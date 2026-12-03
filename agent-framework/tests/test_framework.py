import contextlib
import io
import json
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path

FRAMEWORK = Path(__file__).resolve().parent.parent  # /agent-framework
sys.path.insert(0, str(FRAMEWORK))

import cli
from agent import Agent, extract_thinking, load_prompt, parse_tool_call
from config import Config, ConfigError, ContextConfig, load_config
from context import ContextManager
from llm import LLMProvider, LLMResponse
from memory import LongTermMemory
from metrics import Metrics, export_snapshot, format_metrics, to_prometheus
from planner import Plan, PlanError, write_status
from safety import LoopGuard, redact, run_with_timeout
from tools import safe_eval

SHIPPED_CONFIG = FRAMEWORK.parent / "agents" / "configfile.config"


class Scripted(LLMProvider):
    """Returns canned replies in order; records every request."""

    def __init__(self, replies, tokens=(10, 5)):
        self.replies, self.calls, self.tokens = list(replies), [], tokens

    def chat(self, messages):
        self.calls.append(messages)
        text = self.replies.pop(0) if self.replies else "done"
        return LLMResponse(text, *self.tokens)


def tool(name, **args):
    return json.dumps({"tool": name, "args": args})


class Base(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.addCleanup(self._tmp.cleanup)

    def cfg(self, **sections):
        c = Config(root=self.tmp)
        c.memory.memory_file = str(self.tmp / "mem.json")
        c.memory.session_dir = str(self.tmp / "sessions")
        c.planning.status_file = str(self.tmp / "plan.json")
        c.metrics.export_path = str(self.tmp / "metrics.json")
        c.logging.trace_file = str(self.tmp / "trace.jsonl")
        c.tools.workspace = str(self.tmp)
        for sec, vals in sections.items():
            for k, v in vals.items():
                setattr(getattr(c, sec), k, v)
        return c

    def agent(self, replies, cfg=None, **kw):
        prov = Scripted(replies)
        a = Agent(cfg or self.cfg(), "You are a test agent.", provider=prov, **kw)
        a.events = []
        a.on(a.events.append)
        a.prov = prov
        return a


# ---------------------------------------------------------------- config
class ConfigTests(Base):
    def write_config(self, body):
        d = self.tmp / "agents"
        d.mkdir(exist_ok=True)
        p = d / "configfile.config"
        p.write_text(body)
        return p

    def test_defaults_and_root(self):
        p = self.write_config("[llm]\nmodel = abc\n")
        cfg = load_config(p)
        self.assertEqual(cfg.llm.model, "abc")
        self.assertEqual(cfg.root, self.tmp)
        self.assertTrue(cfg.planning.enabled and cfg.memory.enabled and cfg.metrics.enabled)

    def test_env_override_and_bad_value(self):
        p = self.write_config("[llm]\nmodel = abc\n")
        os.environ["AGENTFW_LLM_MODEL"] = "xyz"
        try:
            self.assertEqual(load_config(p).llm.model, "xyz")
        finally:
            del os.environ["AGENTFW_LLM_MODEL"]
        os.environ["AGENTFW_CONTEXT_MAX_CONTEXT_TOKENS"] = "lots"
        try:
            with self.assertRaises(ConfigError):
                load_config(p)
        finally:
            del os.environ["AGENTFW_CONTEXT_MAX_CONTEXT_TOKENS"]

    def test_validation(self):
        for body in ["[metrics]\nformat = xml\n", "[safety]\ntool_timeout = -1\n", "[llm]\nprovider = nope\n"]:
            with self.assertRaises(ConfigError):
                load_config(self.write_config(body))

    def test_missing_files(self):
        with self.assertRaises(ConfigError):
            load_config(self.tmp / "nope.config")
        with self.assertRaises(ConfigError):
            load_prompt(self.tmp / "nope.md")

    @unittest.skipUnless(SHIPPED_CONFIG.is_file(), "shipped config not present")
    def test_shipped_config_loads(self):
        cfg = load_config(SHIPPED_CONFIG)
        self.assertEqual(cfg.root, FRAMEWORK.parent)


# ---------------------------------------------------------------- context
class ContextTests(unittest.TestCase):
    def cm(self, **kw):
        base = dict(max_context_tokens=600, keep_last_messages=2, max_message_tokens=200, strategy="truncate")
        base.update(kw)
        return ContextManager(ContextConfig(**base), "SYSTEM", reserve_output_tokens=100)

    def test_truncate(self):
        c = self.cm()
        for i in range(40):
            c.add("user" if i % 2 == 0 else "assistant", f"message {i} " + "x" * 200)
        out = c.build()
        self.assertLessEqual(c.total_tokens(), c.budget)
        self.assertIn("message 39", out[-1]["content"])

    def test_pinned_and_clamp(self):
        c = self.cm()
        c.add("user", "IMPORTANT", pinned=True)
        for _ in range(40):
            c.add("assistant", "y" * 200)
        c.build()
        self.assertTrue(any(m.content == "IMPORTANT" for m in c.messages))
        c.add("user", "z" * 50000)
        self.assertIn("truncated", c.messages[-1].content)

    def test_summarize_and_fallback(self):
        c = self.cm(strategy="summarize")
        c.summarizer = lambda old, prior: f"summary of {len(old)} msgs"
        for i in range(30):
            c.add("user" if i % 2 == 0 else "assistant", "w" * 150)
        self.assertIn("summary of", c.build()[0]["content"])
        self.assertLessEqual(c.total_tokens(), c.budget)

        d = self.cm(strategy="summarize")
        d.summarizer = lambda old, prior: (_ for _ in ()).throw(RuntimeError("down"))
        for _ in range(30):
            d.add("user", "w" * 150)
        d.build()
        self.assertLessEqual(d.total_tokens(), d.budget)

    def test_blocks_count_and_clear(self):
        c = self.cm()
        base = c.total_tokens()
        c.set_block("plan", "## Plan\n" + "step " * 100)
        self.assertGreater(c.total_tokens(), base)
        self.assertIn("## Plan", c.system_text())
        c.set_block("plan", "")
        self.assertEqual(c.total_tokens(), base)

    def test_state_roundtrip(self):
        c = self.cm()
        c.add("user", "hi")
        c.summary = "S"
        d = self.cm()
        d.load_state(c.to_state())
        self.assertEqual((d.summary, d.messages[0].content), ("S", "hi"))


# ---------------------------------------------------------------- planner
class PlannerTests(Base):
    def test_create_update_progress(self):
        p = Plan.create("goal", ["a", "b", "c", "d"])
        self.assertEqual(p.progress()["percent"], 0)
        p.update(1, "done")
        p.update(2, "completed", "ok")  # alias
        p.update(3, "in progress")  # alias
        pr = p.progress()
        self.assertEqual((pr["done"], pr["in_progress"], pr["pending"], pr["percent"]), (2, 1, 1, 50))
        self.assertEqual(pr["current"], "c")
        p.update(3, "skipped")
        p.update(4, "done")
        self.assertTrue(p.finished)
        self.assertEqual(p.progress()["percent"], 100)

    def test_rendering(self):
        p = Plan.create("g", ["one", "two"])
        p.update(1, "done", "fine")
        self.assertEqual(p.render_bar(10, ascii=True), "[#####-----] 1/2 50%")
        cl = p.render_checklist()
        self.assertIn("[x] 1. one  (fine)", cl)
        self.assertIn("[ ] 2. two", cl)
        p.update(2, "failed")
        self.assertIn("[!] 2. two", p.render_checklist())
        self.assertFalse(p.finished)

    def test_errors(self):
        with self.assertRaises(PlanError):
            Plan.create("g", [])
        with self.assertRaises(PlanError):
            Plan.create("g", ["x"] * 31)
        p = Plan.create("g", ["a"])
        with self.assertRaises(PlanError):
            p.update(9, "done")
        with self.assertRaises(PlanError):
            p.update(1, "nonsense")

    def test_add_step_after_and_roundtrip(self):
        p = Plan.create("g", ["a", "c"])
        s = p.add_step("b", after=1)
        self.assertEqual([x.title for x in p.steps], ["a", "b", "c"])
        self.assertEqual(s.id, 3)
        q = Plan.from_dict(p.to_dict())
        self.assertEqual(q.render_checklist(), p.render_checklist())

    def test_status_file(self):
        p = Plan.create("g", ["a", "b"])
        p.update(1, "done")
        path = self.tmp / "s" / "status.json"
        write_status(path, p)
        d = json.loads(path.read_text())
        self.assertEqual(d["progress"]["percent"], 50)
        self.assertIn("1/2", d["bar"])
        write_status(path, None)
        self.assertIsNone(json.loads(path.read_text())["goal"])


# ---------------------------------------------------------------- memory & safety
class MemoryTests(Base):
    def test_add_search_forget_persist(self):
        path = self.tmp / "m.json"
        m = LongTermMemory(path)
        m.add("The user prefers green tea", ["drinks"])
        m.add("Project deadline is Friday")
        m.add("Favorite language is Python")
        hits = m.search("what tea do I like?")
        self.assertEqual(hits[0][1].text, "The user prefers green tea")
        self.assertEqual(m.search("completely unrelated zebra"), [])
        m2 = LongTermMemory(path)  # persisted
        self.assertEqual(len(m2.all()), 3)
        self.assertTrue(m2.forget(2))
        self.assertFalse(m2.forget(99))
        self.assertEqual(len(LongTermMemory(path).all()), 2)

    def test_dedupe_redact_prune(self):
        m = LongTermMemory(self.tmp / "m.json", max_items=3)
        a = m.add("likes tea")
        b = m.add("  Likes   TEA ")
        self.assertEqual(a.id, b.id)
        item = m.add("my api_key = sk-abcdefghijklmnopqrstuvwxyz123456")
        self.assertNotIn("sk-abcdef", item.text)
        self.assertIn("[REDACTED]", item.text)
        for i in range(5):
            m.add(f"fact number {i}")
        self.assertEqual(len(m.all()), 3)

    def test_corrupt_file_is_survivable(self):
        p = self.tmp / "m.json"
        p.write_text("{ not json")
        m = LongTermMemory(p)
        self.assertEqual(m.all(), [])
        self.assertTrue(p.with_suffix(".corrupt").exists())


class SafetyTests(unittest.TestCase):
    def test_redact(self):
        s = redact("Authorization: Bearer abcdefghijklmnop1234 and password=hunter2 AKIAABCDEFGHIJKLMNOP")
        self.assertNotIn("hunter2", s)
        self.assertNotIn("abcdefghijklmnop1234", s)
        self.assertNotIn("AKIAABCDEFGHIJKLMNOP", s)

    def test_timeout(self):
        self.assertEqual(run_with_timeout(lambda: 5, 1), 5)
        with self.assertRaises(TimeoutError):
            run_with_timeout(lambda: time.sleep(2), 0.1)
        with self.assertRaises(ValueError):
            run_with_timeout(lambda: (_ for _ in ()).throw(ValueError("x")), 1)

    def test_loop_guard(self):
        g = LoopGuard(3)
        self.assertEqual([g.check("a", {"x": 1}) for _ in range(3)], [1, 2, 3])
        self.assertEqual(g.check("a", {"x": 2}), 1)

    def test_calc_safe(self):
        self.assertEqual(safe_eval("2*(3+4)"), 14)
        for bad in ["__import__('os')", "2**9999", "open('x')"]:
            with self.assertRaises(Exception):
                safe_eval(bad)


# ---------------------------------------------------------------- metrics
class MetricsTests(Base):
    def test_snapshot_math(self):
        m = Metrics(price_input_per_1k=1.0, price_output_per_1k=2.0)
        for s in (0.1, 0.2, 0.3, 0.4):
            m.record_llm("chat", s, 1000, 500)
        m.record_llm("summarize", 0.5, 0, 0, estimated=True, error=True)
        m.record_tool("calc", 0.01)
        m.record_tool("calc", 0.03, error=True)
        m.record_run(2.0, 4, True)
        m.record_run(1.0, 2, False)
        s = m.snapshot(memory_items=3)
        self.assertEqual(s["llm"]["calls"], 5)
        self.assertEqual(s["llm"]["errors"], 1)
        self.assertEqual(s["llm"]["total_tokens"], 6000)
        self.assertEqual(s["llm"]["latency_ms"]["max"], 500.0)
        self.assertEqual(s["tools"]["by_name"]["calc"], {"calls": 2, "errors": 1, "avg_ms": 20.0})
        self.assertEqual((s["runs"]["count"], s["runs"]["failures"], s["runs"]["avg_steps"]), (2, 1, 3.0))
        self.assertEqual(s["cost_usd"], 8.0)  # 4000 in * $1/1k + 2000 out * $2/1k
        self.assertIn("LLM", format_metrics(s))

    def test_exports(self):
        s = Metrics().snapshot(context={"used_tokens": 5, "budget_tokens": 10, "percent": 50.0,
                                        "summarized_messages": 0, "dropped_messages": 0},
                               plan={"percent": 40, "finished": 2, "total": 5}, memory_items=1)
        prom = to_prometheus(s)
        for needle in ("# TYPE agentfw_llm_calls_total counter", 'agentfw_tokens_total{type="input"}',
                       "agentfw_plan_progress_percent 40", "agentfw_memory_items 1"):
            self.assertIn(needle, prom)
        j = export_snapshot(s, self.tmp / "a" / "m.json", "json")
        self.assertEqual(json.loads(j.read_text())["memory_items"], 1)
        p = self.tmp / "m.jsonl"
        export_snapshot(s, p, "jsonl")
        export_snapshot(s, p, "jsonl")
        self.assertEqual(len(p.read_text().strip().splitlines()), 2)
        export_snapshot(s, self.tmp / "m.prom", "prometheus")
        self.assertIn("agentfw_runs_total", (self.tmp / "m.prom").read_text())


# ---------------------------------------------------------------- agent
class AgentTests(Base):
    def test_parse_and_think_extraction(self):
        self.assertEqual(parse_tool_call('ok {"tool":"a","args":{"x":1}} done'), ("a", {"x": 1}))
        self.assertIsNone(parse_tool_call("plain {not json}"))
        self.assertEqual(extract_thinking("<think>a</think>hello<think>b</think>"), ("hello", ["a", "b"]))
        self.assertEqual(extract_thinking("hi <think>cut off"), ("hi", ["cut off"]))

    def test_plan_flow_checklist_and_progress(self):
        a = self.agent([
            tool("plan_create", goal="ship it", steps=["design", "build", "test"]),
            tool("plan_update", id=1, status="done", note="ok"),
            tool("plan_update", id=2, status="done"),
            tool("plan_update", id=3, status="done"),
            "All shipped.",
        ])
        out = a.run("please ship it")
        self.assertEqual(out, "All shipped.")
        self.assertTrue(a.plan.finished)
        self.assertEqual(a.progress()["percent"], 100)
        self.assertIn("100%", a.progress_bar(10, ascii=True))
        plan_events = [e for e in a.events if e["type"] == "plan"]
        self.assertEqual([e["progress"]["percent"] for e in plan_events], [0, 33, 67, 100])
        status = json.loads((self.tmp / "plan.json").read_text())
        self.assertEqual(status["progress"]["percent"], 100)
        # model sees the live plan in its system prompt on later turns
        self.assertIn("## Current plan: ship it", a.prov.calls[2][0]["content"])
        self.assertIn("[x] 1. design", a.prov.calls[2][0]["content"])

    def test_plan_errors_do_not_crash(self):
        a = self.agent([tool("plan_update", id=1, status="done"), tool("plan_create", goal="g", steps=[]),
                        tool("plan_create", goal="g", steps="a; b"), tool("plan_update", id=9, status="done"), "ok"])
        a.run("go")
        self.assertEqual(len(a.plan.steps), 2)  # string steps are split leniently
        errs = [e for e in a.events if e["type"] == "tool_result" and not e["ok"]]
        self.assertEqual(len(errs), 3)

    def test_think_tool_and_tags(self):
        a = self.agent([tool("think", thought="step one"), "<think>hmm</think>The answer."])
        self.assertEqual(a.run("question"), "The answer.")
        thoughts = [e["text"] for e in a.events if e["type"] == "think"]
        self.assertEqual(thoughts, ["step one", "hmm"])
        self.assertNotIn("<think>", " ".join(m.content for m in a.ctx.messages))

    def test_memory_tools_and_cross_session_injection(self):
        a = self.agent([tool("remember", text="User's cat is named Miso", tags="pets"), "Saved."])
        a.run("remember my cat")
        a2 = self.agent(["Her name is Miso."])  # brand new agent, same memory file
        a2.run("what is my cat called?")
        self.assertIn("Miso", a2.prov.calls[0][0]["content"])
        self.assertTrue(any(e["type"] == "memory" and e["action"] == "inject" for e in a2.events))
        a3 = self.agent([tool("forget", id=1), "Forgotten."])
        a3.run("forget the cat")
        self.assertEqual(LongTermMemory(self.tmp / "mem.json").all(), [])

    def test_memory_disabled_has_no_tools(self):
        a = self.agent(["hi"], cfg=self.cfg(memory={"enabled": False}, planning={"enabled": False},
                                            agent={"think_tool": False}))
        self.assertNotIn("remember", a.tools.names)
        self.assertNotIn("plan_create", a.tools.names)
        self.assertNotIn("think", a.tools.names)

    def test_session_resume_restores_plan(self):
        cfg = self.cfg()
        a = Agent(cfg, "p", provider=Scripted([tool("plan_create", goal="g", steps=["a", "b"]),
                                               tool("plan_update", id=1, status="done"), "ok"]), session="s1")
        a.run("go")
        b = Agent(cfg, "p", provider=Scripted(["x"]), session="s1")
        self.assertEqual(b.progress()["percent"], 50)
        self.assertTrue(any("go" in m.content for m in b.ctx.messages))

    def test_metrics_after_run(self):
        a = self.agent([tool("calculator", expression="2+2"), tool("calculator", expression="bad("), "four"])
        a.run("math")
        s = a.metrics_snapshot()
        self.assertEqual(s["llm"]["calls"], 3)
        self.assertEqual(s["llm"]["input_tokens"], 30)
        self.assertEqual(s["tools"]["by_name"]["calculator"]["calls"], 2)
        self.assertEqual(s["tools"]["errors"], 1)
        self.assertEqual(s["runs"]["count"], 1)
        exported = json.loads((self.tmp / "metrics.json").read_text())  # exported automatically
        self.assertEqual(exported["llm"]["calls"], 3)

    def test_estimated_tokens_when_provider_reports_none(self):
        prov = Scripted(["hello there"], tokens=(0, 0))
        a = Agent(self.cfg(), "p", provider=prov)
        a.run("hi")
        s = a.metrics_snapshot()
        self.assertEqual(s["llm"]["calls_with_estimated_tokens"], 1)
        self.assertGreater(s["llm"]["input_tokens"], 0)

    def test_run_limits(self):
        a = self.agent([tool("calculator", expression="1+1")] * 5,
                       cfg=self.cfg(safety={"max_run_tokens": 20}))
        out = a.run("go")
        self.assertIn("token budget", out)
        self.assertEqual(a.metrics_snapshot()["runs"]["failures"], 1)
        self.assertTrue(any(e["type"] == "limit" for e in a.events))

    def test_max_steps(self):
        calls = [tool("calculator", expression=f"{i}+1") for i in range(20)]
        a = self.agent(calls, cfg=self.cfg(agent={"max_steps": 3}))
        self.assertIn("stopped after 3 steps", a.run("go"))
        self.assertEqual(a.metrics_snapshot()["runs"]["failures"], 1)

    def test_loop_guard_blocks_and_aborts(self):
        a = self.agent([tool("calculator", expression="1+1")] * 10, cfg=self.cfg(agent={"max_steps": 10}))
        out = a.run("go")
        self.assertIn("called repeatedly", out)
        self.assertTrue(any(e["type"] == "loop" for e in a.events))

    def test_approval_gate(self):
        (self.tmp / "f.txt").write_text("secret contents")
        cfg = self.cfg(tools={"enabled": "read_file"}, safety={"require_approval": "read_file"})
        denied = self.agent([tool("read_file", path="f.txt"), "ok"], cfg=cfg)
        denied.run("read it")
        res = [e for e in denied.events if e["type"] == "tool_result"][0]
        self.assertFalse(res["ok"])
        self.assertNotIn("secret contents", res["result"])
        asked = []
        allowed = self.agent([tool("read_file", path="f.txt"), "ok"], cfg=cfg,
                             approver=lambda n, args: asked.append((n, args)) or True)
        allowed.run("read it")
        self.assertEqual(asked, [("read_file", {"path": "f.txt"})])
        res = [e for e in allowed.events if e["type"] == "tool_result"][0]
        self.assertIn("secret contents", res["result"])

    def test_workspace_sandbox(self):
        cfg = self.cfg(tools={"enabled": "read_file"})
        a = self.agent([tool("read_file", path="../../etc/passwd"), "ok"], cfg=cfg)
        a.run("read")
        res = [e for e in a.events if e["type"] == "tool_result"][0]
        self.assertFalse(res["ok"])
        self.assertIn("workspace", res["result"])

    def test_tool_timeout(self):
        a = self.agent([tool("slow"), "ok"], cfg=self.cfg(safety={"tool_timeout": 1}))

        @a.tools.register("slow", "sleeps")
        def slow():
            time.sleep(3)
            return "late"

        t0 = time.time()
        a.run("go")
        self.assertLess(time.time() - t0, 2.5)
        res = [e for e in a.events if e["type"] == "tool_result"][0]
        self.assertIn("timed out", res["result"])

    def test_cancel(self):
        a = self.agent([tool("calculator", expression="1+1"), "x"])
        a.on(lambda e: a.cancel() if e["type"] == "tool_result" else None)
        self.assertEqual(a.run("go"), "(cancelled)")

    def test_trace_log_redacts(self):
        a = self.agent(["fine"])
        a.run("my password=hunter2 please")
        text = (self.tmp / "trace.jsonl").read_text()
        self.assertIn("run_start", text)
        self.assertNotIn("hunter2", text)

    def test_broken_listener_does_not_break_agent(self):
        a = self.agent(["fine"])
        a.on(lambda e: 1 / 0)
        with self.assertLogs("agentfw.agent", level="ERROR"):
            self.assertEqual(a.run("hi"), "fine")

    def test_long_conversation_stays_in_budget(self):
        cfg = self.cfg(context={"max_context_tokens": 2000}, llm={"max_output_tokens": 256})
        from llm import MockProvider
        a = Agent(cfg, "p", provider=MockProvider(cfg.llm))
        for i in range(60):
            a.run(f"turn {i} " + "lorem ipsum " * 40)
        self.assertLessEqual(a.ctx.total_tokens(), a.ctx.budget)
        self.assertTrue(a.ctx.summary)

    def test_mock_provider_end_to_end(self):
        from llm import MockProvider
        cfg = self.cfg()
        a = Agent(cfg, "p", provider=MockProvider(cfg.llm))
        self.assertEqual(a.run("calc 2*(3+4)"), "The tool returned: 14")
        self.assertEqual(a.run("plan: a; b; c"), "All plan steps are complete.")
        self.assertEqual(a.progress()["percent"], 100)


# ---------------------------------------------------------------- CLI
class CLITests(Base):
    def project(self):
        (self.tmp / "agents").mkdir()
        (self.tmp / "agents" / "prompt.md").write_text("You are a CLI test agent.")
        cfgp = self.tmp / "agents" / "configfile.config"
        cfgp.write_text("[logging]\ntrace_file =\n")
        return cfgp

    def run_cli(self, *argv, stdin=""):
        out, err = io.StringIO(), io.StringIO()
        old_in = sys.stdin
        sys.stdin = io.StringIO(stdin)
        try:
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                code = cli.main(list(argv))
        finally:
            sys.stdin = old_in
        return code, out.getvalue(), err.getvalue()

    def test_once_shows_checklist_and_bar_on_stderr(self):
        cfgp = self.project()
        code, out, err = self.run_cli("--config", str(cfgp), "--once", "plan: one; two")
        self.assertEqual(code, 0)
        self.assertEqual(out.strip(), "All plan steps are complete.")
        self.assertIn("[x] 1. one", err)
        self.assertIn("100%", err)

    def test_quiet_hides_progress(self):
        cfgp = self.project()
        _, out, err = self.run_cli("--config", str(cfgp), "--quiet", "--once", "plan: one; two")
        self.assertNotIn("100%", err)

    def test_metrics_out_and_format(self):
        cfgp = self.project()
        target = self.tmp / "out.prom"
        code, _, _ = self.run_cli("--config", str(cfgp), "--once", "hello", "--metrics-out", str(target),
                                  "--metrics-format", "prometheus")
        self.assertEqual(code, 0)
        self.assertIn("agentfw_llm_calls_total 1", target.read_text())

    def test_missing_prompt_is_a_clean_error(self):
        cfgp = self.project()
        code, _, err = self.run_cli("--config", str(cfgp), "--prompt", str(self.tmp / "none.md"), "--once", "hi")
        self.assertEqual(code, 2)
        self.assertIn("Prompt file not found", err)

    def test_interactive_commands(self):
        cfgp = self.project()
        stdin = "\n".join(["/plan", "/plan write a poem", "/progress", "/think off", "/remember I like jazz",
                           "/memory", "/metrics", "/forget 1", "/bogus", "/reset", "/quit"]) + "\n"
        code, out, _ = self.run_cli("--config", str(cfgp), "--session", "t", stdin=stdin)
        self.assertEqual(code, 0)
        self.assertIn("no active plan", out)
        self.assertIn("3/3 100%", out)
        self.assertIn("thinking display: off", out)
        self.assertIn("I like jazz", out)
        self.assertIn("LLM", out)
        self.assertIn("unknown command", out)
        self.assertIn("long-term memory kept", out)


if __name__ == "__main__":
    unittest.main()
