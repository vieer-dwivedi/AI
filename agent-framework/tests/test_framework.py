import os, sys, tempfile, unittest
from pathlib import Path

FRAMEWORK = Path(__file__).resolve().parent.parent  # /agent-framework
sys.path.insert(0, str(FRAMEWORK))

from agent import Agent, parse_tool_call, load_prompt
from config import ConfigError, ContextConfig, load_config
from context import ContextManager
from tools import safe_eval

CONFIG = FRAMEWORK.parent / "agents" / "configfile.config"  # /agents/configfile.config


class ConfigTests(unittest.TestCase):
    def test_loads_default(self):
        cfg = load_config(CONFIG)
        self.assertEqual(cfg.root, FRAMEWORK.parent)
        self.assertTrue(cfg.tools.enabled_list)

    def test_env_override(self):
        os.environ["AGENTFW_LLM_MODEL"] = "xyz"
        try:
            self.assertEqual(load_config(CONFIG).llm.model, "xyz")
        finally:
            del os.environ["AGENTFW_LLM_MODEL"]

    def test_bad_value(self):
        os.environ["AGENTFW_CONTEXT_MAX_CONTEXT_TOKENS"] = "lots"
        try:
            with self.assertRaises(ConfigError):
                load_config(CONFIG)
        finally:
            del os.environ["AGENTFW_CONTEXT_MAX_CONTEXT_TOKENS"]

    def test_missing_config(self):
        with self.assertRaises(ConfigError):
            load_config("nope.config")

    def test_missing_prompt(self):
        with self.assertRaises(ConfigError):
            load_prompt(Path("/nonexistent/prompt.md"))


class ContextTests(unittest.TestCase):
    def cm(self, **kw):
        base = dict(max_context_tokens=600, keep_last_messages=2, max_message_tokens=200, strategy="truncate")
        base.update(kw)
        return ContextManager(ContextConfig(**base), "SYSTEM", reserve_output_tokens=100)

    def test_truncate_keeps_budget_and_latest(self):
        c = self.cm()
        for i in range(40):
            c.add("user" if i % 2 == 0 else "assistant", f"message {i} " + "x" * 200)
        out = c.build()
        self.assertLessEqual(c.total_tokens(), c.budget)
        self.assertIn("message 39", out[-1]["content"])
        self.assertGreater(c.stats["dropped_messages"], 0)

    def test_pinned_survives(self):
        c = self.cm()
        c.add("user", "IMPORTANT FACT", pinned=True)
        for i in range(40):
            c.add("assistant", "y" * 200)
        c.build()
        self.assertTrue(any(m.content == "IMPORTANT FACT" for m in c.messages))

    def test_clamp_big_message(self):
        c = self.cm()
        c.add("user", "z" * 50000)
        self.assertIn("truncated", c.messages[0].content)
        self.assertLess(len(c.messages[0].content), 2000)

    def test_summarize(self):
        c = self.cm(strategy="summarize")
        c.summarizer = lambda old, prior: f"summary of {len(old)} msgs"
        for i in range(30):
            c.add("user" if i % 2 == 0 else "assistant", "w" * 150)
        out = c.build()
        self.assertIn("summary of", out[0]["content"])
        self.assertGreater(c.stats["summarized_messages"], 0)
        self.assertLessEqual(c.total_tokens(), c.budget)

    def test_summarizer_failure_falls_back(self):
        c = self.cm(strategy="summarize")
        def boom(old, prior): raise RuntimeError("down")
        c.summarizer = boom
        for i in range(30):
            c.add("user", "w" * 150)
        c.build()
        self.assertLessEqual(c.total_tokens(), c.budget)

    def test_state_roundtrip(self):
        c = self.cm()
        c.add("user", "hi"); c.summary = "S"
        d = self.cm(); d.load_state(c.to_state())
        self.assertEqual((d.summary, d.messages[0].content), ("S", "hi"))


class ToolTests(unittest.TestCase):
    def test_parse(self):
        self.assertEqual(parse_tool_call('ok {"tool":"a","args":{"x":1}} done'), ("a", {"x": 1}))
        self.assertIsNone(parse_tool_call("plain answer {not json}"))

    def test_calc_safe(self):
        self.assertEqual(safe_eval("2*(3+4)"), 14)
        for bad in ["__import__('os')", "2**9999", "open('x')"]:
            with self.assertRaises(Exception):
                safe_eval(bad)


class AgentTests(unittest.TestCase):
    """Uses the mock provider regardless of what the real config says."""

    def cfg(self, tmp=None):
        cfg = load_config(CONFIG)
        cfg.llm.provider, cfg.llm.model = "mock", "mock-1"
        cfg.tools.enabled = "current_time, calculator"
        if tmp:
            cfg.memory.session_dir = tmp
        return cfg

    def make(self, session=None, tmp=None):
        return Agent.from_files(self.cfg(tmp), session=session)

    def test_plain_reply(self):
        self.assertIn("hello", self.make().run("hello"))

    def test_tool_loop(self):
        self.assertIn("14", self.make().run("calc 2*(3+4)"))

    def test_tool_error_is_reported_not_raised(self):
        a = self.make()
        self.assertIn("ERROR", a.tools.call("calculator", {"expression": "import os"}))

    def test_session_resume(self):
        with tempfile.TemporaryDirectory() as d:
            a = self.make("s1", d); a.run("remember banana")
            b = self.make("s1", d)
            self.assertTrue(any("banana" in m.content for m in b.ctx.messages))

    def test_long_conversation_stays_in_budget(self):
        cfg = self.cfg()
        cfg.context.max_context_tokens = 1500
        a = Agent.from_files(cfg)
        for i in range(60):
            a.run(f"turn {i} " + "lorem ipsum " * 40)
        self.assertLessEqual(a.ctx.total_tokens(), a.ctx.budget)
        self.assertTrue(a.ctx.summary)


if __name__ == "__main__":
    unittest.main()
