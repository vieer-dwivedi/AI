import contextlib
import io
import json
import os
import sys
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from unittest import mock

FRAMEWORK = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(FRAMEWORK))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import cli
import evals
from agent import Agent
from config import LLMConfig
from llm import AnthropicProvider, LLMError, LLMProvider, LLMResponse, create_provider
from test_framework import Base, Scripted, tool  # noqa: E402


class FakeServer:
    """Local HTTP server that records requests and replays queued (status, json) responses."""

    def __init__(self, responses):
        self.responses = list(responses)
        self.requests = []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
                outer.requests.append({
                    "path": self.path,
                    "headers": {k.lower(): v for k, v in self.headers.items()},
                    "body": json.loads(body),
                })
                status, payload = outer.responses.pop(0) if outer.responses else (200, {})
                data = json.dumps(payload).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *args):
                pass

        self.httpd = HTTPServer(("127.0.0.1", 0), Handler)
        self.port = self.httpd.server_address[1]
        threading.Thread(target=self.httpd.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True).start()

    @property
    def url(self):
        return f"http://127.0.0.1:{self.port}/v1"

    def stop(self):
        self.httpd.shutdown()
        self.httpd.server_close()


def openai_reply(text, pt=11, ct=7):
    return 200, {"choices": [{"message": {"content": text}}], "usage": {"prompt_tokens": pt, "completion_tokens": ct}}


MSGS = [{"role": "system", "content": "sys"}, {"role": "user", "content": "hi"}]


class ProviderTests(unittest.TestCase):
    def serve(self, responses):
        srv = FakeServer(responses)
        self.addCleanup(srv.stop)
        return srv

    def provider(self, srv, provider="openai_compatible", key_env="AGENTFW_TEST_KEY", **kw):
        os.environ["AGENTFW_TEST_KEY"] = "secret123"
        self.addCleanup(os.environ.pop, "AGENTFW_TEST_KEY", None)
        cfg = LLMConfig(provider=provider, model="m1", base_url=srv.url, api_key_env=key_env,
                        temperature=0.5, max_output_tokens=50, max_retries=2, **kw)
        return create_provider(cfg)

    # ---- OpenAI-compatible
    def test_openai_request_and_response(self):
        srv = self.serve([openai_reply("hello", 11, 7)])
        r = self.provider(srv).chat(MSGS)
        self.assertEqual((r.text, r.input_tokens, r.output_tokens), ("hello", 11, 7))
        req = srv.requests[0]
        self.assertEqual(req["path"], "/v1/chat/completions")
        self.assertEqual(req["headers"]["authorization"], "Bearer secret123")
        self.assertEqual(req["body"], {"model": "m1", "messages": MSGS, "temperature": 0.5, "max_tokens": 50})

    def test_openai_without_key_sends_no_auth_header(self):  # e.g. Ollama
        srv = self.serve([openai_reply("ok")])
        self.provider(srv, key_env="").chat(MSGS)
        self.assertNotIn("authorization", srv.requests[0]["headers"])

    def test_missing_api_key_env_is_a_clear_error_and_sends_nothing(self):
        srv = self.serve([openai_reply("ok")])
        p = self.provider(srv, key_env="AGENTFW_DOES_NOT_EXIST")
        with self.assertRaisesRegex(LLMError, "AGENTFW_DOES_NOT_EXIST"):
            p.chat(MSGS)
        self.assertEqual(srv.requests, [])

    def test_retries_on_server_errors_then_succeeds(self):
        srv = self.serve([(500, {"error": "boom"}), (429, {"error": "slow down"}), openai_reply("finally")])
        with mock.patch("llm.time.sleep") as sleep:
            r = self.provider(srv).chat(MSGS)
        self.assertEqual(r.text, "finally")
        self.assertEqual(len(srv.requests), 3)
        self.assertEqual(sleep.call_count, 2)

    def test_gives_up_after_max_retries(self):
        srv = self.serve([(503, {"error": "down"})] * 5)
        with mock.patch("llm.time.sleep"):
            with self.assertRaisesRegex(LLMError, "HTTP 503"):
                self.provider(srv).chat(MSGS)
        self.assertEqual(len(srv.requests), 3)  # 1 try + 2 retries

    def test_client_errors_are_not_retried(self):
        srv = self.serve([(400, {"error": "bad request: model not found"})] * 3)
        with mock.patch("llm.time.sleep") as sleep:
            with self.assertRaisesRegex(LLMError, "model not found"):
                self.provider(srv).chat(MSGS)
        self.assertEqual(len(srv.requests), 1)
        sleep.assert_not_called()

    def test_unexpected_response_shape(self):
        srv = self.serve([(200, {"nope": True})])
        with self.assertRaisesRegex(LLMError, "Unexpected response shape"):
            self.provider(srv).chat(MSGS)

    def test_network_error(self):
        srv = FakeServer([])
        url = srv.url
        srv.stop()  # nothing is listening any more
        cfg = LLMConfig(provider="openai_compatible", model="m", base_url=url, max_retries=1, timeout=2)
        with mock.patch("llm.time.sleep"):
            with self.assertRaisesRegex(LLMError, "Network error"):
                create_provider(cfg).chat(MSGS)

    # ---- Anthropic
    def test_anthropic_request_and_response(self):
        srv = self.serve([(200, {"content": [{"type": "text", "text": "hel"}, {"type": "tool_use", "id": "x"},
                                             {"type": "text", "text": "lo"}],
                                 "usage": {"input_tokens": 21, "output_tokens": 4}})])
        msgs = [{"role": "system", "content": "be brief"}, {"role": "assistant", "content": "earlier"},
                {"role": "user", "content": "one"}, {"role": "user", "content": "two"}]
        r = self.provider(srv, provider="anthropic").chat(msgs)
        self.assertEqual((r.text, r.input_tokens, r.output_tokens), ("hello", 21, 4))
        req = srv.requests[0]
        self.assertEqual(req["path"], "/v1/messages")
        self.assertEqual(req["headers"]["x-api-key"], "secret123")
        self.assertEqual(req["headers"]["anthropic-version"], "2023-06-01")
        self.assertEqual(req["body"]["system"], "be brief")
        self.assertEqual(req["body"]["max_tokens"], 50)
        # must start with a user turn and never have two same-role turns in a row
        self.assertEqual(req["body"]["messages"], [
            {"role": "user", "content": "(conversation continues)"},
            {"role": "assistant", "content": "earlier"},
            {"role": "user", "content": "one\n\ntwo"},
        ])

    def test_anthropic_convert_edge_cases(self):
        system, msgs = AnthropicProvider._convert([{"role": "system", "content": "s"}])
        self.assertEqual((system, msgs[0]["role"]), ("s", "user"))

    # ---- the whole agent loop over real HTTP
    def test_agent_loop_over_http(self):
        srv = self.serve([openai_reply(json.dumps({"tool": "calculator", "args": {"expression": "2+2"}})),
                          openai_reply("The answer is 4.")])
        from config import Config
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            cfg = Config(root=Path(tmp))
            cfg.llm = LLMConfig(provider="openai_compatible", model="m1", base_url=srv.url, max_output_tokens=200)
            cfg.memory.memory_file = str(Path(tmp) / "m.json")
            cfg.metrics.export_every_run = False
            cfg.logging.trace_file = ""
            cfg.planning.status_file = ""
            agent = Agent(cfg, "You are a test agent.")
            self.assertEqual(agent.run("what is 2+2?"), "The answer is 4.")
        self.assertEqual(len(srv.requests), 2)
        self.assertEqual(srv.requests[1]["body"]["messages"][-1]["content"], "[tool_result:calculator]\n4")
        self.assertEqual(agent.metrics_snapshot()["llm"]["input_tokens"], 22)  # real usage numbers, not estimates


class RepairTests(Base):
    def test_malformed_tool_call_is_repaired(self):
        a = self.agent(['{"tool": "calculator", "args": {expression: "1+1"}}',  # invalid JSON
                        tool("calculator", expression="1+1"), "two"])
        self.assertEqual(a.run("add"), "two")
        self.assertEqual([e["attempt"] for e in a.events if e["type"] == "repair"], [1])
        self.assertIn("not valid JSON", a.prov.calls[1][-1]["content"])  # the model was told what went wrong

    def test_repair_gives_up_after_two_tries(self):
        bad = '{"tool": broken'
        a = self.agent([bad] * 5)
        self.assertEqual(a.run("go"), bad)
        self.assertEqual(len(a.prov.calls), 3)

    def test_ordinary_braces_are_not_a_repair(self):
        a = self.agent(["Use {curly} braces like this."])
        self.assertEqual(a.run("go"), "Use {curly} braces like this.")
        self.assertEqual(len(a.prov.calls), 1)


class Boom(LLMProvider):
    def chat(self, messages):
        raise RuntimeError("provider exploded")


class EvalTests(Base):
    def run_cases(self, cases, reply_lists):
        queue = list(reply_lists)
        return evals.run_cases(self.cfg(), "You are a test agent.", cases, lambda: Scripted(queue.pop(0)))

    def test_pass_and_fail_reporting(self):
        report = self.run_cases(
            [
                {"name": "good", "input": "2+2?", "expect_contains": ["4"], "expect_tools": ["calculator"],
                 "forbid_tools": ["read_file"], "max_steps": 2},
                {"name": "bad", "input": "x", "expect_contains": ["xyz"], "expect_tools": ["calculator"],
                 "expect_not_contains": ["no tools"]},
                {"name": "limits", "input": "go", "max_steps": 1, "max_tokens": 5},
                {"name": "plan", "input": "p", "expect_plan_percent": 100},
                {"name": "multi", "inputs": ["first", "second"], "expect_contains": ["second reply"]},
            ],
            [
                [tool("calculator", expression="2+2"), "It is 4"],
                ["no tools used here"],
                [tool("calculator", expression="1+1"), "done"],
                [tool("plan_create", goal="g", steps=["a", "b"]), tool("plan_update", id=1, status="done"), "ok"],
                ["first reply", "second reply"],
            ],
        )
        res = {r["name"]: r for r in report["results"]}
        self.assertTrue(res["good"]["passed"])
        self.assertEqual(res["good"]["tools"], ["calculator"])
        self.assertFalse(res["bad"]["passed"])
        self.assertEqual(len(res["bad"]["failures"]), 3)
        self.assertEqual(len(res["limits"]["failures"]), 2)  # steps and tokens
        self.assertIn("plan progress is 50%", res["plan"]["failures"][0])
        self.assertTrue(res["multi"]["passed"])
        self.assertEqual((report["total"], report["passed"], report["failed"]), (5, 2, 3))
        text = evals.format_report(report)
        self.assertIn("[FAIL] bad", text)
        self.assertIn("2/5 passed", text)

    def test_crashing_agent_is_a_failed_case(self):
        report = evals.run_cases(self.cfg(), "p", [{"name": "boom", "input": "x"}], lambda: Boom(self.cfg().llm))
        self.assertFalse(report["results"][0]["passed"])
        self.assertIn("provider exploded", report["results"][0]["failures"][0])

    def test_evals_never_touch_real_memory(self):
        cfg = self.cfg()
        evals.run_cases(cfg, "p", [{"input": "remember the secret handshake"}], lambda: Scripted([
            tool("remember", text="the secret handshake"), "ok"]))
        self.assertFalse(Path(cfg.memory.memory_file).exists())
        self.assertFalse((self.tmp / "trace.jsonl").exists())

    def test_load_cases_validation(self):
        p = self.tmp / "c.json"
        p.write_text(json.dumps({"cases": [{"input": "hi"}]}))
        self.assertEqual(len(evals.load_cases(p)), 1)
        for bad in ([], [{"name": "no input"}], {"cases": "nope"}):
            p.write_text(json.dumps(bad))
            with self.assertRaises(ValueError):
                evals.load_cases(p)


class EvalCLITests(Base):
    def project(self, cases):
        (self.tmp / "agents").mkdir()
        (self.tmp / "agents" / "prompt.md").write_text("You are a CLI test agent.")
        cfgp = self.tmp / "agents" / "configfile.config"
        cfgp.write_text("[logging]\ntrace_file =\n")
        cases_path = self.tmp / "cases.json"
        cases_path.write_text(json.dumps(cases))
        return cfgp, cases_path

    def run_cli(self, *argv):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = cli.main(list(argv))
        return code, out.getvalue(), err.getvalue()

    def test_exit_codes_and_report_file(self):
        cfgp, cases = self.project([{"name": "calc", "input": "calc 6*7", "expect_contains": ["42"]}])
        report = self.tmp / "report.json"
        code, out, _ = self.run_cli("--config", str(cfgp), "--eval", str(cases), "--eval-report", str(report))
        self.assertEqual(code, 0)
        self.assertIn("1/1 passed", out)
        self.assertEqual(json.loads(report.read_text())["passed"], 1)

        cases.write_text(json.dumps([{"name": "nope", "input": "hello", "expect_contains": ["zzz"]}]))
        code, out, _ = self.run_cli("--config", str(cfgp), "--eval", str(cases))
        self.assertEqual(code, 1)
        self.assertIn("[FAIL] nope", out)

        cases.write_text("not json")
        code, _, err = self.run_cli("--config", str(cfgp), "--eval", str(cases))
        self.assertEqual(code, 2)
        self.assertIn("Eval error", err)

    @unittest.skipUnless((FRAMEWORK / "evals" / "sample_evals.json").is_file(), "sample evals not present")
    def test_shipped_sample_evals_pass_on_mock(self):
        cfgp, _ = self.project([{"input": "x"}])
        code, out, _ = self.run_cli("--config", str(cfgp), "--eval", str(FRAMEWORK / "evals" / "sample_evals.json"))
        self.assertEqual(code, 0, out)


if __name__ == "__main__":
    unittest.main()
