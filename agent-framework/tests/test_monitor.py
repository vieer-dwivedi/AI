import contextlib
import io
import json
import os
import socket
import sys
import threading
import time
import unittest
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

FRAMEWORK = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(FRAMEWORK))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import cli
from agent import Agent
from config import ConfigError, MonitorConfig, load_config
from llm import LLMProvider, LLMResponse
from monitor import Monitor
from test_framework import Base, Scripted, tool  # noqa: E402


class Clock:
    def __init__(self, t=1_000_000.0):
        self.t = t

    def __call__(self):
        return self.t


class Flaky(LLMProvider):
    """Raises for the first `fail_times` calls, then answers."""

    def __init__(self, fail_times):
        self.n = fail_times

    def chat(self, messages):
        if self.n > 0:
            self.n -= 1
            raise RuntimeError("boom")
        return LLMResponse("ok", 5, 3)


class Slow(Scripted):
    def chat(self, messages):
        time.sleep(0.2)
        return super().chat(messages)


def ev(type_, run="r1", **kw):
    return {"type": type_, "run": run, **kw}


def wait_for(cond, timeout=3.0):
    end = time.time() + timeout
    while time.time() < end:
        if cond():
            return True
        time.sleep(0.02)
    return cond()


def fetch(url, headers=None, method="GET"):
    req = urllib.request.Request(url, headers=headers or {}, method=method, data=b"" if method == "POST" else None)
    try:
        with urllib.request.urlopen(req, timeout=5) as r:
            return r.status, {k.lower(): v for k, v in r.headers.items()}, r.read().decode()
    except urllib.error.HTTPError as e:
        try:
            return e.code, {k.lower(): v for k, v in e.headers.items()}, e.read().decode()
        finally:
            e.close()


class MonBase(Base):
    def monitor(self, agent, clock=None, **mcfg):
        mon = Monitor(agent, MonitorConfig(port=0, **mcfg), **({"clock": clock} if clock else {}))
        self.addCleanup(mon.close)
        return mon

    def failing_agent(self, fail_times=99):
        a = Agent(self.cfg(), "p", provider=Flaky(fail_times))
        a.events = []
        a.on(a.events.append)
        return a

    def run_fails(self, agent, n):
        for _ in range(n):
            with self.assertRaises(RuntimeError):
                agent.run("go")


# ------------------------------------------------------------------ state tracking
class MonitorStateTests(MonBase):
    def test_tracks_run_lifecycle(self):
        a = self.agent([tool("calculator", expression="1+1"), "done"])
        mon = self.monitor(a)
        seen = []
        a.on(lambda e: seen.append((e["type"], mon.health()["status"], (mon.current or {}).get("phase"))))
        a.run("add")
        self.assertIn(("llm_start", "running", "llm:chat"), seen)
        self.assertIn(("tool_call", "running", "tool:calculator"), seen)
        self.assertEqual(mon.health()["status"], "idle")
        (run,) = mon.runs()
        self.assertEqual((run["ok"], run["steps"], run["tool_calls"], run["tools"]), (True, 2, 1, ["calculator"]))
        self.assertEqual((run["llm_calls"], run["tokens"], run["input"]), (2, 30, "add"))
        self.assertEqual(mon.runs_total, 1)

    def test_failures_tracked_then_cleared_by_success(self):
        a = self.failing_agent(fail_times=3)
        mon = self.monitor(a)
        self.run_fails(a, 3)
        self.assertEqual((mon.runs_failed, mon.consecutive_failures), (3, 3))
        run = mon.runs()[-1]
        self.assertFalse(run["ok"])
        self.assertIn("RuntimeError: boom", run["error"])
        self.assertEqual(run["llm_errors"], 1)
        h = mon.health()
        self.assertFalse(h["healthy"])
        self.assertIn("3 runs in a row", h["reasons"][0])
        a.run("now it works")
        self.assertEqual(mon.consecutive_failures, 0)
        self.assertTrue(mon.health()["healthy"])

    def test_history_and_event_buffer_are_bounded(self):
        a = self.agent(["x"] * 10)
        mon = self.monitor(a, event_buffer=10, history_size=3)
        for _ in range(5):
            a.run("hi")
        self.assertEqual(len(mon.runs()), 3)
        self.assertEqual(len(mon.events(1000)), 10)
        self.assertEqual(mon.runs_total, 5)

    def test_events_are_redacted_and_clipped(self):
        a = self.agent(["ok"])
        mon = self.monitor(a)
        a.run("my password=hunter2 " + "x" * 1000)
        blob = json.dumps(mon.events(100)) + json.dumps(mon.runs())
        self.assertNotIn("hunter2", blob)
        for e in mon.events(100):
            for v in e.values():
                if isinstance(v, str):
                    self.assertLessEqual(len(v), 300)

    def test_status_document(self):
        a = self.agent([tool("plan_create", goal="g", steps=["a", "b"]), tool("plan_update", id=1, status="done"),
                        tool("plan_update", id=2, status="done"), "finished"])
        mon = self.monitor(a)
        a.run("do it")
        s = mon.status()
        self.assertEqual(s["agent"]["name"], a.cfg.agent.name)
        self.assertIn("plan_create", s["agent"]["tools"])
        self.assertEqual(s["plan"]["progress"]["percent"], 100)
        self.assertEqual(s["metrics"]["llm"]["calls"], 4)
        self.assertIsNone(s["run"])
        self.assertTrue(s["health"]["healthy"])
        json.dumps(s)  # must be serialisable

    def test_prometheus_text(self):
        a = self.agent(["hi"])
        mon = self.monitor(a)
        a.run("hello")
        text = mon.prometheus()
        for needle in ("agentfw_up 1", "agentfw_healthy 1", "agentfw_run_in_progress 0",
                       "agentfw_llm_calls_total 1", "agentfw_consecutive_run_failures 0"):
            self.assertIn(needle, text)

    def test_close_detaches_from_agent(self):
        a = self.agent(["x", "y"])
        mon = Monitor(a, MonitorConfig(port=0))
        a.run("one")
        mon.close()
        a.run("two")
        self.assertEqual(mon.runs_total, 1)


# ------------------------------------------------------------------ alerts
class AlertTests(MonBase):
    def test_stall_alert_fires_once_and_recovers(self):
        clock = Clock()
        mon = self.monitor(self.agent([]), clock, stall_seconds=30)
        mon(ev("run_start", input="x"))
        mon(ev("llm_start", label="chat"))
        clock.t += 31
        h = mon.health()
        self.assertEqual((h["status"], h["healthy"]), ("stuck", False))
        self.assertIn("llm:chat", h["reasons"][0])
        self.assertEqual(mon.check_time_alerts(), ["stall"])
        self.assertEqual(mon.check_time_alerts(), [])  # no duplicate while still stuck
        self.assertEqual(mon.alerts()[-1]["severity"], "critical")
        mon(ev("llm_end", ok=True, input_tokens=1, output_tokens=1))  # activity resumes
        self.assertEqual(mon.health()["status"], "running")
        clock.t += 31
        self.assertEqual(mon.check_time_alerts(), ["stall"])  # a new stall alerts again
        self.assertEqual(mon.alerts_total, 2)

    def test_long_run_alert(self):
        clock = Clock()
        mon = self.monitor(self.agent([]), clock, stall_seconds=0, alert_run_seconds=10)
        mon(ev("run_start", input="x"))
        clock.t += 5
        mon(ev("tool_call", name="slow", args={}))
        self.assertEqual(mon.check_time_alerts(), [])
        clock.t += 6
        self.assertEqual(mon.check_time_alerts(), ["long_run"])
        self.assertEqual(mon.check_time_alerts(), [])

    def test_no_time_alerts_when_idle(self):
        clock = Clock()
        mon = self.monitor(self.agent([]), clock, stall_seconds=1, alert_run_seconds=1)
        clock.t += 1000
        self.assertEqual(mon.check_time_alerts(), [])
        self.assertTrue(mon.health()["healthy"])

    def test_consecutive_failures_alert_and_cooldown(self):
        a = self.failing_agent()
        mon = self.monitor(a, alert_consecutive_failures=3)
        self.run_fails(a, 4)
        keys = [x["key"] for x in mon.alerts()]
        self.assertEqual(keys, ["consecutive_failures"])  # 4th failure is inside the cooldown
        self.assertTrue(any(e["type"] == "alert" for e in a.events))  # also on the agent's event stream
        trace = (self.tmp / "trace.jsonl").read_text()
        self.assertIn('"type": "alert"', trace)  # and in the audit trail

    def test_cooldown_expires(self):
        clock = Clock()
        mon = self.monitor(self.agent([]), clock, alert_consecutive_failures=1, alert_cooldown_seconds=60)

        def failed_run():
            mon(ev("run_start", input="x"))
            mon(ev("run_end", ok=False, steps=1, seconds=0.1, error="boom"))

        failed_run()
        clock.t += 10
        failed_run()
        self.assertEqual(mon.alerts_total, 1)
        clock.t += 61
        failed_run()
        self.assertEqual(mon.alerts_total, 2)

    def test_error_rate_alert(self):
        def drive(mon, calls, errors):
            mon(ev("run_start", input="x"))
            for i in range(calls):
                mon(ev("tool_call", name="t", args={}))
                mon(ev("tool_result", name="t", ok=i >= errors, result="r"))
            mon(ev("run_end", ok=True, steps=1, seconds=0.1))

        mon = self.monitor(self.agent([]), alert_error_rate=0.3)
        drive(mon, 5, 5)  # 100% errors but too few calls to judge
        self.assertEqual(mon.alerts_total, 0)
        mon2 = self.monitor(self.agent([]), alert_error_rate=0.3)
        drive(mon2, 12, 2)  # ~17% - below threshold
        self.assertEqual(mon2.alerts_total, 0)
        mon3 = self.monitor(self.agent([]), alert_error_rate=0.3)
        drive(mon3, 12, 6)  # 50%
        self.assertEqual([x["key"] for x in mon3.alerts()], ["error_rate"])

    def test_cost_alert(self):
        a = self.agent(["hi"], cfg=self.cfg(metrics={"price_input_per_1k": 100.0}))
        mon = self.monitor(a, alert_cost_usd=0.5)
        a.run("x")
        self.assertEqual([x["key"] for x in mon.alerts()], ["cost"])

    def test_context_alert(self):
        a = self.agent(["hi"], cfg=self.cfg(context={"max_context_tokens": 1100}, llm={"max_output_tokens": 256}))
        mon = self.monitor(a, alert_context_percent=50)
        a.run("x")
        self.assertIn("context", [x["key"] for x in mon.alerts()])

    def test_agent_guards_become_alerts(self):
        a = self.agent([tool("calculator", expression="1+1")] * 10, cfg=self.cfg(agent={"max_steps": 10}))
        mon = self.monitor(a)
        a.run("go")
        self.assertIn("agent_loop", [x["key"] for x in mon.alerts()])
        b = self.agent([tool("calculator", expression="1+1")] * 5, cfg=self.cfg(safety={"max_run_tokens": 20}))
        mon2 = self.monitor(b)
        b.run("go")
        self.assertIn("agent_limit", [x["key"] for x in mon2.alerts()])

    def test_alert_file_and_redaction(self):
        path = self.tmp / "alerts" / "a.jsonl"
        mon = self.monitor(self.agent([]), alert_file=str(path))
        mon._alert("custom", "warning", "leaked password=hunter2 in logs")
        rec = json.loads(path.read_text().strip())
        self.assertEqual(rec["key"], "custom")
        self.assertNotIn("hunter2", json.dumps(rec))

    def test_webhook_delivery(self):
        got = []

        class H(BaseHTTPRequestHandler):
            def do_POST(self):
                got.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
                self.send_response(200)
                self.send_header("Content-Length", "0")
                self.end_headers()

            def log_message(self, *a):
                pass

        srv = HTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True).start()
        self.addCleanup(lambda: (srv.shutdown(), srv.server_close()))
        mon = self.monitor(self.agent([]), alert_webhook=f"http://127.0.0.1:{srv.server_address[1]}/hook")
        mon._alert("custom", "critical", "token=abc123def456 exposed")
        self.assertTrue(wait_for(lambda: got))
        self.assertEqual((got[0]["source"], got[0]["key"], got[0]["severity"]), ("agentfw", "custom", "critical"))
        self.assertNotIn("abc123def456", json.dumps(got[0]))

    def test_webhook_failure_never_breaks_anything(self):
        a = self.failing_agent()
        self.monitor(a, alert_consecutive_failures=1, alert_webhook="http://127.0.0.1:1/nope")
        self.run_fails(a, 1)  # alert fires, webhook is unreachable, the agent just carries on
        time.sleep(0.2)


# ------------------------------------------------------------------ HTTP server
class ServerTests(MonBase):
    def start(self, replies=None, **mcfg):
        a = self.agent(replies or ["hello"])
        mon = self.monitor(a, **mcfg)
        return a, mon, mon.start()

    def test_endpoints(self):
        a, mon, url = self.start([tool("plan_create", goal="g", steps=["a"]), tool("plan_update", id=1, status="done"), "ok"])
        a.run("go")
        code, _, body = fetch(url + "health")
        self.assertEqual((code, json.loads(body)["status"]), (200, "idle"))
        s = json.loads(fetch(url + "status")[2])
        self.assertEqual((s["plan"]["progress"]["percent"], s["metrics"]["llm"]["calls"]), (100, 3))
        code, hdrs, body = fetch(url + "metrics")
        self.assertTrue(hdrs["content-type"].startswith("text/plain"))
        self.assertIn("agentfw_up 1", body)
        self.assertLessEqual(len(json.loads(fetch(url + "events?n=3")[2])), 3)
        self.assertEqual(len(json.loads(fetch(url + "runs")[2])), 1)
        self.assertEqual(json.loads(fetch(url + "alerts")[2]), [])
        self.assertEqual(json.loads(fetch(url + "events?n=abc")[2]) != [], True)  # bad n falls back to default
        self.assertEqual(fetch(url + "nope")[0], 404)
        self.assertEqual(fetch(url + "health/")[0], 200)  # trailing slash is fine

    def test_dashboard_is_self_contained_and_locked_down(self):
        _, _, url = self.start()
        code, hdrs, html = fetch(url)
        self.assertEqual(code, 200)
        self.assertTrue(hdrs["content-type"].startswith("text/html"))
        self.assertIn("<title>agentfw monitor</title>", html)
        self.assertIn("default-src 'none'", hdrs["content-security-policy"])
        self.assertEqual(hdrs["x-content-type-options"], "nosniff")
        self.assertNotIn("http://", html)
        self.assertNotIn("https://", html)  # no external resources, works offline
        self.assertNotIn("innerHTML", html)  # content is inserted as text, never as markup

    def test_health_returns_503_when_unhealthy(self):
        _, mon, url = self.start()
        mon.consecutive_failures = 3
        code, _, body = fetch(url + "health")
        self.assertEqual(code, 503)
        self.assertFalse(json.loads(body)["healthy"])
        self.assertEqual(fetch(url + "metrics")[0], 200)  # metrics still scrapeable
        self.assertIn("agentfw_healthy 0", fetch(url + "metrics")[2])

    def test_read_only(self):
        _, _, url = self.start()
        for method in ("POST",):
            self.assertEqual(fetch(url + "status", method=method)[0], 405)

    def test_token_auth(self):
        os.environ["AGENTFW_TEST_MON_TOKEN"] = "s3cret-token"
        self.addCleanup(os.environ.pop, "AGENTFW_TEST_MON_TOKEN", None)
        _, _, url = self.start(token_env="AGENTFW_TEST_MON_TOKEN")
        self.assertEqual(fetch(url + "status")[0], 401)
        self.assertEqual(fetch(url + "status", {"Authorization": "Bearer wrong"})[0], 401)
        self.assertEqual(fetch(url + "status?token=wrong")[0], 401)
        self.assertEqual(fetch(url + "status", {"Authorization": "Bearer s3cret-token"})[0], 200)
        self.assertEqual(fetch(url + "status?token=s3cret-token")[0], 200)
        self.assertEqual(fetch(url)[0], 401)  # the dashboard page too

    def test_refuses_unsafe_or_misconfigured_start(self):
        a = self.agent(["x"])
        with self.assertRaises(ConfigError):  # public bind without a token
            self.monitor(a, host="0.0.0.0").start()
        with self.assertRaises(ConfigError):  # token_env points at an unset variable
            self.monitor(a, token_env="AGENTFW_TOKEN_THAT_IS_NOT_SET").start()

    def test_observes_a_live_run_from_another_thread(self):
        a = self.agent([], cfg=self.cfg())
        a.provider = Slow([tool("calculator", expression="1+1"), tool("calculator", expression="2+2"),
                           tool("calculator", expression="3+3"), "all done"])
        mon = self.monitor(a)
        url = mon.start()
        result = {}
        t = threading.Thread(target=lambda: result.update(answer=a.run("count things")))
        t.start()
        running, phases = [], set()
        errors = []
        end = time.time() + 5
        while t.is_alive() and time.time() < end:
            try:
                s = json.loads(fetch(url + "status")[2])
                if s["run"]:
                    running.append(s)
                    phases.add(s["run"]["phase"].split(":")[0])
            except Exception as e:  # any failure while the agent is busy is a bug
                errors.append(e)
            time.sleep(0.03)
        t.join()
        self.assertEqual(errors, [])
        self.assertEqual(result["answer"], "all done")
        self.assertTrue(running, "never saw the run in progress")
        self.assertEqual(running[-1]["health"]["status"], "running")
        self.assertIn("llm", phases)
        self.assertEqual(json.loads(fetch(url + "health")[2])["status"], "idle")
        self.assertEqual(mon.runs()[-1]["tool_calls"], 3)

    def test_concurrent_requests_are_safe(self):
        a, mon, url = self.start()
        failures = []

        def hammer():
            for path in ("status", "metrics", "events", "runs", "health"):
                if fetch(url + path)[0] != 200:
                    failures.append(path)

        threads = [threading.Thread(target=hammer) for _ in range(8)]
        for th in threads:
            th.start()
        a.run("meanwhile")
        for th in threads:
            th.join()
        self.assertEqual(failures, [])

    def test_close_frees_the_port(self):
        _, mon, url = self.start()
        self.assertEqual(fetch(url + "health")[0], 200)
        mon.close()
        with self.assertRaises(urllib.error.URLError):
            urllib.request.urlopen(url + "health", timeout=1)


# ------------------------------------------------------------------ config
class MonitorConfigTests(Base):
    def load(self, body):
        d = self.tmp / "agents"
        d.mkdir(exist_ok=True)
        p = d / "configfile.config"
        p.write_text(body)
        return load_config(p)

    def test_defaults_are_safe(self):
        m = self.load("[llm]\nmodel = x\n").monitor
        self.assertFalse(m.enabled)  # opt-in
        self.assertEqual((m.host, m.token_env), ("127.0.0.1", ""))

    def test_validation(self):
        for body in ("[monitor]\nport = 70000\n", "[monitor]\nalert_webhook = ftp://x\n",
                     "[monitor]\nalert_error_rate = 2\n", "[monitor]\nstall_seconds = -1\n",
                     "[monitor]\nevent_buffer = 2\n", "[monitor]\nenabled = true\nhost = 0.0.0.0\n"):
            with self.assertRaises(ConfigError, msg=body):
                self.load(body)
        ok = self.load("[monitor]\nenabled = true\nhost = 0.0.0.0\ntoken_env = MY_TOKEN\n").monitor
        self.assertEqual(ok.host, "0.0.0.0")


# ------------------------------------------------------------------ CLI
class MonitorCLITests(Base):
    def project(self):
        (self.tmp / "agents").mkdir()
        (self.tmp / "agents" / "prompt.md").write_text("You are a CLI test agent.")
        p = self.tmp / "agents" / "configfile.config"
        p.write_text("[logging]\ntrace_file =\n")
        return p

    def run_cli(self, *argv, stdin=""):
        out, err = io.StringIO(), io.StringIO()
        old = sys.stdin
        sys.stdin = io.StringIO(stdin)
        try:
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                code = cli.main(list(argv))
        finally:
            sys.stdin = old
        return code, out.getvalue(), err.getvalue()

    def test_monitor_flag_and_command(self):
        cfgp = self.project()
        code, out, err = self.run_cli("--config", str(cfgp), "--monitor", "--monitor-port", "0",
                                      stdin="hello\n/monitor\n/quit\n")
        self.assertEqual(code, 0)
        self.assertIn("[monitor] dashboard: http://127.0.0.1:", err)
        self.assertIn("dashboard: http://127.0.0.1:", out)
        self.assertIn("healthy: True", out)

    def test_command_without_flag(self):
        cfgp = self.project()
        _, out, _ = self.run_cli("--config", str(cfgp), stdin="/monitor\n/quit\n")
        self.assertIn("monitoring is off", out)

    def test_port_in_use_does_not_stop_the_agent(self):
        cfgp = self.project()
        s = socket.socket()
        s.bind(("127.0.0.1", 0))
        s.listen()
        self.addCleanup(s.close)
        code, out, err = self.run_cli("--config", str(cfgp), "--monitor", "--monitor-port",
                                      str(s.getsockname()[1]), "--once", "hello")
        self.assertEqual(code, 0)
        self.assertIn("[monitor] could not start", err)
        self.assertIn("hello", out)

    def test_enabled_in_config(self):
        cfgp = self.project()
        cfgp.write_text("[logging]\ntrace_file =\n[monitor]\nenabled = true\nport = 0\n")
        _, _, err = self.run_cli("--config", str(cfgp), "--once", "hi")
        self.assertIn("[monitor] dashboard:", err)


if __name__ == "__main__":
    unittest.main()
