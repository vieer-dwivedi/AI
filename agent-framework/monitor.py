"""Live monitoring for an Agent: run state, health, alerts, Prometheus metrics and a web dashboard.

    from monitor import Monitor
    mon = Monitor(agent, cfg.monitor)      # attaches to the agent's event stream
    url = mon.start()                      # watcher thread + HTTP server (http://127.0.0.1:8765/)
    ...
    mon.health()   mon.status()   mon.alerts()   mon.close()

Endpoints (all GET, JSON unless noted; all need the token when [monitor] token_env is set):
    /          live HTML dashboard           /health   200 healthy / 503 unhealthy (for probes)
    /status    everything in one document    /metrics  Prometheus text (agent metrics + monitor gauges)
    /events    recent events (?n=50)         /runs     finished runs         /alerts   recent alerts

The server binds to 127.0.0.1 by default and refuses to bind elsewhere without a token. Alerts go to the
log, the event stream (and so the trace file), optionally a JSONL file and a webhook.
"""
from __future__ import annotations

import hmac
import json
import logging
import os
import threading
import time
import urllib.request
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Callable, Optional
from urllib.parse import parse_qs, urlparse

from config import ConfigError, MonitorConfig
from metrics import to_prometheus
from safety import redact

log = logging.getLogger("agentfw.monitor")
LOOPBACK = ("127.0.0.1", "localhost", "::1")


def _iso(t: float) -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(t))


class Monitor:
    def __init__(self, agent, cfg: MonitorConfig, clock: Callable[[], float] = time.time):
        self.agent = agent
        self.cfg = cfg
        self.clock = clock
        self._lock = threading.RLock()
        self.started = clock()
        self.last_activity = self.started
        self.current: Optional[dict] = None  # the run in progress, if any
        self.runs_total = 0
        self.runs_failed = 0
        self.consecutive_failures = 0
        self.alerts_total = 0
        self._events: deque = deque(maxlen=cfg.event_buffer)
        self._history: deque = deque(maxlen=cfg.history_size)
        self._alerts: deque = deque(maxlen=200)
        self._last_alert: dict = {}
        self._stall_alerted = False
        self._long_alerted = False
        self._stop = threading.Event()
        self._watcher: Optional[threading.Thread] = None
        self._server: Optional[ThreadingHTTPServer] = None
        self._server_thread: Optional[threading.Thread] = None
        self._token = ""
        agent.on(self)

    # ------------------------------------------------------------------ event intake
    def __call__(self, ev: dict) -> None:
        t = ev.get("type")
        now = self.clock()
        with self._lock:
            self._record_event(ev, now)
            if t == "alert":  # our own alerts must not count as agent activity
                return
            self.last_activity = now
            self._stall_alerted = False  # any activity ends a stall
            cur = self.current
            if t == "run_start":
                self.current = {
                    "run": ev.get("run"), "started": now, "started_at": _iso(now),
                    "input": redact(str(ev.get("input", "")))[:200], "steps": 0, "phase": "starting",
                    "tokens": 0, "tool_calls": 0, "tool_errors": 0, "llm_calls": 0, "llm_errors": 0,
                    "tools": [], "last_activity": now,
                }
                self._long_alerted = False
                return
            if cur is not None:
                cur["last_activity"] = now
                if t == "llm_start":
                    cur["phase"] = f"llm:{ev.get('label')}"
                    if ev.get("label") == "chat":
                        cur["steps"] += 1
                elif t == "llm_end":
                    cur["phase"] = "between steps"
                    cur["llm_calls"] += 1
                    cur["tokens"] += int(ev.get("input_tokens") or 0) + int(ev.get("output_tokens") or 0)
                    if not ev.get("ok", True):
                        cur["llm_errors"] += 1
                elif t == "tool_call":
                    cur["phase"] = f"tool:{ev.get('name')}"
                    cur["tool_calls"] += 1
                    cur["tools"].append(ev.get("name"))
                elif t == "tool_result":
                    cur["phase"] = "between steps"
                    if not ev.get("ok", True):
                        cur["tool_errors"] += 1
            if t == "llm_end":
                self._check_context()
            elif t in ("loop", "limit"):
                what = ev.get("reason") or f"repeated call to {ev.get('name')}"
                self._alert(f"agent_{t}", "warning", f"agent guard triggered ({t}): {what}")
            elif t == "run_end":
                self._finish_run(ev, now)

    def _record_event(self, ev: dict, now: float) -> None:
        item: dict = {"ts": _iso(now), "type": ev.get("type"), "run": ev.get("run")}
        for k, v in ev.items():
            if k in ("type", "run"):
                continue
            if isinstance(v, (int, float, bool)) or v is None:
                item[k] = v
            else:
                text = v if isinstance(v, str) else json.dumps(v, default=str, ensure_ascii=False)
                item[k] = redact(text)[:300]
        self._events.append(item)

    def _finish_run(self, ev: dict, now: float) -> None:
        cur = self.current or {}
        self._history.append({
            "run": ev.get("run"), "ok": bool(ev.get("ok")), "steps": ev.get("steps"),
            "seconds": ev.get("seconds"), "tokens": ev.get("tokens", cur.get("tokens", 0)),
            "llm_calls": cur.get("llm_calls", 0), "llm_errors": cur.get("llm_errors", 0),
            "tool_calls": cur.get("tool_calls", 0), "tool_errors": cur.get("tool_errors", 0),
            "tools": cur.get("tools", []), "input": cur.get("input", ""),
            "error": redact(str(ev.get("error") or ""))[:200], "ended_at": _iso(now),
        })
        self.current = None
        self.runs_total += 1
        if ev.get("ok"):
            self.consecutive_failures = 0
        else:
            self.runs_failed += 1
            self.consecutive_failures += 1
        self._evaluate_run_alerts()

    # ------------------------------------------------------------------ alerts
    def _evaluate_run_alerts(self) -> None:
        c = self.cfg
        if c.alert_consecutive_failures and self.consecutive_failures >= c.alert_consecutive_failures:
            self._alert("consecutive_failures", "critical",
                        f"{self.consecutive_failures} runs in a row have failed")
        if c.alert_error_rate:
            calls = sum(r["llm_calls"] + r["tool_calls"] for r in self._history)
            errors = sum(r["llm_errors"] + r["tool_errors"] for r in self._history)
            if calls >= 10 and errors / calls > c.alert_error_rate:
                self._alert("error_rate", "warning",
                            f"{errors}/{calls} recent LLM/tool calls failed ({100 * errors / calls:.0f}%)")
        if c.alert_cost_usd and self.agent.metrics.cost_usd >= c.alert_cost_usd:
            self._alert("cost", "warning", f"cumulative cost ${self.agent.metrics.cost_usd} reached the "
                                           f"${c.alert_cost_usd} threshold")
        self._check_context()

    def _check_context(self) -> None:
        limit = self.cfg.alert_context_percent
        if not limit:
            return
        try:
            pct = self.agent.ctx.usage()["percent"]
        except Exception:
            return
        if pct >= limit:
            self._alert("context", "warning", f"context window is {pct}% full (threshold {limit}%)")

    def check_time_alerts(self, now: Optional[float] = None) -> list:
        """Raise stall / long-run alerts. Called by the watcher thread; callable directly in tests."""
        now = self.clock() if now is None else now
        raised: list = []
        with self._lock:
            cur = self.current
            if not cur:
                return raised
            silent = now - cur["last_activity"]
            if self.cfg.stall_seconds and silent > self.cfg.stall_seconds and not self._stall_alerted:
                self._stall_alerted = True
                raised.append(("stall", "critical", f"no activity for {int(silent)}s (phase: {cur['phase']})"))
            if (self.cfg.alert_run_seconds and now - cur["started"] > self.cfg.alert_run_seconds
                    and not self._long_alerted):
                self._long_alerted = True
                raised.append(("long_run", "warning",
                               f"run {cur['run']} has been going for {int(now - cur['started'])}s"))
        for key, severity, message in raised:
            self._alert(key, severity, message, dedupe=False)
        return [r[0] for r in raised]

    def _alert(self, key: str, severity: str, message: str, dedupe: bool = True) -> bool:
        now = self.clock()
        with self._lock:
            last = self._last_alert.get(key)
            if dedupe and last is not None and now - last < self.cfg.alert_cooldown_seconds:
                return False
            self._last_alert[key] = now
            rec = {"ts": _iso(now), "key": key, "severity": severity, "message": redact(message),
                   "run": (self.current or {}).get("run")}
            self._alerts.append(rec)
            self.alerts_total += 1
        log.warning("ALERT [%s] %s: %s", severity, key, rec["message"])
        try:
            self.agent.emit_event("alert", key=key, severity=severity, message=rec["message"])
        except Exception:
            log.debug("could not emit alert event", exc_info=True)
        self._deliver(rec)
        return True

    def _deliver(self, rec: dict) -> None:
        c = self.cfg
        if c.alert_file:
            try:
                path = self.agent.cfg.resolve(c.alert_file)
                path.parent.mkdir(parents=True, exist_ok=True)
                with path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            except OSError:
                log.warning("could not write alert file", exc_info=True)
        if c.alert_webhook:
            threading.Thread(target=self._post_webhook, args=(rec,), daemon=True).start()

    def _post_webhook(self, rec: dict) -> None:
        body = json.dumps({"source": "agentfw", "agent": self.agent.cfg.agent.name, **rec}).encode()
        req = urllib.request.Request(self.cfg.alert_webhook, data=body, method="POST",
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=3):
                pass
        except Exception:
            log.debug("alert webhook failed", exc_info=True)  # alerting must never break the agent

    # ------------------------------------------------------------------ views
    def health(self, now: Optional[float] = None) -> dict:
        now = self.clock() if now is None else now
        with self._lock:
            cur = self.current
            silent = now - (cur["last_activity"] if cur else self.last_activity)
            stuck = bool(cur and self.cfg.stall_seconds and silent > self.cfg.stall_seconds)
            reasons = []
            if stuck:
                reasons.append(f"run {cur['run']} has been silent for {int(silent)}s (phase: {cur['phase']})")
            n = self.cfg.alert_consecutive_failures
            if n and self.consecutive_failures >= n:
                reasons.append(f"{self.consecutive_failures} runs in a row have failed")
            return {
                "status": "stuck" if stuck else ("running" if cur else "idle"),
                "healthy": not reasons,
                "reasons": reasons,
                "uptime_s": round(now - self.started, 1),
                "seconds_since_activity": round(silent, 1),
                "runs": {"total": self.runs_total, "failed": self.runs_failed,
                         "consecutive_failures": self.consecutive_failures},
                "alerts_total": self.alerts_total,
            }

    def events(self, n: int = 50) -> list:
        with self._lock:
            return list(self._events)[-max(1, n):]

    def runs(self) -> list:
        with self._lock:
            return list(self._history)

    def alerts(self, n: int = 20) -> list:
        with self._lock:
            return list(self._alerts)[-max(1, n):]

    def status(self) -> dict:
        now = self.clock()
        with self._lock:
            run = None
            if self.current:
                run = {k: v for k, v in self.current.items() if k not in ("started", "last_activity")}
                run["elapsed_s"] = round(now - self.current["started"], 1)
                run["silent_s"] = round(now - self.current["last_activity"], 1)
        try:
            metrics = self.agent.metrics_snapshot()
        except Exception as e:  # reading from another thread can race with a running agent
            metrics = {"error": f"{type(e).__name__}: {e}"}
        plan = self.agent.plan
        return {
            "agent": {"name": self.agent.cfg.agent.name,
                      "model": f"{self.agent.cfg.llm.provider}:{self.agent.cfg.llm.model}",
                      "tools": self.agent.tools.names},
            "health": self.health(now),
            "run": run,
            "plan": plan.status_dict() if plan else None,
            "metrics": metrics,
            "alerts": self.alerts(20),
        }

    def prometheus(self) -> str:
        h = self.health()
        try:
            text = to_prometheus(self.agent.metrics_snapshot())
        except Exception:
            text = ""
        rows = [
            ("agentfw_up", "gauge", "The monitor is running", 1),
            ("agentfw_healthy", "gauge", "1 when the agent is healthy", 1 if h["healthy"] else 0),
            ("agentfw_run_in_progress", "gauge", "1 while a run is active", 1 if self.current else 0),
            ("agentfw_seconds_since_activity", "gauge", "Seconds since the last agent event", h["seconds_since_activity"]),
            ("agentfw_consecutive_run_failures", "gauge", "Failed runs in a row", self.consecutive_failures),
            ("agentfw_alerts_total", "counter", "Alerts raised", self.alerts_total),
        ]
        extra = "".join(f"# HELP {n} {d}\n# TYPE {n} {k}\n{n} {v}\n" for n, k, d, v in rows)
        return text + extra

    # ------------------------------------------------------------------ lifecycle
    def start(self, serve: bool = True) -> Optional[str]:
        """Start the watcher thread (stall/long-run alerts) and, if serve, the HTTP server. Returns the URL."""
        if self._watcher is None:
            self._stop.clear()
            self._watcher = threading.Thread(target=self._watch, name="agentfw-monitor", daemon=True)
            self._watcher.start()
        return self.start_server() if serve else None

    def _watch(self) -> None:
        interval = max(0.05, min(1.0, (self.cfg.stall_seconds or 4) / 4))
        while not self._stop.wait(interval):
            try:
                self.check_time_alerts()
            except Exception:
                log.debug("watcher error", exc_info=True)

    def start_server(self) -> str:
        c = self.cfg
        token = ""
        if c.token_env:
            token = os.environ.get(c.token_env, "")
            if not token:
                raise ConfigError(f"[monitor] token_env {c.token_env!r} is not set in the environment")
        if c.host not in LOOPBACK and not token:
            raise ConfigError("[monitor] refusing to listen on a non-loopback host without token_env")
        self._token = token
        self._server = ThreadingHTTPServer((c.host, c.port), self._make_handler())
        self._server.daemon_threads = True
        self._server_thread = threading.Thread(
            target=self._server.serve_forever, kwargs={"poll_interval": 0.05},
            name="agentfw-monitor-http", daemon=True)
        self._server_thread.start()
        return self.url

    @property
    def url(self) -> str:
        if not self._server:
            return ""
        host, port = self._server.server_address[:2]
        return f"http://{host}:{port}/"

    def close(self) -> None:
        self._stop.set()
        if self._server:
            self._server.shutdown()
            self._server.server_close()
            self._server = None
        for th in (self._watcher, self._server_thread):
            if th is not None:
                th.join(timeout=2)
        self._watcher = self._server_thread = None
        self.agent.off(self)

    # ------------------------------------------------------------------ HTTP
    def _make_handler(self):
        mon = self

        class Handler(BaseHTTPRequestHandler):
            server_version = "agentfw-monitor"

            def log_message(self, *args):  # keep the console clean
                pass

            def _send(self, status: int, body: bytes, ctype: str) -> None:
                self.send_response(status)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.send_header("X-Content-Type-Options", "nosniff")
                if ctype.startswith("text/html"):
                    self.send_header("Content-Security-Policy",
                                     "default-src 'none'; style-src 'unsafe-inline'; "
                                     "script-src 'unsafe-inline'; connect-src 'self'")
                self.end_headers()
                self.wfile.write(body)

            def _json(self, status: int, obj) -> None:
                self._send(status, json.dumps(obj, ensure_ascii=False).encode(), "application/json; charset=utf-8")

            def _authorized(self, query: dict) -> bool:
                if not mon._token:
                    return True
                supplied = ""
                auth = self.headers.get("Authorization", "")
                if auth.lower().startswith("bearer "):
                    supplied = auth[7:].strip()
                elif "token" in query:
                    supplied = query["token"][0]
                return hmac.compare_digest(supplied.encode(), mon._token.encode())

            def do_GET(self):
                url = urlparse(self.path)
                query = parse_qs(url.query)
                path = url.path.rstrip("/") or "/"
                if not self._authorized(query):
                    return self._json(401, {"error": "unauthorized"})
                try:
                    if path == "/":
                        self._send(200, DASHBOARD_HTML.encode(), "text/html; charset=utf-8")
                    elif path == "/health":
                        h = mon.health()
                        self._json(200 if h["healthy"] else 503, h)
                    elif path == "/status":
                        self._json(200, mon.status())
                    elif path == "/metrics":
                        self._send(200, mon.prometheus().encode(), "text/plain; version=0.0.4; charset=utf-8")
                    elif path == "/events":
                        try:
                            n = int(query.get("n", ["50"])[0])
                        except ValueError:
                            n = 50
                        self._json(200, mon.events(min(max(n, 1), 1000)))
                    elif path == "/runs":
                        self._json(200, mon.runs())
                    elif path == "/alerts":
                        self._json(200, mon.alerts(100))
                    else:
                        self._json(404, {"error": "not found"})
                except Exception:
                    log.exception("monitor request failed")
                    self._json(500, {"error": "internal error"})

            def _not_allowed(self):
                self._json(405, {"error": "read-only: use GET"})

            do_POST = do_PUT = do_DELETE = do_PATCH = _not_allowed

        return Handler


DASHBOARD_HTML = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>agentfw monitor</title>
<style>
:root{--bg:#f6f7f9;--card:#fff;--fg:#1d2330;--mut:#6b7385;--line:#e2e5eb;--ok:#1a7f4b;--warn:#b7791f;--bad:#c0392b;--acc:#3b6df0}
@media (prefers-color-scheme:dark){:root{--bg:#12151c;--card:#1b2029;--fg:#e7eaf0;--mut:#8f98ab;--line:#2b3240;--ok:#4cc38a;--warn:#e0a84a;--bad:#ef6a5b;--acc:#6f95ff}}
*{box-sizing:border-box}body{margin:0;font:14px/1.45 system-ui,sans-serif;background:var(--bg);color:var(--fg)}
header{display:flex;gap:12px;align-items:center;padding:14px 20px;border-bottom:1px solid var(--line);background:var(--card)}
h1{font-size:16px;margin:0}h2{font-size:12px;text-transform:uppercase;letter-spacing:.06em;color:var(--mut);margin:0 0 8px}
.pill{padding:2px 10px;border-radius:99px;font-weight:600;font-size:12px;color:#fff;background:var(--mut)}
.pill.ok{background:var(--ok)}.pill.bad{background:var(--bad)}.pill.warn{background:var(--warn)}
main{display:grid;gap:14px;padding:16px 20px;grid-template-columns:repeat(auto-fit,minmax(340px,1fr))}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:14px;min-width:0}
.wide{grid-column:1/-1}.mut{color:var(--mut)}.mono{font-family:ui-monospace,Menlo,Consolas,monospace;font-size:12px}
progress{width:100%;height:16px;accent-color:var(--acc)}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(120px,1fr));gap:8px}
.tile{border:1px solid var(--line);border-radius:8px;padding:8px}.tile b{display:block;font-size:18px}
ul{list-style:none;margin:6px 0 0;padding:0}li{padding:1px 0}
table{width:100%;border-collapse:collapse}th,td{text-align:left;padding:4px 6px;border-bottom:1px solid var(--line);vertical-align:top}
th{color:var(--mut);font-weight:600;font-size:12px}
.log{max-height:300px;overflow:auto}.t-tool_call{color:var(--acc)}.t-alert,.t-run_end.bad{color:var(--bad)}.t-think{color:var(--mut)}
.err{color:var(--bad)}.okc{color:var(--ok)}
</style></head><body>
<header><h1 id="title">agentfw monitor</h1><span id="pill" class="pill">...</span><span id="sub" class="mut"></span>
<span style="flex:1"></span><span id="upd" class="mut mono"></span></header>
<main>
<section class="card"><h2>Run</h2><div id="run" class="mut">idle</div><div id="reasons" class="err"></div></section>
<section class="card"><h2>Plan</h2><div id="plan" class="mut">no active plan</div></section>
<section class="card wide"><h2>Metrics</h2><div id="tiles" class="tiles"></div></section>
<section class="card"><h2>Alerts</h2><div id="alerts" class="mut">none</div></section>
<section class="card"><h2>Recent runs</h2><div id="runs" class="mut">none yet</div></section>
<section class="card wide"><h2>Live events</h2><div id="events" class="log mono"></div></section>
</main>
<script>
const tok = new URLSearchParams(location.search).get('token');
const headers = tok ? {'Authorization': 'Bearer ' + tok} : {};
async function get(p){const r = await fetch(p, {headers, cache:'no-store'}); if(!r.ok) throw new Error(p+' '+r.status); return r.json();}
function el(tag, text, cls){const e = document.createElement(tag); if(text!==undefined) e.textContent = text; if(cls) e.className = cls; return e;}
function fill(id, ...kids){const n = document.getElementById(id); n.replaceChildren(...kids); return n;}
function fmt(n){return typeof n === 'number' ? n.toLocaleString() : String(n ?? '-');}
function tile(label, value){const t = el('div', undefined, 'tile'); t.append(el('b', value), el('span', label, 'mut')); return t;}
function table(cols, rows){const t = el('table'); const h = el('tr'); cols.forEach(c => h.append(el('th', c))); t.append(h);
  rows.forEach(r => {const tr = el('tr'); r.forEach(v => tr.append(el('td', v))); t.append(tr);}); return t;}
async function refresh(){
  try{
    const [s, ev] = await Promise.all([get('/status'), get('/events?n=40')]);
    const h = s.health;
    document.getElementById('title').textContent = 'agentfw monitor - ' + s.agent.name;
    const pill = document.getElementById('pill'); pill.textContent = h.status + (h.healthy ? '' : ' / unhealthy');
    pill.className = 'pill ' + (h.healthy ? (h.status === 'running' ? 'warn' : 'ok') : 'bad');
    document.getElementById('sub').textContent = s.agent.model + ' | up ' + Math.round(h.uptime_s) + 's | runs ' + h.runs.total + ' (' + h.runs.failed + ' failed)';
    document.getElementById('upd').textContent = new Date().toLocaleTimeString();
    fill('reasons', ...h.reasons.map(r => el('div', r)));
    const r = s.run;
    fill('run', r ? el('div', 'run ' + r.run + ' | step ' + r.steps + ' | ' + r.phase + ' | ' + r.elapsed_s + 's elapsed | ' + r.tool_calls + ' tool calls | ' + fmt(r.tokens) + ' tokens\\n' + r.input, 'mono') : el('span', 'idle - last activity ' + Math.round(h.seconds_since_activity) + 's ago'));
    document.getElementById('run').style.whiteSpace = 'pre-wrap';
    const p = s.plan;
    if(p && p.progress){
      const bar = el('progress'); bar.max = 100; bar.value = p.progress.percent;
      const list = el('ul'); p.steps.forEach(st => {const m = {done:'[x]',in_progress:'[~]',pending:'[ ]',failed:'[!]',skipped:'[-]'}[st.status] || '[ ]';
        list.append(el('li', m + ' ' + st.id + '. ' + st.title + (st.note ? '  (' + st.note + ')' : ''), 'mono'));});
      fill('plan', el('div', p.goal + ' - ' + p.progress.finished + '/' + p.progress.total + ' (' + p.progress.percent + '%)'), bar, list);
    } else fill('plan', el('span', 'no active plan', 'mut'));
    const m = s.metrics, l = m.llm || {}, t = m.tools || {}, c = m.context || {};
    fill('tiles', tile('LLM calls', fmt(l.calls)), tile('tokens in/out', fmt(l.input_tokens) + ' / ' + fmt(l.output_tokens)),
      tile('latency p95', ((l.latency_ms || {}).p95 ?? '-') + ' ms'), tile('tool calls', fmt(t.calls)), tile('tool errors', fmt(t.errors)),
      tile('cost', '$' + fmt(m.cost_usd)), tile('context', c.percent !== undefined ? c.percent + '%' : '-'), tile('memory items', fmt(m.memory_items)));
    fill('alerts', s.alerts.length ? table(['time','severity','alert'], s.alerts.slice().reverse().map(a => [a.ts.slice(11), a.severity, a.key + ': ' + a.message])) : el('span', 'none', 'mut'));
    const runs = await get('/runs');
    fill('runs', runs.length ? table(['run','ok','steps','sec','tokens','tools'], runs.slice().reverse().slice(0,8).map(x => [x.run, x.ok ? 'yes' : 'NO', x.steps, x.seconds, x.tokens, x.tool_calls + (x.tool_errors ? ' (' + x.tool_errors + ' err)' : '')])) : el('span', 'none yet', 'mut'));
    const box = document.getElementById('events');
    const stick = box.scrollTop + box.clientHeight >= box.scrollHeight - 20;
    fill('events', ...ev.map(e => {
      const detail = Object.entries(e).filter(([k]) => !['ts','type','run'].includes(k)).map(([k, v]) => k + '=' + v).join(' ');
      return el('div', e.ts.slice(11) + ' ' + e.type.padEnd(11) + ' ' + detail.slice(0, 160), 't-' + e.type + (e.type === 'run_end' && !e.ok ? ' bad' : ''));
    }));
    if(stick) box.scrollTop = box.scrollHeight;
  }catch(err){
    const pill = document.getElementById('pill'); pill.textContent = 'unreachable'; pill.className = 'pill bad';
    document.getElementById('sub').textContent = String(err);
  }
}
refresh(); setInterval(refresh, 2000);
</script></body></html>
"""
