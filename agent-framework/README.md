# agent-framework

A small, dependency-free (pure Python 3.10+) LLM agent framework: **planning with a live checklist and
progress bar, long-term memory, a `think` scratchpad, context-window management, metrics export,**
tools, sessions and safety guards.

Config and prompt live in your existing `/agents` folder; the code is flat in `/agent-framework`:

```
/agents/configfile.config   <- LLM details + every setting (edit this)
/agents/prompt.md           <- YOUR system prompt (required; any path via config or --prompt)

/agent-framework/
  run.py cli.py     entry point + console UI (checklist, progress bar, commands)
  agent.py          the loop: prompt -> LLM <-> tools, events, guards
  planner.py        Plan: checklist, progress, bar, status file
  memory.py         long-term memory (remember / recall / forget)
  context.py        context-window manager (budget, clamp, summarize, truncate, pin)
  metrics.py        counters + JSON / JSONL / Prometheus export
  monitor.py        live monitoring: health, alerts, HTTP dashboard, /metrics endpoint
  safety.py         secret redaction, tool timeout, loop guard
  llm.py            providers: openai_compatible, anthropic, mock (+ retries/backoff)
  tools.py          tool registry + built-ins (current_time, calculator, read_file, list_files)
  config.py session.py  config loader, saved conversations
  evals.py evals/   eval harness + sample cases  (python agent-framework/run.py --eval agent-framework/evals/sample_evals.json)
  tests/            103 tests, all in temp folders  (python -m unittest discover -s agent-framework/tests)
```

## Quick start (from /workspaces/AI)
```bash
python agent-framework/run.py                                  # interactive (offline mock LLM by default)
python agent-framework/run.py --once "plan: research; draft; review"
python agent-framework/run.py --session work                   # resume this conversation next time
python agent-framework/run.py --once "hi" --metrics-out m.prom --metrics-format prometheus
python agent-framework/run.py --monitor                        # live dashboard at http://127.0.0.1:8765/
```
Progress, thinking and tool activity print to **stderr**; the final answer prints to **stdout**
(`--quiet` hides the former). Chat commands:

| command | does |
|---|---|
| `/plan [goal]` | show the checklist + progress bar; with a goal the agent plans and executes it |
| `/progress` | progress bar only |
| `/think [on\|off]` | show/hide the agent's thinking |
| `/memory`, `/remember <text>`, `/forget <id>` | manage long-term memory |
| `/metrics [json\|prom]`, `/export [path]` | show / write metrics |
| `/monitor` | dashboard URL + health (when started with `--monitor`) |
| `/stats`, `/reset`, `/help`, `/quit` | context usage, clear chat+plan (memory kept) |

## Use a real LLM (edit `/agents/configfile.config`)
```ini
[llm]
provider = openai_compatible
model = gpt-4o-mini
base_url = https://api.openai.com/v1   ; Ollama: http://localhost:11434/v1
api_key_env = OPENAI_API_KEY           ; NAME of the env var, not the key
```
`provider = anthropic` + `base_url = https://api.anthropic.com/v1` for Claude. Any value can be overridden per
run: `AGENTFW_LLM_MODEL=gpt-4o python agent-framework/run.py`.

## Planning, checklist, progress bar
The agent gets `plan_create`, `plan_update`, `plan_add`. Statuses: pending, in_progress, done, failed, skipped.
The current plan is injected into the prompt every turn so it never loses track, and is shown to you:
```
Plan: ship it
[█████████████░░░░░░░] 2/3 67%
[x] 1. design  (ok)
[x] 2. build
[ ] 3. test
```
Access it from code or any UI:
* `agent.progress()` -> `{"done", "total", "percent", "current", ...}`, `agent.progress_bar()`, `agent.checklist()`
* `agent.on(callback)` -> events `plan`, `think`, `tool_call`, `tool_result`, `memory`, `approval`, `loop`, `limit`, `run_start`, `run_end`
* `[planning] status_file` (JSON, rewritten on every change) -> poll it from a web page/dashboard

## Think
The model gets a `think` tool, and `<think>…</think>` blocks from reasoning models are stripped from answers.
Both show up as `[think]` lines (toggle with `/think` or `[agent] show_thinking`).

## Memory
* **Short-term**: the conversation, managed by the context window (below), saved per `--session`.
* **Long-term**: `remember` / `recall` / `forget` tools, stored in `[memory] memory_file`. The most relevant
  items (keyword/IDF match) are injected into the prompt each turn. Secrets (API keys, passwords, tokens)
  are redacted before saving; the store is capped at `max_items` (least-used/oldest dropped).

## Context window
Budget = `max_context_tokens` - `max_output_tokens`. Before each call: clip oversized messages -> summarize old
turns into a rolling summary (above `summarize_trigger`) -> summarize everything but the newest message ->
last resort drop oldest unpinned. System prompt, plan and memory sections are never dropped.
Note the built-in instructions (tools, planning, think, memory) cost roughly 700-800 tokens; with a very small
window, switch features off in the config.

## Metrics
`agent.metrics_snapshot()`, `/metrics`, and an automatic file after every run (`[metrics]`): LLM calls, errors,
input/output tokens (estimated when a provider reports none), latency avg/p50/p95/max, per-tool calls/errors/avg ms,
runs, steps, failures, cost (set `price_*_per_1k`), context usage, plan progress, memory size.
Formats: `json`, `jsonl` (append per run), `prometheus` (text exposition).

## Monitoring
Live visibility into a running agent. Off by default; start it with `--monitor` (or `[monitor] enabled = true`):
```bash
python agent-framework/run.py --monitor            # prints  [monitor] dashboard: http://127.0.0.1:8765/
```
| endpoint | what |
|---|---|
| `/` | live dashboard: health, current step/phase, plan checklist + progress bar, metrics tiles, alerts, recent runs, event log (refreshes every 2 s, works offline) |
| `/health` | `200` healthy / `503` unhealthy + reasons, for liveness/readiness probes |
| `/status` | everything in one JSON document (agent, health, current run, plan, metrics, alerts) |
| `/metrics` | Prometheus text: all agent metrics plus `agentfw_up`, `agentfw_healthy`, `agentfw_run_in_progress`, `agentfw_seconds_since_activity`, `agentfw_consecutive_run_failures`, `agentfw_alerts_total` |
| `/events?n=50`, `/runs`, `/alerts` | recent events, finished runs (steps, tokens, tools, error), alerts |

**Health** is `idle`, `running` or `stuck` (a run with no activity for `stall_seconds`, e.g. a hung model call).
It turns unhealthy when stuck or after `alert_consecutive_failures` failed runs in a row.

**Alerts** (each throttled by `alert_cooldown_seconds`): `stall`, `long_run`, `consecutive_failures`, `error_rate`,
`cost`, `context` (window nearly full), plus the agent's own `loop`/`limit` guards. They go to the log, the event
stream (so also the trace file), and optionally `[monitor] alert_file` (JSONL) and `alert_webhook` (JSON POST; a
failing webhook never affects the agent).

**Security**: read-only (GET only); binds to loopback by default and refuses any other host unless `token_env` names
an env var holding a bearer token (`Authorization: Bearer ...` or `?token=...`; a token in the URL can end up in
browser history, so prefer the header for scripts). The dashboard inserts data as text (no markup injection), sends a
strict CSP and loads nothing external. Events, runs and alerts are secret-redacted and clipped. There is no TLS: for
remote access put it behind a reverse proxy.

```python
from monitor import Monitor
mon = Monitor(agent, cfg.monitor)      # attaches to the agent's event stream
print(mon.start())                     # watcher thread + HTTP server; mon.start(serve=False) for alerts only
mon.health(); mon.status(); mon.alerts(); mon.runs()
mon.close()
```
Prometheus: `scrape_configs: [{job_name: agentfw, static_configs: [{targets: ["127.0.0.1:8765"]}]}]`.
One monitor watches one agent object. Stall detection is event-based, so keep `stall_seconds` above
`[safety] tool_timeout` and your slowest model call.

## Safety
`[safety]`: `require_approval` (tools that need your y/n; denied when no approver is set), `tool_timeout`,
per-run `max_run_tokens` / `max_run_cost_usd` / `max_run_seconds`, `loop_limit` (blocks identical repeated tool
calls). `read_file`/`list_files` are sandboxed to `[tools] workspace`. `[logging] trace_file` keeps a redacted
JSONL audit trail of every event. Ctrl+C cancels a run; `agent.cancel()` does the same from code.
A tool that exceeds its timeout stops being waited on but cannot be force-killed (Python limitation).

## Evals
Declarative cases in JSON, run on a fresh throw-away agent each (no real memory/session/trace is touched):
```json
{"cases": [{"name": "uses the calculator", "input": "calc 6*7",
            "expect_contains": ["42"], "expect_tools": ["calculator"], "max_steps": 3}]}
```
Checks: `expect_contains`, `expect_not_contains`, `expect_tools`, `forbid_tools`, `expect_plan_percent`,
`max_steps`, `max_tokens`; `"inputs": [...]` for multi-turn. `python agent-framework/run.py --eval cases.json
[--eval-report report.json]` prints PASS/FAIL per case with steps/tokens/time and exits 1 if anything fails,
so it works in CI. Point it at a real model (config) to regression-test prompts and tools.

## Robustness
* The OpenAI-compatible and Anthropic providers are tested against a local fake HTTP server (request shape,
  auth headers, retries on 429/5xx with backoff, no retry on 4xx, network errors, real token usage).
* A malformed tool call (e.g. invalid JSON) is sent back to the model with the error, up to 2 tries per run,
  instead of being returned to you as the answer.

## Custom tools
```python
def register(registry):
    @registry.register("word_count", "Count words.", {"text": "the text"})
    def word_count(text): return len(text.split())
```
Point `[tools] custom_module` at the file and add `word_count` to `[tools] enabled`.

## Use as a library
```python
import sys; sys.path.insert(0, "agent-framework")
from agent import Agent
from config import load_config
agent = Agent.from_files(load_config(), session="demo", approver=lambda name, args: True)
agent.on(lambda e: print(e["type"]))
print(agent.run("plan: a; b; c"), agent.progress_bar())
```
Runtime data (sessions, memory, metrics, plan status, trace log) is written under `agent-framework/` and ignored by git.
