# /test - sample agent

A runnable tour of `/agent-framework`. One command shows every tool in action.

```bash
python test/sample_agent.py                  # offline demo, no API key
python test/sample_agent.py --ask-approval   # you answer y/n when the agent wants to read a file
python test/sample_agent.py --live           # your real LLM decides (set it in test/sample.config first)
python test/sample_agent.py --monitor        # live dashboard at http://127.0.0.1:8765/ (demo is slowed so you can watch)
```

## What's here

| file | purpose |
|---|---|
| `sample_agent.py` | the demo; read it top to bottom, it is commented as a tutorial |
| `sample.config` | this agent's settings (same format as `/agents/configfile.config`, kept separate) |
| `prompt.md` | the agent's system prompt (required by the framework) |
| `custom_tools.py` | how to add your own tool (`word_count`) |
| `workspace/` | files the agent may read (`notes.txt`, `todo.md`); tools are sandboxed to this folder |
| `data/` | created when you run it: memory, plan status, metrics, audit trace (git-ignored) |

## The 12 tools and where the demo uses them

| tool | what it does | comes from |
|---|---|---|
| `think` | private scratchpad, shown as `think` lines | framework (`[agent] think_tool`) |
| `plan_create`, `plan_update`, `plan_add` | checklist + progress bar | framework (`[planning]`) |
| `remember`, `recall`, `forget` | long-term memory across sessions | framework (`[memory]`) |
| `current_time`, `calculator`, `list_files`, `read_file` | built-in tools | `[tools] enabled` |
| `word_count` | your own tool | `[tools] custom_module` |

`read_file` is listed under `[safety] require_approval`, so the framework asks the approver function before it runs
(the demo auto-approves; `--ask-approval` asks you).

## Reading the output

```
  tool    | calculator({"expression": "1200 + 1200*0.15 + 80"})
  result  | OK 1460.0
  plan    | [########--------] 4/8 50%  next: Work out the total budget
  memory  | add: User prefers jasmine tea
  approve | read_file: approved
```
Part 1 is one `agent.run()` that goes through all 12 tools. Part 2 builds a second, empty agent that still knows the
tea preference, because relevant long-term memories are injected into its prompt automatically.

## The minimum you need in your own code

```python
import sys; sys.path.insert(0, "agent-framework")
from agent import Agent
from config import load_config

cfg = load_config("test/sample.config")             # one .config file configures everything
agent = Agent.from_files(cfg, approver=lambda name, args: True)
agent.on(lambda event: print(event["type"]))        # optional: stream events to your UI
answer = agent.run("Prepare a short project status brief.")

agent.progress_bar()      # '[#####---] 5/8 62%'
agent.checklist()         # '[x] 1. ...\n[ ] 2. ...'
agent.progress()          # {'percent': 62, 'current': '...', ...}
agent.metrics_snapshot()  # tokens, latency, per-tool stats, cost
agent.export_metrics()    # JSON / JSONL / Prometheus file

from monitor import Monitor                      # live monitoring (dashboard, /health, /metrics, alerts)
mon = Monitor(agent, cfg.monitor); print(mon.start())
mon.health(); mon.alerts()
```

## Make it yours

* **Real model:** in `sample.config` set `provider`, `model`, `base_url`, `api_key_env` (the *name* of the env var holding
  your key), then `python test/sample_agent.py --live`. Without `--live` the script still replays the scripted demo.
* **New tool:** add a function in `custom_tools.py` with `@registry.register(name, description, {arg: meaning})`, then add
  its name to `[tools] enabled`.
* **Different rules:** edit `[safety]` (approvals, timeouts, run limits), `[memory]`, `[planning]`, `[metrics]`.
* **See the raw data:** `data/plan_status.json` is what a dashboard would poll, `data/trace.jsonl` is the audit log
  (secrets redacted), `data/memory.json` is long-term memory.
