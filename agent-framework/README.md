# agent-framework

A small, dependency-free (pure Python 3.10+) LLM agent framework with
**context-window management**, a **user-supplied prompt file**, tools, and
persistent sessions.

Config and prompt live in your existing `/agents` folder; the code is flat in `/agent-framework`:

```
/agents/configfile.config   <- LLM details + all settings (edit this)
/agents/prompt.md           <- YOUR system prompt (required; any path via config or --prompt)

/agent-framework/
  run.py       entry point
  cli.py       interactive chat / one-shot
  agent.py     the loop: prompt -> LLM <-> tools -> answer
  context.py   context-window manager (budget, clamp, summarize, truncate, pin)
  llm.py       providers: openai_compatible, anthropic, mock (+ retries/backoff)
  tools.py     tool registry + built-ins (current_time, calculator, read_file, list_files)
  config.py    typed config loader + validation + env overrides
  session.py   save/resume conversations as JSON
  tests/       unit tests
```

## Quick start (from the project root, /workspaces/AI)
```bash
python agent-framework/run.py                        # interactive, offline mock LLM by default
python agent-framework/run.py --once "calc 2*(3+4)"
python agent-framework/run.py --session work         # saved to agent-framework/sessions/work.json
python agent-framework/run.py --prompt agents/my_prompt.md
python -m unittest discover -s agent-framework/tests
```
Chat commands: `/stats` (token usage), `/reset`, `/help`, `/quit`.

## Use a real LLM (edit `/agents/configfile.config`)
```ini
[llm]
provider = openai_compatible
model = gpt-4o-mini
base_url = https://api.openai.com/v1   ; Ollama: http://localhost:11434/v1
api_key_env = OPENAI_API_KEY           ; NAME of the env var, not the key
```
Set `provider = anthropic` and `base_url = https://api.anthropic.com/v1` for Claude models.
Any value can be overridden per run: `AGENTFW_LLM_MODEL=gpt-4o python agent-framework/run.py`.

## How the context window is maintained
Budget = `max_context_tokens` - `max_output_tokens` (room for the reply).
Before every LLM call (`ContextManager.build()`):
1. Oversized messages (e.g. huge tool output) are clipped to `max_message_tokens` (head + tail kept).
2. Above `summarize_trigger` x budget, older turns (all but the last `keep_last_messages`)
   are compressed by the LLM into a rolling summary injected into the system prompt.
3. Still too big? Everything but the newest message is summarized.
4. Last resort (or `strategy = truncate`, or summarizer error): oldest unpinned messages are dropped.
The system prompt and pinned messages are never dropped; the newest message always stays.
Set `token_counter = tiktoken` for exact counts (optional `pip install tiktoken`).

## Tools
The model calls a tool by replying with `{"tool": "name", "args": {...}}`
(provider-agnostic, works with any chat model). Enable built-ins in `[tools] enabled`.
Custom tools: point `[tools] custom_module` at a `.py` file:
```python
def register(registry):
    @registry.register("word_count", "Count words.", {"text": "the text"})
    def word_count(text): return len(text.split())
```
then add `word_count` to `enabled`. `read_file`/`list_files` are sandboxed to `[tools] workspace`
(default: the `agent-framework` folder).

## Use as a library
```python
import sys; sys.path.insert(0, "agent-framework")
from agent import Agent
from config import load_config
agent = Agent.from_files(load_config(), session="demo")   # default config: /agents/configfile.config
print(agent.run("hello"))
```
