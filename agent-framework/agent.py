"""The agent loop: prompt file -> context manager -> LLM <-> tools, with planning, memory,
thinking, metrics, safety guards and an event stream a UI can subscribe to."""
from __future__ import annotations

import json
import logging
import re
import threading
import time
import uuid
from pathlib import Path
from typing import Callable, Optional

from config import Config, ConfigError
from context import ContextManager, Message
from llm import LLMProvider, LLMResponse, create_provider
from memory import LongTermMemory
from metrics import Metrics, export_snapshot
from planner import Plan, PlanError, write_status
from safety import LoopGuard, redact, run_with_timeout
from session import SessionStore
from tools import ToolRegistry, build_registry

log = logging.getLogger("agentfw.agent")

TOOL_INSTRUCTIONS = """

## Tools
You can call tools. To call one, reply with ONLY one JSON object, nothing else:
{"tool": "<name>", "args": {...}}
The result comes back as a message starting with [tool_result:<name>]. You may then
call another tool or give your final answer. A reply without a tool JSON object is
treated as your final answer to the user.

Available tools:
{tools}
"""

PLANNING_INSTRUCTIONS = """

## Planning
For any task that needs three or more steps, first call `plan_create` with a goal and an ordered
list of short steps. Then work through them: call `plan_update` with status "in_progress" when you
start a step and "done" (with a brief note) when it is finished; use "failed" or "skipped" with a
reason when appropriate, and `plan_add` if you discover a missing step. The user can see the plan
and a progress bar, so keep it accurate. Do not create a plan for simple questions. When a plan
exists it is shown below under "Current plan".
"""

THINK_INSTRUCTIONS = """

## Thinking
For non-trivial problems, call the `think` tool to reason step by step before acting. It has no
side effects; it only helps you organise your thoughts.
"""

MEMORY_INSTRUCTIONS = """

## Long-term memory
Use `remember` to store durable facts or preferences worth keeping across conversations (never
secrets or passwords), `recall` to search your memory, and `forget` to delete an entry by id.
Relevant memories are listed automatically under "Relevant long-term memories" when they exist.
"""

SUMMARIZER_SYSTEM = (
    "You compress conversations. Produce a compact, factual summary that preserves "
    "user goals, decisions, key facts, names, numbers, file paths, and open tasks. "
    "Merge the prior summary with the new transcript. No preamble."
)

_THINK_RE = re.compile(r"<think>(.*?)</think>", re.S | re.I)
_OPEN_THINK_RE = re.compile(r"<think>(.*)$", re.S | re.I)


def load_prompt(path: Path) -> str:
    if not path.is_file():
        raise ConfigError(
            f"Prompt file not found: {path}\n"
            "Create it (plain text/markdown) or pass --prompt path/to/prompt.md"
        )
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        raise ConfigError(f"Prompt file is empty: {path}")
    return text


def parse_tool_call(text: str) -> Optional[tuple]:
    """Find the first JSON object in text that has a string 'tool' key."""
    dec = json.JSONDecoder()
    i = text.find("{")
    while i != -1:
        try:
            obj, _ = dec.raw_decode(text[i:])
            if isinstance(obj, dict) and isinstance(obj.get("tool"), str):
                args = obj.get("args", {})
                return obj["tool"], args if isinstance(args, dict) else {}
        except json.JSONDecodeError:
            pass
        i = text.find("{", i + 1)
    return None


def extract_thinking(text: str) -> tuple:
    """Split <think>...</think> blocks (reasoning models) from the visible reply."""
    thoughts = [t.strip() for t in _THINK_RE.findall(text) if t.strip()]
    visible = _THINK_RE.sub("", text)
    m = _OPEN_THINK_RE.search(visible)  # unterminated block (cut-off output)
    if m:
        if m.group(1).strip():
            thoughts.append(m.group(1).strip())
        visible = visible[: m.start()]
    return visible.strip(), thoughts


def looks_like_tool_call(text: str) -> bool:
    """True for output that was clearly meant as a tool call but isn't valid JSON."""
    return bool(re.search(r"\{\s*['\"]?tool['\"]?\s*:", text))


def _as_list(value) -> list:
    if isinstance(value, (list, tuple)):
        return [str(x).strip() for x in value if str(x).strip()]
    if isinstance(value, str):
        parts = re.split(r"[;\n]+", value)
        return [re.sub(r"^\s*(?:[-*\u2022]|\d+[.)])\s*", "", p).strip() for p in parts if p.strip()]
    return []


def _as_int(value) -> int:
    try:
        return int(str(value).strip())
    except (TypeError, ValueError):
        raise PlanError(f"id must be a number, got {value!r}") from None


class Agent:
    def __init__(
        self,
        cfg: Config,
        prompt_text: str,
        provider: Optional[LLMProvider] = None,
        tools: Optional[ToolRegistry] = None,
        memory: Optional[LongTermMemory] = None,
        session: Optional[str] = None,
        approver: Optional[Callable[[str, dict], bool]] = None,
    ):
        self.cfg = cfg
        self.provider = provider or create_provider(cfg.llm)
        self.metrics = Metrics(cfg.metrics.price_input_per_1k, cfg.metrics.price_output_per_1k)
        self.plan: Optional[Plan] = None
        self.show_thinking = cfg.agent.show_thinking
        self.approver = approver  # (tool_name, args) -> bool ; None = deny tools that need approval
        self.run_id = ""
        self._listeners: list = []
        self._cancel = threading.Event()
        self._loop_guard = LoopGuard(cfg.safety.loop_limit)
        self._approval_tools = set(cfg.safety.require_approval_list)

        self.tools = tools if tools is not None else build_registry(cfg.tools, cfg.root)
        if memory is not None:
            self.memory: Optional[LongTermMemory] = memory
        elif cfg.memory.enabled:
            self.memory = LongTermMemory(cfg.resolve(cfg.memory.memory_file), cfg.memory.max_items)
        else:
            self.memory = None
        self._register_core_tools()

        system = prompt_text
        if self.tools.names:
            system += TOOL_INSTRUCTIONS.replace("{tools}", self.tools.describe())
        if cfg.planning.enabled:
            system += PLANNING_INSTRUCTIONS
        if cfg.agent.think_tool:
            system += THINK_INSTRUCTIONS
        if self.memory is not None:
            system += MEMORY_INSTRUCTIONS
        self.ctx = ContextManager(
            cfg.context,
            system,
            reserve_output_tokens=cfg.llm.max_output_tokens,
            summarizer=self._summarize,
        )
        self.store = SessionStore(cfg.resolve(cfg.memory.session_dir), session) if session else None
        if self.store:
            extra = self.store.load_into(self.ctx)
            if extra is not None:
                log.info("resumed session %s", session)
                if extra.get("plan"):
                    self.plan = Plan.from_dict(extra["plan"])

    @classmethod
    def from_files(cls, cfg: Config, prompt_file: Optional[str] = None, **kw) -> "Agent":
        path = cfg.resolve(prompt_file or cfg.agent.prompt_file)
        return cls(cfg, load_prompt(path), **kw)

    # ---- events (progress, thinking, tools ...) ---------------------------------
    def on(self, listener: Callable[[dict], None]) -> None:
        """Subscribe to events: run_start, think, tool_call, tool_result, plan, memory,
        approval, loop, repair, limit, llm_start, llm_end, alert, run_end. Each event is a dict with a 'type' key."""
        self._listeners.append(listener)

    def off(self, listener) -> None:
        if listener in self._listeners:
            self._listeners.remove(listener)

    def _emit(self, type_: str, **data) -> None:
        event = {"type": type_, "run": self.run_id, **data}
        for fn in list(self._listeners):
            try:
                fn(event)
            except Exception:  # a broken UI must never break the agent
                log.exception("event listener failed")
        self._trace(event)

    def emit_event(self, type_: str, **data) -> None:
        """Publish a custom event on the agent's event bus (the monitor uses this for alerts)."""
        self._emit(type_, **data)

    def _trace(self, event: dict) -> None:
        if not self.cfg.logging.trace_file:
            return
        try:
            def clip(v):
                return v[:2000] if isinstance(v, str) else v
            rec = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"), **{k: clip(v) for k, v in event.items()}}
            line = redact(json.dumps(rec, ensure_ascii=False, default=str))
            path = self.cfg.resolve(self.cfg.logging.trace_file)
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a", encoding="utf-8") as f:
                f.write(line + "\n")
        except Exception:
            log.debug("trace write failed", exc_info=True)

    # ---- plan API (also used by the plan_* tools) ------------------------------------
    def create_plan(self, goal: str, steps: list) -> Plan:
        self.plan = Plan.create(goal, steps)
        self._plan_changed()
        return self.plan

    def _plan_changed(self) -> None:
        try:
            write_status(self.cfg.resolve(self.cfg.planning.status_file) if self.cfg.planning.status_file else None, self.plan)
        except OSError:
            log.warning("could not write plan status file", exc_info=True)
        self._emit("plan", progress=self.plan.progress() if self.plan else None)

    def progress(self) -> Optional[dict]:
        return self.plan.progress() if self.plan else None

    def progress_bar(self, width: int = 20, ascii: bool = False) -> str:
        return self.plan.render_bar(width, ascii) if self.plan else ""

    def checklist(self) -> str:
        return self.plan.render_checklist() if self.plan else ""

    # ---- tools the framework itself provides ------------------------------------------------
    def _register_core_tools(self) -> None:
        reg, cfg = self.tools, self.cfg

        if cfg.agent.think_tool:
            @reg.register("think", "Private scratchpad: reason step by step before acting. No side effects.",
                          {"thought": "your reasoning"})
            def think(thought: str):
                self._emit("think", text=str(thought))
                return "ok"

        if cfg.planning.enabled:
            @reg.register("plan_create", "Create the plan/checklist for a multi-step task (replaces any existing plan).",
                          {"goal": "one-line goal", "steps": "list of short step titles"})
            def plan_create(goal: str, steps):
                try:
                    plan = self.create_plan(str(goal), _as_list(steps))
                except PlanError as e:
                    return f"ERROR: {e}"
                return "Plan created.\n" + plan.render_checklist()

            @reg.register("plan_update", "Set a plan step's status.",
                          {"id": "step number", "status": "pending|in_progress|done|failed|skipped", "note": "optional short note"})
            def plan_update(id, status, note=""):
                if not self.plan:
                    return "ERROR: no plan exists yet; call plan_create first"
                try:
                    step = self.plan.update(_as_int(id), str(status), str(note or ""))
                except PlanError as e:
                    return f"ERROR: {e}"
                self._plan_changed()
                p = self.plan.progress()
                tail = " Plan complete." if self.plan.finished else ""
                return f"Step {step.id} is now {step.status}. Progress {p['finished']}/{p['total']} ({p['percent']}%).{tail}"

            @reg.register("plan_add", "Add a missing step to the plan.",
                          {"title": "short step title", "after": "optional id of the step to insert after"})
            def plan_add(title: str, after=None):
                if not self.plan:
                    return "ERROR: no plan exists yet; call plan_create first"
                try:
                    step = self.plan.add_step(str(title), _as_int(after) if after not in (None, "") else None)
                except PlanError as e:
                    return f"ERROR: {e}"
                self._plan_changed()
                return f"Added step {step.id}."

        if self.memory is not None:
            mem = self.memory

            @reg.register("remember", "Save a durable fact/preference to long-term memory (secrets are redacted).",
                          {"text": "the fact", "tags": "optional comma-separated tags"})
            def remember(text: str, tags: str = ""):
                if not str(text).strip():
                    return "ERROR: nothing to remember"
                item = mem.add(str(text), [t for t in str(tags).split(",")])
                self._emit("memory", action="add", id=item.id, text=item.text)
                return f"Saved memory #{item.id}."

            @reg.register("recall", "Search long-term memory.", {"query": "what to look for", "k": "max results (default 5)"})
            def recall(query: str, k: int = 5):
                hits = mem.search(str(query), _as_int(k))
                if not hits:
                    return "No matching memories."
                return "\n".join(f"#{it.id}: {it.text}" for _, it in hits)

            @reg.register("forget", "Delete a long-term memory by id.", {"id": "memory id"})
            def forget(id):
                ok = mem.forget(_as_int(id))
                if ok:
                    self._emit("memory", action="forget", id=_as_int(id))
                return "Forgotten." if ok else "ERROR: no memory with that id"

    # ---- LLM access (timed + counted) ---------------------------------------------------------
    def _llm(self, messages: list, label: str) -> LLMResponse:
        self._emit("llm_start", label=label)
        t0 = time.perf_counter()
        try:
            resp = self.provider.chat(messages)
        except Exception as e:
            seconds = time.perf_counter() - t0
            self.metrics.record_llm(label, seconds, 0, 0, estimated=True, error=True)
            self._emit("llm_end", label=label, ok=False, seconds=round(seconds, 4), input_tokens=0,
                       output_tokens=0, error=f"{type(e).__name__}: {e}")
            raise
        seconds = time.perf_counter() - t0
        count = self.ctx.counter.count
        estimated = not (resp.input_tokens or resp.output_tokens)
        in_t = resp.input_tokens or sum(count(m["content"]) + 4 for m in messages)
        out_t = resp.output_tokens or count(resp.text)
        self.metrics.record_llm(label, seconds, in_t, out_t, estimated=estimated)
        self._emit("llm_end", label=label, ok=True, seconds=round(seconds, 4), input_tokens=in_t,
                   output_tokens=out_t, estimated=estimated)
        return resp

    def _summarize(self, old: list, prior: str) -> str:
        transcript = "\n".join(f"{m.role.upper()}: {m.content}" for m in old)
        user = (f"Prior summary:\n{prior}\n\n" if prior else "") + f"New transcript to merge:\n{transcript}"
        resp = self._llm(
            [{"role": "system", "content": SUMMARIZER_SYSTEM}, {"role": "user", "content": user}],
            "summarize",
        )
        return resp.text

    # ---- prompt blocks ---------------------------------------------------------------------------
    def _refresh_memory_block(self, query: str) -> None:
        if self.memory is None:
            return
        lines, used = [], 0
        for _, it in self.memory.search(query, self.cfg.memory.top_k):
            line = f"- (#{it.id}) {it.text}"
            t = self.ctx.counter.count(line)
            if used + t > self.cfg.memory.max_inject_tokens:
                break
            lines.append(line)
            used += t
        self.ctx.set_block("memory", "## Relevant long-term memories\n" + "\n".join(lines) if lines else "")
        if lines:
            self._emit("memory", action="inject", count=len(lines))

    def _refresh_plan_block(self) -> None:
        self.ctx.set_block("plan", self.plan.prompt_block() if self.plan else "")

    # ---- guards ---------------------------------------------------------------------------------------
    def cancel(self) -> None:
        """Ask a running run() (e.g. from another thread/UI) to stop at the next step."""
        self._cancel.set()

    def _limit_hit(self, start: dict) -> Optional[str]:
        s = self.cfg.safety
        used = self.metrics.input_tokens + self.metrics.output_tokens - start["tokens"]
        if s.max_run_tokens and used >= s.max_run_tokens:
            return f"token budget of {s.max_run_tokens} reached"
        if s.max_run_cost_usd and self.metrics.cost_usd - start["cost"] >= s.max_run_cost_usd:
            return f"cost budget of ${s.max_run_cost_usd} reached"
        if s.max_run_seconds and time.perf_counter() - start["t"] >= s.max_run_seconds:
            return f"time limit of {s.max_run_seconds}s reached"
        return None

    def _execute_tool(self, name: str, args: dict) -> str:
        """Run one tool with approval, loop detection and timeout. Returns the result text."""
        repeats = self._loop_guard.check(name, args)
        limit = self.cfg.safety.loop_limit
        if limit and repeats >= limit:
            self._emit("loop", name=name, repeats=repeats)
            return (f"ERROR: identical call to {name} repeated {repeats} times; it was not run. "
                    "Try a different approach or give your final answer.")
        if name in self._approval_tools:
            approved = bool(self.approver(name, args)) if self.approver else False
            self._emit("approval", name=name, approved=approved)
            if not approved:
                return f"ERROR: the user did not approve running {name}"
        t0 = time.perf_counter()
        try:
            result = run_with_timeout(self.tools.call, self.cfg.safety.tool_timeout, name, args)
        except TimeoutError as e:
            result = f"ERROR: {name} {e}"
        self.metrics.record_tool(name, time.perf_counter() - t0, result.startswith("ERROR"))
        return result

    # ---- main loop ------------------------------------------------------------------------------------
    def run(self, user_input: str) -> str:
        t_start = time.perf_counter()
        self.run_id = uuid.uuid4().hex[:8]
        self._cancel.clear()
        self._loop_guard.reset()
        start = {"t": t_start, "tokens": self.metrics.input_tokens + self.metrics.output_tokens,
                 "cost": self.metrics.cost_usd}
        self._emit("run_start", input=user_input)
        self._refresh_memory_block(user_input)
        self.ctx.add("user", user_input)
        final, steps, ok, repairs, err = None, 0, True, 0, ""
        try:
            for _ in range(self.cfg.agent.max_steps):
                if self._cancel.is_set():
                    ok, final = False, "(cancelled)"
                    break
                reason = self._limit_hit(start)
                if reason:
                    self._emit("limit", reason=reason)
                    ok, final = False, f"(stopped: {reason})"
                    break
                steps += 1
                self._refresh_plan_block()
                resp = self._llm(self.ctx.build(), "chat")
                text, thoughts = extract_thinking(resp.text)
                for th in thoughts:
                    self._emit("think", text=th)
                call = parse_tool_call(text) if self.tools.names else None
                self.ctx.add("assistant", text or "(no visible reply)")
                if call is None:
                    if self.tools.names and repairs < 2 and looks_like_tool_call(text):
                        repairs += 1  # give the model a chance to fix a malformed call
                        self._emit("repair", attempt=repairs)
                        self.ctx.add(
                            "user",
                            "[tool_result:error]\nERROR: that looked like a tool call but was not valid JSON. "
                            'Reply with ONLY {"tool": "<name>", "args": {...}} using double quotes, '
                            "or give your final answer in plain text.",
                        )
                        continue
                    final = text or "(no answer)"
                    break
                name, args = call
                self._emit("tool_call", name=name, args=args)
                result = self._execute_tool(name, args)
                self._emit("tool_result", name=name, ok=not result.startswith("ERROR"), result=result[:300])
                self.ctx.add("user", f"[tool_result:{name}]\n{result}")
                if self._loop_guard.limit and self._loop_guard.count >= self._loop_guard.limit + 2:
                    ok, final = False, f"(stopped: {name} was called repeatedly with the same arguments)"
                    break
            else:
                ok = False
            if final is None:
                final = f"(stopped after {self.cfg.agent.max_steps} steps without a final answer)"
            if not ok or final.startswith("(stopped") or final == "(cancelled)":
                self.ctx.add("assistant", final)
            return final
        except BaseException as e:
            ok = False
            err = f"{type(e).__name__}: {e}".rstrip(": ")
            raise
        finally:
            duration = time.perf_counter() - t_start
            self.metrics.record_run(duration, steps, ok)
            try:
                self.save()
                if self.memory is not None:
                    self.memory.flush()
                if self.cfg.metrics.enabled and self.cfg.metrics.export_every_run:
                    self.export_metrics()
            except Exception:
                log.warning("post-run housekeeping failed", exc_info=True)
            self._emit("run_end", ok=ok, steps=steps, seconds=round(duration, 4), error=err,
                       tokens=self.metrics.input_tokens + self.metrics.output_tokens - start["tokens"])

    # ---- metrics ---------------------------------------------------------------------------------------
    def metrics_snapshot(self) -> dict:
        return self.metrics.snapshot(
            context=self.ctx.usage(),
            plan=self.progress(),
            memory_items=len(self.memory.items) if self.memory is not None else None,
        )

    def export_metrics(self, path: Optional[str] = None, fmt: Optional[str] = None) -> Path:
        target = self.cfg.resolve(path or self.cfg.metrics.export_path)
        return export_snapshot(self.metrics_snapshot(), target, fmt or self.cfg.metrics.format)

    # ---- persistence --------------------------------------------------------------------------------------
    def save(self) -> None:
        if self.store and self.cfg.memory.autosave:
            self.store.save(self.ctx, {"plan": self.plan.to_dict() if self.plan else None})

    def reset(self) -> None:
        """Clear the conversation and plan. Long-term memory is kept."""
        self.ctx.reset()
        self.plan = None
        self._plan_changed()
        self.save()
