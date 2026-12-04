"""Typed loader for /agents/configfile.config (INI) with env-var overrides."""
from __future__ import annotations

import configparser
import os
from dataclasses import dataclass, field, fields
from pathlib import Path

# /agent-framework/config.py  ->  <project root>/agents/configfile.config
DEFAULT_CONFIG = Path(__file__).resolve().parent.parent / "agents" / "configfile.config"


class ConfigError(Exception):
    pass


@dataclass
class LLMConfig:
    provider: str = "mock"
    model: str = "mock-1"
    base_url: str = ""
    api_key_env: str = ""
    temperature: float = 0.2
    max_output_tokens: int = 1024
    timeout: int = 60
    max_retries: int = 3
    retry_backoff: float = 1.5
    anthropic_version: str = "2023-06-01"


@dataclass
class ContextConfig:
    max_context_tokens: int = 8000
    strategy: str = "summarize"
    summarize_trigger: float = 0.8
    keep_last_messages: int = 6
    max_message_tokens: int = 2000
    summary_max_tokens: int = 400
    token_counter: str = "approx"


@dataclass
class AgentConfig:
    name: str = "assistant"
    prompt_file: str = "agents/prompt.md"
    max_steps: int = 8
    show_thinking: bool = True
    think_tool: bool = True


@dataclass
class PlanningConfig:
    enabled: bool = True
    # JSON file rewritten on every plan change (progress, bar, checklist) - poll it from any UI
    status_file: str = "agent-framework/state/plan_status.json"


@dataclass
class ToolsConfig:
    enabled: str = "current_time, calculator"
    workspace: str = "agent-framework"
    custom_module: str = ""

    @property
    def enabled_list(self) -> list[str]:
        return [t.strip() for t in self.enabled.split(",") if t.strip()]


@dataclass
class MemoryConfig:
    enabled: bool = True
    memory_file: str = "agent-framework/memory/long_term.json"
    top_k: int = 4
    max_items: int = 500
    max_inject_tokens: int = 400
    session_dir: str = "agent-framework/sessions"
    autosave: bool = True


@dataclass
class MetricsConfig:
    enabled: bool = True
    export_path: str = "agent-framework/metrics/metrics.json"
    format: str = "json"  # json | jsonl | prometheus
    export_every_run: bool = True
    price_input_per_1k: float = 0.0
    price_output_per_1k: float = 0.0


@dataclass
class SafetyConfig:
    require_approval: str = ""  # comma separated tool names that need a yes/no from the user
    tool_timeout: int = 30  # seconds, 0 = no limit
    max_run_tokens: int = 0  # 0 = unlimited
    max_run_cost_usd: float = 0.0
    max_run_seconds: int = 0
    loop_limit: int = 3  # identical consecutive tool calls before they are blocked

    @property
    def require_approval_list(self) -> list[str]:
        return [t.strip() for t in self.require_approval.split(",") if t.strip()]


@dataclass
class MonitorConfig:
    enabled: bool = False  # opt-in: starts a local HTTP dashboard + health/metrics endpoints
    host: str = "127.0.0.1"  # anything other than loopback requires token_env
    port: int = 8765  # 0 = pick a free port
    token_env: str = ""  # NAME of the env var holding a bearer token (blank = no auth, loopback only)
    event_buffer: int = 200  # recent events kept for the dashboard
    history_size: int = 50  # finished runs kept
    stall_seconds: int = 60  # a run with no activity this long is "stuck" (0 = off)
    alert_run_seconds: int = 0  # alert when one run takes longer than this (0 = off)
    alert_consecutive_failures: int = 3  # alert/unhealthy after this many failed runs in a row (0 = off)
    alert_error_rate: float = 0.0  # alert when > this fraction of recent LLM/tool calls failed (0 = off)
    alert_cost_usd: float = 0.0  # alert when cumulative cost reaches this (0 = off)
    alert_context_percent: int = 90  # alert when the context window is this full (0 = off)
    alert_cooldown_seconds: int = 60  # don't repeat the same alert more often than this
    alert_file: str = ""  # also append alerts here as JSON lines
    alert_webhook: str = ""  # also POST alerts (JSON) to this http(s) URL


@dataclass
class LoggingConfig:
    level: str = "WARNING"
    trace_file: str = "agent-framework/logs/trace.jsonl"  # blank = off


@dataclass
class Config:
    llm: LLMConfig = field(default_factory=LLMConfig)
    context: ContextConfig = field(default_factory=ContextConfig)
    agent: AgentConfig = field(default_factory=AgentConfig)
    planning: PlanningConfig = field(default_factory=PlanningConfig)
    tools: ToolsConfig = field(default_factory=ToolsConfig)
    memory: MemoryConfig = field(default_factory=MemoryConfig)
    metrics: MetricsConfig = field(default_factory=MetricsConfig)
    safety: SafetyConfig = field(default_factory=SafetyConfig)
    monitor: MonitorConfig = field(default_factory=MonitorConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)
    root: Path = field(default_factory=Path.cwd)
    path: Path | None = None

    def resolve(self, p: str) -> Path:
        path = Path(p).expanduser()
        return path if path.is_absolute() else (self.root / path)


_TRUE = {"1", "true", "yes", "on"}
_FALSE = {"0", "false", "no", "off"}


def _coerce(raw: str, default, where: str):
    raw = raw.strip()
    try:
        if isinstance(default, bool):
            low = raw.lower()
            if low in _TRUE:
                return True
            if low in _FALSE:
                return False
            raise ValueError("expected true/false")
        if isinstance(default, int):
            return int(raw)
        if isinstance(default, float):
            return float(raw)
    except ValueError as e:
        raise ConfigError(f"Invalid value {raw!r} for {where}: {e}") from None
    return raw


def _load_section(cp: configparser.ConfigParser, name: str, cls):
    obj = cls()
    for f in fields(cls):
        where = f"[{name}] {f.name}"
        env = os.environ.get(f"AGENTFW_{name.upper()}_{f.name.upper()}")
        if env is not None:
            raw = env
        elif cp.has_option(name, f.name):
            raw = cp.get(name, f.name)
        else:
            continue
        setattr(obj, f.name, _coerce(raw, getattr(obj, f.name), where))
    return obj


def _validate(cfg: Config) -> None:
    if cfg.llm.provider not in {"openai_compatible", "anthropic", "mock"}:
        raise ConfigError(
            f"[llm] provider must be openai_compatible | anthropic | mock, got {cfg.llm.provider!r}"
        )
    if cfg.context.strategy not in {"summarize", "truncate"}:
        raise ConfigError("[context] strategy must be summarize | truncate")
    if cfg.context.token_counter not in {"approx", "tiktoken"}:
        raise ConfigError("[context] token_counter must be approx | tiktoken")
    if not 0.1 <= cfg.context.summarize_trigger <= 1.0:
        raise ConfigError("[context] summarize_trigger must be between 0.1 and 1.0")
    if cfg.context.max_context_tokens <= cfg.llm.max_output_tokens:
        raise ConfigError(
            "[context] max_context_tokens must be larger than [llm] max_output_tokens"
        )
    if cfg.agent.max_steps < 1:
        raise ConfigError("[agent] max_steps must be >= 1")
    if cfg.metrics.format not in {"json", "jsonl", "prometheus"}:
        raise ConfigError("[metrics] format must be json | jsonl | prometheus")
    if cfg.memory.top_k < 0 or cfg.memory.max_items < 1:
        raise ConfigError("[memory] top_k must be >= 0 and max_items >= 1")
    s = cfg.safety
    if min(s.tool_timeout, s.max_run_tokens, s.max_run_seconds, s.loop_limit) < 0 or s.max_run_cost_usd < 0:
        raise ConfigError("[safety] numeric limits must be >= 0 (0 = unlimited)")


def _validate_monitor(m: MonitorConfig) -> None:
    if not 0 <= m.port <= 65535:
        raise ConfigError("[monitor] port must be between 0 and 65535")
    if m.event_buffer < 10 or m.history_size < 1:
        raise ConfigError("[monitor] event_buffer must be >= 10 and history_size >= 1")
    nums = (m.stall_seconds, m.alert_run_seconds, m.alert_consecutive_failures,
            m.alert_context_percent, m.alert_cooldown_seconds, m.alert_cost_usd, m.alert_error_rate)
    if min(nums) < 0 or m.alert_error_rate > 1 or m.alert_context_percent > 100:
        raise ConfigError("[monitor] thresholds must be >= 0 (error_rate <= 1, context_percent <= 100)")
    if m.alert_webhook and not m.alert_webhook.startswith(("http://", "https://")):
        raise ConfigError("[monitor] alert_webhook must start with http:// or https://")
    if m.enabled and m.host not in ("127.0.0.1", "localhost", "::1") and not m.token_env:
        raise ConfigError("[monitor] refusing to listen on a non-loopback host without token_env")


def load_config(path: str | os.PathLike | None = None) -> Config:
    p = Path(path).expanduser().resolve() if path else DEFAULT_CONFIG
    if not p.is_file():
        raise ConfigError(f"Config file not found: {p}")
    cp = configparser.ConfigParser(interpolation=None)
    try:
        cp.read(p, encoding="utf-8")
    except configparser.Error as e:
        raise ConfigError(f"Could not parse {p}: {e}") from None
    cfg = Config(
        llm=_load_section(cp, "llm", LLMConfig),
        context=_load_section(cp, "context", ContextConfig),
        agent=_load_section(cp, "agent", AgentConfig),
        planning=_load_section(cp, "planning", PlanningConfig),
        tools=_load_section(cp, "tools", ToolsConfig),
        memory=_load_section(cp, "memory", MemoryConfig),
        metrics=_load_section(cp, "metrics", MetricsConfig),
        safety=_load_section(cp, "safety", SafetyConfig),
        monitor=_load_section(cp, "monitor", MonitorConfig),
        logging=_load_section(cp, "logging", LoggingConfig),
        root=p.parent.parent,  # parent of /agents = project root
        path=p,
    )
    _validate(cfg)
    _validate_monitor(cfg.monitor)
    return cfg
