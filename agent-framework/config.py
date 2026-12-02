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
    session_dir: str = "agent-framework/sessions"
    autosave: bool = True


@dataclass
class LoggingConfig:
    level: str = "WARNING"


@dataclass
class Config:
    llm: LLMConfig = field(default_factory=LLMConfig)
    context: ContextConfig = field(default_factory=ContextConfig)
    agent: AgentConfig = field(default_factory=AgentConfig)
    tools: ToolsConfig = field(default_factory=ToolsConfig)
    memory: MemoryConfig = field(default_factory=MemoryConfig)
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
        tools=_load_section(cp, "tools", ToolsConfig),
        memory=_load_section(cp, "memory", MemoryConfig),
        logging=_load_section(cp, "logging", LoggingConfig),
        root=p.parent.parent,  # parent of /agents = project root
        path=p,
    )
    _validate(cfg)
    return cfg
