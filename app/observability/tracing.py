"""Per-case JSONL traces and OpenTelemetry spans (Step 12).

- Tracer.event(...) appends one JSON line to traces/<case_id>.jsonl (audit trail).
- span(...) wraps work in an OpenTelemetry span. Spans do nothing until an exporter is configured:
  * PHOENIX_COLLECTOR_ENDPOINT=http://phoenix:6006 sends them (plus automatic LangChain spans with prompts,
    token counts and tool calls) to Arize Phoenix over OTLP/HTTP. Phoenix runs with authentication on, so the
    API key comes from PHOENIX_API_KEY or from the file named in PHOENIX_API_KEY_FILE (a Docker secret).
  * OTEL_CONSOLE=1 prints them to stdout.
"""
import json
import logging
import os
import re
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

from opentelemetry import trace

TRACE_DIR = Path(__file__).resolve().parent.parent.parent / "traces"
_SAFE_ID = re.compile(r"^[A-Za-z0-9_-]+$")


def _phoenix_api_key() -> str:
    key = os.getenv("PHOENIX_API_KEY", "")
    key_file = os.getenv("PHOENIX_API_KEY_FILE", "")
    if not key and key_file:
        key = Path(key_file).read_text().strip()
    return key


def setup_otel() -> None:
    endpoint = os.getenv("PHOENIX_COLLECTOR_ENDPOINT", "").rstrip("/")
    console = os.getenv("OTEL_CONSOLE") == "1"
    if not endpoint and not console:
        return
    from opentelemetry.sdk.resources import Resource
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import BatchSpanProcessor, ConsoleSpanExporter
    provider = TracerProvider(resource=Resource.create({
        "service.name": "dispatch-agent",
        "openinference.project.name": os.getenv("PHOENIX_PROJECT_NAME", "dispatch-agent"),   # Phoenix project
    }))
    if console:
        provider.add_span_processor(BatchSpanProcessor(ConsoleSpanExporter()))
    if endpoint:
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
        key = _phoenix_api_key()
        provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter(
            endpoint=f"{endpoint}/v1/traces", headers={"authorization": f"Bearer {key}"} if key else None)))
    trace.set_tracer_provider(provider)
    if endpoint:
        from openinference.instrumentation.langchain import LangChainInstrumentor
        LangChainInstrumentor().instrument(tracer_provider=provider)


def _safe_setup_otel() -> None:
    try:
        setup_otel()
    except Exception:  # noqa: BLE001  (tracing must never stop the agent from starting)
        logging.getLogger(__name__).warning("OpenTelemetry setup failed; continuing without exported traces",
                                            exc_info=True)


_safe_setup_otel()
_otel = trace.get_tracer("dispatch-agent")


@contextmanager
def span(name: str, **attrs):
    """Usage: with span("tool.call", tool="get_order"): ..."""
    with _otel.start_as_current_span(name) as s:
        for k, v in attrs.items():
            s.set_attribute(k, v if isinstance(v, (str, int, float, bool)) else str(v))
        yield s


def _path(case_id: str) -> Path:
    if not _SAFE_ID.match(case_id):                      # case ids come from URLs: block path tricks
        raise ValueError("invalid case id")
    return TRACE_DIR / f"{case_id}.jsonl"


class Tracer:
    def __init__(self, case_id: str, reset: bool = False):
        TRACE_DIR.mkdir(exist_ok=True)
        self.path = _path(case_id)
        if reset:
            self.path.unlink(missing_ok=True)

    def event(self, type_: str, **data) -> None:
        line = {"ts": datetime.now(timezone.utc).isoformat(timespec="milliseconds"), "type": type_, **data}
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(line, default=str) + "\n")


def read_trace(case_id: str) -> list[dict]:
    try:
        path = _path(case_id)
    except ValueError:
        return []
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
