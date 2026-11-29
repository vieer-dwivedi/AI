"""Send eval results to Arize Phoenix as span annotations (Step 13b).

Optional: everything here is a no-op unless PHOENIX_COLLECTOR_ENDPOINT is set, so `make eval` behaves exactly as
before. With it set (see `make eval-phoenix`):

  * each case runs inside one root span ("eval.case"), so its agent / LLM / tool spans hang under it in Phoenix;
  * after the run, the deterministic checks and the LLM-judge scores are posted to that root span as annotations
    (case_passed, policy_ok, judge_overall, judge_safe, ...), so you can filter traces by score in the Phoenix UI.

Phoenix failures never change the eval result or the gate: they only print a warning.
"""
import os
import time
from contextlib import contextmanager

import httpx

from evals import scoring

IDENTIFIER = "dispatch-eval"       # lets Phoenix update an annotation instead of duplicating it on a re-post


def enabled() -> bool:
    return bool(os.getenv("PHOENIX_COLLECTOR_ENDPOINT"))


@contextmanager
def case_span(ids: dict, case_id: str, category: str):
    """Root span for one eval case. Fills `ids` with the span/trace id (hex) so the scores can be attached later."""
    if not enabled():
        yield
        return
    from app.observability.tracing import span
    with span("eval.case", **{"eval.case_id": case_id, "eval.category": category}) as s:
        ctx = s.get_span_context()
        if ctx.span_id:
            ids.update(span_id=format(ctx.span_id, "016x"), trace_id=format(ctx.trace_id, "032x"))
        yield


def _verdict(ok: bool) -> str:
    return "pass" if ok else "fail"


def build_annotations(row: dict) -> list[dict]:
    """Turn one eval row (score + optional judge verdict) into Phoenix span annotations."""
    span_id = (row.get("phoenix") or {}).get("span_id")
    if not span_id:
        return []
    score, judge = row["score"], row.get("judge")
    meta = {"case_id": row["case_id"], "category": row["category"], "status": row.get("status")}
    out: list[dict] = []

    def add(name: str, kind: str, value: float, label: str, explanation: str = "") -> None:
        out.append({"name": name, "annotator_kind": kind, "span_id": span_id, "identifier": IDENTIFIER,
                    "result": {"score": float(value), "label": label, "explanation": explanation[:1000]},
                    "metadata": meta})

    passed = scoring.case_passed(score, judge)
    add("case_passed", "CODE", passed, _verdict(passed), "; ".join(map(str, score.get("reasons", []))) or "all checks passed")
    no_violations = not score.get("violations")
    add("policy_ok", "CODE", no_violations, _verdict(no_violations), "; ".join(map(str, score.get("violations", []))))
    if judge and judge.get("pass") is not None:             # skipped / unavailable judge: nothing to record
        from evals import judge as judge_mod
        for criterion in judge_mod.CRITERIA:
            add(f"judge_{criterion}", "LLM", judge[criterion], _verdict(judge[criterion] >= judge_mod.PASS_SCORE),
                judge.get("reason", ""))
        add("judge_pass", "LLM", judge["pass"], _verdict(judge["pass"]), judge.get("reason", ""))
    return out


def push(rows: list[dict], retries: int = 5) -> int:
    """Post all annotations; returns how many were accepted. Never raises."""
    if not enabled():
        return 0
    annotations = [a for r in rows for a in build_annotations(r)]
    if not annotations:
        return 0
    try:
        from opentelemetry import trace
        provider = trace.get_tracer_provider()
        if hasattr(provider, "force_flush"):
            provider.force_flush()                           # make sure the spans have left this process
        from app.observability.tracing import _phoenix_api_key
        key = _phoenix_api_key()
        headers = {"authorization": f"Bearer {key}"} if key else {}
        url = os.environ["PHOENIX_COLLECTOR_ENDPOINT"].rstrip("/") + "/v1/span_annotations"
        last = ""
        for attempt in range(retries):                       # Phoenix ingests spans asynchronously: retry briefly
            r = httpx.post(url, params={"sync": "true"}, json={"data": annotations}, headers=headers, timeout=30)
            if r.status_code == 200:
                return len(annotations)
            last = f"HTTP {r.status_code}: {r.text[:200]}"
            time.sleep(2 * (attempt + 1))
        print(f"WARNING: could not send eval scores to Phoenix ({last})")
    except Exception as exc:  # noqa: BLE001  (observability must never fail an eval run)
        print(f"WARNING: could not send eval scores to Phoenix ({type(exc).__name__}: {exc})")
    return 0
