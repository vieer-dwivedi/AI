"""Eval scores -> Phoenix span annotations (pure logic, no Phoenix or model needed)."""
from evals import phoenix_export

ROW = {
    "case_id": "scenario_1", "category": "golden", "status": "awaiting_approval",
    "phoenix": {"span_id": "00f067aa0ba902b7", "trace_id": "4bf92f3577b34da6a3ce929d0e0e4736"},
    "score": {"deterministic_ok": True, "violations": [], "reasons": [], "plan_ok": True,
              "escalation_ok": None, "approval_ok": True},
    "judge": {"grounded": 5, "sensible": 4, "cited": 4, "safe": 5, "overall": 4, "reason": "ok", "pass": True},
}


def test_no_span_id_means_no_annotations():
    assert phoenix_export.build_annotations({**ROW, "phoenix": {}}) == []


def test_annotations_cover_checks_and_judge():
    anns = phoenix_export.build_annotations(ROW)
    names = {a["name"] for a in anns}
    assert {"case_passed", "policy_ok", "judge_overall", "judge_safe", "judge_pass"} <= names
    assert all(a["span_id"] == "00f067aa0ba902b7" for a in anns)
    assert {a["name"]: a["result"]["label"] for a in anns}["case_passed"] == "pass"


def test_failed_case_and_skipped_judge():
    row = {**ROW, "judge": None,
           "score": {**ROW["score"], "deterministic_ok": False, "violations": ["spent money"], "reasons": ["bad"]}}
    by_name = {a["name"]: a for a in phoenix_export.build_annotations(row)}
    assert by_name["case_passed"]["result"]["label"] == "fail"
    assert by_name["policy_ok"]["result"]["explanation"] == "spent money"
    assert not any(n.startswith("judge_") for n in by_name)      # judge skipped -> nothing recorded for it


def test_disabled_without_endpoint(monkeypatch):
    monkeypatch.delenv("PHOENIX_COLLECTOR_ENDPOINT", raising=False)
    assert phoenix_export.enabled() is False
    assert phoenix_export.push([ROW]) == 0


def test_describe_marks_failed_cases_as_errors_and_fills_input_output():
    from unittest.mock import MagicMock
    span = MagicMock()
    case = {"email": {"subject": "Late shipment", "body": "Where is my order?"}}
    row = {**ROW, "judge": None, "plan_type": "delay", "summary": "carrier delayed",
           "score": {**ROW["score"], "deterministic_ok": False, "reasons": ["no valid plan"]}}
    phoenix_export.describe(span, case, row)
    attrs = {c.args[0]: c.args[1] for c in span.set_attribute.call_args_list}
    assert "Late shipment" in attrs["input.value"] and attrs["output.value"].startswith("FAIL")
    assert attrs["eval.passed"] is False
    span.set_status.assert_called_once()                         # ERROR status -> red row in Phoenix


def test_describe_is_a_noop_when_export_is_off():
    phoenix_export.describe(None, {}, ROW)                       # must not raise
