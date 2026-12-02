"""DBA Phase 8 (I.42 / I.43): one place for result provenance and for size / cost limits. Pure, no ephemeris.

Every tool result gets provenance = {tool, rule_id, school, source, options_used, engine_version, inputs_hash,
uncertainty, truncated}; values a tool already set are kept.
inputs_hash = sha256 of the tool name and ALL its arguments (defaults included) plus the content of a cases file, so two
results can be compared. It is a fingerprint, NOT anonymisation: birth data can be guessed back from a hash.
"""
import hashlib
import json
import os

ENGINE_VERSION = "0.2"
PRIVATE_ARGS = ("birth", "longitude", "latitude", "geo_longitude", "events", "places")   # hashed, not repeated
FILE_ARGS = ("cases_path",)
SHOWS_UNCERTAINTY = ("dba_resolution_report", "dba_window_bands", "dba_stability_report")

# numeric bounds (inclusive) and list-length bounds, by argument name
NUMBER_LIMITS = {"maha_count": (1, 108), "max_results": (1, 5000), "max_windows": (1, 2000), "max_groups": (1, 200)}
LIST_LIMITS = {"ayanamsas": 6, "year_modes": 6, "rules": 10, "events": 50, "divisions": 12, "extra_karakas": 9, "nodes": 4, "lords": 9, "links": 4, "extras": 2, "houses": 12}
TOOL_MAX_LEVEL = {"dba_find_event_windows": 4, "dba_rectify_dasha": 3, "dba_blind_recovery_test": 3}
MAX_PERIODS = 600_000          # a full 120-year cycle at level 6 is 9**6 = 531,441
MAX_RESAMPLES = 100_000
MAX_CASES = 5000
MAX_CASE_CANDIDATES = 20_000   # blind recovery: cases x candidate birth times


def check_limits(tool, args):
    for k, (lo, hi) in NUMBER_LIMITS.items():
        if args.get(k) is not None and not lo <= args[k] <= hi:
            raise ValueError("%s must be %d..%d" % (k, lo, hi))
    for k, n in LIST_LIMITS.items():
        if args.get(k) is not None and len(args[k]) > n:
            raise ValueError("%s: at most %d entries" % (k, n))
    if any(not 1 <= d <= 150 for d in (args.get("divisions") or [])):
        raise ValueError("divisions must be 1..150")
    if tool in TOOL_MAX_LEVEL and not 1 <= args.get("level", 1) <= TOOL_MAX_LEVEL[tool]:
        raise ValueError("level must be 1..%d for %s" % (TOOL_MAX_LEVEL[tool], tool))
    rs = args.get("ruleset")
    if isinstance(rs, dict):
        for k in ("n_perm", "n_boot"):
            if k in rs and not 0 <= rs[k] <= MAX_RESAMPLES:
                raise ValueError("%s must be 0..%d" % (k, MAX_RESAMPLES))


def check_work(level, span_years, cycle_years=120, branching=9):
    """Refuse a period walk that would visit too many periods, however few of them match."""
    estimate = branching ** level * max(float(span_years) / cycle_years, 0)
    if estimate > MAX_PERIODS:
        raise ValueError("search too large (about %d periods at level %d, limit %d): use a coarser level or a shorter range"
                         % (estimate, level, MAX_PERIODS))


def _file_digest(path):
    if not path or not os.path.isfile(path):
        return None
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(65536), b""):
            h.update(block)
    return h.hexdigest()


def inputs_hash(tool, args):
    body = {"tool": tool, "args": args, "files": {k: _file_digest(args.get(k)) for k in FILE_ARGS if k in args}}
    return hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":"), default=str).encode()).hexdigest()


def any_truncated(x):
    if isinstance(x, dict):
        return any((str(k).endswith("truncated") and v is True) or any_truncated(v) for k, v in x.items())
    return isinstance(x, (list, tuple)) and any(any_truncated(v) for v in x)


def uncertainty_block(tool, args):
    if "birth" not in args and "cases_path" not in args:
        return {"applies": False, "reason": "no chart or event dates in this tool"}
    if tool in SHOWS_UNCERTAINTY:
        return {"applies": True, "computed_in_this_result": True,
                "note": "covers only the error sources given in this call's options"}
    return {"applies": True, "computed_in_this_result": False,
            "note": "dates and facts here assume the birth time, ayanamsa and year length are exact",
            "assess_with": list(SHOWS_UNCERTAINTY)}


def finish(tool, args, result, digest):
    if not isinstance(result, dict):
        return result
    prov = dict(result.get("provenance") or {})
    prov.setdefault("tool", tool)
    prov.setdefault("rule_id", result.get("rule_id") or "TOOL-" + tool)
    prov.setdefault("school", result.get("school") or "not school-specific")
    prov.setdefault("source", "; ".join(result["sources"]) if result.get("sources") else
                    "DBA engine; see the tool description and mcp/DBA/Readme.md")
    given = {k: v for k, v in args.items() if k not in PRIVATE_ARGS and v is not None}
    prov["options_used"] = {**given, **(prov.get("options_used") or {})}
    prov["engine_version"] = ENGINE_VERSION
    prov["inputs_hash"] = digest
    prov.setdefault("uncertainty", uncertainty_block(tool, args))
    prov["truncated"] = any_truncated(result)
    return {**result, "provenance": prov}
