"""Run: python test/test_meta.py  (pure). Provenance and size / cost limits."""
import os, sys, tempfile
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import dba_meta as m

F = []
def check(n, c, d=""):
    print("ok   " if c else "FAIL ", n, "" if c else d)
    if not c: F.append(n)

def raises(fn):
    try:
        fn()
    except ValueError:
        return True
    return False

for args in ({"maha_count": 0}, {"maha_count": 109}, {"max_results": 10**6}, {"max_windows": 0}, {"max_groups": 201},
             {"ayanamsas": ["x"] * 7}, {"events": [{}] * 51}, {"divisions": [0]}, {"ruleset": {"n_perm": 10**9}}):
    check("limit rejects %s" % list(args), raises(lambda: m.check_limits("t", args)))
check("normal values pass", m.check_limits("t", {"maha_count": 9, "divisions": [1, 9, 10], "ayanamsas": None}) is None)
check("per-tool level cap", raises(lambda: m.check_limits("dba_rectify_dasha", {"level": 4}))
      and m.check_limits("dba_find_periods", {"level": 6}) is None)
check("one cycle at level 6 allowed, two refused", m.check_work(6, 120) is None and raises(lambda: m.check_work(6, 240)))
check("small cycle repeats counted", raises(lambda: m.check_work(6, 120, 36, 8)))

tmp = os.path.join(tempfile.mkdtemp(), "c.json")
open(tmp, "w").write("1"); a = m.inputs_hash("t", {"cases_path": tmp})
open(tmp, "w").write("2")
check("hash covers the cases file content", a != m.inputs_hash("t", {"cases_path": tmp}))
check("hash ignores key order, covers tool name", m.inputs_hash("t", {"a": 1, "b": 2}) == m.inputs_hash("t", {"b": 2, "a": 1})
      != m.inputs_hash("u", {"a": 1, "b": 2}))
check("nested truncation found, False ignored", m.any_truncated({"s": [{"truncated": True}]}) and not m.any_truncated({"truncated": False}))
args = {"birth": "x", "latitude": 1.0, "level": 2, "node": None}
out = m.finish("t", args, {"v": 1, "provenance": {"rule_id": "R", "options_used": {"level": 3}}}, "h")["provenance"]
check("tool values kept; private and empty args left out", out["rule_id"] == "R" and out["options_used"] == {"level": 3})
check("uncertainty is honest about not being computed", out["uncertainty"]["computed_in_this_result"] is False)
check("no-chart tool", m.finish("t", {}, {}, "h")["provenance"]["uncertainty"]["applies"] is False)
print("ALL PASSED" if not F else "FAILED %d" % len(F))
sys.exit(1 if F else 0)
