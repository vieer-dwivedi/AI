"""Run every BNN test suite and print a one-line summary per suite.  python mcp/bnn/test/run_all.py"""
import subprocess, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SUITES = ["test_data_rules.py", "test_transit.py", "test_server.py", "try_client.py", "test_robustness.py"]
bad = 0
for s in SUITES:
    p = subprocess.run([sys.executable, str(HERE / s)], capture_output=True, text=True)
    lines = p.stdout.splitlines()
    ok = sum(1 for l in lines if l.startswith("ok"))
    fail = [l for l in lines if l.startswith("FAIL")]
    status = "PASS" if p.returncode == 0 else "FAIL"
    print("%-22s %s  (%d checks ok, %d failed)" % (s, status, ok, len(fail)))
    for l in fail:
        print("    " + l[:200])
    bad += p.returncode != 0
sys.exit(1 if bad else 0)
