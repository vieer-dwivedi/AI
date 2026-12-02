"""Run every chakra test: `python mcp/chakra/test/run_all.py [--online]`.

Default: data integrity + tool-level + transport (offline). `--online` also re-verifies every bibliography DOI against Crossref.
Exit code 1 if any suite fails."""
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
suites = ["test_data.py", "test_server.py", "test_http.py"] + (["verify_refs.py"] if "--online" in sys.argv else [])
bad = []
for name in suites:
    print(f"\n=== {name} ===", flush=True)
    r = subprocess.run([sys.executable, os.path.join(HERE, name)], cwd=os.path.dirname(HERE))
    if r.returncode:
        bad.append(name)
print("\nALL SUITES PASSED" if not bad else f"\nFAILED SUITES: {bad}")
sys.exit(1 if bad else 0)
