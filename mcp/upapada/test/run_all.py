"""Run every Upapada test file in sequence with the current interpreter.  Exit code 0 = all green.

    /workspaces/AI/.venv/bin/python mcp/upapada/test/run_all.py
"""

import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
FILES = ["test_core.py", "test_book_chart.py", "test_engine.py", "test_mcp_e2e.py"]

failed = []
for f in FILES:
    r = subprocess.run([sys.executable, str(HERE / f)], capture_output=True, text=True)
    tail = [ln for ln in (r.stdout + r.stderr).strip().splitlines() if ln.strip()][-3:]
    print(f"{'PASS' if r.returncode == 0 else 'FAIL'}  {f}\n      " + "\n      ".join(tail))
    if r.returncode:
        failed.append(f)
print("\nALL GREEN" if not failed else f"\nFAILED: {failed}")
sys.exit(1 if failed else 0)
