import sys
from pathlib import Path

# make sibling modules (config.py, cli.py, ...) importable no matter where this is run from
sys.path.insert(0, str(Path(__file__).resolve().parent))

from cli import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
