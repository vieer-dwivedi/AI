"""Shared helpers for the Panchang tests. Tests are stdlib `unittest` (also collected by pytest if installed).

Run all:      /workspaces/AI/.venv/bin/python mcp/panchang/test/run_all.py
Run one file: /workspaces/AI/.venv/bin/python mcp/panchang/test/test_03_limbs.py

Reference values come from Drik Panchang (New Delhi and Mumbai, Oct/Dec 2026 and the 2026 festival list) and a
Mumbai panchang for 1-12 Dec 2026 gathered during development. Published tables round to whole minutes and round
sunrise/sunset first, so time comparisons use a tolerance of 2 minutes unless a test says otherwise.
"""

from __future__ import annotations

import sys
import unittest
from datetime import date, datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import astro  # noqa: E402
import panchang_day as pd  # noqa: E402
from state import Location, PanchangOptions  # noqa: E402

MUMBAI = Location(place_name="Mumbai")
DELHI = Location(place_name="New Delhi")
LONDON = Location(place_name="London")
NEWYORK = Location(place_name="New York")
SYDNEY = Location(place_name="Sydney")
SINGAPORE = Location(place_name="Singapore")
OPT = PanchangOptions()
E = pd.make_ephem(OPT)

TOL_MIN = 2.0  # minutes


def local_dt(jd: float, loc: Location) -> datetime:
    return astro.jd_to_dt(jd, loc.tz)


def hhmm(jd: float, loc: Location) -> str:
    return local_dt(jd, loc).strftime("%H:%M")


def minutes_between(jd: float, loc: Location, d: date, hh: int, mm: int, extra_days: int = 0) -> float:
    """Signed minutes from the reference clock time (on date d + extra_days) to jd."""
    ref = datetime(d.year, d.month, d.day, hh, mm, tzinfo=loc.tz) + timedelta(days=extra_days)
    return (astro.dt_to_jd(ref) - jd) * 1440.0 * -1.0


class PanchangTestCase(unittest.TestCase):
    def assertClock(self, jd: float, loc: Location, d: date, hh: int, mm: int, extra_days: int = 0, tol: float = TOL_MIN, msg: str = "") -> None:
        diff = minutes_between(jd, loc, d, hh, mm, extra_days)
        self.assertLessEqual(abs(diff), tol, f"{msg} expected {hh:02d}:{mm:02d} (+{extra_days}d), got {local_dt(jd, loc)} ({diff:+.1f} min)")
