"""Check the engine against PVR Narasimha Rao's textbook Example 29 / Chart 1 (published A1..A12).

Chart (from the book, via PyJHora's pvr_tests): 9 Apr 2000, 17:55, 42.5N 71.2W, UTC-4.
Book answer (rasi indices, 0=Aries): A1..A12 = [2,4,5,4,0,2,1,9,9,5,1,6]

    /workspaces/AI/.venv/bin/python mcp/upapada/test/test_book_chart.py
"""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import up_astro as A  # noqa: E402
import up_core as c  # noqa: E402

BOOK = [2, 4, 5, 4, 0, 2, 1, 9, 9, 5, 1, 6]
# chart_1 = ['4/2/6','','1','7','','L','','','','8','','3/0/5'] -> planet numbers 0 Sun .. 8 Ketu
MANUAL = {"Sun": 11, "Moon": 2, "Mars": 0, "Mercury": 11, "Jupiter": 0, "Venus": 11, "Saturn": 0, "Rahu": 3, "Ketu": 9}


class BookChart(unittest.TestCase):
    def test_manual_chart_stronger_colord(self):
        ch = c.chart_from_signs(5, MANUAL)
        got = [r["pada_index"] for r in c.all_padas(ch, "stronger_colord", "classical")]
        self.assertEqual(got, BOOK, f"got {[c.SIGNS_EN[g] for g in got]}")

    def test_swisseph_positions_reproduce_the_chart(self):
        st = A.ChartState(date_of_birth="2000-04-09", time_of_birth="17:55", latitude=42.5, longitude=-71.2, timezone_offset_hours=-4)
        ch = A.build_chart(st)
        self.assertEqual(ch.lagna, 5)
        for p, s in MANUAL.items():
            self.assertEqual(ch.sign_of(p), s, p)
        got = [r["pada_index"] for r in c.all_padas(ch, "stronger_colord", "classical")]
        self.assertEqual(got, BOOK)

    def test_classical_lordship_diverges_only_where_expected(self):
        ch = c.chart_from_signs(5, MANUAL)
        got = [r["pada_index"] for r in c.all_padas(ch, "classical", "classical")]
        diff = [i + 1 for i, (a, b) in enumerate(zip(got, BOOK)) if a != b]
        print("houses where Mars/Saturn-only differs from the book:", diff)
        self.assertTrue(set(diff) <= {3, 6})  # only Scorpio/Aquarius houses may differ


if __name__ == "__main__":
    unittest.main(verbosity=2)
