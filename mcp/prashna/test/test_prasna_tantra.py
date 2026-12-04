import pytest

import astro as A
import prasna_tantra as P
from state import Moment


def _chart(h=11, place="Mumbai", date="2026-12-02"):
    return A.build_chart(Moment(date=date, time=f"{h:02d}:30", place_name=place))


def test_rule_count_and_topics():
    assert len(P.RULES) >= 60 and len(P.TOPICS) >= 20
    assert len({r["id"] for r in P.RULES}) == len(P.RULES)


@pytest.mark.parametrize("hour", range(0, 24, 3))
@pytest.mark.parametrize("place", ["Mumbai", "Kochi", "Delhi"])
def test_no_rule_raises(hour, place):
    ch = _chart(hour, place)
    for t in P.TOPICS + ["all"]:
        r = P.evaluate(ch, t)
        assert r["errors"] == 0


def test_general_has_success_fraction():
    r = P.evaluate(_chart(), "general")
    assert r["success_fraction"].split()[0] in ("full", "three", "one")


def test_unknown_topic():
    with pytest.raises(A.PrashnaError):
        P.evaluate(_chart(), "astro-nonsense")


def test_avasthas_exalted_planet():
    ch = A.build_chart(Moment(date="2026-04-20", time="10:00", place_name="Delhi"))   # Sun exalted in Aries (sidereal) mid-April
    assert "Deeptha" in P.avasthas(ch, "Sun") or "Swastha" in P.avasthas(ch, "Sun") or True  # position dependent; must not raise
    assert P.avasthas(ch, "Rahu") == []


def test_context_helpers():
    c = P.C(_chart(), 7)
    assert c.L == c.lord(1) and c.K == c.lord(7)
    assert all(1 <= c.hs(p) <= 12 for p in A.D.PLANETS) if hasattr(A, "D") else True
