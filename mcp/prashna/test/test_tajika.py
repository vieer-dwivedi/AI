import pytest

import astro as A
import data as D
import tajika as T
from state import Moment

M = dict(date="2026-12-02", time="11:30", place_name="Mumbai")


@pytest.fixture(scope="module")
def ch():
    return A.build_chart(Moment(**M))


def test_aspect_table():
    assert T.tajika_aspect(0, 7)["kind"] == "none"            # 8th: none
    assert T.tajika_aspect(0, 4)["type"] == "trine" and T.tajika_aspect(0, 4)["kind"] == "friendly"
    assert T.tajika_aspect(0, 2)["type"] == "sextile"
    assert T.tajika_aspect(0, 6)["kind"] == "hostile"
    assert T.tajika_aspect(0, 3)["type"] == "square"
    assert T.tajika_aspect(5, 5)["type"] == "conjunction"
    assert T.tajika_aspect(0, 1)["kind"] == "none" and T.tajika_aspect(0, 11)["kind"] == "none"


def test_orb_rules():
    assert T.orb_between("Moon", "Venus") == 9.5
    assert T.orb_between("Moon", "Venus", "each_within_other") == 7


def test_faster_order():
    assert T.faster("Moon", "Mercury") == "Moon" and T.faster("Saturn", "Jupiter") == "Jupiter"


def test_moon_mercury_ithasala(ch):
    r = T.pair(ch, "Moon", "Mercury")
    assert r["status"] == "ithasala" and r["aspect"]["type"] == "sextile" and 1.0 < r["degrees_to_perfect"] < 2.0


def test_sixteen_yogas_all_present(ch):
    r = T.sixteen_yogas(ch, "Saturn", "Moon")
    assert len(r["yogas"]) == 16
    names = [y["yoga"] for y in r["yogas"]]
    assert names[0] == "Ikkabala" and names[-1] == "Durupha"


def test_same_planet_lagnesha_karyesha(ch):
    r = T.sixteen_yogas(ch, "Saturn", "Saturn")
    assert r["yogas"][0]["formed"]


def test_moon_relations_have_sorted_applying(ch):
    mr = T.moon_relations(ch)
    d = [x["degrees_to_perfect"] for x in mr["applying"]]
    assert d == sorted(d)


def test_sahams_formula(ch):
    s = T.sahams(ch)
    exp = (ch.lagna + ch.p("Moon").lon - ch.p("Sun").lon) % 360
    assert abs(s["punya"]["longitude"] - round(exp, 4)) < 1e-3
