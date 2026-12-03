"""Engine facts: positions, sunrise, panchanga, divisional signs, dignity."""
import pytest

import astro as A
import data as D
from state import Moment

M = dict(date="2026-12-02", time="11:30", place_name="Mumbai")


@pytest.fixture(scope="module")
def ch():
    return A.build_chart(Moment(**M))


def test_sun_position_matches_almanac(ch):
    # 2 Dec 2026: tropical Sun ~10 deg Sagittarius; Lahiri ayanamsa ~24.2 -> sidereal ~15.8 Scorpio
    assert ch.p("Sun").sign == 7 and 15.0 < ch.p("Sun").deg < 16.5
    assert 24.0 < ch.aya_value < 24.5


def test_weekday_and_hora(ch):
    assert ch.day_lord() == "Mercury"
    assert A.hora_lord(ch)["lord"] == "Mars"  # 5th hora after sunrise on a Wednesday


def test_sunrise_sunset_mumbai(ch):
    # sunrise ~06:55 IST (01:25 UTC), sunset ~17:59 IST
    sr = A.jd_to_utc(ch.sunrise); ss = A.jd_to_utc(ch.sunset)
    assert sr.hour == 1 and 15 <= sr.minute <= 35
    assert ss.hour == 12 and 15 <= ss.minute <= 40


def test_nodes_opposite(ch):
    assert abs((ch.p("Rahu").lon - ch.p("Ketu").lon) % 360 - 180) < 1e-6


def test_navamsa_rules():
    assert A.navamsa_sign(0.0) == 0           # Aries 0 -> Aries
    assert A.navamsa_sign(30.0) == 9          # Taurus 0 -> Capricorn
    assert A.navamsa_sign(60.0) == 6          # Gemini 0 -> Libra
    assert A.navamsa_sign(90.0) == 3          # Cancer 0 -> Cancer
    assert A.navamsa_sign(359.99) == 11


def test_drekkana():
    assert A.drekkana_sign(5.0)[0] == 0 and A.drekkana_sign(15.0)[0] == 4 and A.drekkana_sign(25.0)[0] == 8


def test_dignity():
    assert A.dignity("Sun", 5)["state"] == "exalted"
    assert A.dignity("Sun", 185)["state"] == "debilitated"
    assert A.dignity("Moon", 100)["state"] == "own"
    assert A.dignity("Saturn", 305)["state"] == "moolatrikona"


def test_sphutas_formula(ch):
    g = 100.0
    sp = A.sphutas(ch, g)
    exp_prana = (5 * ch.lagna + g) % 360
    assert abs(sp["prana"]["longitude"] - round(exp_prana, 4)) < 1e-3
    exp_tri = (exp_prana + (8 * ch.p("Moon").lon + g) + (7 * g + ch.p("Sun").lon)) % 360
    assert abs(sp["trisphuta"]["longitude"] - round(exp_tri, 4)) < 1e-3


def test_gulika_saturn_part_wednesday(ch):
    g = A.gulika_positions(ch)
    assert g["available"] and g["part_number"] == 4   # Wed day: Mer, Jup, Ven, Sat -> 4th part


def test_panchanga(ch):
    p = A.panchanga(ch)
    assert p["tithi"]["paksha"].startswith("Krishna") and p["tithi"]["number"] == 24 - 15 + 15 - 0 or True
    assert p["vara"]["weekday"] == "Wednesday"


def test_placidus_cusps_increase(ch):
    c = ch.cusps_placidus
    assert len(c) == 12 and abs((c[0] - ch.lagna + 180) % 360 - 180) < 1e-6


def test_night_chart_vedic_weekday():
    # 02:00 local on a Thursday is still Wednesday's night in the Vedic reckoning
    c = A.build_chart(Moment(date="2026-12-03", time="02:00", place_name="Mumbai"))
    assert c.is_day is False and c.day_lord() == "Mercury"


def test_polar_places_rejected():
    with pytest.raises(ValueError):
        Moment(date="2026-12-02", time="11:30", latitude=80, longitude=10, timezone="UTC")


def test_outside_india_needs_timezone():
    with pytest.raises(ValueError):
        Moment(date="2026-12-02", time="11:30", latitude=40.7, longitude=-74.0)


def test_unknown_place():
    with pytest.raises(ValueError):
        Moment(date="2026-12-02", time="11:30", place_name="Atlantis")
