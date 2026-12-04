"""Tests for Pushkara, Chara Karakas/Karakamsa, upagrahas (Gulika/Mandi + solar)."""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest

import upagrahas as U
import varga_core as C
import varga_engine as E
import varga_tables as T
from chart import ChartError, ChartState, build_chart


def manual(**kw):
    base = dict(Lagna=0.1, Sun=1, Moon=2, Mars=3, Mercury=4, Jupiter=5, Venus=6, Saturn=7, Rahu=8)
    base.update(kw)
    return build_chart(ChartState(manual_longitudes=base))


# ---------- Pushkara ------------------------------------------------------------------------------------------------
def test_pushkara_arcs_facts():
    arcs = E.pushkara_arcs()
    assert len(arcs) == 24
    lords = [a["navamsa_lord"] for a in arcs]
    assert {l: lords.count(l) for l in set(lords)} == {"Venus": 9, "Jupiter": 9, "Moon": 3, "Mercury": 3}
    assert sorted((a["sign"], a["navamsa_sign"]) for a in arcs if a["vargottama"]) == [("Cancer", "Cancer"), ("Sagittarius", "Sagittarius"), ("Taurus", "Taurus")]
    aries = [(a["from_dms"], a["to_dms"]) for a in arcs if a["sign"] == "Aries"]
    assert aries == [("20°00'", "23°20'"), ("26°40'", "30°00'")]
    taurus = [(a["from_dms"], a["to_dms"]) for a in arcs if a["sign"] == "Taurus"]
    assert taurus == [("6°40'", "10°00'"), ("13°20'", "16°40'")]
    gem = [(a["from_dms"], a["to_dms"]) for a in arcs if a["sign"] == "Gemini"]
    assert gem == [("16°40'", "20°00'"), ("23°20'", "26°40'")]
    can = [(a["from_dms"], a["to_dms"]) for a in arcs if a["sign"] == "Cancer"]
    assert can == [("0°00'", "3°20'"), ("6°40'", "10°00'")]


def test_pushkara_membership_and_bhaga():
    ch = manual(Sun=20.0, Moon=19.99, Mars=30 + 13.5, Mercury=30 + 15.0, Jupiter=3 * 30 + 1.0, Venus=8 * 30 + 29.0, Saturn=30 + 14.2)
    rows = {r["body"]: r for r in E.pushkara_analysis(ch)["bodies"]}
    assert rows["Sun"]["in_pushkara_navamsa"] and not rows["Moon"]["in_pushkara_navamsa"]          # Aries 20° in, 19.99° out
    assert rows["Sun"]["pushkara_navamsa_lord"] == "Venus"                                          # Aries 20-23°20' = 7th navamsa = Libra
    assert rows["Mars"]["in_pushkara_bhaga"] and rows["Mars"]["in_pushkara_navamsa"]                # Taurus 13.5: bhaga arc 13-14, 5th navamsa
    assert not rows["Saturn"]["in_pushkara_bhaga"] and rows["Saturn"]["in_pushkara_navamsa"]        # Taurus 14.2: just past the 13-14 arc
    assert rows["Mercury"]["in_pushkara_navamsa"] and rows["Mercury"]["pushkara_and_vargottama"]    # Taurus 15° -> 5th navamsa, Taurus in Taurus
    assert rows["Jupiter"]["in_pushkara_navamsa"] and rows["Jupiter"]["pushkara_and_vargottama"]    # Cancer 1° -> Cancer
    assert rows["Venus"]["in_pushkara_navamsa"] and rows["Venus"]["pushkara_and_vargottama"]        # Sagittarius 29° -> Sagittarius
    with pytest.raises(C.VargaError):
        E.pushkara_analysis(ch, "bogus")


def test_pushkara_bhaga_arc_ends_at_degree():
    ch = manual(Sun=20.5, Moon=21.5, Mars=0.5, Mercury=1.5, Jupiter=2.5, Venus=3.5, Saturn=4.5)
    r = {x["body"]: x for x in E.pushkara_analysis(ch)["bodies"]}
    assert r["Sun"]["in_pushkara_bhaga"] and not r["Moon"]["in_pushkara_bhaga"]                       # Aries 21 -> arc 20..21
    jp = {x["body"]: x for x in E.pushkara_analysis(ch, "jataka_parijata")["bodies"]}
    assert jp["Sun"]["in_pushkara_bhaga"]


# ---------- Chara Karakas -----------------------------------------------------------------------------------------
def karaka_chart():
    # degrees within sign: Sun 25, Moon 20, Mars 15, Mercury 10, Jupiter 5, Venus 2, Saturn 1 ; Rahu 27 -> counts as 3
    return build_chart(ChartState(manual_longitudes=dict(Lagna=0.1, Sun=25, Moon=30 + 20, Mars=60 + 15, Mercury=90 + 10, Jupiter=120 + 5,
                                                         Venus=150 + 2, Saturn=180 + 1, Rahu=210 + 27)))


def roles(res):
    return {x["role"]: x["planet"] for x in res["karakas"]}


def test_karaka_schemes():
    ch = karaka_chart()
    eight = roles(E.chara_karakas(ch, "eight"))
    assert eight == {"AK": "Sun", "AmK": "Moon", "BK": "Mars", "MK": "Mercury", "PiK": "Jupiter", "PuK": "Rahu", "GK": "Venus", "DK": "Saturn"}
    seven = roles(E.chara_karakas(ch, "seven"))
    assert seven == {"AK": "Sun", "AmK": "Moon", "BK": "Mars", "MK": "Mercury", "PiK": None, "PuK": "Jupiter", "GK": "Venus", "DK": "Saturn"}
    merged = roles(E.chara_karakas(ch, "seven_pk_merged_mk"))
    assert merged["PuK"] == "Mercury" and merged["PiK"] == "Jupiter" and merged["GK"] == "Venus"
    mixed = E.chara_karakas(ch, "mixed")
    assert mixed["scheme"] == "seven_pk_merged_mk" and any("mixed" in n for n in mixed["notes"])


def test_karaka_mixed_tie_uses_eight():
    ch = build_chart(ChartState(manual_longitudes=dict(Lagna=0.1, Sun=10.2, Moon=30 + 10.7, Mars=60 + 15, Mercury=90 + 20, Jupiter=120 + 5,
                                                       Venus=150 + 2, Saturn=180 + 1, Rahu=210 + 27)))
    assert E.chara_karakas(ch, "mixed")["scheme"] == "eight"
    with pytest.raises(C.VargaError):
        E.chara_karakas(ch, "bogus")


def test_karakamsa():
    res = E.chara_karakas(karaka_chart(), "eight")
    assert res["atmakaraka"] == "Sun"
    # Sun 25° Aries: 25/3.3333 = part index 7 -> Aries + 7 = Scorpio
    assert res["karakamsa"]["sign"] == "Scorpio" and res["karakamsa"]["lord"] == "Mars"
    h9 = res["houses_from_karakamsa_in_navamsa"]
    assert sum(len(v) for v in h9.values()) == 9 and sum(len(v) for v in res["houses_from_karakamsa_in_rasi"].values()) == 9
    assert "Sun" in h9[1]                                       # the AK itself is in the Karakamsa (house 1 from it)
    assert res["ishta_devata_indicator"]["twelfth_from_karakamsa_sign"] == "Libra"


# ---------- upagrahas ---------------------------------------------------------------------------------------------
def test_solar_upagraha_formulas():
    u = U.solar_upagrahas(100.0)
    assert u["Dhuma"] == pytest.approx(233.3333, abs=1e-3)
    assert u["Vyatipata"] == pytest.approx(126.6667, abs=1e-3)
    assert u["Parivesha"] == pytest.approx(306.6667, abs=1e-3)
    assert u["Indrachapa"] == pytest.approx(53.3333, abs=1e-3)
    assert u["Upaketu"] == pytest.approx(70.0, abs=1e-3)
    assert (u["Upaketu"] - 100.0) % 360 == pytest.approx(330.0, abs=1e-3)   # Upaketu = Sun - 30°


MUMBAI = dict(latitude=19.076, longitude=72.8777, timezone="Asia/Kolkata")
DAY_SATURN_PORTION = {0: 7, 1: 6, 2: 5, 3: 4, 4: 3, 5: 2, 6: 1}      # weekday (Sun=0) -> Saturn's day portion
NIGHT_SATURN_PORTION = {0: 3, 1: 2, 2: 1, 3: 7, 4: 6, 5: 5, 6: 4}    # classical table


def test_saturn_portion_table_day_and_night():
    # 1990-05-13 was a Sunday
    for i in range(7):
        day = f"1990-05-{13 + i}"
        g = U.gulika_mandi(build_chart(ChartState(date=day, time="12:00", **MUMBAI)))
        assert g["birth_in"] == "day" and g["saturn_portion"] == DAY_SATURN_PORTION[i], (day, g["saturn_portion"])
        n = U.gulika_mandi(build_chart(ChartState(date=day, time="22:30", **MUMBAI)))
        assert n["birth_in"] == "night" and n["saturn_portion"] == NIGHT_SATURN_PORTION[i], (day, n["saturn_portion"])


def test_before_sunrise_belongs_to_previous_vedic_day():
    # Monday 1990-05-14 03:00 is still Sunday's night -> Saturn's night portion for Sunday = 3
    g = U.gulika_mandi(build_chart(ChartState(date="1990-05-14", time="03:00", **MUMBAI)))
    assert g["vedic_weekday"] == "Sunday" and g["birth_in"] == "night" and g["saturn_portion"] == 3


def test_part_options_are_ordered_and_validated():
    ch = build_chart(ChartState(date="1990-05-15", time="10:30", **MUMBAI))
    b = U.gulika_mandi(ch, "begin", "begin")
    m = U.gulika_mandi(ch, "middle", "middle")
    e = U.gulika_mandi(ch, "end", "end")
    assert b["Gulika"]["longitude"] == pytest.approx(b["Mandi"]["longitude"])
    d_mid = (m["Gulika"]["longitude"] - b["Gulika"]["longitude"]) % 360
    d_end = (e["Gulika"]["longitude"] - b["Gulika"]["longitude"]) % 360
    assert 0 < d_mid < d_end < 60                       # the Lagna advances through the portion: begin < middle < end
    assert len(b["portions"]) == 8 and b["portions"][7]["lord"] is None
    hs = U.gulika_mandi(ch, sunrise_convention="standard")
    assert abs(hs["Gulika"]["longitude"] - U.gulika_mandi(ch)["Gulika"]["longitude"]) < 1.5
    with pytest.raises(C.VargaError):
        U.gulika_mandi(ch, gulika_part="nope")
    with pytest.raises(C.VargaError):
        U.gulika_mandi(ch, sunrise_convention="nope")


def test_manual_chart_has_only_solar_upagrahas():
    ch = manual()
    with pytest.raises(ChartError):
        U.gulika_mandi(ch)
    pos = U.upagraha_positions(ch)
    assert set(pos) == set(U.SUN_UPAGRAHAS)
    with pytest.raises(ChartError):
        U.upagraha_positions(ch, include_solar=False)


def test_upagraha_vargas_shape():
    ch = build_chart(ChartState(date="1990-05-15", time="10:30", **MUMBAI))
    res = U.upagraha_vargas(ch, [9, 60])
    assert set(res["upagrahas"]) == {"Gulika", "Mandi"} | set(U.SUN_UPAGRAHAS)
    assert set(res["upagrahas"]["Gulika"]) == {"natal", "D9", "D60"}
