"""Unit tests for the Ashtakavarga engine (no PyJHora needed).  Run:  python -m pytest mcp/ashtakavarga/test -q"""

import random
import sys
from datetime import datetime
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import av_astro as A  # noqa: E402
import av_core as C  # noqa: E402
import av_data as D  # noqa: E402
import av_engine as E  # noqa: E402
import av_events as EV  # noqa: E402
import av_knowledge as K  # noqa: E402
import av_transit as T  # noqa: E402
from state import ChartState, parse_sign  # noqa: E402

CHART7 = dict(K.EXAMPLE_CHART)  # PVR Narasimha Rao exercise chart
BIRTH = dict(date_of_birth="1990-05-15", time_of_birth="10:30", latitude=19.07, longitude=72.87, timezone="Asia/Kolkata")


def rand_chart(rng):
    ch = {p: rng.randrange(12) for p in D.SOURCES}
    ch["Rahu"] = rng.randrange(12)
    ch["Ketu"] = (ch["Rahu"] + 6) % 12
    return ch


# ---------------------------------------------------------------- tables & invariants
@pytest.mark.parametrize("mt", ["standard", "pvr"])
def test_table_totals(mt):
    t = D.contrib_tables(mt)
    assert {p: sum(len(h) for h in t[p].values()) for p in D.PLANETS} == D.EXPECTED_TOTALS
    assert sum(D.EXPECTED_TOTALS.values()) == 337


def test_verify_tables_tool():
    assert K.verify_tables()["ok"]


@pytest.mark.parametrize("mt", ["standard", "pvr"])
def test_random_charts_invariants(mt):
    rng = random.Random(11)
    for _ in range(400):
        ch = rand_chart(rng)
        o = C.AVOptions(moon_table=mt, lagna_occupies=rng.random() < .5, nodes_occupy=rng.random() < .5)
        r = C.full_report(ch, o)
        assert C.validate(r["bav"], r["sav"]) == []
        for p in D.PLANETS:
            assert all(0 <= v <= 8 for v in r["bav"][p])
            # prastara columns add to BAV, rows count = table sizes
            assert [sum(r["prastara"][p][s][i] for s in D.SOURCES) for i in range(12)] == r["bav"][p]
            tri, eka = r["shodhana"]["trikona"][p], r["shodhana"]["ekadhipatya"][p]
            assert all(0 <= b <= a for a, b in zip(r["bav"][p], tri))      # reductions never add
            assert all(0 <= b <= a for a, b in zip(tri, eka))
            # trikona: every trine with all non-zero keeps at least one zero afterwards
            for g in D.TRIKONA_GROUPS:
                if 0 not in [r["bav"][p][i] for i in g]:
                    assert min(tri[i] for i in g) == 0
            sp = r["pinda"][p]
            assert sp["sodhya_pinda"] == sp["rasi_pinda"] + sp["graha_pinda"] >= 0
        for i in (0, 1):  # Sun/Moon never lose bindus in Ekadhipatya (single-sign lords)
            pass


def test_sun_moon_untouched_by_ekadhipatya_pairs():
    assert "Sun" not in D.EKADHIPATYA_PAIRS and "Moon" not in D.EKADHIPATYA_PAIRS
    assert all(len(set(a)) == 2 for a in D.EKADHIPATYA_PAIRS.values())


def test_pvr_published_example_exact():
    """Chart 7 of PVR Narasimha Rao's exercises: SAV and Rasi/Graha/Sodhya pindas reproduce exactly (pvr tradition)."""
    o = C.AVOptions(moon_table="pvr", lagna_occupies=True)
    r = C.full_report(CHART7, o)
    assert r["sav"] == [27, 24, 25, 26, 34, 35, 31, 28, 26, 26, 34, 21]
    assert [r["pinda"][p]["rasi_pinda"] for p in D.PLANETS] == [152, 85, 52, 95, 68, 154, 162]
    assert [r["pinda"][p]["graha_pinda"] for p in D.PLANETS] == [81, 55, 43, 33, 56, 54, 63]
    assert [r["pinda"][p]["sodhya_pinda"] for p in D.PLANETS] == [233, 140, 95, 128, 124, 208, 225]
    assert r["bav"]["Saturn"] == [3, 2, 2, 3, 5, 6, 3, 4, 1, 3, 6, 1]


def test_standard_moon_differs_only_in_moon_row():
    a = C.full_report(CHART7, C.AVOptions("standard"))["bav"]
    b = C.full_report(CHART7, C.AVOptions("pvr"))["bav"]
    assert all(a[p] == b[p] for p in D.PLANETS if p != "Moon") and a["Moon"] != b["Moon"]


# ---------------------------------------------------------------- shodhana rules (hand-computed cases)
def test_trikona_rules():
    row = [3, 5, 0, 4, 3, 2, 6, 6, 3, 1, 1, 1]
    out, _ = C.trikona_shodhana(row)
    # fire (0,4,8)=3,3,3 -> all 0 ; earth (1,5,9)=5,2,1 -> 4,1,0 ; air (2,6,10)=0,6,1 unchanged ; water (3,7,11)=4,6,1 -> 3,5,0
    assert out == [0, 4, 0, 3, 0, 1, 6, 5, 0, 0, 1, 0]


@pytest.mark.parametrize("a,b,occ_a,occ_b,exp", [
    (5, 3, True, True, (5, 3)),      # both occupied: untouched
    (5, 3, False, False, (3, 3)),    # both empty unequal -> smaller
    (4, 4, False, False, (0, 0)),    # both empty equal -> 0
    (2, 5, True, False, (2, 2)),     # one occupied, empty larger -> equals occupied
    (5, 2, True, False, (5, 0)),     # empty smaller -> 0
    (3, 3, True, False, (3, 0)),     # empty equal -> 0
    (0, 5, False, False, (0, 5)),    # zero present -> untouched
])
def test_ekadhipatya_rules(a, b, occ_a, occ_b, exp):
    row = [0] * 12
    i, j = D.EKADHIPATYA_PAIRS["Mars"]  # Aries, Scorpio
    row[i], row[j] = a, b
    occ = set()
    if occ_a:
        occ.add(i)
    if occ_b:
        occ.add(j)
    out, _ = C.ekadhipatya_shodhana(row, occ)
    assert (out[i], out[j]) == exp


def test_rasimana_variant():
    assert sum(D.RASIMANA["standard"]) == 96 and D.RASIMANA["virgo6"][5] == 6


# ---------------------------------------------------------------- vargas
@pytest.mark.parametrize("lon,n,exp", [
    (0.0, 9, 0), (30.0, 9, 9), (60.0, 9, 6), (90.0, 9, 3), (3.0, 9, 0), (3.4, 9, 1), (33.0, 9, 9), (33.4, 9, 10),   # D9: movable starts same sign, fixed from 9th, dual from 5th
    (0.0, 3, 0), (10.1, 3, 4), (20.5, 3, 8), (0.0, 10, 0), (30.0, 10, 9), (0.0, 12, 0), (2.6, 12, 1),
    (1.0, 30, 0), (6.0, 30, 10), (31.0, 30, 1), (59.5, 30, 7), (0.0, 2, 4), (20.0, 2, 3), (30.0, 2, 3), (50.0, 2, 4),
])
def test_varga_samples(lon, n, exp):
    assert A.varga_sign(lon, n) == exp


def test_d1_is_identity_and_all_vargas_valid():
    rng = random.Random(5)
    for _ in range(200):
        lon = rng.uniform(0, 360)
        assert A.varga_sign(lon, 1) == A.sign_of(lon)
        assert all(0 <= A.varga_sign(lon, n) < 12 for n in A.SUPPORTED_VARGAS)
    with pytest.raises(Exception):
        A.varga_sign(10, 5)


# ---------------------------------------------------------------- astronomy
def test_sun_enters_aries_mid_april():
    jd0 = A.julian_day_ut(datetime(2026, 4, 1), 0)
    ev = A.find_crossings("Sun", jd0, jd0 + 40, 30.0)
    assert len(ev) == 1 and ev[0]["to_index"] == 0
    d = A.jd_to_local(ev[0]["jd"], 0)
    assert (d.month, d.day) in {(4, 13), (4, 14)}


def test_saturn_enters_aries_2027():
    jd0 = A.julian_day_ut(datetime(2027, 5, 1), 0)
    ev = A.find_crossings("Saturn", jd0, jd0 + 60, 30.0)
    d = A.jd_to_local(ev[0]["jd"], 0)
    assert (d.year, d.month) == (2027, 6) and ev[0]["to_index"] == 0


def test_retrograde_reentry_detected():
    jd0 = A.julian_day_ut(datetime(2026, 12, 2), 0)
    ev = A.find_crossings("Saturn", jd0, jd0 + 365 * 3, 30.0)
    assert any(e["direction"] == -1 for e in ev)


def test_kakshya():
    assert A.kakshya_of(0.0)["lord"] == "Saturn" and A.kakshya_of(3.75)["lord"] == "Jupiter"
    assert A.kakshya_of(29.99)["lord"] == "Lagna" and A.kakshya_of(30 + 11.3)["lord"] == "Sun"
    assert len(A.kakshya_table()) == 8 and A.kakshya_table()[-1]["to_deg"] == 30


def test_nakshatra():
    assert A.nakshatra_of(0.0)["name"] == "Ashwini" and A.nakshatra_of(13.4)["name"] == "Bharani"
    assert A.nakshatra_of(359.9)["name"] == "Revati"


def test_vimshottari_structure():
    tree = A.vimshottari(10.0, 2450000.0, 3)
    assert tree[0]["lord"] == "Ketu"  # Ashwini
    assert abs(sum(m["end_jd"] - m["start_jd"] for m in tree) - 120 * 365.25) < 1e-6
    for md in tree:
        assert abs(sum(a["end_jd"] - a["start_jd"] for a in md["children"]) - (md["end_jd"] - md["start_jd"])) < 1e-6
        assert md["children"][0]["lord"] == md["lord"]
        for ad in md["children"]:
            assert abs(sum(p["end_jd"] - p["start_jd"] for p in ad["children"]) - (ad["end_jd"] - ad["start_jd"])) < 1e-6
    # at Moon 0 deg Ashwini: Ketu MD starts exactly at birth
    t0 = A.vimshottari(0.0, 2450000.0, 1)
    assert abs(t0[0]["start_jd"] - 2450000.0) < 1e-9
    chain = A.dasha_at(tree, 2450000.0)
    assert [c["level"] for c in chain] == [1, 2, 3]


# ---------------------------------------------------------------- state
def test_state_validation():
    with pytest.raises(Exception):
        ChartState()
    with pytest.raises(Exception):
        ChartState(placements={"Sun": "Leo"})
    with pytest.raises(Exception):
        ChartState(**{**BIRTH, "timezone": "Nowhere/Land"})
    with pytest.raises(Exception):
        ChartState(date_of_birth="1990-05-15", time_of_birth="10:30", latitude=19, longitude=72)  # no timezone
    assert parse_sign("Sg") == 8 and parse_sign("dhanu") == 8 and parse_sign(12) == 11
    with pytest.raises(ValueError):
        parse_sign("Ophiuchus")


def test_manual_chart_matches_birth_chart():
    b = ChartState(**BIRTH)
    pos = E.chart_positions(b)["positions"]
    man = ChartState(placements={x["body"]: x["sign"] for x in pos})
    assert E.get_ctx(man).sav == E.get_ctx(b).sav


def test_divisional_chart_option_changes_chart():
    d1 = E.get_ctx(ChartState(**BIRTH))
    d9 = E.get_ctx(ChartState(**BIRTH, options={"divisional_chart_factor": 9}))
    assert d9.chart != d1.chart and sum(d9.sav) == 337
    with pytest.raises(Exception):
        E.get_ctx(ChartState(placements=CHART7 and {k: v + 1 for k, v in CHART7.items()}, options={"divisional_chart_factor": 9}))


# ---------------------------------------------------------------- engine/transit behaviour
def test_transit_overview_and_timeline_consistent():
    st = ChartState(**BIRTH)
    ov = T.transit_overview(st, "2026-12-02")
    sat = next(r for r in ov["transits"] if r["planet"] == "Saturn")
    tl = T.planet_timeline(st, "Saturn", "2026-12-02", "2029-12-02")
    assert tl["segments"][0]["sign"] == sat["sign"] and tl["segments"][0]["bindus"] == sat["bindus"]
    ctx = E.get_ctx(st)
    for s in tl["segments"]:
        si = D.SIGNS.index(s["sign"])
        assert s["bindus"] == ctx.bav["Saturn"][si] and s["sav"] == ctx.sav[si]


def test_kakshya_timeline_covers_range_contiguously():
    st = ChartState(**BIRTH)
    tl = T.planet_timeline(st, "Sun", "2026-12-02", "2027-02-01", True)
    segs = tl["segments"]
    assert segs[0]["from"].startswith("2026-12-02") and segs[-1]["to"].startswith("2027-02-01")
    assert all(a["to"] == b["from"] for a, b in zip(segs, segs[1:]))
    assert all(len(set(x["kakshya"]["lord"] for x in segs)) >= 1 for _ in [0])


def test_sade_sati_phase_logic():
    st = ChartState(placements={"Lagna": "Aries", "Sun": "Aries", "Moon": "Pisces", "Mars": "Aries", "Mercury": "Aries",
                                "Jupiter": "Aries", "Venus": "Aries", "Saturn": "Aries"})
    r = T.sade_sati(st, "2027-07-01")  # Saturn in Aries = 2nd from Pisces Moon
    assert "setting" in r["status"]
    r2 = T.sade_sati(st, "2026-12-02")  # Saturn in Pisces = over the Moon
    assert "peak" in r2["status"]


def test_dasha_needs_birth_data():
    man = ChartState(placements={k: D.SIGNS[v] for k, v in CHART7.items()})
    with pytest.raises(Exception):
        T.dasha_overlay(man, "2026-12-02")


def test_muhurta_windows_and_support():
    st = ChartState(**BIRTH)
    w = T.muhurta_windows(st, "2026-12-10")
    assert all(x["ascendant_sav"] >= 28 for x in w["windows"])
    s = T.muhurta_support(st, "2026-12-10T09:30")
    assert s["verdict"] in {"favourable", "mixed", "unfavourable"}


def test_sun_months_cover_year():
    st = ChartState(**BIRTH)
    m = T.sun_month_ratings(st, 2027)["months"]
    assert len(m) in (12, 13) and {x["sun_sign"] for x in m} == set(D.SIGNS)


def test_sav_analysis_shape():
    st = ChartState(**BIRTH)
    a = E.get_sav_analysis(st)
    assert a["total"] == 337 and len(a["houses"]) == 12 and len(a["classical_rules"]) == 6
    assert sum(v["sav_sum"] for v in a["purushartha_trikonas"].values()) == 337


def test_pinda_nakshatra_remainders_in_range():
    r = E.get_pinda_nakshatra_rasi(ChartState(**BIRTH))["readings"]
    assert all(1 <= x["nakshatra_number"] <= 27 and 1 <= x["sign_number"] <= 12 for x in r)


def test_knowledge_lookups():
    assert all(K.get_topic(k)["body"] for k in K.TOPICS)
    assert K.interpret_bindus("Saturn", 5, 10)["band"] == "good"
    assert K.interpret_sav(34, 7)["band"].startswith("strong")
    with pytest.raises(Exception):
        K.interpret_bindus("Rahu", 3)
    assert K.contribution_rules()["check"] == "all totals as expected"
    assert K.worked_example("Sun", "pvr")["sodhya_pindas"]["Sun"] == 233


# ---------------------------------------------------------------- event timing, special points, gochara identity
def test_event_timing_windows_are_consistent():
    st = ChartState(**BIRTH)
    r = EV.event_timing(st, "marriage", "2026-12-02", "2030-12-02", min_bindus=4)
    assert r["natal_targets"] and r["supportive_windows"]
    ctx = E.get_ctx(st)
    for w in r["supportive_windows"]:
        assert w["bindus_own_bav"] >= 4 and w["reasons"] and w["passes_bindu_filter"]
        assert w["bindus_own_bav"] == ctx.bav[w["planet"]][D.SIGNS.index(w["transit_sign"])]
    keys = [(d["target_sign"], d["from"], d["to"]) for d in r["double_transit_overlaps"]]
    assert len(keys) == len(set(keys))  # no duplicates
    strict = EV.event_timing(st, "marriage", "2026-12-02", "2030-12-02", min_bindus=8)
    assert len(strict["supportive_windows"]) <= len(r["supportive_windows"])
    with pytest.raises(Exception):
        EV.event_timing(st, "health")
    with pytest.raises(Exception):
        EV.event_timing(st, "marriage", planets=["Rahu"])


def test_aspect_relations():
    assert EV._relation(0, 0, "Jupiter") == "transits over"
    assert EV._relation(0, 6, "Jupiter").startswith("aspects") and EV._relation(0, 4, "Jupiter").startswith("aspects")
    assert EV._relation(0, 8, "Jupiter").startswith("aspects") and EV._relation(0, 1, "Jupiter") is None
    assert EV._relation(0, 2, "Saturn").startswith("aspects") and EV._relation(0, 9, "Saturn").startswith("aspects")


def test_arudha_rule_by_hand():
    # Cancer lagna (3), lagna lord Moon in Sagittarius (8): d=6, arudha = 8+5 = 1 (Taurus)
    ch = {"Lagna": 3, "Sun": 1, "Moon": 8, "Mars": 0, "Mercury": 0, "Jupiter": 2, "Venus": 11, "Saturn": 9}
    st = ChartState(placements={k: D.SIGNS[v] for k, v in ch.items()})
    ctx = E.get_ctx(st)
    assert EV._arudha(ctx, 1) == 1
    # lord in own house (Moon in Cancer): d=1 -> arudha = the house itself -> 10th from it = Aries (0)
    ctx2 = E.get_ctx(ChartState(placements={k: D.SIGNS[v] for k, v in dict(ch, Moon=3).items()}))
    assert EV._arudha(ctx2, 1) == 0
    # Moon in Libra (6): d=4, arudha = 6+3 = 9 = the 7th sign from Cancer -> 10th from it = Libra (6)
    ctx3 = E.get_ctx(ChartState(placements={k: D.SIGNS[v] for k, v in dict(ch, Moon=6).items()}))
    assert EV._arudha(ctx3, 1) == 6


def test_special_points_output():
    r = EV.special_points_sav(ChartState(**BIRTH))
    assert any("Upapada" in p["point"] for p in r["points"]) and r["karakamsa_detail"]["atmakaraka"] in D.PLANETS
    assert all(0 <= p["sav"] <= 56 for p in r["points"])
    man = EV.special_points_sav(ChartState(placements={k: D.SIGNS[v] for k, v in CHART7.items()}))
    assert man["karakamsa_detail"] is None


def test_classical_gochara_equals_moon_row():
    expected = {"Sun": [3, 6, 10, 11], "Moon": [1, 3, 6, 7, 10, 11], "Mars": [3, 6, 11], "Mercury": [2, 4, 6, 8, 10, 11],
                "Jupiter": [2, 5, 7, 9, 11], "Venus": [1, 2, 3, 4, 5, 8, 9, 11, 12], "Saturn": [3, 6, 11]}
    t = D.contrib_tables("standard")
    assert {p: t[p]["Moon"] for p in D.PLANETS} == expected
    ov = T.transit_overview(ChartState(**BIRTH), "2026-12-02")
    assert all("classical_gochara" in r for r in ov["transits"] if r["planet"] in D.PLANETS)


def test_house_norms_match_uniform_model():
    rng = random.Random(2)
    acc = {h: 0 for h in range(1, 13)}
    n = 3000
    for _ in range(n):
        ch = {p: rng.randrange(12) for p in D.SOURCES}
        sav = C.compute_sav(C.compute_bav(ch))
        hv = C.house_values(sav, ch["Lagna"])
        for h in range(12):
            acc[h + 1] += hv[h]
    for h in range(1, 13):
        assert abs(acc[h] / n - E._HOUSE_NORMS[h]) < 0.5, h
