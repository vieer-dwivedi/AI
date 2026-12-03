"""Engine tests: manual-longitude charts (Rayudu's example), ephemeris charts, Lagna boundary search, comparisons."""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest

import nadi_chart as H
import nadi_core as C
import nadi_data as D
import nadi_engine as E

S = C.parse_sign


def lon(sign, deg):
    return S(sign) * 30 + C.parse_degrees(deg)


RAYUDU_STATE = H.BirthState(manual_longitudes={
    "Lagna": lon("Libra", "5:54"), "Venus": lon("Libra", "7:04"), "Rahu": lon("Libra", "27:16"), "Moon": lon("Capricorn", "20:09"),
    "Jupiter": lon("Aquarius", "2:07"), "Saturn": lon("Pisces", "23:51"), "Mercury": lon("Leo", "5:59"), "Mars": lon("Leo", "6:33"),
    "Sun": lon("Leo", "20:51")})
MUMBAI = H.BirthState(date="1990-05-17", time="10:30:00", latitude=19.076, longitude=72.8777, timezone="Asia/Kolkata")


def test_manual_chart_reproduces_rayudu_nadi_chart():
    res = E.nadiamsa_chart(RAYUDU_STATE, methods=["rayudu"], divisions=["equal"])
    sign_of = {b: r["d150_sign_by_method"]["equal"]["rayudu"] for b, r in res["bodies"].items()}
    assert sign_of == {"Lagna": "Pisces", "Sun": "Pisces", "Mars": "Pisces", "Moon": "Taurus", "Ketu": "Leo", "Venus": "Virgo", "Jupiter": "Scorpio",
                       "Mercury": "Sagittarius", "Saturn": "Sagittarius", "Rahu": "Aquarius"}
    ch = res["d150_sign_charts"]["rayudu"]["equal"]
    assert ch["lagna_sign"] == "Pisces" and ch["houses"][0]["house"] == 1 and ch["houses"][0]["sign"] == "Pisces"
    assert {"Sun", "Mars"} <= set(ch["houses"][0]["bodies"])
    # Rayudu's reading: Saturn and Mercury in the 10th (Sagittarius is 10th from Pisces)
    tenth = [h for h in ch["houses"] if h["house"] == 10][0]
    assert tenth["sign"] == "Sagittarius" and set(tenth["bodies"]) == {"Mercury", "Saturn"}
    assert res["meta"]["source"] == "manual"


def test_default_methods_and_all_methods():
    res = E.nadiamsa_chart(RAYUDU_STATE)
    assert list(res["d150_sign_charts"]) == C.DEFAULT_METHODS
    res = E.nadiamsa_chart(RAYUDU_STATE, methods=["all"], include_sign_charts=False)
    assert set(res["bodies"]["Sun"]["d150_sign_by_method"]["equal"]) == set(C.METHOD_ORDER)
    with pytest.raises(C.NadiError):
        E.nadiamsa_chart(RAYUDU_STATE, methods=["bogus"])
    with pytest.raises(C.NadiError):
        E.nadiamsa_chart(RAYUDU_STATE, divisions=["bogus"])


def test_row_contents_for_a_point():
    r = E.nadiamsa_of_longitude(sign="Scorpio", degrees="25:44", methods=["rayudu"], divisions=["unequal"])
    assert r["nadiamsa_chandra_kala_non_uniform"]["nadi_name"] == "Mala"
    assert r["d60_shashtiamsa"]["part_in_sign"] == 52 and r["d60_shashtiamsa"]["nadiamsas_in_this_d60_part"]["of"] >= 1
    assert r["ardha_nadiamsa_d300"]["ruler"] in D.NINE_GRAHAS
    r2 = E.nadiamsa_of_longitude(longitude=7 * 30 + 25.7333333)
    assert r2["rasi"] == "Scorpio" and "nadiamsa_uniform_12min" in r2 and "nadiamsa_chandra_kala_non_uniform" in r2
    for bad in ({}, {"sign": "Aries"}, {"sign": "Aries", "degrees": 31}):
        with pytest.raises(C.NadiError):
            E.nadiamsa_of_longitude(**bad)


def test_d60_chart_structure():
    res = E.d60_nadiamsa_chart(RAYUDU_STATE)
    rows = {r["body"]: r for r in res["bodies"]}
    assert set(rows) == set(D.BODIES)
    sun = rows["Sun"]  # Leo 20°51': part 42 (odd sign -> name #42)
    assert sun["d60"]["part"] == 42 and sun["d60"]["name"] == D.D60[41][0]
    assert sun["d60_sign_equals_d150_self_sign"] in (True, False)
    assert sun["nadis_sharing_this_d60_part"]["this_one_is_number"] in range(1, 8)
    assert rows["Moon"]["d60"]["sign"] == D.SIGNS[(S("Capricorn") + 40) % 12]  # Capricorn 20°09' -> part 41


def test_ardha_chart():
    res = E.ardha_nadiamsa(RAYUDU_STATE)
    assert "rayudu" not in res["d300_sign_by_method"]
    assert all(r["ruler"] in D.NINE_GRAHAS for r in res["bodies"])
    assert E.ardha_nadiamsa(RAYUDU_STATE, fixed_reading="reverse_from_ketu")["fixed_sign_reading"] == "reverse_from_ketu"


def test_compare_traditions_point_and_chart():
    p = E.compare_traditions(sign="Taurus", degrees="15:23:45")
    eq = p["points"]["Point"]["equal"]
    assert set(eq["sign_by_method"]) == set(C.METHOD_ORDER)
    assert sum(len(v) for v in eq["agreement_groups"].values()) == len(C.METHOD_ORDER)
    c = E.compare_traditions(state=RAYUDU_STATE)
    assert set(c["points"]) == set(D.BODIES)
    with pytest.raises(C.NadiError):
        E.compare_traditions()


def test_tables_and_find():
    t = E.nadi_table_report("Taurus", "unequal")
    assert len(t["rows"]) == 150 and t["rows"][0]["nadi_number"] == 150 and t["rows"][-1]["nadi_number"] == 1
    f = E.find_nadi_report("Gemini", number=1, division="equal")
    assert f["matches"][0]["from_deg"] == 15.0 and f["matches"][0]["absolute_from"] == 75.0
    al = E.d60_alignment_report()
    assert al["total_nadiamsas"] == 150 and sum(al["parts_by_nadi_count"].values()) == 60
    assert E.d60_alignment_report(False)["parts"] is None
    assert E.traditions_report()["all_methods"] == C.METHOD_ORDER


# ---------------------------------------------------------------- ephemeris
def test_ephemeris_sun_at_j2000():
    st = H.BirthState(date="2000-01-01", time="12:00", latitude=0.0, longitude=0.0, utc_offset=0)
    ch = H.build_chart(st)
    assert 256.45 < ch.lon["Sun"] < 256.58  # Lahiri sidereal
    assert abs((ch.lon["Ketu"] - ch.lon["Rahu"]) % 360 - 180) < 1e-9
    assert 23.8 < ch.ayanamsa_value < 23.9


def test_timezone_and_offset_agree():
    a = H.build_chart(MUMBAI)
    b = H.build_chart(H.BirthState(date="1990-05-17", time="10:30", latitude=19.076, longitude=72.8777, utc_offset=5.5))
    assert abs(a.lon["Moon"] - b.lon["Moon"]) < 1e-9 and a.utc.startswith("1990-05-17 05:00:00")


@pytest.mark.parametrize("ay", list(D.AYANAMSAS))
@pytest.mark.parametrize("nt", ["mean", "true"])
def test_all_ayanamsas_and_nodes_build(ay, nt):
    st = H.BirthState(date="1990-05-17", time="10:30", latitude=19.076, longitude=72.8777, timezone="Asia/Kolkata", ayanamsa=ay, node_type=nt)
    ch = H.build_chart(st)
    assert set(ch.lon) == set(D.BODIES) and all(0 <= v < 360 for v in ch.lon.values())


def test_invalid_states():
    for kw in ({"date": "1990-02-30"}, {"time": "25:00"}, {"timezone": "Mars/Base"}):
        base = dict(date="1990-05-17", time="10:30", latitude=19.0, longitude=72.0, timezone="Asia/Kolkata")
        base.update(kw)
        with pytest.raises(H.ChartError):
            H.build_chart(H.BirthState(**base))
    with pytest.raises(Exception):
        H.BirthState(date="1990-05-17", time="10:30", latitude=99, longitude=0, utc_offset=0)
    with pytest.raises(Exception):
        H.BirthState(date="1990-05-17", time="10:30", latitude=1, longitude=0)
    with pytest.raises(Exception):
        H.BirthState(ayanamsa="nope", date="1990-05-17", time="10:30", latitude=1, longitude=0, utc_offset=0)
    with pytest.raises(Exception):
        H.BirthState(manual_longitudes={"Sun": 1})


def test_house_cusps():
    for system in D.HOUSE_SYSTEMS:
        c = H.house_cusps(MUMBAI, system)
        assert len(c) == 12 and all(0 <= x < 360 for x in c)
    lag = H.build_chart(MUMBAI).lon["Lagna"]
    assert abs(H.house_cusps(MUMBAI, "equal")[0] - lag) < 1e-6 and abs(H.house_cusps(MUMBAI, "placidus")[0] - lag) < 1e-6
    ws = H.house_cusps(MUMBAI, "whole_sign")
    assert all(abs(x % 30) < 1e-6 for x in ws)
    res = E.house_cusp_nadis(MUMBAI, "sripati")
    assert len(res["houses"]) == 12 and "nadi_equal" in res["houses"][0] and "nadi_unequal" in res["houses"][0]
    with pytest.raises(H.ChartError):
        H.house_cusps(RAYUDU_STATE)
    with pytest.raises(H.ChartError):
        H.house_cusps(MUMBAI, "nope")


# ---------------------------------------------------------------- Lagna boundary search, verified independently of the search code
def _asc_at(state, seconds):
    from datetime import timedelta
    swe = H._swe()
    utc = H.to_utc(state) + timedelta(seconds=seconds)
    with H._LOCK:
        H._set_mode(state)
        jd = swe.julday(utc.year, utc.month, utc.day, utc.hour + utc.minute / 60 + utc.second / 3600 + utc.microsecond / 3.6e9)
        return swe.houses_ex(jd, state.latitude, state.longitude, b"W", swe.FLG_SIDEREAL)[1][0] % 360


@pytest.mark.parametrize("time", ["10:30:00", "03:17:41", "22:05:12"])
def test_lagna_boundaries_are_real_boundaries(time):
    st = H.BirthState(date="1990-05-17", time=time, latitude=19.076, longitude=72.8777, timezone="Asia/Kolkata")
    res = E.birth_time_sensitivity(st, 900)["lagna_stability"]
    base_lon = _asc_at(st, 0)
    keyf = {"nadi_uniform": lambda l: (int(l // 30), C.equal_index(C.split_longitude(l)[1])),
            "nadi_chandra_kala": lambda l: (int(l // 30), C.unequal_index(C.split_longitude(l)[1])),
            "d60_part": lambda l: (int(l // 30), C.d60_part(C.split_longitude(l)[1])),
            "ardha_nadi_d300": lambda l: (int(l // 30), C.ardha_index(C.split_longitude(l)[1]))}
    for name, f in keyf.items():
        after, before = res[name]["part_ends_seconds_after_birth"], res[name]["part_began_seconds_before_birth"]
        assert after is not None and before is not None and after > 0 and before > 0
        assert f(_asc_at(st, after - 0.05)) == f(base_lon) != f(_asc_at(st, after + 0.05))
        assert f(_asc_at(st, -before + 0.05)) == f(base_lon) != f(_asc_at(st, -before - 0.05))
    # nesting: finer divisions change no later than coarser ones
    assert res["ardha_nadi_d300"]["part_ends_seconds_after_birth"] <= res["nadi_uniform"]["part_ends_seconds_after_birth"] + 1e-6
    assert res["nadi_chandra_kala"]["part_ends_seconds_after_birth"] <= res["d60_part"]["part_ends_seconds_after_birth"] + 1e-6
    assert res["nadi_uniform"]["part_ends_seconds_after_birth"] < 400  # a 12' arc passes in minutes at most at this latitude


def test_sensitivity_window_limit_and_others():
    r = E.birth_time_sensitivity(MUMBAI, 5)
    assert r["lagna_stability"]["rasi_sign"]["part_ends_seconds_after_birth"] is None
    assert r["other_bodies_uniform_nadi"]["Saturn"]["uniform_nadi_ends_hours_after"] > 0
    with pytest.raises(H.ChartError):
        E.birth_time_sensitivity(RAYUDU_STATE)
    with pytest.raises(H.ChartError):
        E.birth_time_sensitivity(MUMBAI, 0)


def test_compare_births_twins():
    twin = H.BirthState(date="1990-05-17", time="10:30:40", latitude=19.076, longitude=72.8777, timezone="Asia/Kolkata")
    res = E.compare_births(MUMBAI, twin)
    rows = {r["body"]: r for r in res["bodies"]}
    assert rows["Lagna"]["same_nadi_uniform"] is False  # 40 s apart: the Lagna has moved on
    assert rows["Saturn"]["same_nadi_chandra_kala"] is True and rows["Saturn"]["same_rasi"] is True
    assert "Lagna" in res["bodies_in_different_nadiamsa"]
    same = E.compare_births(MUMBAI, MUMBAI)
    assert same["bodies_in_different_nadiamsa"] == [] and all(r["separation_arcsec"] == 0 for r in same["bodies"])


def test_chart_with_ephemeris_is_self_consistent():
    res = E.nadiamsa_chart(MUMBAI, methods=["rayudu", "odd_even"])
    lag = res["bodies"]["Lagna"]
    assert lag["rasi"] == "Cancer" and 94.1 < lag["longitude"] < 94.2
    assert lag["nadiamsa_uniform_12min"]["nadi_number"] == C.equal_index(lag["degree_in_sign"])  # Cancer is movable
    assert res["meta"]["utc"].startswith("1990-05-17 05:00:00") and "warning" in res["meta"]


# ---------------------------------------------------------------- rectification slots
@pytest.mark.parametrize("division", ["unequal", "equal"])
def test_rectification_slots_tile_the_window_and_are_real(division):
    st = H.BirthState(date="1990-05-17", time="10:30:15", latitude=19.076, longitude=72.8777, timezone="Asia/Kolkata")
    res = E.rectification_slots(st, 3, 4, division)
    sl = res["slots"]
    assert sl[0]["from_seconds_vs_recorded"] == -180 and sl[-1]["to_seconds_vs_recorded"] == 240
    for a, b in zip(sl, sl[1:]):
        assert a["to_seconds_vs_recorded"] == b["from_seconds_vs_recorded"]
    assert sum(1 for x in sl if x["contains_recorded_time"]) == 1
    assert res["slot_count"] == len(sl) and abs(sum(x["duration_seconds"] for x in sl) - 420) < 0.01
    classify = (C.unequal_index if division == "unequal" else C.equal_index)
    for x in sl[:-1]:  # interior boundaries: the part differs either side, and equals the slot's own nadi just inside
        t = x["to_seconds_vs_recorded"]
        a, b = _asc_at(st, t - 0.05), _asc_at(st, t + 0.05)
        assert (int(a // 30), classify(a % 30)) != (int(b // 30), classify(b % 30))
    for x in sl:
        mid = _asc_at(st, (x["from_seconds_vs_recorded"] + x["to_seconds_vs_recorded"]) / 2)
        loc = C.locate(int(mid // 30), mid % 30, division)
        assert loc["nadi_number"] == x["nadi_number"]
    assert sl[0]["from_local"].startswith("1990-05-17 10:27:15") and sl[-1]["to_local"].startswith("1990-05-17 10:34:15")


def test_rectification_slot_errors():
    with pytest.raises(H.ChartError):
        E.rectification_slots(RAYUDU_STATE)
    with pytest.raises(H.ChartError):
        E.rectification_slots(MUMBAI, 100, 100)
    with pytest.raises(C.NadiError):
        E.rectification_slots(MUMBAI, 1, 1, "bogus")


def test_daylight_saving_warnings():
    gap = H.BirthState(date="2024-03-10", time="02:30:00", latitude=40.7, longitude=-74.0, timezone="America/New_York")
    ov = H.BirthState(date="2024-11-03", time="01:30:00", latitude=40.7, longitude=-74.0, timezone="America/New_York")
    ok = H.BirthState(date="2024-06-10", time="02:30:00", latitude=40.7, longitude=-74.0, timezone="America/New_York")
    assert any("does not exist" in n for n in E.nadiamsa_chart(gap)["meta"]["notes"])
    assert any("occurs twice" in n for n in E.nadiamsa_chart(ov)["meta"]["notes"])
    assert E.nadiamsa_chart(ok)["meta"]["notes"] == [] and E.nadiamsa_chart(MUMBAI)["meta"]["notes"] == []


# ---------------------------------------------------------------- sunrise, special lagnas, karakas, D60 traditions
@pytest.mark.parametrize("time", ["10:30:15", "03:00:00", "18:45:00", "23:59:59"])
def test_sunrise_governs_the_birth(time):
    st = H.BirthState(date="1990-05-17", time=time, latitude=19.076, longitude=72.8777, timezone="Asia/Kolkata")
    r = H.sunrise_before_birth(st)
    assert 0 <= r["elapsed_minutes"] < 24 * 60 + 5
    local = r["sunrise_utc"].hour * 60 + r["sunrise_utc"].minute + 330
    assert 6 * 60 <= local % 1440 <= 6 * 60 + 8      # Mumbai, mid-May: about 06:03
    modes = [H.sunrise_before_birth(st, m)["jd_ut"] for m in ("upper_limb", "disc_center", "geometric_center")]
    assert modes[0] < modes[1] < modes[2]


def test_sunrise_uses_previous_day_before_dawn():
    pre = H.sunrise_before_birth(H.BirthState(date="1990-05-17", time="03:00", latitude=19.076, longitude=72.8777, timezone="Asia/Kolkata"))
    day = H.sunrise_before_birth(H.BirthState(date="1990-05-17", time="10:30", latitude=19.076, longitude=72.8777, timezone="Asia/Kolkata"))
    assert pre["sunrise_utc"].day == 16 and day["sunrise_utc"].day == 17 and pre["elapsed_minutes"] > 1200


def test_sunrise_errors():
    with pytest.raises(H.ChartError):
        H.sunrise_before_birth(RAYUDU_STATE)
    with pytest.raises(H.ChartError):
        H.sunrise_before_birth(MUMBAI, "bogus")
    with pytest.raises(H.ChartError):
        H.sunrise_before_birth(H.BirthState(date="2024-06-21", time="12:00", latitude=78.2, longitude=15.6, utc_offset=2))


def test_special_lagna_nadiamsa_report():
    res = E.special_lagna_nadiamsa(MUMBAI)
    rows = {r["lagna"]: r for r in res["lagnas"]}
    assert set(rows) == {"Bhava Lagna", "Hora Lagna", "Ghati Lagna", "Chandra Lagna"}
    moon = H.build_chart(MUMBAI).lon["Moon"]
    assert abs(rows["Chandra Lagna"]["longitude"] - moon) < 1e-5
    sun, el = H.sunrise_before_birth(MUMBAI)["sun_longitude"], res["elapsed_since_sunrise_minutes"]
    for name, rate in (("Bhava Lagna", 0.25), ("Hora Lagna", 0.5), ("Ghati Lagna", 1.25)):
        assert abs(((rows[name]["longitude"] - sun - el * rate + 180) % 360) - 180) < 1e-3
    assert abs(res["elapsed_ghatis"] * 24 - el) < 0.01
    for r in rows.values():
        assert 1 <= r["nadiamsa_chandra_kala"]["nadi_number"] <= 150 and set(r["d150_sign_by_method"]) == set(C.DEFAULT_METHODS)
    with pytest.raises(H.ChartError):
        E.special_lagna_nadiamsa(RAYUDU_STATE)


def test_karaka_nadiamsa_report():
    res = E.karaka_nadiamsa(RAYUDU_STATE, 7)
    gr = [k["graha"] for k in res["karakas"]]
    assert gr[0] == "Saturn" and res["karakas"][0]["karaka"] == "Atmakaraka" and len(gr) == 7   # Saturn 23 deg 51' is highest
    assert all(k["d60"]["name"] for k in res["karakas"]) and "Rahu" in [k["graha"] for k in E.karaka_nadiamsa(RAYUDU_STATE, 8)["karakas"]]
    with pytest.raises(C.NadiError):
        E.karaka_nadiamsa(RAYUDU_STATE, 5)


def test_d60_traditions_report():
    res = E.d60_traditions(RAYUDU_STATE)
    rows = {r["body"]: r for r in res["bodies"]}
    assert set(rows) == set(D.BODIES) and set(res["variants"]) == set(C.D60_VARIANT_ORDER)
    sun = rows["Sun"]  # Leo (odd) 20 deg 51': parashara and even_reversed agree
    assert sun["variants"]["parashara"]["d60_sign"] == sun["variants"]["even_reversed"]["d60_sign"]
    moon = rows["Moon"]  # Capricorn (even): they differ except by coincidence of parity
    assert moon["variants"]["parashara"]["d60_sign"] == D.SIGNS[(S("Capricorn") + 40) % 12]
    assert moon["variants"]["even_reversed"]["d60_sign"] == D.SIGNS[(S("Capricorn") + moon["deity_number"] - 1) % 12]
    assert sum(len(v) for v in moon["agreement_groups"].values()) == 3


def test_lagna_lookup_key_and_new_method_in_chart():
    res = E.nadiamsa_chart(MUMBAI, methods=["self_even_reversed"])
    k = res["bodies"]["Lagna"]["deva_keralam_lookup_key"]
    assert k["ascendant_sign"] == "Cancer" and k["ascendant_class"] == "Movable" and k["bhaga"] in ("Purva", "Uttara")
    assert "deva_keralam_lookup_key" not in res["bodies"]["Sun"]
    assert "self_even_reversed" in C.METHODS and E.traditions_report()["d60_variants"]
