"""Engine tests: tables, dignity logic, Vimshopaka, Saptavargaja, ephemeris reference values."""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest

import varga_core as C
import varga_engine as E
import varga_tables as T
from chart import ChartState, ChartError, build_chart


# ---------- table integrity -----------------------------------------------------------------------------------------
def test_vimshopaka_weights_sum_to_20():
    for name, w in T.VIMSHOPAKA_SCHEMES.items():
        assert sum(w.values()) == pytest.approx(20.0), name


def test_vimshopaka_scheme_membership():
    assert set(T.VIMSHOPAKA_SCHEMES["shadvarga"]) == {1, 2, 3, 9, 12, 30}
    assert set(T.VIMSHOPAKA_SCHEMES["saptavarga"]) == {1, 2, 3, 7, 9, 12, 30}
    assert set(T.VIMSHOPAKA_SCHEMES["dashavarga"]) == {1, 2, 3, 7, 9, 10, 12, 16, 30, 60}
    assert set(T.VIMSHOPAKA_SCHEMES["shodashavarga"]) == set(T.CORE_VARGAS)
    assert T.VIMSHOPAKA_SCHEMES["shodashavarga"][60] == 4 and T.VIMSHOPAKA_SCHEMES["dashavarga"][60] == 5
    # Saptavarga: Rasi 5, Hora 2, Drekkana 3, Saptamsa 1, Navamsa 2.5, Dwadasamsa 4.5, Trimsamsa 2 (cross-checked with 3 independent sources)
    assert T.VIMSHOPAKA_SCHEMES["saptavarga"] == {1: 5, 2: 2, 3: 3, 7: 1, 9: 2.5, 12: 4.5, 30: 2}


def test_core_vargas():
    assert T.CORE_VARGAS == [1, 2, 3, 4, 7, 9, 10, 12, 16, 20, 24, 27, 30, 40, 45, 60]
    assert T.EXTRA_VARGAS == [5, 6, 8, 11]
    assert T.EXTENDED_VARGAS == [81, 108, 144, 150]


def test_named_states_cover_counts():
    assert T.VARGA_VISESHA["shodashavarga"][16] == "Sri Vallabha" and T.VARGA_VISESHA["dashavarga"][10] == "Sridhama"
    assert T.VARGA_VISESHA["saptavarga"][7] == "Mukuta" and 7 not in T.VARGA_VISESHA["shadvarga"]


def test_dignity_tables_consistent():
    for p in T.SEVEN:
        assert T.DEBIL_SIGN[p] == (T.EXALT_SIGN[p] + 6) % 12
        for s in T.OWN_SIGNS[p]:
            assert T.SIGN_LORDS[s] == p
    # symmetry of friendship is NOT required classically, but a planet is never its own friend/enemy
    for p in T.SEVEN:
        assert p not in T.NAT_FRIENDS[p] and p not in T.NAT_ENEMIES[p]
        assert not set(T.NAT_FRIENDS[p]) & set(T.NAT_ENEMIES[p])


def test_basic_dignity():
    assert E.basic_dignity("Sun", 0) == "exalted" and E.basic_dignity("Sun", 6) == "debilitated"
    assert E.basic_dignity("Sun", 4, 10.0) == "moolatrikona" and E.basic_dignity("Sun", 4, 25.0) == "own"
    assert E.basic_dignity("Moon", 1, 2.0) == "exalted"
    assert E.basic_dignity("Mercury", 5, 10.0) == "exalted" and E.basic_dignity("Mercury", 5, 17.0) == "exalted"  # whole sign exalted
    assert E.basic_dignity("Rahu", 0) is None


def test_compound_relations():
    signs = {p: 0 for p in T.PLANETS}
    signs["Moon"] = 1   # Moon 2nd from Sun -> temporary friend
    assert E.temporal_relation("Sun", "Moon", signs) == "friend"
    assert E.compound_relation("Sun", "Moon", signs) == "adhimitra"      # natural friend + temporary friend
    signs["Moon"] = 0   # same sign -> temporary enemy
    assert E.compound_relation("Sun", "Moon", signs) == "sama"           # friend + enemy -> neutral
    assert E.compound_relation("Sun", "Saturn", {**signs, "Saturn": 0}) == "adhishatru"   # enemy + enemy
    assert E.compound_relation("Moon", "Mars", {**signs, "Mars": 0}) == "shatru"          # neutral + enemy
    assert E.compound_relation("Moon", "Mars", {**signs, "Mars": 2}) == "mitra"           # neutral + friend


# ---------- ephemeris reference values ---------------------------------------------------------------------------
def test_ephemeris_j2000_lahiri():
    ch = build_chart(ChartState(date="2000-01-01", time="12:00", latitude=51.4769, longitude=0.0, utc_offset=0))
    assert ch.ayanamsa_value == pytest.approx(23.857, abs=0.01)
    assert ch.lon["Sun"] == pytest.approx(256.5157, abs=0.01)           # tropical 280.372 - 23.857
    assert C.sign_of(ch.lon["Sun"]) == 8                                  # Sagittarius
    assert (ch.lon["Ketu"] - ch.lon["Rahu"]) % 360 == pytest.approx(180.0)


def test_timezone_conversion():
    a = build_chart(ChartState(date="1990-05-15", time="10:30", latitude=19.076, longitude=72.8777, timezone="Asia/Kolkata"))
    b = build_chart(ChartState(date="1990-05-15", time="10:30", latitude=19.076, longitude=72.8777, utc_offset=5.5))
    assert a.utc == b.utc == "1990-05-15 05:00:00 UTC"
    assert a.lon["Moon"] == pytest.approx(b.lon["Moon"])


def test_ayanamsa_options_differ_and_validate():
    base = dict(date="1990-05-15", time="10:30", latitude=19.076, longitude=72.8777, timezone="Asia/Kolkata")
    la = build_chart(ChartState(**base, ayanamsa="lahiri"))
    ra = build_chart(ChartState(**base, ayanamsa="raman"))
    assert la.lon["Sun"] != ra.lon["Sun"] and 0.5 < abs(la.ayanamsa_value - ra.ayanamsa_value) < 2.0
    with pytest.raises(ValueError):
        ChartState(**base, ayanamsa="nonsense")
    with pytest.raises(ValueError):
        ChartState(date="1990-05-15")
    with pytest.raises(ChartError):
        build_chart(ChartState(**base | {"timezone": "Mars/Phobos"}))


def test_true_node_vs_mean_node():
    base = dict(date="1990-05-15", time="10:30", latitude=19.076, longitude=72.8777, timezone="Asia/Kolkata")
    m = build_chart(ChartState(**base, node_type="mean"))
    t = build_chart(ChartState(**base, node_type="true"))
    assert abs(m.lon["Rahu"] - t.lon["Rahu"]) < 3.0 and m.lon["Rahu"] != t.lon["Rahu"]


def test_manual_longitudes():
    st = ChartState(manual_longitudes=dict(Lagna=10, Sun=20, Moon=100, Mars=200, Mercury=30, Jupiter=250, Venus=300, Saturn=350, Rahu=45))
    ch = build_chart(st)
    assert ch.lon["Ketu"] == pytest.approx(225.0) and ch.source == "manual" and ch.has_lagna
    with pytest.raises(ValueError):
        ChartState(manual_longitudes=dict(Sun=1))
    nolagna = build_chart(ChartState(manual_longitudes=dict(Sun=20, Moon=100, Mars=200, Mercury=30, Jupiter=250, Venus=300, Saturn=350, Rahu=45)))
    assert not nolagna.has_lagna and "Lagna" not in E.bodies(nolagna)
    with pytest.raises(C.VargaError):
        E.varga_houses(nolagna, 9)


# ---------- Vimshopaka / Saptavargaja on a constructed chart ---------------------------------------------------------
def all_own_chart():
    """Every planet at 15° of its own sign in D1: all-Rasi own sign. Used for score bounds."""
    return build_chart(ChartState(manual_longitudes=dict(
        Lagna=0, Sun=4 * 30 + 15, Moon=3 * 30 + 15, Mars=0 * 30 + 15, Mercury=2 * 30 + 15, Jupiter=8 * 30 + 15, Venus=1 * 30 + 15, Saturn=9 * 30 + 15,
        Rahu=100)))


def test_vimshopaka_bounds_and_structure():
    ch = all_own_chart()
    for scheme in T.VIMSHOPAKA_SCHEMES:
        v = E.vimshopaka(ch, scheme)
        for p, x in v["planets"].items():
            assert 5.0 - 1e-9 <= x["score"] <= 20.0 + 1e-9
            pts = sum(r["points"] for r in x["vargas"])
            assert pts == pytest.approx(x["score"], abs=0.01)
    # D1 own sign contributes full weight
    v = E.vimshopaka(ch, "shadvarga")
    sun_d1 = next(r for r in v["planets"]["Sun"]["vargas"] if r["varga"] == "D1")
    assert sun_d1["points"] == pytest.approx(6.0) and sun_d1["state"].startswith("Swavarga")


def test_vimshopaka_exact_hand_case():
    """Sun at 15° Leo (own, MT zone) -> D1 20/20. D9: Leo fixed -> start Aries, 15° = part 4 (index 4) -> Aries+4 = Leo (own). Check weight math."""
    ch = all_own_chart()
    d = C.divide(4 * 30 + 15, 9)
    assert d.sign == 4
    v = E.vimshopaka(ch, "shadvarga")
    row = next(r for r in v["planets"]["Sun"]["vargas"] if r["varga"] == "D9")
    assert row["points"] == pytest.approx(5.0)


def test_good_varga_names():
    ch = all_own_chart()
    v = E.vimshopaka(ch, "shodashavarga")
    for p, x in v["planets"].items():
        n = x["good_vargas"]
        assert x["good_varga_name"] == T.VARGA_VISESHA["shodashavarga"].get(n)


def test_debilitation_flag():
    ch = build_chart(ChartState(manual_longitudes=dict(Lagna=0, Sun=190, Moon=100, Mars=200, Mercury=30, Jupiter=250, Venus=300, Saturn=350, Rahu=45)))
    a = E.vimshopaka(ch, "shadvarga", debilitation_lowest=True)["planets"]["Sun"]["score"]
    b = E.vimshopaka(ch, "shadvarga", debilitation_lowest=False)["planets"]["Sun"]["score"]
    assert a <= b


def test_combustion():
    ch = build_chart(ChartState(manual_longitudes=dict(Lagna=0, Sun=100, Moon=100, Mars=200, Mercury=105, Jupiter=250, Venus=300, Saturn=350, Rahu=45)))
    assert E.is_combust(ch, "Mercury") and E.is_combust(ch, "Moon")
    assert not E.is_combust(ch, "Mars") and not E.is_combust(ch, "Sun")
    v = E.vimshopaka(ch, "shadvarga")
    assert v["planets"]["Mercury"]["combust"] and v["planets"]["Mercury"]["classical_good_vargas"] == 0


def test_saptavargaja_bounds():
    ch = all_own_chart()
    s = E.saptavargaja(ch)
    for p, x in s["planets"].items():
        assert 7 * 1.875 - 1e-6 <= x["virupas"] <= 45 + 6 * 30 + 1e-6
        assert len(x["vargas"]) == 7
    # Sun 15° Leo: D1 moolatrikona 45
    assert s["planets"]["Sun"]["vargas"][0]["virupas"] == 45.0


def test_vargottama_navamsa_known_cases():
    # 29°50' Sagittarius: last navamsa of dual sign -> Sagittarius (vargottama); 0°10' Aries -> Aries; 15° Taurus -> Taurus? (Taurus starts Capricorn)
    # Classical vargottama zones: Aries 0-3°20', Taurus 13°20'-16°40', Gemini 6°40'-10°, Cancer 20-23°20', Leo 0-3°20', Virgo 13°20'-16°40'...
    ch = build_chart(ChartState(manual_longitudes=dict(Lagna=0.1, Sun=8 * 30 + 29.83, Moon=30 + 15, Mars=200, Mercury=30 + 20, Jupiter=250, Venus=300, Saturn=350, Rahu=45)))
    v = E.vargottama(ch)
    assert v["bodies"]["Sun"]["vargottama_navamsa"] and v["bodies"]["Lagna"]["vargottama_navamsa"]
    assert v["bodies"]["Moon"]["vargottama_navamsa"]          # 15° Taurus = 5th navamsa = Taurus
    assert not v["bodies"]["Mercury"]["vargottama_navamsa"]   # 20° Taurus = 7th navamsa
    # exhaustive: vargottama zones per sign start where (start + part) % 12 == sign
    zones = {s: [p for p in range(9) if C.divide(s * 30 + p * 3.3333333 + 0.01, 9).sign == s] for s in range(12)}
    assert zones[0] == [0] and zones[1] == [4] and zones[2] == [8] and zones[3] == [0] and zones[4] == [4] and zones[8] == [8]


def test_varga_houses_and_chart_shapes():
    ch = all_own_chart()
    h = E.varga_houses(ch, 9)
    assert len(h["houses"]) == 12 and h["houses"][0]["house"] == 1
    assert sum(len(x["occupants"]) for x in h["houses"]) == 9
    assert all(1 <= v <= 12 for v in h["planet_houses"].values())
    t = E.shodashavarga_table(ch)
    assert set(t["table"]) == set(T.BODIES) and len(t["vargas"]) == 16


def test_hora_and_trimsamsa_and_d60():
    ch = all_own_chart()
    hr = E.hora_analysis(ch)
    assert {r["planet"] for r in hr["planets"]} == set(T.SEVEN)
    tr = E.trimsamsa_analysis(ch)
    assert all(r["trimsamsa_lord"] in ("Mars", "Saturn", "Jupiter", "Mercury", "Venus") for r in tr["bodies"])
    d60 = E.shashtiamsa_analysis(ch)
    assert set(d60["benefic"]) | set(d60["malefic"]) == set(T.BODIES)


def test_bhava_lord_check_and_topics():
    ch = all_own_chart()
    b = E.bhava_lord_check(ch)
    assert len(b["houses"]) == 12
    assert E.topic_vargas("marriage")["matches"][0]["vargas"][0]["varga"] == "D9"
    assert any(m["topic"] == "career" for m in E.topic_vargas("my career prospects")["matches"])


def test_compare_methods_and_errors():
    ch = all_own_chart()
    cm = E.compare_methods(ch, 3)
    assert set(cm["methods"]) == {"parashara", "cyclic", "even_reversed", "somanatha", "jagannatha"}
    assert "jagannatha" in cm["method_notes"]
    assert set(E.compare_methods(ch, 30)["methods"]) == {"parashara", "cyclic", "even_reversed", "somanatha", "from_sign"}
    assert "krishna_mishra" in E.compare_methods(ch, 9)["methods"]
    with pytest.raises(C.VargaError):
        E.basis_signs(ch, "bogus", 9, "parashara")
    with pytest.raises(C.VargaError):
        E.vimshopaka(ch, "bogus")
    with pytest.raises(C.VargaError):
        E.planet_report(ch, "Pluto")


def test_friendship_basis_changes_scores_on_a_real_chart():
    ch = build_chart(ChartState(date="1990-05-15", time="10:30", latitude=19.076, longitude=72.8777, timezone="Asia/Kolkata"))
    a = E.vimshopaka(ch, "shodashavarga", "rasi", detail=False)["planets"]
    b = E.vimshopaka(ch, "shodashavarga", "varga", detail=False)["planets"]
    assert set(a) == set(b)
    assert any(a[p]["score"] != b[p]["score"] for p in T.SEVEN)                      # temporal friendship from each varga differs from D1
    assert all(a[p]["good_vargas"] == b[p]["good_vargas"] for p in T.SEVEN)         # own/exalted counts do not depend on friendship


def test_planet_report():
    ch = all_own_chart()
    rep = E.planet_report(ch, "sun")
    assert len(rep["vargas"]) == 16 and set(rep["vimshopaka"]) == set(T.VIMSHOPAKA_SCHEMES)
    rep = E.planet_report(ch, "Rahu", [9, 60])
    assert len(rep["vargas"]) == 2 and "vimshopaka" not in rep


def test_d60_part_vs_list_position():
    odd = E.body_row(build_chart(ChartState(manual_longitudes=dict(Lagna=5.1, Sun=1, Moon=2, Mars=3, Mercury=4, Jupiter=5, Venus=6, Saturn=7, Rahu=8))), "Lagna", 60)
    assert odd["shashtiamsa"]["part_number"] == 11 and odd["shashtiamsa"]["bphs_list_position"] == 11 and odd["shashtiamsa"]["name"] == "Maya"
    even = E.body_row(build_chart(ChartState(manual_longitudes=dict(Lagna=35.1, Sun=1, Moon=2, Mars=3, Mercury=4, Jupiter=5, Venus=6, Saturn=7, Rahu=8))), "Lagna", 60)
    assert even["shashtiamsa"]["part_number"] == 11 and even["shashtiamsa"]["bphs_list_position"] == 50 and even["shashtiamsa"]["name"] == "Praveena"


def test_saptavargaja_moolatrikona_switch():
    # Sun at 25° Leo: in Leo but outside its moolatrikona range (0-20°) -> own (30) by degree, 45 by sign-only convention
    ch = build_chart(ChartState(manual_longitudes=dict(Lagna=0, Sun=4 * 30 + 25, Moon=100, Mars=200, Mercury=30, Jupiter=250, Venus=300, Saturn=350, Rahu=45)))
    assert E.saptavargaja(ch)["planets"]["Sun"]["vargas"][0]["virupas"] == 30.0
    assert E.saptavargaja(ch, moolatrikona_by_degree=False)["planets"]["Sun"]["vargas"][0]["virupas"] == 45.0


def test_exalted_as_own_switch():
    ch = build_chart(ChartState(manual_longitudes=dict(Lagna=0, Sun=10, Moon=100, Mars=200, Mercury=30, Jupiter=250, Venus=300, Saturn=350, Rahu=45)))  # Sun exalted in Aries
    a = E.vimshopaka(ch, "shadvarga", exalted_as_own=True)["planets"]["Sun"]["vargas"][0]
    b = E.vimshopaka(ch, "shadvarga", exalted_as_own=False)["planets"]["Sun"]["vargas"][0]
    assert a["vishwa"] == 20.0 and a["dignity"] == "exalted" and b["dignity"] == "exalted" and b["vishwa"] in (18.0, 15.0, 10.0, 7.0, 5.0)


def test_true_positions_option():
    base = dict(date="1984-03-21", time="04:05", latitude=13.0827, longitude=80.2707, utc_offset=5.5)
    a = build_chart(ChartState(**base)); b = build_chart(ChartState(**base, true_positions=True))
    d = abs(a.lon["Sun"] - b.lon["Sun"]) * 3600
    assert 5 < d < 40            # aberration/light-time ~20 arc-seconds
    assert a.lon["Lagna"] == pytest.approx(b.lon["Lagna"])


def test_d60_disputed_entries_are_reported():
    ch = build_chart(ChartState(manual_longitudes=dict(Lagna=26.1, Sun=1, Moon=2, Mars=3, Mercury=4, Jupiter=5, Venus=6, Saturn=7, Rahu=8)))
    rows = {r["body"]: r for r in E.shashtiamsa_analysis(ch)["bodies"]}
    assert rows["Lagna"]["bphs_list_position"] == 53 and rows["Lagna"]["disputed"] is None   # Aries 26.1 -> part 53 (Nirmala, undisputed)
    ch2 = build_chart(ChartState(manual_longitudes=dict(Lagna=12.7, Sun=1, Moon=2, Mars=3, Mercury=4, Jupiter=5, Venus=6, Saturn=7, Rahu=8)))
    row = {r["body"]: r for r in E.shashtiamsa_analysis(ch2)["bodies"]}["Lagna"]
    assert row["name"] == "Ardra" and row["bphs_list_position"] == 26 and "Venkatesa" in row["disputed"]   # 12.5-13.0° = part 26
