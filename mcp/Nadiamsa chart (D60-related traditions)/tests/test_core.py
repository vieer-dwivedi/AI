"""Core tests: exact derivation of the 150 parts, numbering, every published worked example, invariants.
Run:  cd "mcp/Nadiamsa chart (D60-related traditions)" && python -m pytest tests -q
"""

import os
import random
import re
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest

import nadi_core as C
import nadi_data as D

S = C.parse_sign

# KAS Corner table 1: upper boundaries of the 150 non-uniform parts, as printed (h:m:s).
KAS_UPPER = """0:30:00 0:40:00 0:45:00 1:00:00 1:06:40 1:15:00 1:20:00 1:30:00 1:52:30 2:00:00 2:13:20 2:15:00 2:30:00 2:40:00 3:00:00 3:20:00 3:30:00
3:45:00 4:00:00 4:17:08 4:26:40 4:30:00 4:40:00 5:00:00 5:15:00 5:20:00 5:30:00 5:33:20 5:37:30 6:00:00 6:15:00 6:30:00 6:40:00 6:45:08 7:00:00 7:20:00
7:30:00 7:46:40 8:00:00 8:15:00 8:30:00 8:34:16 8:40:00 8:45:00 8:53:20 9:00:00 9:20:00 9:22:30 9:30:00 9:45:00 10:00:00 10:30:00 10:40:00 11:00:00
11:06:40 11:15:00 11:20:00 11:30:00 12:00:00 12:13:20 12:30:00 12:40:00 12:45:00 12:51:24 13:00:00 13:07:30 13:20:00 13:30:00 13:45:00 14:00:00
14:15:00 14:26:40 14:30:00 14:40:00 15:00:00 15:20:00 15:30:00 15:33:20 15:45:00 16:00:00 16:15:00 16:30:00 16:40:00 16:52:30 17:00:00 17:08:34
17:15:00 17:20:00 17:30:00 17:46:40 18:00:00 18:30:00 18:40:00 18:45:00 18:53:20 19:00:00 19:20:00 19:30:00 20:00:00 20:15:00 20:30:00 20:37:20
20:40:00 21:00:00 21:06:40 21:15:00 21:20:00 21:25:45 21:30:00 21:45:00 22:00:00 22:13:20 22:30:00 22:40:00 23:00:00 23:15:00 23:20:00 23:30:00
23:45:00 24:00:00 24:22:30 24:26:40 24:30:00 24:40:00 24:45:00 25:00:00 25:20:00 25:30:00 25:33:20 25:42:51 26:00:00 26:15:00 26:30:00 26:40:00
27:00:00 27:20:00 27:30:00 27:45:00 27:46:40 28:00:00 28:17:30 28:30:00 28:40:00 28:45:00 28:53:20 29:00:00 29:15:00 29:20:00 29:30:00 30:00:00""".split()

# KAS Corner table 2, moveable column (names as printed there).
KAS_NAMES = ("Vasudha Vaishnavi Braahmi Kaalakota Shankari Sudhakari Samaa Saumya Suraa Maya Manohara Madhavi Manjuswana Ghora Kumbhini Kutila Prabha Para "
             "Payasvini Mala Jagati Jarjhara Dhruva Musala Mudgara Paashaa Champaka Daamaka Mahi Kulasha Kamala Kaanta Kaala Karikara Kahama Durdhara Durbhaga "
             "Vishwa Visheerna Vikata Avila Vibhrama Sukhada Snigdha Sodara Surasundari Amritaplavini Kaala Kaamadhuk Karaverani Gahvara Kundini Raudraa "
             "Vishaakhya Vishanaashini Narmada Sheetala Nimnaa Preeta Priyavardhini Managhna Durbhaga Chira Chitrini Chiranjeevini Bhoopa Gakahara Naalaa "
             "Nalini Nirmala Nadi Sudhaamritaamshu Kaalika Kalushankura Trailokyamohankari Mahaamaari Susheetala Sukhada Suprabha Shobha Shobhana Shivada Shiva "
             "Balaa Jwaala Gada Gaadha Nootana Sumanohara Somavalli Somalata Mangala Mudrika Kshudha Mokshaapavarga Balaya Navaneta Nishaachari Nirritti Nigada "
             "Sara Sangeeta Saamada Sama Viwhwambhara Kumari Kokila Kunjaraakriti Aindra Swaaha Swara Vahni Preetaa Rakshajalaplava Vaaruni Madira Maitri "
             "Haarini Harini Marut Dhananjaya Dhanakari Dhanada Kamchhapambuja Maamshani Shoeini Raudri Shiva Shivakari Kalaa Kunda Mukunda Bharata Harita "
             "Kadale Smara Kandala Kokila Paapa Kaamini Kalashodbhava Veerapraso Sangara Shatayajna Shatavari Prahvi Patalini Naaga Pankaja Parmeshwari").split()


def _hms(t):
    d, m, s = map(int, t.split(":"))
    return d + m / 60 + s / 3600


def _norm(x):
    return re.sub(r"(.)\1+", r"\1", re.sub(r"\(.*\)", "", x).lower())


# ---------------------------------------------------------------- exact derivation of the non-uniform division
def test_union_of_sixteen_vargas_is_exactly_150():
    assert len(C.UPPER) == 150 and C.UPPER[-1] == 30
    # 285 divisions in total with Trimshamsa as 5 parts, 135 of them repeats -> 150 distinct
    assert sum(n if n != 30 else 5 for n in C.UNION_DIVISIONS) == 285


@pytest.mark.parametrize("mode", C.D30_MODES)
def test_trimshamsa_treatment_does_not_change_the_union(mode):
    assert C.shodasha_boundaries(mode) == C.UPPER


def test_smallest_and_largest_part():
    w = [C.UPPER[0]] + [C.UPPER[i] - C.UPPER[i - 1] for i in range(1, 150)]
    assert min(w) * 3600 == 100  # 1'40"
    assert max(w) * 60 == 30     # 30'


def test_nadis_per_degree_distribution():
    per = [sum(1 for i in range(150) if int(C.LOWER_F[i] + 1e-9) == deg) for deg in range(30)]
    assert sum(per) == 150
    counts = {k: per.count(k) for k in set(per)}
    assert counts == {3: 2, 4: 6, 5: 14, 6: 6, 7: 2}
    assert per[10] == 3 and per[19] == 3 and per[8] == 7 and per[21] == 7  # 11th/20th degrees: 3; 9th/22nd: 7 (KAS)


def test_every_varga_boundary_is_a_nadi_boundary():
    for n in C.UNION_DIVISIONS:
        for k in range(1, n + 1):
            assert (C.Fr(30 * k, n)) in set(C.UPPER)


def test_points_in_one_nadi_share_every_varga_part():
    rnd = random.Random(7)
    for _ in range(3000):
        idx = rnd.randint(1, 150)
        lo, hi = C.LOWER_F[idx - 1], C.UPPER_F[idx - 1]
        a, b = (lo + (hi - lo) * rnd.uniform(0.001, 0.999) for _ in range(2))
        for n in C.UNION_DIVISIONS:
            assert int(a * n // 30) == int(b * n // 30)
        assert C.unequal_index(a) == C.unequal_index(b) == idx


def test_against_kas_table_1_only_three_printing_errors():
    assert len(KAS_UPPER) == 150
    bad = [i + 1 for i in range(150) if abs(_hms(KAS_UPPER[i]) - C.UPPER_F[i]) > 3 / 3600]
    assert bad == [34, 102, 141]
    assert C.UPPER_F[33] == 6.75 and C.UPPER_F[101] == 20.625 and abs(C.UPPER_F[140] - 28.125) < 1e-9


# ---------------------------------------------------------------- names and numbering
def test_names_against_kas_table_2():
    assert len(D.NADI_NAMES) == 150 and len(KAS_NAMES) == 150
    for i, (mine, kas) in enumerate(zip(D.NADI_NAMES, KAS_NAMES)):
        acceptable = {_norm(mine)} | {_norm(v) for v in D.NAME_VARIANTS.get(i + 1, [])}
        assert _norm(kas) in acceptable, (i + 1, mine, kas)


def test_spot_names():
    n = D.NADI_NAMES
    assert (n[0], n[19], n[74], n[75], n[91], n[130], n[149]) == ("Vasudha", "Mala", "Trailokyamohankari", "Mahamari", "Mangala", "Kunda", "Parameshwari")
    assert n[32] == n[47] == n[129] == "Kala"  # names repeat


def test_numbering_is_bijective_and_inverse():
    for sign in range(12):
        nums = [C.number_from_index(i, sign) for i in range(1, 151)]
        assert sorted(nums) == list(range(1, 151))
        for i in range(1, 151):
            assert C.index_from_number(C.number_from_index(i, sign), sign) == i


def test_modality_start_rules():
    f = lambda s, d, dv="equal": C.locate(S(s), d, dv)["nadi_number"]
    assert (f("Aries", 0.0), f("Aries", 29.99)) == (1, 150)
    assert (f("Taurus", 0.0), f("Taurus", 29.99)) == (150, 1)       # fixed: 1 is the last 12'
    assert (f("Gemini", 0.0), f("Gemini", 14.99), f("Gemini", 15.0), f("Gemini", 29.99)) == (76, 150, 1, 75)
    for s0 in (0, 3, 6, 9):  # same arc in a triplet: n, 151-n, (n+74)%150+1
        for deg in (0.05, 7.3, 14.99, 15.0, 22.2, 29.95):
            n = C.locate(s0, deg)["nadi_number"]
            assert C.locate(s0 + 1, deg)["nadi_number"] == 151 - n
            assert C.locate(s0 + 2, deg)["nadi_number"] == (n + 74) % 150 + 1


def test_kas_worked_example_mars_25_44_scorpio():
    loc = C.locate(S("Scorpio"), C.parse_degrees("25:44"), "unequal")
    assert loc["position_index"] == 131 and loc["nadi_number"] == 20 and loc["nadi_name"] == "Mala"


def test_boundary_belongs_to_next_part():
    assert C.equal_index(0.2) == 2 and C.equal_index(0.19999999999) == 2 and C.equal_index(0.19) == 1
    assert C.unequal_index(0.5) == 2 and C.unequal_index(0.4999) == 1 and C.unequal_index(29.9999) == 150
    assert C.split_longitude(359.99999999999) == (0, 0.0)


def test_bhaga_follows_counting_direction():
    assert C.locate(0, 0.01)["bhaga"] == "Purva" and C.locate(0, 0.19)["bhaga"] == "Uttara"
    assert C.locate(1, 29.99)["bhaga"] == "Purva" and C.locate(1, 0.01)["bhaga"] == "Uttara"  # fixed: counted from the end
    assert C.locate(0, 0.0)["eighth"] == 1 and C.locate(0, 0.1999)["eighth"] == 8


def test_find_nadi_roundtrip_and_names():
    rnd = random.Random(3)
    for _ in range(500):
        s, idx = rnd.randrange(12), rnd.randint(1, 150)
        for dv in C.DIVISIONS:
            lo, hi = C.part_bounds(idx, dv)
            n = C.locate(s, (lo + hi) / 2, dv)["nadi_number"]
            hit = C.find_nadi(s, number=n, division=dv)[0]
            assert hit["from_deg"] == lo and hit["to_deg"] == hi
    assert [m["nadi_number"] for m in C.find_nadi(0, name="kala")] == [33, 48, 130]
    assert C.find_nadi(0, name="Mahamaya")[0]["nadi_number"] == 76
    with pytest.raises(C.NadiError):
        C.find_nadi(0, name="Nope")


# ---------------------------------------------------------------- Rayudu's published sign-chart placements
RAYUDU = [("Taurus", "10:58", "Libra"), ("Leo", "20:51", "Pisces"), ("Scorpio", "10:58", "Aries"), ("Aquarius", "24:40", "Aries"),
          ("Gemini", "18:27", "Sagittarius"), ("Gemini", "1:10", "Virgo"), ("Virgo", "18:27", "Pisces"), ("Virgo", "1:10", "Sagittarius"),
          ("Sagittarius", "18:27", "Gemini"), ("Sagittarius", "1:10", "Pisces"), ("Pisces", "23:51", "Sagittarius"), ("Pisces", "1:10", "Gemini")]


@pytest.mark.parametrize("sign,deg,expected", RAYUDU)
def test_rayudu_worked_examples(sign, deg, expected):
    assert D.SIGNS[C.chart_sign(S(sign), C.parse_degrees(deg), "rayudu")] == expected


def test_rayudu_full_example_chart():
    rasi = {"Lagna": ("Libra", "5:54"), "Venus": ("Libra", "7:04"), "Rahu": ("Libra", "27:16"), "Moon": ("Capricorn", "20:09"),
            "Jupiter": ("Aquarius", "2:07"), "Saturn": ("Pisces", "23:51"), "Ketu": ("Aries", "27:16"), "Mercury": ("Leo", "5:59"),
            "Mars": ("Leo", "6:33"), "Sun": ("Leo", "20:51")}
    want = {"Lagna": "Pisces", "Sun": "Pisces", "Mars": "Pisces", "Moon": "Taurus", "Ketu": "Leo", "Venus": "Virgo", "Jupiter": "Scorpio",
            "Mercury": "Sagittarius", "Saturn": "Sagittarius", "Rahu": "Aquarius"}
    got = {b: D.SIGNS[C.chart_sign(S(s), C.parse_degrees(d), "rayudu")] for b, (s, d) in rasi.items()}
    assert got == want


def test_rayudu_equals_triplet_base_plus_part():
    for s in range(12):
        for deg in (0.0, 3.3, 10.5, 29.99):
            assert C.chart_sign(s, deg, "rayudu") == (3 * (s // 3) + C.equal_index(deg) - 1) % 12


# ---------------------------------------------------------------- odd/even rule (web calculators, Somanatha/alternate)
def test_odd_even_published_examples():
    assert D.SIGNS[C.chart_sign(S("Taurus"), 15.39583, "odd_even")] == "Scorpio" and C.equal_index(15.39583) == 77
    assert D.SIGNS[C.chart_sign(S("Cancer"), 12.258, "odd_even")] == "Aquarius" and C.equal_index(12.258) == 62


def test_odd_even_first_twelve_parts():
    assert [C.chart_sign(0, 0.2 * k + 0.01, "odd_even") for k in range(12)] == list(range(12))
    assert [C.chart_sign(1, 0.2 * k + 0.01, "odd_even") for k in range(12)] == list(range(11, -1, -1))


# ---------------------------------------------------------------- family rules and invariants
@pytest.mark.parametrize("method", [m for m in C.METHOD_ORDER if m not in ("rayudu", "aries")])
@pytest.mark.parametrize("parts", [150, 300])
def test_every_chart_sign_receives_equal_share(method, parts):
    cnt = [0] * 12
    for s in range(12):
        for p in range(parts):
            cnt[C.chart_sign(s, (p + 0.5) * 30 / parts, method, parts)] += 1
    assert cnt == [parts] * 12


def test_rayudu_and_aries_use_triplet_or_aries_base():
    assert C.chart_sign(5, 0.1, "aries") == 0 and C.chart_sign(5, 0.5, "aries") == 2
    assert C.chart_sign(2, 0.1, "rayudu") == 0 and C.chart_sign(8, 0.1, "rayudu") == 6
    with pytest.raises(C.NadiError):
        C.chart_sign(0, 1.0, "rayudu", parts=300)


def test_self_rule_is_the_bphs_d60_principle():
    rnd = random.Random(11)
    for _ in range(2000):
        lon = rnd.uniform(0, 360)
        s, d = C.split_longitude(lon)
        assert C.varga_sign(lon, 60, "self") == (s + int(d * 2)) % 12 == (s + C.d60_part(d) - 1) % 12


def test_modality_start_signs():
    assert C.chart_sign(1, 0.01, "navamsa_style") == (1 + 8) % 12 and C.chart_sign(2, 0.01, "navamsa_style") == (2 + 4) % 12
    assert C.chart_sign(1, 0.01, "panchamsa_style") == (1 + 4) % 12 and C.chart_sign(2, 0.01, "panchamsa_style") == (2 + 8) % 12


def test_unequal_division_sign_charts_and_errors():
    assert C.chart_sign(0, 0.55, "self", 150, "unequal") == 1  # second non-uniform part
    with pytest.raises(C.NadiError):
        C.chart_sign(0, 1.0, "self", 300, "unequal")
    with pytest.raises(C.NadiError):
        C.chart_sign(0, 1.0, "bogus")


# ---------------------------------------------------------------- D60 and its alignment with the nadis
def test_d60_names_and_direction():
    assert len(D.D60) == 60
    assert C.d60_entry(0, 0.1)["name"] == "Ghora" and C.d60_entry(1, 0.1)["name"] == "Chandrarekha"
    assert C.d60_entry(0, 29.9)["name"] == "Chandrarekha" and C.d60_entry(1, 29.9)["name"] == "Ghora"
    assert sum(1 for _, n in D.D60 if n == "B") + sum(1 for _, n in D.D60 if n == "M") == 60


def test_d60_matches_sibling_shodasha_server_when_present():
    sib = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "shodasha"))
    if not os.path.isdir(sib):
        pytest.skip("sibling shodasha server not present")
    sys.path.insert(0, sib)
    try:
        import varga_core as VC
        import varga_tables as VT
    except Exception as exc:  # pragma: no cover
        pytest.skip(f"cannot import sibling: {exc}")
    finally:
        sys.path.remove(sib)
    assert [tuple(x) for x in VT.D60] == [tuple(x) for x in D.D60]
    rnd = random.Random(5)
    for _ in range(1500):
        lon = rnd.uniform(0, 360)
        assert C.varga_sign(lon, 60, "self") == VC.divide(lon, 60, "parashara").sign
        s, d = C.split_longitude(lon)
        assert C.d60_entry(s, d)["name"] == VC.d60_entry(VC.divide(lon, 60, "parashara"))[0]


def test_d60_parts_hold_whole_nadis():
    al = C.d60_alignment()
    assert len(al) == 60 and sum(r["count"] for r in al) == 150
    assert min(r["count"] for r in al) >= 1 and max(r["count"] for r in al) <= 7
    flat = [i for r in al for i in r["nadi_position_indices"]]
    assert flat == list(range(1, 151))
    assert al[0]["nadi_position_indices"] == [1] and al[1]["nadi_position_indices"] == [2, 3, 4]


# ---------------------------------------------------------------- ardha nadiamsa (D300)
@pytest.mark.parametrize("reading", C.FIXED_READINGS)
def test_ardha_each_graha_owns_100_across_a_triplet(reading):
    for s0 in (0, 3, 6, 9):
        tally = {g: 0 for g in D.NINE_GRAHAS}
        for s in (s0, s0 + 1, s0 + 2):
            sign_tally = {g: 0 for g in D.NINE_GRAHAS}
            for n in range(1, 301):
                g = C.ardha_ruler(n, s, reading)
                tally[g] += 1
                sign_tally[g] += 1
            extra = sorted(g for g, c in sign_tally.items() if c == 34)
            expect = {0: ["Mars", "Moon", "Sun"], 1: ["Ketu", "Rahu", "Saturn"], 2: ["Jupiter", "Mercury", "Venus"]}[s % 3]
            assert extra == expect and sorted(sign_tally.values()) == [33] * 6 + [34] * 3
        assert set(tally.values()) == {100}


def test_ardha_numbering_and_halves():
    assert C.ardha_number(1, 0) == 1 and C.ardha_number(1, 1) == 300 and C.ardha_number(1, 2) == 151
    for s in (0, 1, 2):
        a = C.ardha_locate(s, 5.05)["half_of_nadi"], C.ardha_locate(s, 5.15)["half_of_nadi"]
        assert sorted(a) == ["Purva", "Uttara"]
        assert {C.ardha_locate(s, 5.05)["parent_nadi_number"], C.ardha_locate(s, 5.15)["parent_nadi_number"]} == {C.locate(s, 5.1)["nadi_number"]}
    assert C.ardha_ruler(1, 0) == "Sun" and C.ardha_ruler(1, 1) == "Saturn" and C.ardha_ruler(1, 1, "reverse_from_ketu") == "Ketu"
    assert C.ardha_ruler(1, 2) == "Mercury"


# ---------------------------------------------------------------- parsing
def test_parsing():
    assert C.parse_degrees("20.85") == 20.85 and abs(C.parse_degrees("20:51") - 20.85) < 1e-12
    assert abs(C.parse_degrees("20°51'36\"") - 20.86) < 1e-9 and abs(C.parse_degrees("20 51 36") - 20.86) < 1e-9
    assert S("scorpio") == 7 and S("Sco") == 7 and S(11) == 11
    for bad in ("x", "20:xx"):
        with pytest.raises(C.NadiError):
            C.parse_degrees(bad)
    with pytest.raises(C.NadiError):
        S("Foo")
    assert C.dms(4.2857142, 0) == "4°17'09\""


# ---------------------------------------------------------------- D60 traditions, karakas, special lagnas
def test_d60_variants_relationships():
    rnd = random.Random(21)
    for _ in range(3000):
        sg, dg = rnd.randrange(12), rnd.uniform(0, 29.9999)
        part = C.d60_part(dg)
        par, rev, ari = (C.d60_variant_sign(sg, dg, v) for v in C.D60_VARIANT_ORDER)
        assert par == (sg + part - 1) % 12 and ari == (part - 1) % 12
        assert rev == ((sg + part - 1) % 12 if C.is_odd_sign(sg) else (sg + 60 - part) % 12)
        # the even-reversed D60 is the D60 case of the D150 'self_even_reversed' rule
        assert rev == C.chart_sign(sg, dg, "self_even_reversed", parts=60)
        e1, e2 = C.d60_entry(sg, dg, "parashara"), C.d60_entry(sg, dg, "even_reversed")
        assert (e1["name"], e1["nature"]) == (e2["name"], e2["nature"])
        assert e1["d60_lord"] == D.SIGN_LORDS[par] and e2["d60_lord"] == D.SIGN_LORDS[rev]
    with pytest.raises(C.NadiError):
        C.d60_variant_sign(0, 1.0, "bogus")


def test_d60_even_reversed_follows_the_deity_serial_number():
    for sg in range(12):
        for part in (1, 17, 60):
            dg = (part - 0.5) * 0.5
            serial = C.d60_entry(sg, dg)["shashtiamsa_number"]
            assert C.d60_variant_sign(sg, dg, "even_reversed") == (sg + serial - 1) % 12


def test_d60_recension_notes():
    notes = lambda number: C.d60_entry(0, (number - 0.5) * 0.5).get("recension_notes", [])  # odd sign: part == deity number
    assert any("benefic" in n for n in notes(16)) and any("benefic" in n for n in notes(26)) and any("benefic" in n for n in notes(27))
    assert any("disputed" in n for n in notes(36)) and any("disputed" in n for n in notes(41))
    assert any("Rakshogana" in n for n in notes(5)) and notes(1) == [] and notes(28) == []


def test_chara_karakas():
    lons = {"Sun": 10.5, "Moon": 50.2, "Mars": 126.55, "Mercury": 125.98, "Jupiter": 302.12, "Venus": 187.07, "Saturn": 353.85, "Rahu": 207.27}
    k7 = C.chara_karakas(lons, 7)
    degs = [x["degrees_used"] for x in k7]
    assert degs == sorted(degs, reverse=True) and k7[0]["karaka"] == "Atmakaraka" and k7[-1]["karaka"] == "Darakaraka" and len(k7) == 7
    assert k7[0]["graha"] == "Saturn" and "Rahu" not in [x["graha"] for x in k7]
    k8 = C.chara_karakas(lons, 8)
    assert len(k8) == 8 and "Rahu" in [x["graha"] for x in k8]
    rahu = [x for x in k8 if x["graha"] == "Rahu"][0]
    assert abs(rahu["degrees_used"] - (30 - 27.27)) < 1e-6 and [x["karaka"] for x in k8][4] == "Pitrikaraka"
    tie = C.chara_karakas({**lons, "Mars": 120.5, "Sun": 0.5 + 30 * 5}, 7)
    assert any(x["tied_with"] for x in tie)
    with pytest.raises(C.NadiError):
        C.chara_karakas(lons, 6)


def test_special_lagnas_match_bphs_worked_example():
    # Santhanam, BPHS ch.4: Sun at sunrise 4s 12 deg = 132 deg, birth at 12 ghatis 30 vighatis = 300 minutes after sunrise
    r = C.special_lagna_longitudes(132.0, 300.0)
    assert r["Bhava Lagna"] == 207.0 and C.split_longitude(r["Bhava Lagna"]) == (6, 27.0)       # Libra 27
    assert r["Hora Lagna"] == 282.0 and C.split_longitude(r["Hora Lagna"]) == (9, 12.0)         # Capricorn 12
    assert r["Ghati Lagna"] == 147.0                                                            # 12 signs + 30 vighatis/2 = 15 deg
    # Ghati Lagna: a sign per ghati, half a degree per vighati
    assert abs(C.special_lagna_longitudes(0.0, 24.0)["Ghati Lagna"] - 30.0) < 1e-9 and abs(C.special_lagna_longitudes(0.0, 0.4)["Ghati Lagna"] - 0.5) < 1e-9
