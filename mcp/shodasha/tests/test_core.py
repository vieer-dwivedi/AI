"""Tests for the pure varga arithmetic. Run: python -m pytest shodasha/tests -q  (from mcp/)  or  cd shodasha && python -m pytest tests"""

import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest

import varga_core as C
import varga_tables as T


def sgn(lon, n, m="parashara"):
    return C.divide(lon, n, m).sign


# ---------- identities that hold independently of any table --------------------------------------------------------
def test_navamsa_is_absolute_ninth_harmonic():
    """D9 sign == floor(lon*9/30) mod 12 for every longitude (classical identity)."""
    rnd = random.Random(1)
    for _ in range(5000):
        lon = rnd.uniform(0, 360)
        assert sgn(lon, 9) == int(lon * 9 // 30) % 12


def test_dwadasamsa_counts_from_own_sign():
    rnd = random.Random(2)
    for _ in range(3000):
        lon = rnd.uniform(0, 360)
        s = int(lon // 30)
        assert sgn(lon, 12) == (s + int((lon - 30 * s) // 2.5)) % 12


def test_chaturthamsa_kendra_rule():
    for s in range(12):
        for p in range(4):
            lon = s * 30 + p * 7.5 + 0.1
            assert sgn(lon, 4) == (s + 3 * p) % 12


def test_drekkana_trine_rule():
    for s in range(12):
        assert [sgn(s * 30 + x, 3) for x in (1, 11, 21)] == [s, (s + 4) % 12, (s + 8) % 12]


def test_every_varga_covers_all_parts_and_valid_signs():
    for n in T.VARGAS:
        if n == 30:
            continue
        seen = set()
        for s in range(12):
            for p in range(n):
                lon = s * 30 + (p + 0.5) * 30 / n
                d = C.divide(lon, n)
                assert d.part == p and 0 <= d.sign < 12
                seen.add((s, p))
        assert len(seen) == 12 * n


def test_equal_division_parts_cycle_through_12_signs_consecutively():
    """Within one natal sign the varga signs run consecutively (zodiacal) for all equal divisions except D2, D3, D4, D5."""
    for n in (6, 7, 8, 9, 10, 11, 12, 16, 20, 24, 27, 40, 45, 60):
        for s in range(12):
            signs = [C.divide(s * 30 + (p + 0.5) * 30 / n, n).sign for p in range(n)]
            for a, b in zip(signs, signs[1:]):
                assert b == (a + 1) % 12, (n, s, signs)


# ---------- hand-checked BPHS cases ------------------------------------------------------------------------------
def test_hora():
    assert sgn(5, 2) == 4 and sgn(20, 2) == 3          # Aries: Sun-hora Leo, Moon-hora Cancer
    assert sgn(30 + 5, 2) == 3 and sgn(30 + 20, 2) == 4  # Taurus reversed
    assert C.hora_lord(C.divide(5, 2)) == "Sun" and C.hora_lord(C.divide(35, 2)) == "Moon"


def test_navamsa_starts():
    assert sgn(0.1, 9) == 0      # Aries (fire/movable) -> Aries
    assert sgn(30.1, 9) == 9     # Taurus -> Capricorn
    assert sgn(60.1, 9) == 6     # Gemini -> Libra
    assert sgn(90.1, 9) == 3     # Cancer -> Cancer
    assert sgn(120.1, 9) == 0    # Leo -> Aries
    assert sgn(240.1, 9) == 0    # Sagittarius -> Aries


def test_saptamsa():
    assert sgn(1, 7) == 0 and sgn(30 + 1, 7) == (1 + 6) % 12   # odd same sign, even from 7th
    assert sgn(25, 7) == 5                                      # 6th part of Aries -> Virgo
    assert sgn(29, 7) == 6                                      # 7th part of Aries -> Libra


def test_dasamsa():
    assert sgn(1, 10) == 0 and sgn(30 + 1, 10) == (1 + 8) % 12  # Taurus -> Capricorn


def test_shodasamsa_starts():
    assert sgn(0.1, 16) == 0          # movable from Aries
    assert sgn(30.1, 16) == 4         # fixed from Leo
    assert sgn(60.1, 16) == 8         # dual from Sagittarius


def test_vimsamsa_starts():
    assert sgn(0.1, 20) == 0 and sgn(30.1, 20) == 8 and sgn(60.1, 20) == 4


def test_chaturvimsamsa_starts():
    assert sgn(0.1, 24) == 4          # odd -> Leo
    assert sgn(30.1, 24) == 3         # even -> Cancer


def test_saptavimsamsa_starts():
    assert [sgn(s * 30 + 0.1, 27) for s in range(4)] == [0, 3, 6, 9]


def test_khavedamsa_and_akshavedamsa():
    assert sgn(0.1, 40) == 0 and sgn(30.1, 40) == 6
    assert sgn(0.1, 45) == 0 and sgn(30.1, 45) == 4 and sgn(60.1, 45) == 8


def test_ashtamsa_panchamsa_shashthamsa():
    assert [sgn(s * 30 + 0.1, 8) for s in range(3)] == [0, 8, 4]
    assert [sgn(s * 6 + 0.1, 5) for s in range(5)] == [0, 10, 8, 2, 6]            # Aries natal: 5 parts
    assert [sgn(30 + p * 6 + 0.1, 5) for p in range(5)] == [1, 5, 11, 9, 7]       # Taurus natal
    assert sgn(0.1, 6) == 0 and sgn(30.1, 6) == 6


def test_rudramsa_rath_rule():
    assert sgn(0.1, 11) == 0              # Aries starts at Aries
    assert sgn(30.1, 11) == 11            # Taurus (1 sign on) starts 1 sign back = Pisces
    assert sgn(60.1, 11) == 10            # Gemini starts at Aquarius


def test_trimsamsa_boundaries():
    # odd sign (Aries): Mars 0-5 Aries, Saturn 5-10 Aquarius, Jupiter 10-18 Sag, Mercury 18-25 Gemini, Venus 25-30 Libra
    for lon, exp in [(0, 0), (4.99, 0), (5, 10), (9.99, 10), (10, 8), (17.99, 8), (18, 2), (24.99, 2), (25, 6), (29.99, 6)]:
        assert sgn(lon, 30) == exp, lon
    # even sign (Taurus): Venus 0-5 Taurus, Mercury 5-12 Virgo, Jupiter 12-20 Pisces, Saturn 20-25 Cap, Mars 25-30 Scorpio
    for lon, exp in [(30, 1), (34.99, 1), (35, 5), (41.99, 5), (42, 11), (49.99, 11), (50, 9), (54.99, 9), (55, 7), (59.99, 7)]:
        assert sgn(lon, 30) == exp, lon
    assert C.d30_lord(C.divide(26, 30)) == "Venus" and C.d30_lord(C.divide(56, 30)) == "Mars"


def test_shashtiamsa_rule_and_names():
    # BPHS: (degrees*2) counted from the sign itself
    assert sgn(0.1, 60) == 0 and sgn(0.6, 60) == 1 and sgn(6.1, 60) == 0          # 12 parts -> wraps
    assert sgn(30 + 0.1, 60) == 1
    d = C.divide(0.1, 60)
    assert C.d60_entry(d)[:2] == ("Ghora", "M")
    d = C.divide(29.9, 60)                      # odd sign, 60th -> Chandrarekha
    assert C.d60_entry(d)[0] == "Chandrarekha"
    d = C.divide(30.1, 60)                      # even sign reversed: 1st part gets name #60
    assert C.d60_entry(d)[0] == "Chandrarekha"
    d = C.divide(59.9, 60)                      # even, last part -> Ghora
    assert C.d60_entry(d)[0] == "Ghora"


def test_d60_table_shape():
    assert len(T.D60) == 60
    assert sum(1 for _, n in T.D60 if n == "B") + sum(1 for _, n in T.D60 if n == "M") == 60
    assert T.D60[2][0] == "Deva" and T.D60[23][0] == "Maheshwara" and T.D60[59][0] == "Chandrarekha"


# ---------- deities -----------------------------------------------------------------------------------------------
def test_deities():
    assert C.deity(C.divide(1, 3)) == "Narada" and C.deity(C.divide(21, 3)) == "Durvasa"
    assert C.deity(C.divide(1, 7)) .startswith("Kshara") and C.deity(C.divide(30 + 1, 7)).startswith("Shuddha")
    assert C.deity(C.divide(1, 10)) == "Indra" and C.deity(C.divide(31, 10)) == "Ananta"
    assert C.deity(C.divide(1, 16)) == "Brahma" and C.deity(C.divide(31, 16)) == "Surya"
    assert C.deity(C.divide(0.5, 20)) == "Kali" and C.deity(C.divide(30.5, 20)) == "Daya"
    assert C.deity(C.divide(0.5, 24)) == "Skanda" and C.deity(C.divide(30.5, 24)) == "Bhima"
    assert C.deity(C.divide(0.5, 27)).startswith("Dasra") and C.deity(C.divide(30.5, 27)).startswith("Pushya")
    assert C.deity(C.divide(0.5, 40)) == "Vishnu"
    assert C.deity(C.divide(0.5, 45)) == "Brahma" and C.deity(C.divide(30.5, 45)) == "Shiva"
    assert C.deity(C.divide(0.5, 30)) == "Agni" and C.deity(C.divide(31, 30)) == "Varuna"


# ---------- Parivritti variants -----------------------------------------------------------------------------------
def test_parivritti_cyclic_is_harmonic_for_prime_cases():
    """Cyclic parivritti == absolute harmonic: sign = floor(lon*n/30) mod 12."""
    rnd = random.Random(3)
    for n in (2, 3, 4, 5, 6, 7, 8, 10, 11, 12, 16, 20, 40, 45):
        for _ in range(500):
            lon = rnd.uniform(0, 360)
            assert sgn(lon, n, "cyclic") == int(lon * n // 30) % 12


def test_somanatha_alternate_scheme():
    # Hora example from the reference: Ar=(Ar,Ta), Ta=(Pi,Aq), Ge=(Ge,Cn), Cn=(Cp,Sg)
    got = [[sgn(s * 30 + x, 2, "somanatha") for x in (1, 16)] for s in range(4)]
    assert got == [[0, 1], [11, 10], [2, 3], [9, 8]] or got == [[0, 1], [11, 10], [2, 3], [9, 8]]
    # Drekkana: Aries (0,1,2), Taurus (11,10,9), Gemini (3,4,5), Cancer (8,7,6)
    got = [[sgn(s * 30 + x, 3, "somanatha") for x in (1, 11, 21)] for s in range(4)]
    assert got == [[0, 1, 2], [11, 10, 9], [3, 4, 5], [8, 7, 6]]


def test_method_errors():
    with pytest.raises(C.VargaError):
        C.divide(10, 9, "jagannatha")          # variant defined only for D3
    with pytest.raises(C.VargaError):
        C.divide(10, 1, "cyclic")
    with pytest.raises(C.VargaError):
        C.divide(10, 99)
    with pytest.raises(C.VargaError):
        C.divide(10, 9, "nonsense")
    assert "jagannatha" in C.methods_for(3) and "jagannatha" not in C.methods_for(9)
    assert C.methods_for(9)[0] == "parashara" and "krishna_mishra" in C.methods_for(9)


# ---------- extended vargas D81 / D108 / D144 / D150 ---------------------------------------------------------------
def test_nava_navamsa_equals_absolute_81st_harmonic():
    rnd = random.Random(8)
    for _ in range(4000):
        lon = rnd.uniform(0, 360)
        assert sgn(lon, 81) == int(lon * 81 // 30) % 12 == sgn(lon, 81, "cyclic")


def test_nested_divisions_follow_their_definition():
    rnd = random.Random(9)
    for n, (a, b) in C.NESTED.items():
        for _ in range(2000):
            lon = rnd.uniform(0, 360)
            first = C.divide(lon, a)
            assert sgn(lon, n) == C.divide(first.sign * 30 + first.varga_degree, b).sign


def test_extended_hand_cases():
    # D144 = D12 of D12: 0°01' Aries -> D12 Aries (part 0) -> position 0.4 -> D12 Aries
    assert sgn(0.01, 144) == 0
    # 2.6° Aries: D12 part 1 -> Taurus, position ~1.2° -> D12 part 0 -> Taurus
    assert sgn(2.6, 144) == 1
    # D108 = D12 of D9: 0.1° Aries -> D9 Aries(0.9°) -> D12 part 0 -> Aries. 30.1° Taurus -> D9 Capricorn(position 0.9) -> D12 Capricorn
    assert sgn(0.1, 108) == 0 and sgn(30.1, 108) == 9
    # and the absolute-part identity: D108 sign = (D9 sign + part inside the navamsa counted in 12ths) mod 12
    rnd = random.Random(10)
    for _ in range(1000):
        lon = rnd.uniform(0, 360)
        d9 = C.divide(lon, 9)
        assert sgn(lon, 108) == (d9.sign + int(d9.fraction * 12 + 1e-9) % 12) % 12 or d9.fraction * 12 % 1 < 1e-6
    # D150 uniform: 12 arc-minute parts counted from the sign
    assert [sgn(0.01 + 0.2 * k, 150) for k in range(14)] == [k % 12 for k in range(14)]
    assert sgn(30.01, 150) == 1 and sgn(30.21, 150) == 2


# ---------- named variants ---------------------------------------------------------------------------------------
def test_named_variants_hand_cases():
    # Jagannatha Drekkana: Aries -> Ar,Le,Sg ; Taurus -> Cp,Ta,Vi ; Gemini -> Li,Aq,Ge ; Cancer -> Cn,Sc,Pi ; Leo repeats Aries
    exp = {0: (0, 4, 8), 1: (9, 1, 5), 2: (6, 10, 2), 3: (3, 7, 11), 4: (0, 4, 8)}
    for s_, e in exp.items():
        assert tuple(sgn(s_ * 30 + x, 3, "jagannatha") for x in (1, 11, 21)) == e
    # D7 even-sign variants (Taurus, 1st part): start 7th = Scorpio, backward continues Libra
    assert sgn(30 + 0.1, 7, "even_backward") == 7 and sgn(30 + 4.5, 7, "even_backward") == 6
    assert sgn(30 + 0.1, 7, "even_backward_end_7th") == 1 and sgn(30 + 25.9, 7, "even_backward_end_7th") == 7
    # D10: Taurus first part starts 9th (Capricorn) and goes backward
    assert sgn(30 + 0.1, 10, "even_backward") == 9 and sgn(30 + 3.1, 10, "even_backward") == 8
    # D11 Raman is the mirror of the Rath rule
    for lon in (0.1, 30.1, 95.5, 200.2):
        assert sgn(lon, 11, "raman") == (11 - sgn(lon, 11)) % 12
    # D12 even backward, D30 from sign, D60 from Aries
    assert sgn(30 + 0.1, 12, "even_backward") == 1 and sgn(30 + 2.6, 12, "even_backward") == 0
    assert sgn(30 + 5.5, 30, "from_sign") == (1 + 5) % 12
    assert sgn(30 + 0.1, 60, "from_aries") == 0 and sgn(60 + 0.6, 60, "from_aries") == 1
    # Krishna Mishra navamsa: fire forward from Aries; water backward from Cancer; air forward from Libra; earth backward from Capricorn
    assert [sgn(0.1 + 3.4 * k, 9, "krishna_mishra") for k in range(3)] == [0, 1, 2]
    assert [sgn(90.1 + 3.4 * k, 9, "krishna_mishra") for k in range(3)] == [3, 2, 1]
    assert [sgn(180.1 + 3.4 * k, 9, "krishna_mishra") for k in range(3)] == [6, 7, 8]
    assert [sgn(30.1 + 3.4 * k, 9, "krishna_mishra") for k in range(3)] == [9, 8, 7]


def test_phase_and_position():
    d = C.divide(0.0, 9)
    assert d.phase == "beginning" and d.varga_degree == pytest.approx(0.0)
    d = C.divide(1.66666667, 9)
    assert d.phase == "middle"
    d = C.divide(3.2, 9)
    assert d.phase == "end"
    d = C.divide(10.0, 9)
    assert d.sign == 3 and d.part == 3


def test_wraparound_and_boundary_stability():
    assert C.divide(360.0, 9).sign == C.divide(0.0, 9).sign
    assert C.divide(-0.0000001, 9).natal_sign == 0 or C.divide(-0.0000001, 9).natal_sign == 11
    assert C.divide(29.999999, 60).part == 59
