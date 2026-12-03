"""Arudha devices, validated against worked examples in the sources."""
import pytest

import arudha as R
import astro as A


def test_prasna_tantra_ma_example():
    r = R.pranakshara("ma")                       # 'Ma' is the 5th (odd) letter of pa-varga: ascendant Aquarius
    assert r["varga_planet"] == "Saturn" and r["prasna_tantra_sign"] == "Aquarius"
    assert r["prasna_marga_sign"] == "Capricorn"  # ma is the Capricorn letter in Prasna Marga's table


def test_prasna_marga_retroflex_letters():
    assert R.pranakshara("tta")["prasna_marga_sign"] == "Leo"
    assert R.pranakshara("nna")["prasna_marga_sign"] == "Virgo"
    assert R.pranakshara("ddha")["prasna_marga_sign"] == "Leo"   # intervening letters follow the first


def test_vowels_to_signs():
    assert [R.pranakshara(v)["prasna_marga_sign"] for v in ("a", "aa", "i", "ii", "u", "uu", "ri", "rii", "e", "ai", "o", "au")] == [
        "Aries", "Taurus", "Gemini", "Cancer", "Leo", "Virgo", "Libra", "Scorpio", "Sagittarius", "Capricorn", "Aquarius", "Pisces"]


def test_devanagari_and_syllables():
    assert R.pranakshara("ट")["varga_planet"] == "Mercury"
    assert R.pranakshara("khi")["varga_planet"] == "Mars"


def test_number_and_cowries():
    assert R.arudha_from_number(59)["arudha_sign"] == "Aquarius"    # 59 mod 12 = 11
    assert R.arudha_from_number(108)["arudha_sign"] == "Pisces"
    assert R.arudha_from_number(1)["arudha_sign"] == "Aries"
    assert R.arudha_from_cowries(24)["arudha_sign"] == "Pisces"
    with pytest.raises(A.PrashnaError):
        R.arudha_from_number(109)


def test_chatra_illustration_from_prasna_marga():
    # Arudha Taurus, Lagna Leo -> count 4 ; Veethi Taurus (Sun in Virgo) -> Leo
    r = R.chatra_rasi(1, 4, 5)
    assert r["count_arudha_to_lagna"] == 4 and r["veethi_sign"] == "Taurus" and r["chatra_sign"] == "Leo"


@pytest.mark.parametrize("sun,veethi", [(1, 0), (2, 0), (3, 0), (4, 0), (5, 1), (6, 1), (11, 1), (0, 1), (7, 2), (8, 2), (9, 2), (10, 2)])
def test_veethi(sun, veethi):
    assert R.veethi_rasi(sun) == veethi


def test_ashtamangala():
    r = R.ashtamangala_number([40, 35, 17])      # 40%8=0->8, 35%8=3, 17%8=1
    assert r["ashtamangala_number"] == "831"
    assert [d["planet"] for d in r["digits"]] == ["Rahu", "Jupiter", "Sun"]


def test_touch():
    assert R.arudha_from_touch("head")["sprishtanga_sign"] == "Aries"
    assert R.arudha_from_touch("left knee")["sprishtanga_sign"] == "Capricorn"
    assert R.arudha_from_touch("right foot")["sprishtanga_sign"] == "Pisces"
    with pytest.raises(A.PrashnaError):
        R.arudha_from_touch("elbow-ish thing xyz")


def test_udaya_arudha_relation():
    assert R.udaya_arudha_relation(0, 4)["favourable"] and R.udaya_arudha_relation(0, 0)["favourable"]
    assert not R.udaya_arudha_relation(0, 2)["favourable"]


def test_direction_candidates():
    assert R.arudha_from_direction("E")["candidate_signs"] == ["Aries", "Leo", "Sagittarius"]
    assert R.arudha_from_direction("North")["candidate_signs"] == ["Cancer", "Scorpio", "Pisces"]
