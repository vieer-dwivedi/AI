"""Arudha, Chatra, Veethi and the other 'where is the question rooted' devices of Prasna Marga.

Sources (see kb.py for the full list): Prasna Marga ch. II (procedure for Arudha, touch, direction, Pranakshara),
ch. IV-V (Arudha by cowries/Ashtamangala, Veethi/Chatra), Prasna Tantra (varga of the first letter, multiple
questions), Nav-Ratnamala (Udaya/Arudha relationship).
"""

from __future__ import annotations

import re
from typing import Any, Optional

import astro as A
import data as D

# ------------------------------------------------------------------------------------ Veethi & Chatra
def veethi_rasi(sun_sign: int) -> int:
    """Veethi (path) sign from the Sun's sign: Sun in Taurus..Leo -> Aries; Virgo, Libra, Pisces, Aries -> Taurus;
    Scorpio..Aquarius -> Gemini (Prasna Marga ch. V; Raman's notes)."""
    if sun_sign in (1, 2, 3, 4):
        return 0
    if sun_sign in (5, 6, 11, 0):
        return 1
    return 2


def chatra_rasi(arudha_sign: int, lagna_sign: int, sun_sign: int) -> dict[str, Any]:
    """Chatra (umbrella/shelter) sign.

    Count the signs from Arudha to the (Udaya) Lagna, inclusive; count the same number from the Veethi sign.
    When the Udaya Lagna itself is the reference, its Chatra is its own navamsa sign (Prasna Marga).
    """
    n = D.count_from(arudha_sign, lagna_sign)
    v = veethi_rasi(sun_sign)
    return {"veethi_sign": D.SIGN_NAMES[v], "veethi_sign_index": v, "count_arudha_to_lagna": n,
            "chatra_sign": D.SIGN_NAMES[(v + n - 1) % 12], "chatra_sign_index": (v + n - 1) % 12,
            "rule": "Chatra = the n-th sign from the Veethi sign, n = signs counted from Arudha to Udaya Lagna "
                    "(inclusive). Valid for Arudha; for the Udaya Lagna as reference use its own navamsa."}


# ------------------------------------------------------------------------------------ number 1-108
def arudha_from_number(n: int) -> dict[str, Any]:
    if not 1 <= n <= 108:
        raise A.PrashnaError("The Arudha number must be between 1 and 108 (the 108 navamsas).")
    nav_sign = (n - 1) % 12            # the n-th navamsa from 0 Aries cycles Aries..Pisces 9 times
    rasi = (n - 1) // 9                # the rasi that contains the n-th navamsa
    pos_in_rasi = (n - 1) % 9 + 1
    return {"number": n, "arudha_sign": D.SIGN_NAMES[nav_sign], "arudha_sign_index": nav_sign,
            "method": "number mod 12 (0 -> 12): the navamsa sign of the n-th navamsa (Prasna Marga practice).",
            "alternative_reading": {
                "rasi_containing_the_navamsa": D.SIGN_NAMES[rasi], "navamsa_position_in_that_rasi": pos_in_rasi,
                "note": "Some Kerala traditions read the quotient (rasi) and remainder (navamsa) of n/9 separately "
                        "to see 'hidden aspects of the query'. Use arudha_sign as the Arudha lagna."}}


def arudha_from_cowries(count: int) -> dict[str, Any]:
    """A handful of cowries (out of the 108): remove multiples of 12; the remainder (0 -> 12) is the Arudha sign."""
    if count < 1:
        raise A.PrashnaError("Give the number of cowries drawn (>= 1).")
    r = count % 12 or 12
    return {"cowries": count, "remainder": r, "arudha_sign": D.SIGN_NAMES[r - 1], "arudha_sign_index": r - 1,
            "rule": "Take a handful out of the 108 cowries, deduct multiples of 12; the remainder counts from Aries."}


# ------------------------------------------------------------------------------------ direction / touch
_DIRS = {"e": "East", "east": "East", "s": "South", "south": "South", "w": "West", "west": "West", "n": "North",
         "north": "North", "ne": "North-East", "north-east": "North-East", "northeast": "North-East",
         "se": "South-East", "south-east": "South-East", "southeast": "South-East",
         "sw": "South-West", "south-west": "South-West", "southwest": "South-West",
         "nw": "North-West", "north-west": "North-West", "northwest": "North-West"}
_CARD_SIGNS = {"East": [0, 4, 8], "South": [1, 5, 9], "West": [2, 6, 10], "North": [3, 7, 11]}
_INTER = {"North-East": ("North", "East"), "South-East": ("South", "East"), "South-West": ("South", "West"),
          "North-West": ("North", "West")}


def arudha_from_direction(direction: str, udaya_sign: Optional[int] = None) -> dict[str, Any]:
    """Direction in which the querist stands/faces. Cardinal directions own three signs each (Aries/Leo/Sagittarius
    = East, Taurus/Virgo/Capricorn = South, Gemini/Libra/Aquarius = West, Cancer/Scorpio/Pisces = North). Prasna
    Marga assigns the eight directions to signs through its own chakra; the intercardinal assignment is not
    reproduced here: for those directions both adjacent cardinal groups are returned as candidates."""
    key = _DIRS.get(direction.strip().lower())
    if key is None:
        raise A.PrashnaError("direction must be one of N, NE, E, SE, S, SW, W, NW (or the full names).")
    if key in _CARD_SIGNS:
        cands = _CARD_SIGNS[key]
        basis = "cardinal direction: the three signs of that quarter"
    else:
        a, b = _INTER[key]
        cands = sorted(set(_CARD_SIGNS[a] + _CARD_SIGNS[b]))
        basis = "intercardinal direction: union of the two adjacent quarters (interpretive; see kb 'arudha_direction')"
    chosen = udaya_sign if udaya_sign in cands else None
    return {"direction": key, "candidate_signs": [D.SIGN_NAMES[c] for c in cands], "candidate_indices": cands,
            "basis": basis,
            "suggested_arudha": D.SIGN_NAMES[chosen] if chosen is not None else None,
            "how_to_choose": ("Pick the candidate sign that is the Udaya Lagna if it is among them; otherwise the "
                              "candidate that is occupied/aspected by planets or that matches the touch/number "
                              "(use a second device to decide).")}


_TOUCH_WORDS: list[tuple[int, tuple[str, ...]]] = [
    (0, ("head", "forehead", "hair", "skull", "crown", "scalp")),
    (1, ("face", "eye", "eyes", "nose", "mouth", "lips", "cheek", "chin", "neck", "throat", "ear", "ears", "teeth")),
    (2, ("chest", "shoulder", "shoulders", "arm", "arms", "hand", "hands", "fingers", "palm", "breast")),
    (3, ("heart", "ribs", "side", "lungs")),
    (4, ("belly", "stomach", "abdomen upper", "back", "spine")),
    (5, ("waist", "hip", "hips", "loin", "loins", "navel", "intestine")),
    (6, ("lower abdomen", "abdomen", "bladder", "pelvis")),
    (7, ("sex organ", "sex organs", "genital", "genitals", "private parts", "anus", "groin")),
    (8, ("thigh", "thighs")),
    (9, ("knee", "knees")),
    (10, ("calf", "calves", "shin", "shins", "buttock", "buttocks", "ankle", "ankles", "shank", "shanks")),
    (11, ("foot", "feet", "toe", "toes", "sole", "soles", "heel")),
]


def arudha_from_touch(part: str) -> dict[str, Any]:
    """Sprishtanga: the body part touched by the querist -> its sign (Aries = head ... Pisces = feet).

    Also returns the house of the chart that governs that limb: for disease questions the limb touched is the
    seat of trouble (Prasna Marga ch. II 'The touch analysed')."""
    text = part.strip().lower()
    best: Optional[tuple[int, int]] = None
    for sign, words in _TOUCH_WORDS:
        for w in words:
            if re.search(rf"\b{re.escape(w)}\b", text):
                if best is None or len(w) > best[1]:
                    best = (sign, len(w))
    if best is None:
        raise A.PrashnaError("Could not map that body part. Try: head, face, neck, chest, arm, heart, belly, waist, "
                             "lower abdomen, sex organs, thigh, knee, calf, foot.")
    s = best[0]
    return {"touched": part, "sprishtanga_sign": D.SIGN_NAMES[s], "sign_index": s, "limb_of_sign": D.SIGN_BODY[s],
            "note": "Sign-to-limb order follows Varahamihira as given in Raman's notes to Prasna Marga "
                    "(head, face, chest, heart, belly, waist, abdomen, sex organs, thighs, knees, "
                    "buttocks/shanks, feet)."}


# ------------------------------------------------------------------------------------ Pranakshara
# Seven varga groups (Prasna Marga/Prasna Tantra): a=Sun, ka=Mars, cha=Venus, ta(retroflex)=Mercury,
# tha(dental)=Jupiter, pa=Saturn, ya=Moon (the Moon's group also holds the semivowels/sibilants).
_VOWELS = [("a", 0), ("aa", 1), ("i", 2), ("ii", 3), ("u", 4), ("uu", 5), ("ri", 6), ("rii", 7), ("e", 8),
           ("ai", 9), ("o", 10), ("au", 11)]
_VARGAS = [
    # name, planet, letters (in order; first and last of each 5-letter varga carry the sign), signs (odd, even)
    ("ka-varga", "Mars", ["ka", "kha", "ga", "gha", "nga"], (0, 7)),
    ("cha-varga", "Venus", ["cha", "chha", "ja", "jha", "nya"], (6, 1)),
    ("ta-varga (retroflex)", "Mercury", ["tta", "ttha", "dda", "ddha", "nna"], (2, 5)),
    ("tha-varga (dental)", "Jupiter", ["ta", "tha", "da", "dha", "na"], (8, 11)),
    ("pa-varga", "Saturn", ["pa", "pha", "ba", "bha", "ma"], (10, 9)),
]
# Prasna Marga: 12 signs <- ka, nga, cha, nya, tta(Leo), nna(Virgo), ta, na, pa, ma, ya, ra
_PM_CONS_SIGN = {"ka": 0, "nga": 1, "cha": 2, "nya": 3, "tta": 4, "nna": 5, "ta": 6, "na": 7, "pa": 8, "ma": 9,
                 "ya": 10, "ra": 11}
_ROMAN_ALIASES = {"ā": "aa", "ī": "ii", "ū": "uu", "ṛ": "ri", "ṝ": "rii", "ai": "ai", "ou": "au", "ow": "au",
                  "ee": "ii", "oo": "uu", "ṅ": "nga", "ñ": "nya", "ṭ": "tta", "ḍ": "dda", "ṇ": "nna", "ś": "sa",
                  "ṣ": "sa", "kh": "kha", "gh": "gha", "ch": "cha", "jh": "jha", "th": "tha", "dh": "dha",
                  "ph": "pha", "bh": "bha", "chh": "chha"}
_DEVA = {"अ": "a", "आ": "aa", "इ": "i", "ई": "ii", "उ": "u", "ऊ": "uu", "ऋ": "ri", "ॠ": "rii", "ए": "e", "ऐ": "ai",
         "ओ": "o", "औ": "au", "क": "ka", "ख": "kha", "ग": "ga", "घ": "gha", "ङ": "nga", "च": "cha", "छ": "chha",
         "ज": "ja", "झ": "jha", "ञ": "nya", "ट": "tta", "ठ": "ttha", "ड": "dda", "ढ": "ddha", "ण": "nna",
         "त": "ta", "थ": "tha", "द": "da", "ध": "dha", "न": "na", "प": "pa", "फ": "pha", "ब": "ba", "भ": "bha",
         "म": "ma", "य": "ya", "र": "ra", "ल": "la", "व": "va", "श": "sha", "ष": "sha", "स": "sa", "ह": "ha"}


def _normalize_letter(text: str) -> str:
    """Roman/Devanagari first syllable -> canonical form ('ka', 'kha', 'aa', 'tta' ...)."""
    t = text.strip()
    if not t:
        raise A.PrashnaError("Give the first letter or syllable uttered by the querist.")
    if t[0] in _DEVA:
        return _DEVA[t[0]]
    t = t.lower()
    for k in sorted(_ROMAN_ALIASES, key=len, reverse=True):
        if t.startswith(k):
            t = _ROMAN_ALIASES[k] + t[len(k):]
            break
    return t


_CONS_STEMS = sorted({L[:-1] for _n, _p, letters, _s in _VARGAS for L in letters} | {"y", "r", "l", "v", "sh", "s", "h"},
                     key=len, reverse=True)
_VOWEL_TAILS = {"", "a", "aa", "i", "ii", "u", "uu", "e", "ai", "o", "au", "ri", "rii"}


def _letter_class(sy: str) -> dict[str, Any]:
    """Classify a normalised syllable (e.g. 'ma', 'kha', 'khi', 'i') by varga, planet and Prasna Marga sign."""
    for v, sign in _VOWELS:
        if sy == v:
            return {"kind": "vowel", "varga": "a-varga (vowels)", "planet": "Sun", "position": None,
                    "pm_sign": sign, "letter": v}
    # consonant + optional vowel sign: find the longest consonant stem
    stem = None
    for st in _CONS_STEMS:
        if sy.startswith(st) and sy[len(st):] in _VOWEL_TAILS:
            stem = st
            break
    if stem is None:
        raise A.PrashnaError(f"Could not classify '{sy}'. Use roman syllables such as ka, kha, ma, sa, i, e or a "
                             "Devanagari letter.")
    base = stem + "a"
    for vname, planet, letters, _signs in _VARGAS:
        if base in letters:
            i = letters.index(base)
            sign = _PM_CONS_SIGN[letters[4]] if i == 4 else _PM_CONS_SIGN[letters[0]]  # intervening -> first letter
            return {"kind": "consonant", "varga": vname, "planet": planet, "position": i + 1, "pm_sign": sign,
                    "letter": base}
    if base == "ya":
        return {"kind": "consonant", "varga": "ya-varga", "planet": "Moon", "position": 1, "pm_sign": 10, "letter": "ya"}
    if base == "ra":
        return {"kind": "consonant", "varga": "ya-varga", "planet": "Moon", "position": 2, "pm_sign": 11, "letter": "ra"}
    return {"kind": "consonant", "varga": "ya-varga (semivowels/sibilants)", "planet": "Moon", "position": None,
            "pm_sign": None, "letter": base}


def pranakshara(letter: str, udaya_sign: Optional[int] = None) -> dict[str, Any]:
    """First letter uttered (or first letter of the messenger's message / the house name) -> Lagna and planet.

    Method A (Prasna Marga): 12 vowels = the 12 signs from Aries; the consonants ka, nga, cha, nya, tta, nna, ta, na,
    pa, ma, ya, ra = the 12 signs; the intervening letters of a varga go with the first letter of the varga.
    Method B (Prasna Tantra): seven varga groups belong to Sun (a), Mars (ka), Venus (cha), Mercury (tta),
    Jupiter (ta), Saturn (pa), Moon (ya); 1st/3rd/5th letters give the odd sign of the planet, 2nd/4th the even sign;
    for Sun and Moon use the ascendant. A benefic varga planet means 'good', a malefic one 'bad'.
    """
    sy = _normalize_letter(letter)
    info = _letter_class(sy)
    planet = info["planet"]
    benefic = planet in ("Jupiter", "Venus", "Mercury", "Moon")
    # Method B sign
    tantra_sign: Optional[int] = None
    tantra_note = ""
    if planet in ("Sun", "Moon"):
        tantra_note = "Sun/Moon own one sign each: no odd/even choice; read from the ascendant (Prasna Tantra)."
        tantra_sign = udaya_sign
    else:
        odd, even = next((v[3] for v in _VARGAS if v[1] == planet))
        pos = info["position"] or 1
        tantra_sign = odd if pos % 2 == 1 else even
        tantra_note = (f"letter number {pos} in its group is {'odd' if pos % 2 else 'even'} -> "
                       f"{'odd' if pos % 2 else 'even'} sign of {planet}")
    return {
        "letter": letter, "normalised": sy, "varga": info["varga"], "varga_planet": planet,
        "varga_planet_nature": "benefic (good indication)" if benefic else "malefic (bad indication)",
        "prasna_marga_sign": D.SIGN_NAMES[info["pm_sign"]] if info["pm_sign"] is not None else None,
        "prasna_marga_sign_index": info["pm_sign"],
        "prasna_tantra_sign": D.SIGN_NAMES[tantra_sign] if tantra_sign is not None else None,
        "prasna_tantra_sign_index": tantra_sign, "prasna_tantra_note": tantra_note,
        "use": "Treat the chosen sign as the Arudha (Lagna) of the question (Prasna Marga: 'Take the first letter and "
               "fix the Lagna'); place the planets as on that day.",
        "caveat": ("La, va, sha, sa, ha are not assigned a sign in the passage of Prasna Marga used here; use Method B "
                   "or the Udaya Lagna for them." if info["pm_sign"] is None else ""),
    }


# ------------------------------------------------------------------------------------ Ashtamangala numbers
AYA = {1: ("Dhwaja", "Sun", "East", "Garuda", "banner"), 2: ("Dhuma", "Mars", "South-East", "Cat", "smoke"),
       3: ("Simha", "Jupiter", "South", "Lion", "lion"), 4: ("Shwana", "Mercury", "South-West", "Dog", "dog"),
       5: ("Vrishabha", "Venus", "West", "Serpent", "bull/ox"), 6: ("Khara", "Saturn", "North-West", "Mouse", "donkey"),
       7: ("Gaja", "Moon", "North", "Elephant", "elephant"), 8: ("Dhwanksha", "Rahu", "North-East", "Hare", "crow")}


def ashtamangala_number(piles: list[int]) -> dict[str, Any]:
    """Ashtamangala number from the cowrie piles: for each pile take the remainder mod 8 (0 -> 8).

    Three digits (past, present, future); digit -> planet 1 Sun, 2 Mars, 3 Jupiter, 4 Mercury, 5 Venus, 6 Saturn,
    7 Moon, 8 Rahu; odd digits are favourable, even digits unfavourable. The 'Aya' symbols and their directions are
    the Dhwajadi ayas of Prasna Marga ch. VII (extract by Raman); symbol/animal columns follow that extract."""
    if len(piles) not in (3, 5):
        raise A.PrashnaError("Give the cowrie count of each pile: 3 piles (past, present, future).")
    digits = [(p % 8) or 8 for p in piles]
    rows = []
    labels = ["past", "present", "future"] if len(digits) == 3 else [f"pile {i+1}" for i in range(len(digits))]
    for lab, d in zip(labels, digits):
        nm, planet, direction, animal, sym = AYA[d]
        rows.append({"position": lab, "digit": d, "planet": planet, "aya": nm, "aya_direction": direction,
                     "animal_symbol": animal, "parity": "odd (favourable)" if d % 2 else "even (unfavourable)"})
    odd = sum(1 for d in digits if d % 2)
    return {"ashtamangala_number": "".join(map(str, digits)), "digits": rows,
            "favourable_digits": odd, "of": len(digits),
            "reading": ("all odd: auspicious" if odd == len(digits) else
                        "all even: evil threatens (Prasna Marga extract: 'if all the root numbers are even, evil befall')"
                        if odd == 0 else "mixed: judge each time-slot by its digit"),
            "note": "Past/present/future from left to right (Wikipedia citing S. Dasa's account of a Deva Prashna); "
                    "the odd=good/even=bad rule is a generalisation; the planet's own condition in the chart refines it."}


def root_number_reckoning(n: int) -> dict[str, Any]:
    """'Prediction through numbers' (extract from Prasna Marga): the root number divided by 30, 27, 7 and 12 gives
    tithi, nakshatra, weekday and month/sign (remainder 0 -> the divisor)."""
    if n < 1:
        raise A.PrashnaError("n must be >= 1")
    t, k, w, r = n % 30 or 30, n % 27 or 27, n % 7 or 7, n % 12 or 12
    return {"root_number": n, "tithi_number": t, "nakshatra": D.NAKSHATRAS[k - 1], "weekday_number": w,
            "weekday_from_sunday": D.WEEKDAY_NAMES[w - 1], "month_or_sign_number": r,
            "sign": D.SIGN_NAMES[r - 1],
            "caveat": "Reported in a forum extract of Prasna Marga's numerical chapter; the interpretation of each "
                      "remainder (what it dates or names) depends on the question and is not fixed here."}


# ------------------------------------------------------------------------------------ multiple questions
def multi_question_signs(ch: A.Chart) -> list[dict[str, Any]]:
    """Prasna Tantra: 1st question from the ascendant, 2nd from the Moon's sign, 3rd the Sun's, 4th Jupiter's,
    5th the sign of the stronger of Mercury or Venus (6th, in some texts, the weaker)."""
    s_m = A.strength(ch, "Mercury")["score"]
    s_v = A.strength(ch, "Venus")["score"]
    strong, weak = ("Mercury", "Venus") if s_m >= s_v else ("Venus", "Mercury")
    rows = [{"question": 1, "from": "Ascendant", "sign": ch.lagna_sign},
            {"question": 2, "from": "Moon", "sign": ch.p("Moon").sign},
            {"question": 3, "from": "Sun", "sign": ch.p("Sun").sign},
            {"question": 4, "from": "Jupiter", "sign": ch.p("Jupiter").sign},
            {"question": 5, "from": f"{strong} (the stronger of Mercury/Venus)", "sign": ch.p(strong).sign},
            {"question": 6, "from": f"{weak} (the weaker; some texts)", "sign": ch.p(weak).sign}]
    for r in rows:
        r["sign_name"] = D.SIGN_NAMES[r["sign"]]
    return rows


# ------------------------------------------------------------------------------------ Udaya / Arudha relation
def udaya_arudha_relation(udaya: int, arudha: int) -> dict[str, Any]:
    """Nav-Ratnamala (and Prasna Marga): if the Udaya Lagna and Arudha are the same, or the Arudha is 4th, 5th, 9th
    or 10th from the Udaya (or the Udaya is 4th/5th/9th/10th from the Arudha), the task is accomplished."""
    a_from_u = D.count_from(udaya, arudha)
    u_from_a = D.count_from(arudha, udaya)
    good = {1, 4, 5, 9, 10}
    ok = a_from_u in good or u_from_a in good
    return {"arudha_from_udaya": a_from_u, "udaya_from_arudha": u_from_a, "favourable": ok,
            "reading": ("Udaya and Arudha support each other (same sign or 4/5/9/10): the matter is accomplished."
                        if ok else "No 1/4/5/9/10 relation between Udaya and Arudha: the matter needs effort, or the "
                        "two lagnas pull in different directions; judge from the stronger of the two."),
            "source": "Nav-Ratnamala (quoted at sourcelibrary.org); Prasna Marga on Arudha vs Udaya"}


def sign_strength(ch: A.Chart, sign: int) -> dict[str, Any]:
    """How strong is a sign as a lagna? Lord's strength + benefic/malefic occupants and aspects."""
    lord = D.SIGN_LORDS[sign]
    sc = A.strength(ch, lord)["score"]
    occ = [n for n, b in ch.planets.items() if b.sign == sign]
    asp = A.aspects_on_sign(ch, sign)
    ben = [n for n in occ if A.is_benefic(ch, n) and n not in ("Rahu", "Ketu")]
    mal = [n for n in occ if n in D.MALEFICS]
    bena = [n for n in asp if A.is_benefic(ch, n) and n not in ("Rahu", "Ketu")]
    mala = [n for n in asp if n in D.MALEFICS]
    score = sc + len(ben) + 0.5 * len(bena) - len(mal) - 0.5 * len(mala)
    return {"sign": D.SIGN_NAMES[sign], "lord": lord, "lord_strength": sc, "benefic_occupants": ben,
            "malefic_occupants": mal, "benefic_aspects": bena, "malefic_aspects": mala, "score": round(score, 2)}


def six_rasis(ch: A.Chart, arudha_sign: Optional[int], touched_sign: Optional[int] = None) -> dict[str, Any]:
    """The rasis Prasna Marga says to examine in Prasna Kriya: Arudha, Lagna, Navamsa Lagna, Chatra, Sprishtanga
    (and Jaama, not computed here)."""
    udaya = ch.lagna_sign
    out: dict[str, Any] = {"lagna": D.SIGN_NAMES[udaya], "navamsa_lagna": D.SIGN_NAMES[A.navamsa_sign(ch.lagna)]}
    sun = ch.p("Sun").sign
    if arudha_sign is not None:
        out["arudha"] = D.SIGN_NAMES[arudha_sign]
        out["chatra_for_arudha"] = chatra_rasi(arudha_sign, udaya, sun)
        out["relation"] = udaya_arudha_relation(udaya, arudha_sign)
        su, sa = sign_strength(ch, udaya), sign_strength(ch, arudha_sign)
        out["stronger_reference"] = {"udaya": su, "arudha": sa,
                                     "use": "Arudha" if sa["score"] >= su["score"] else "Udaya Lagna",
                                     "rule": "Chatra is taken only when Arudha is stronger than the Udaya; otherwise "
                                             "the navamsa of the Udaya is the Chatra."}
    out["chatra_for_udaya"] = {"chatra_sign": D.SIGN_NAMES[A.navamsa_sign(ch.lagna)],
                               "rule": "Chatra of the Udaya Lagna is its own navamsa sign."}
    if touched_sign is not None:
        out["sprishtanga"] = D.SIGN_NAMES[touched_sign]
    out["jaama"] = "not computed (algorithm for Jaama Rasi not verified)"
    return out
