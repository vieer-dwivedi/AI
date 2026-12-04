"""Rule engine from Neelakantha's Prasna Tantra (Tajika-based classical Prashna), as translated by B.V. Raman.

Each rule is a small predicate over the chart. Rules are PARAPHRASED (not quoted) and cite the section of the text
('Bhava Prasna' = chapter 2, 'Vishesha Prasna' = chapter 3, 'Prakirnaka' = chapter 4) with the stanza range where known.
Tajika conventions are used throughout: Ithasala = applying yoga (Muthasila), Easarapha = separating, aspects by sign
(friendly 3/11 and 5/9, hostile 4/10 and 7), 'lord of the Lagna' = the querist, 'significator' = lord of the house of the
matter. Gender of planets: Sun, Mars, Jupiter male; Moon, Venus female; Mercury, Saturn neuter.

A fired rule means the chart satisfies the stated combination; it is not a verdict. Combine several, weigh the Moon, and
respect the caveats in `get_limitations`.
"""

from __future__ import annotations

from typing import Any, Callable, Optional

import astro as A
import data as D
import tajika as T

MALE_P = ("Sun", "Mars", "Jupiter")
FEMALE_P = ("Moon", "Venus")
KENDRA = D.KENDRA
SEVEN = D.SEVEN


class C:
    """Chart context with the helpers the rules need."""

    def __init__(self, ch: A.Chart, karya: int = 11, rule: str = "half_sum", ref: Optional[int] = None):
        self.ch, self.karya, self.rule = ch, karya, rule
        self.ref = ch.lagna_sign if ref is None else ref
        self._pair: dict[tuple[str, str], dict[str, Any]] = {}

    # --- basics
    def lord(self, h: int) -> str:
        return D.SIGN_LORDS[(self.ref + h - 1) % 12]

    @property
    def L(self) -> str:
        return self.lord(1)

    @property
    def K(self) -> str:
        return self.lord(self.karya)

    @property
    def moon(self) -> A.Body:
        return self.ch.p("Moon")

    def sign(self, p: str) -> int:
        return self.ch.p(p).sign

    def hs(self, p: str) -> int:
        return D.house_of(self.ch.p(p).sign, self.ref)

    def hsign(self, h: int) -> int:
        return (self.ref + h - 1) % 12

    def occ(self, h: int) -> list[str]:
        return [n for n, b in self.ch.planets.items() if D.house_of(b.sign, self.ref) == h]

    def occ_in(self, houses: list[int]) -> list[str]:
        return [n for n, b in self.ch.planets.items() if D.house_of(b.sign, self.ref) in houses]

    # --- nature
    def ben(self, p: str) -> bool:
        if p in ("Jupiter", "Venus"):
            return True
        if p == "Mercury":
            return A.is_benefic(self.ch, "Mercury")
        if p == "Moon":
            return A.ch_moon_waxing(self.ch)
        return False

    def mal(self, p: str) -> bool:
        return p in ("Sun", "Mars", "Saturn", "Rahu", "Ketu") or (p == "Moon" and not A.ch_moon_waxing(self.ch)) or \
            (p == "Mercury" and not A.is_benefic(self.ch, "Mercury"))

    def retro(self, p: str) -> bool:
        return self.ch.p(p).true_retro

    def comb(self, p: str) -> bool:
        return self.ch.p(p).combust

    def strong(self, p: str) -> bool:
        return p in SEVEN and T.strong(self.ch, p)

    def male_sign(self, s: int) -> bool:
        return s % 2 == 0

    # --- Tajika relations
    def pair(self, a: str, b: str) -> dict[str, Any]:
        if (a, b) in self._pair:
            return self._pair[(a, b)]
        if (b, a) in self._pair:
            return self._pair[(b, a)]
        self._pair[(a, b)] = T.pair(self.ch, a, b, self.rule)
        return self._pair[(a, b)]

    def ith(self, a: str, b: str) -> bool:
        return a != b and a in SEVEN and b in SEVEN and self.pair(a, b)["status"] == "ithasala"

    def eas(self, a: str, b: str) -> bool:
        return a != b and a in SEVEN and b in SEVEN and self.pair(a, b)["status"] == "easarapha"

    def asp(self, a: str, b: str) -> bool:
        """a Tajika aspect (not conjunction) between the signs of two planets."""
        return T.tajika_aspect(self.sign(a), self.sign(b))["kind"] in ("friendly", "hostile")

    def touch(self, p: str, h: int) -> bool:
        """planet p is in, or aspects, house h (by Tajika sign aspects)."""
        s = self.hsign(h)
        return self.sign(p) == s or T.tajika_aspect(self.sign(p), s)["kind"] in ("friendly", "hostile")

    def aspects_h(self, p: str, h: int) -> bool:
        return T.tajika_aspect(self.sign(p), self.hsign(h))["kind"] in ("friendly", "hostile")

    def aspectors_of_house(self, h: int) -> list[str]:
        return [n for n in SEVEN if self.aspects_h(n, h) and self.hs(n) != h]

    def aspectors_of(self, p: str) -> list[str]:
        return [n for n in SEVEN if n != p and self.asp(n, p)]

    def ith_with_planets_in(self, p: str, houses: list[int]) -> list[str]:
        return [x for x in self.occ_in(houses) if x != p and self.ith(p, x)]

    def afflicted(self, p: str) -> bool:
        return self.comb(p) or any(self.mal(x) for x in self.aspectors_of(p)) or \
            any(self.mal(x) for x in SEVEN if x != p and self.sign(x) == self.sign(p))

    def hemmed(self, p: str) -> bool:
        s = self.sign(p)
        return any(self.mal(x) for x in self.ch.planets if self.sign(x) == (s - 1) % 12) and \
            any(self.mal(x) for x in self.ch.planets if self.sign(x) == (s + 1) % 12)

    def mode(self, s: Optional[int] = None) -> str:
        return D.SIGN_MODE[self.ref if s is None else s]


# ------------------------------------------------------------------------------------ avasthas (Prasna Tantra Ch.1)
def avasthas(ch: A.Chart, planet: str) -> list[str]:
    """Eight of the ten Tajika planetary states named in Prasna Tantra: Deeptha (exalted), Deena (debilitated), Muditha
    (friend's sign), Swastha (own sign), Suptha (enemy's sign), Mushita (combust), Pariheena (descending towards
    debilitation), Suveerya (ascending towards exaltation). Nipeeditha (defeated in planetary war) and Athiveerya are not
    computed (definitions not verified)."""
    if planet not in D.EXALT:
        return []
    b = ch.p(planet)
    st = b.dignity.get("state")
    out = []
    if st == "exalted":
        out.append("Deeptha")
    elif st == "debilitated":
        out.append("Deena")
    elif st in ("own", "moolatrikona"):
        out.append("Swastha")
    elif st == "friend sign":
        out.append("Muditha")
    elif st == "enemy sign":
        out.append("Suptha")
    if b.combust:
        out.append("Mushita")
    ex = D.EXALT[planet][0] * 30 + D.EXALT[planet][1]
    up = (ex - b.lon) % 360.0
    if st not in ("exalted", "debilitated"):
        out.append("Suveerya" if up < 180.0 else "Pariheena")
    return out


AVASTHA_RESULTS = {
    "Deeptha": "success", "Deena": "sorrow", "Swastha": "fame", "Muditha": "gain of wealth and happiness",
    "Suptha": "sorrow and fear from enemies", "Nipeeditha": "loss of money", "Mushita": "failure and loss",
    "Pariheena": "failure and loss", "Suveerya": "conveyances and gold", "Athiveerya": "political success"}


# ------------------------------------------------------------------------------------ rule registry
RULES: list[dict[str, Any]] = []


def rule(topic: str, ref: str, text: str, effect: int = 0) -> Callable[[Callable[[C], Any]], Callable[[C], Any]]:
    def deco(fn: Callable[[C], Any]) -> Callable[[C], Any]:
        RULES.append({"id": f"{topic}.{len([r for r in RULES if r['topic'] == topic]) + 1}", "topic": topic, "ref": ref,
                      "text": text, "effect": effect, "fn": fn})
        return fn
    return deco


def _names(x: list[str]) -> str:
    return ", ".join(x)


# ---------------------------------------------------------------- general (Bhava Prasna 1-13; Prakirnaka)
@rule("general", "Bhava Prasna 2", "A benefic in the Lagna (or a head-rising Lagna) promises fulfilment of the wish.", +1)
def _g1(c: C) -> Any:
    ben = [p for p in c.occ(1) if c.ben(p)]
    if ben:
        return f"benefic in the Lagna: {_names(ben)}"
    if D.SIGN_RISING[c.ref] == "shirshodaya":
        return "head-rising (shirshodaya) Lagna"
    return False


@rule("general", "Bhava Prasna 3-4", "Fulfilment is complete when the Lagna lord and the significator aspect each other, or each aspects the other's house, or the Moon aspects both.", +2)
def _g2(c: C) -> Any:
    L, K = c.L, c.K
    if L == K:
        return False
    if c.asp(L, K):
        return "Lagna lord and significator in mutual aspect"
    if c.aspects_h(L, c.karya) and c.aspects_h(K, 1):
        return "each aspects the other's house"
    if c.asp("Moon", L) and c.asp("Moon", K):
        return "the Moon aspects both"
    return False


@rule("general", "Bhava Prasna 5", "If the significator neither aspects the Lagna nor its lord, the wish is not fulfilled.", -2)
def _g3(c: C) -> Any:
    L, K = c.L, c.K
    if L == K:
        return False
    if not (c.touch(K, 1) or c.asp(K, L)):
        return f"{K} (significator) neither occupies/aspects the Lagna nor aspects {L}"
    return False


@rule("general", "Bhava Prasna 8-9", "Planets defeated by malefics, combust, or joined/aspected by malefics give unfavourable results (applies to the Lagna lord and the significator).", -1)
def _g4(c: C) -> Any:
    bad = [p for p in {c.L, c.K} if c.comb(p) or c.afflicted(p)]
    return f"afflicted: {_names(bad)}" if bad else False


@rule("general", "Prakirnaka 5", "The lords of the Lagna and the 11th together (conjunction/aspect/Ithasala) are always beneficial; the Moon's aspect strengthens it.", +1)
def _g5(c: C) -> Any:
    a, b = c.L, c.lord(11)
    if a == b:
        return False
    if c.ith(a, b) or c.asp(a, b) or c.sign(a) == c.sign(b):
        moon = " and the Moon aspects them" if (c.asp("Moon", a) or c.asp("Moon", b)) else ""
        return f"{a} and {b} are linked{moon}"
    return False


@rule("general", "Prakirnaka 8", "The Lagna lord in the 6th makes one's own self the enemy; in the 8th it signals grave danger to the querist's interests or health; in the 12th, continual loss.", -2)
def _g6(c: C) -> Any:
    h = c.hs(c.L)
    return {6: "Lagna lord in the 6th", 8: "Lagna lord in the 8th (grave: use remedies and tact)", 12: "Lagna lord in the 12th"}.get(h, False)


@rule("general", "Prakirnaka 1", "If the lords of the Lagna and the 8th are in the same drekkana, there is gain.", +1)
def _g7(c: C) -> Any:
    a, b = c.L, c.lord(8)
    if a != b and c.sign(a) == c.sign(b) and A.drekkana_sign(c.ch.p(a).lon)[1] == A.drekkana_sign(c.ch.p(b).lon)[1]:
        return f"{a} and {b} share a drekkana"
    return False


@rule("general", "Prakirnaka 6", "When the 10th lord joins or aspects the 9th, or the 11th lord is joined by the lords of the 8th, 10th or 12th, great gain is indicated.", +1)
def _g8(c: C) -> Any:
    if c.lord(10) != c.lord(9) and c.touch(c.lord(10), 9):
        return "10th lord joins/aspects the 9th"
    if any(c.sign(x) == c.sign(c.lord(11)) for x in (c.lord(8), c.lord(10), c.lord(12)) if x != c.lord(11)):
        return "11th lord joined by the lord of the 8th/10th/12th"
    return False


# ---------------------------------------------------------------- finance (Bhava Prasna 6-12)
@rule("finance", "Bhava Prasna 6-8", "Gain of money: the 2nd lord in Ithasala with the Lagna lord or the Moon, or joined/aspected by benefics.", +2)
def _f1(c: C) -> Any:
    l2 = c.lord(2)
    if l2 != c.L and c.ith(c.L, l2):
        return f"Ithasala between the Lagna lord and the 2nd lord {l2}"
    if c.ith("Moon", l2) and l2 != "Moon":
        return "Ithasala between the Moon and the 2nd lord"
    if any(c.ben(x) for x in c.aspectors_of(l2)) or any(c.ben(x) for x in SEVEN if x != l2 and c.sign(x) == c.sign(l2)):
        return "2nd lord joined/aspected by a benefic"
    return False


@rule("finance", "Bhava Prasna 9", "Mercury in the Lagna aspected by the Moon or a malefic: gain, but through trouble.", 0)
def _f2(c: C) -> Any:
    if "Mercury" in c.occ(1) and (c.asp("Moon", "Mercury") or any(c.mal(x) for x in c.aspectors_of("Mercury"))):
        return "Mercury in the Lagna is aspected by the Moon or a malefic"
    return False


@rule("finance", "Bhava Prasna 10", "The Moon, the Lagna lord and the 2nd lord joined or in mutual aspect, in the 2nd, a kendra or a trikona: immediate gain.", +2)
def _f3(c: C) -> Any:
    L, l2 = c.L, c.lord(2)
    if len({L, l2, "Moon"}) < 2:
        return False
    ok = all(c.hs(p) in [2] + KENDRA + [5, 9] for p in {L, l2, "Moon"})
    close = c.sign(L) == c.sign("Moon") == c.sign(l2) or (c.asp(L, "Moon") and c.asp(l2, "Moon"))
    return "Moon, Lagna lord and 2nd lord linked in good houses" if ok and close else False


@rule("finance", "Bhava Prasna 12", "Moon in the 4th or 7th with a benefic in the Lagna, or Jupiter in the Lagna with the Sun in the 10th: money comes quickly.", +1)
def _f4(c: C) -> Any:
    if c.hs("Moon") in (4, 7) and any(c.ben(p) for p in c.occ(1)):
        return "Moon in the 4th/7th and a benefic in the Lagna"
    if "Jupiter" in c.occ(1) and c.hs("Sun") == 10:
        return "Jupiter in the Lagna and the Sun in the 10th"
    return False


@rule("finance", "Bhava Prasna 11", "Malefics in the 2nd: money from a distant place, or with affliction.", 0)
def _f5(c: C) -> Any:
    m = [p for p in c.occ(2) if c.mal(p)]
    return f"malefics in the 2nd: {_names(m)}" if m else False


# ---------------------------------------------------------------- siblings (Bhava Prasna 13-16)
@rule("siblings", "Bhava Prasna 13-14", "Brothers prosper if the 3rd lord aspects the 3rd house, or the 3rd house/lord is aspected by benefics.", +1)
def _s1(c: C) -> Any:
    l3 = c.lord(3)
    if c.aspects_h(l3, 3) or any(c.ben(x) for x in c.aspectors_of_house(3)) or any(c.ben(x) for x in c.aspectors_of(l3)):
        return "3rd house/lord supported"
    return False


@rule("siblings", "Bhava Prasna 15", "The 3rd lord in the 6th in Ithasala with the 6th lord, or the 6th lord in the 3rd, or the 3rd lord afflicted: the brother suffers; if the 3rd lord is combust the trouble is serious.", -2)
def _s2(c: C) -> Any:
    l3 = c.lord(3)
    if c.comb(l3):
        return "3rd lord combust: serious trouble"
    if c.hs(l3) == 6 and l3 != c.lord(6) and c.ith(l3, c.lord(6)):
        return "3rd lord in the 6th with Ithasala to the 6th lord"
    if c.hs(c.lord(6)) == 3 or any(c.mal(x) for x in c.aspectors_of(l3)):
        return "3rd lord/6th lord placement or affliction"
    return False


@rule("general", "Bhava Prasna 16", "A house whose lord falls in the 6th or the 8th suffers in its significations.", -1)
def _s3(c: C) -> Any:
    bad = [f"house {h} (lord {c.lord(h)} in {c.hs(c.lord(h))})" for h in range(1, 13) if c.hs(c.lord(h)) in (6, 8) and h not in (6, 8)]
    return _names(bad) if bad else False


# ---------------------------------------------------------------- land and cultivation (Bhava Prasna 17-24)
@rule("land", "Bhava Prasna 17-18", "Land is gained if the Lagna lord is in Ithasala with the Moon in the 4th, or sits in its own house; affliction by malefics gives the contrary.", +2)
def _l1(c: C) -> Any:
    if c.hs("Moon") == 4 and c.ith(c.L, "Moon"):
        return "Ithasala between the Lagna lord and the Moon in the 4th"
    if c.sign(c.L) in D.OWN.get(c.L, []):
        return "Lagna lord in its own sign"
    return False


@rule("land", "Bhava Prasna 19-24", "Cultivation (Lagna = cultivator, 4th = land, 7th = tilling, 10th = crop): a benefic in the Lagna profits the cultivator; a malefic there brings loss by theft; malefic in the 4th: he gives the land up; benefic in the 7th: cultivation succeeds; the 10th lord in the 10th aspected by benefics: a good crop; malefic in the 10th: no benefit despite yield.", 0)
def _l2(c: C) -> Any:
    out = []
    if any(c.ben(p) for p in c.occ(1)):
        out.append("benefic in the Lagna (profit)")
    if any(c.mal(p) for p in c.occ(1)):
        out.append("malefic in the Lagna (loss by theft)")
    if any(c.mal(p) for p in c.occ(4)):
        out.append("malefic in the 4th (the land will be given up)")
    if any(c.ben(p) for p in c.occ(7)):
        out.append("benefic in the 7th (cultivation succeeds)")
    if c.hs(c.lord(10)) == 10 and any(c.ben(x) for x in c.aspectors_of(c.lord(10))):
        out.append("10th lord in the 10th, aspected by benefics (good crop)")
    if any(c.mal(p) for p in c.occ(10)):
        out.append("malefic in the 10th (no benefit)")
    return "; ".join(out) if out else False


# ---------------------------------------------------------------- children and pregnancy (Bhava Prasna 25-45; Vishesha 115-126)
@rule("children", "Bhava Prasna 25-26", "Children come if the Lagna lord or the Moon is in Ithasala with the 5th lord.", +2)
def _c1(c: C) -> Any:
    l5 = c.lord(5)
    if l5 != c.L and c.ith(c.L, l5):
        return "Ithasala between the Lagna lord and the 5th lord"
    if l5 != "Moon" and c.ith("Moon", l5):
        return "Ithasala between the Moon and the 5th lord"
    return False


@rule("children", "Bhava Prasna 27", "Early issue: the 5th lord in the Lagna while the Lagna lord and the Moon are in the 5th.", +2)
def _c2(c: C) -> Any:
    return "5th lord in the Lagna; Lagna lord and Moon in the 5th" if c.hs(c.lord(5)) == 1 and c.hs(c.L) == 5 and c.hs("Moon") == 5 else False


@rule("children", "Bhava Prasna 28-29", "Sex of the child: the Lagna and the 5th lord in male signs, or the Moon in a male sign in Ithasala with a male planet, indicate a boy; female signs and a female planet a girl.", 0)
def _c3(c: C) -> Any:
    male = sum([c.male_sign(c.ref), c.male_sign(c.sign(c.lord(5)))])
    mm = c.male_sign(c.sign("Moon")) and any(c.ith("Moon", p) for p in MALE_P)
    fm = (not c.male_sign(c.sign("Moon"))) and any(c.ith("Moon", p) for p in FEMALE_P)
    hint = "boy" if male == 2 or mm else "girl" if male == 0 or fm else "mixed"
    return f"indication: {hint} (Lagna/5th lord in male signs: {male}/2; Moon-Ithasala male:{mm} female:{fm})"


@rule("children", "Bhava Prasna 30", "If the query is asked after midday with the Moon behind the Sun, a girl; if the hora lord is a male planet in a male sign, a boy.", 0)
def _c4(c: C) -> Any:
    ch = c.ch
    after_noon = ch.local.hour >= 12
    waning = not A.ch_moon_waxing(ch)
    hora = A.hora_lord(ch)
    if after_noon and waning:
        return "query after midday with a waning Moon: a girl"
    if hora and hora["lord"] in MALE_P and c.male_sign(c.sign(hora["lord"])):
        return f"hora lord {hora['lord']} is a male planet in a male sign: a boy"
    return False


@rule("children", "Bhava Prasna 31-33", "Pregnancy is indicated when the lords of the Lagna and of the Moon's sign are in the 5th; it is absent when the Moon or the Lagna lord is in an apoklima in Ithasala with the Lagna or 5th lord.", 0)
def _c5(c: C) -> Any:
    moon_lord = D.SIGN_LORDS[c.sign("Moon")]
    if c.hs(c.L) == 5 and c.hs(moon_lord) == 5:
        return "pregnancy indicated: Lagna lord and the Moon's sign lord are in the 5th"
    if c.hs("Moon") in D.APOKLIMA and (c.ith("Moon", c.L) or c.ith("Moon", c.lord(5))):
        return "Moon in an apoklima linked to the Lagna/5th lord: no conception yet"
    return False


@rule("children", "Bhava Prasna 34-35", "Miscarriage: a movable Lagna with a malefic in it in Ithasala with a waning Moon, or the Lagna lord/Moon in a movable Lagna in Ithasala with a retrograde planet.", -2)
def _c6(c: C) -> Any:
    if c.mode() == "movable" and any(c.mal(p) and c.ith(p, "Moon") for p in c.occ(1) if p in SEVEN) and not A.ch_moon_waxing(c.ch):
        return "movable Lagna with a malefic in Ithasala with the waning Moon"
    if c.mode() == "movable" and any(c.retro(p) and (c.ith(c.L, p) or c.ith("Moon", p)) for p in SEVEN):
        return "movable Lagna; Lagna lord/Moon in Ithasala with a retrograde planet"
    return False


@rule("children", "Bhava Prasna 36", "Time of delivery: the navamsas of the Lagna still to rise count the months, the degrees left in the ruling navamsa the days.", 0)
def _c7(c: C) -> Any:
    d = A.deg_in_sign(c.ch.lagna)
    idx = int(d // (30 / 9))
    left_nav = 8 - idx
    deg_left = (idx + 1) * (30 / 9) - d
    return f"{left_nav} full navamsa(s) remain after the current one and {deg_left:.1f}° of the current one remain: about {left_nav} month(s) and {deg_left:.0f} day(s) (reading of the rule)"


@rule("children", "Bhava Prasna 37-38", "Child in the womb: the 12th lord in a kendra, joined/aspected by benefics, or the Moon in the 12th with benefics in the bright half: it thrives; a combust malefic 12th lord, or one in an apoklima without benefics: concern.", 0)
def _c8(c: C) -> Any:
    l12 = c.lord(12)
    if c.hs(l12) in KENDRA and any(c.ben(x) for x in c.aspectors_of(l12)):
        return "12th lord in a kendra with benefic aspect: the child thrives"
    if c.hs("Moon") == 12 and A.ch_moon_waxing(c.ch) and any(c.ben(p) for p in c.occ(12) if p != "Moon"):
        return "waxing Moon with benefics in the 12th: the child thrives"
    if c.mal(l12) and (c.comb(l12) or (c.hs(l12) in D.APOKLIMA and not any(c.ben(x) for x in c.aspectors_of(l12)))):
        return "12th lord afflicted: grave concern for the child"
    return False


@rule("children", "Vishesha 115-126", "Children are denied when the Lagna lord and the 5th lord have no mutual link, or the 5th lord is in Ithasala with malefics; the 5th in Taurus, Leo, Virgo or Scorpio with malefics gives few.", -1)
def _c9(c: C) -> Any:
    l5 = c.lord(5)
    if l5 != c.L and not (c.asp(c.L, l5) or c.ith(c.L, l5) or c.sign(c.L) == c.sign(l5)):
        return "no mutual link between the Lagna lord and the 5th lord"
    if l5 in SEVEN and any(c.mal(p) and c.ith(l5, p) for p in SEVEN if p != l5):
        return "5th lord in Ithasala with a malefic"
    if c.hsign(5) in (1, 4, 5, 7) and any(c.mal(p) for p in c.occ(5)):
        return "5th sign Taurus/Leo/Virgo/Scorpio with a malefic: few children"
    return False


@rule("children", "Vishesha 116-125", "A dual Lagna with benefics may give twins; Saturn in a male place gives sons.", 0)
def _c10(c: C) -> Any:
    out = []
    if c.mode() == "dual" and any(c.ben(p) for p in c.occ(1)):
        out.append("dual Lagna with a benefic: twins possible")
    if c.male_sign(c.sign("Saturn")) and c.hs("Saturn") in (1, 5):
        out.append("Saturn in a male sign in the 1st/5th: sons")
    return "; ".join(out) if out else False


# ---------------------------------------------------------------- disease (Bhava Prasna 44-67)
@rule("disease", "Bhava Prasna 44", "In Prasna Tantra's scheme the Lagna is the physician, the 7th the disease, the 10th the patient and the 4th the medicine; malefics in the Lagna, 7th or 4th hinder cure, malefics in the 10th are the patient's own fault, and benefics there help.", 0)
def _d1(c: C) -> Any:
    out = []
    for h, who in ((1, "physician"), (7, "disease"), (10, "patient"), (4, "medicine")):
        m = [p for p in c.occ(h) if c.mal(p)]
        b = [p for p in c.occ(h) if c.ben(p)]
        if m:
            out.append(f"malefic in {h} ({who}): {_names(m)}")
        if b:
            out.append(f"benefic in {h} ({who}): {_names(b)}")
    return "; ".join(out) if out else False


@rule("disease", "Bhava Prasna 45-46", "The disease is destroyed when the Lagna lord and the Moon are in Ithasala with benefics.", +2)
def _d2(c: C) -> Any:
    ok = [p for p in SEVEN if c.ben(p) and p != "Moon" and (c.ith(c.L, p) or c.ith("Moon", p))]
    return f"Lagna lord/Moon in Ithasala with benefic(s) {_names(ok)}" if ok else False


@rule("disease", "Bhava Prasna 47", "Retrograde lords in the disease combinations signal relapse; retrograde planets in kendras in Ithasala with the Moon signal danger.", -1)
def _d3(c: C) -> Any:
    r = [p for p in SEVEN if c.retro(p) and c.hs(p) in KENDRA and c.ith("Moon", p)]
    if r:
        return f"retrograde {_names(r)} in a kendra in Ithasala with the Moon"
    if c.retro(c.L) or c.retro(c.lord(6)):
        return "retrograde Lagna lord or 6th lord: relapse"
    return False


@rule("disease", "Bhava Prasna 48-51", "Grave-danger combinations (read with great tact): the 8th lord in the Lagna; the Lagna lord or 8th lord in the 8th from the Moon; the Lagna lord in Ithasala with a combust or retrograde planet; the Lagna lord and 8th lord in kendras in Ithasala.", -3)
def _d4(c: C) -> Any:
    L, l8 = c.L, c.lord(8)
    out = []
    if c.hs(l8) == 1:
        out.append("8th lord in the Lagna")
    if D.house_of(c.sign(L), c.sign("Moon")) == 8 or D.house_of(c.sign(l8), c.sign("Moon")) == 8:
        out.append("Lagna lord or 8th lord in the 8th from the Moon")
    if any(c.ith(L, p) and (c.comb(p) or c.retro(p)) for p in SEVEN if p != L):
        out.append("Lagna lord in Ithasala with a combust/retrograde planet")
    if L != l8 and c.ith(L, l8) and c.hs(L) in KENDRA and c.hs(l8) in KENDRA:
        out.append("Lagna lord and 8th lord in kendras in Ithasala")
    return ("; ".join(out) + " (classical grave indication: handle with tact and prayer, never as a pronouncement)") if out else False


@rule("disease", "Bhava Prasna 52-55", "Course of the illness by the Lagna: a movable Lagna gives apparent recovery then relapse, a fixed Lagna the disease as suspected, a dual Lagna a different disease; the Sun's dwadashamsa on the Lagna is grave.", 0)
def _d5(c: C) -> Any:
    out = [{"movable": "movable Lagna: apparent recovery, later relapse", "fixed": "fixed Lagna: the disease is as suspected",
            "dual": "dual Lagna: a disease other than the one suspected"}[c.mode()]]
    if D.SIGN_LORDS[A.dwadashamsa_sign(c.ch.lagna)] == "Sun":
        out.append("the dwadashamsa of the Lagna is the Sun's (grave)")
    return "; ".join(out)


@rule("disease", "Vishesha 56-62", "Early recovery: a strong Moon aspected by benefics; a benefic Lagna lord strong in a kendra; benefics in the 3rd, 6th, 9th, 11th. Slow recovery or danger: the 6th lord in the Lagna with the Moon aspected by malefics; the Moon in the 4th/8th hemmed by malefics; the Moon in the Lagna with the Sun in the 7th.", 0)
def _d6(c: C) -> Any:
    out = []
    if c.strong("Moon") and any(c.ben(x) for x in c.aspectors_of("Moon")):
        out.append("+ strong Moon aspected by benefics")
    if c.ben(c.L) and c.hs(c.L) in KENDRA and c.strong(c.L):
        out.append("+ strong benefic Lagna lord in a kendra")
    ben_in = [p for p in c.occ_in([3, 6, 9, 11]) if c.ben(p)]
    if ben_in:
        out.append(f"+ benefics in 3/6/9/11: {_names(ben_in)}")
    if c.hs(c.lord(6)) == 1 and any(c.mal(x) for x in c.aspectors_of("Moon")):
        out.append("- 6th lord in the Lagna and the Moon aspected by malefics")
    if c.hs("Moon") in (4, 8) and c.hemmed("Moon"):
        out.append("- Moon in the 4th/8th hemmed between malefics")
    if c.hs("Moon") == 1 and c.hs("Sun") == 7:
        out.append("- Moon in the Lagna and the Sun in the 7th")
    return "; ".join(out) if out else False


@rule("disease", "Vishesha 63", "Malefics in the apoklimas (3, 6, 9, 12): a hereditary disease, or one caused by water or weapons.", -1)
def _d7(c: C) -> Any:
    m = [p for p in c.occ_in(D.APOKLIMA) if c.mal(p)]
    return f"malefics in apoklimas: {_names(m)}" if m else False


# ---------------------------------------------------------------- service / servants (Bhava Prasna 56-75)
@rule("service", "Bhava Prasna 56-58", "No change of master if the Lagna lord is in a kendra and not in Ithasala with the 6th or 12th lord; a change if it is retrograde in Ithasala with a planet in the 3rd or 9th.", 0)
def _sv1(c: C) -> Any:
    L = c.L
    if c.hs(L) in KENDRA and not (c.ith(L, c.lord(6)) or c.ith(L, c.lord(12))):
        return "Lagna lord in a kendra without Ithasala to the 6th/12th lord: no change of master"
    if c.retro(L) and c.ith_with_planets_in(L, [3, 9]):
        return "retrograde Lagna lord in Ithasala with a planet in the 3rd/9th: a new master"
    return False


@rule("service", "Bhava Prasna 59-60", "Employment is safe if the Lagna lord forms Kamboola with the Moon; a better master comes if the 7th lord does so.", +2)
def _sv2(c: C) -> Any:
    if c.ith(c.L, "Moon"):
        return "Lagna lord in Ithasala with the Moon"
    if c.ith(c.lord(7), "Moon"):
        return "7th lord in Ithasala with the Moon: a better master"
    return False


@rule("service", "Bhava Prasna 61", "A servant or cattle is gained if the Lagna lord and the Moon are in the 6th, or the Lagna lord is in Ithasala with the 6th lord, or the 6th lord is in the Lagna.", +1)
def _sv3(c: C) -> Any:
    if c.hs(c.L) == 6 and c.hs("Moon") == 6:
        return "Lagna lord and Moon in the 6th"
    if c.L != c.lord(6) and c.ith(c.L, c.lord(6)):
        return "Ithasala between the Lagna lord and the 6th lord"
    if c.hs(c.lord(6)) == 1:
        return "6th lord in the Lagna"
    return False


# ---------------------------------------------------------------- marriage (Bhava Prasna 62-84)
@rule("marriage", "Bhava Prasna 62-63", "Marriage takes place if the Lagna lord and the 7th lord are in Ithasala, or the Moon is in Ithasala with the 7th lord; it fails if Easarapha intervenes.", +2)
def _m1(c: C) -> Any:
    L, l7 = c.L, c.lord(7)
    if L != l7 and c.ith(L, l7):
        return "Ithasala between the Lagna lord and the 7th lord"
    if l7 != "Moon" and c.ith("Moon", l7):
        return "Ithasala between the Moon and the 7th lord"
    if L != l7 and c.eas(L, l7):
        return "Easarapha between the Lagna lord and the 7th lord (the moment is passing)"
    return False


@rule("marriage", "Bhava Prasna 64-66", "A benefic in the 7th, or the 7th lord strong and aspected by benefics, favours a good partner; malefics in the 7th spoil it.", 0)
def _m2(c: C) -> Any:
    out = []
    b = [p for p in c.occ(7) if c.ben(p)]
    m = [p for p in c.occ(7) if c.mal(p)]
    if b:
        out.append(f"+ benefic in the 7th: {_names(b)}")
    if m:
        out.append(f"- malefic in the 7th: {_names(m)}")
    if c.strong(c.lord(7)) and any(c.ben(x) for x in c.aspectors_of(c.lord(7))):
        out.append("+ strong 7th lord aspected by benefics")
    return "; ".join(out) if out else False


@rule("marriage", "Bhava Prasna 70-78", "Delay or obstruction: the 7th lord combust or retrograde; Mars or Saturn in the 7th; the Lagna lord or Moon in the 6th/8th/12th.", -1)
def _m3(c: C) -> Any:
    l7 = c.lord(7)
    out = []
    if c.comb(l7):
        out.append("7th lord combust")
    if c.retro(l7):
        out.append("7th lord retrograde")
    if any(p in ("Mars", "Saturn") for p in c.occ(7)):
        out.append("Mars/Saturn in the 7th")
    if c.hs(c.L) in D.DUSTHANA or c.hs("Moon") in D.DUSTHANA:
        out.append("Lagna lord or Moon in a dusthana")
    return "; ".join(out) if out else False


# ---------------------------------------------------------------- war, dispute, victory (Bhava Prasna 85-94; Vishesha 36-55; 153-156)
@rule("victory", "Bhava Prasna 85-87", "In contest the Lagna is the querist and the 7th the opponent: victory to the side whose lord is in Ithasala with the Moon or in a kendra aspected by benefics.", 0)
def _v1(c: C) -> Any:
    L, l7 = c.L, c.lord(7)
    a = c.ith(L, "Moon") or (c.hs(L) in KENDRA and any(c.ben(x) for x in c.aspectors_of(L)))
    b = c.ith(l7, "Moon") or (c.hs(l7) in KENDRA and any(c.ben(x) for x in c.aspectors_of(l7)))
    if a and not b:
        return "the querist's side (Lagna lord) is favoured"
    if b and not a:
        return "the opponent (7th lord) is favoured"
    return "both sides favoured by these tests" if (a and b) else False


@rule("victory", "Bhava Prasna 88-90", "A malefic in the Lagna with a benefic in the 7th favours the opponent; the reverse favours the querist.", 0)
def _v2(c: C) -> Any:
    mal1 = any(c.mal(p) for p in c.occ(1))
    ben7 = any(c.ben(p) for p in c.occ(7))
    ben1 = any(c.ben(p) for p in c.occ(1))
    mal7 = any(c.mal(p) for p in c.occ(7))
    if mal1 and ben7:
        return "malefic in the Lagna, benefic in the 7th: favours the opponent"
    if ben1 and mal7:
        return "benefic in the Lagna, malefic in the 7th: favours the querist"
    return False


# ---------------------------------------------------------------- journey (Bhava Prasna 95-107)
@rule("journey", "Bhava Prasna 95-98", "The journey is undertaken if the Lagna lord is in Ithasala with the 3rd, 9th or 12th lord, or the Moon in a movable sign forms Ithasala with a planet in a movable sign; it is dropped if the Lagna and Moon are fixed.", 0)
def _j1(c: C) -> Any:
    L = c.L
    for h in (3, 9, 12):
        lh = c.lord(h)
        if lh != L and c.ith(L, lh):
            return f"Lagna lord in Ithasala with the lord of the {h}th: the journey is undertaken"
    if c.mode(c.sign("Moon")) == "movable" and any(c.mode(c.sign(p)) == "movable" and c.ith("Moon", p) for p in SEVEN if p != "Moon"):
        return "Moon in a movable sign in Ithasala with a planet in a movable sign"
    if c.mode() == "fixed" and c.mode(c.sign("Moon")) == "fixed":
        return "Lagna and Moon fixed: the journey is dropped"
    return False


@rule("journey", "Bhava Prasna 99-104", "The journey is happy if benefics are in the Lagna, 9th and 12th; malefics in the 8th or the Lagna lord in Easarapha with a malefic bring danger or a return midway.", 0)
def _j2(c: C) -> Any:
    out = []
    if any(c.ben(p) for p in c.occ_in([1, 9, 12])):
        out.append("+ benefic in the Lagna/9th/12th")
    if any(c.mal(p) for p in c.occ(8)):
        out.append("- malefic in the 8th (danger on the way)")
    if any(c.eas(c.L, p) and c.mal(p) for p in SEVEN if p != c.L):
        out.append("- Lagna lord in Easarapha with a malefic (return midway)")
    return "; ".join(out) if out else False


# ---------------------------------------------------------------- authority and honour/friends
@rule("authority", "Bhava Prasna 108-114", "Favour of the ruler or employer (10th = authority): the 10th lord in Ithasala with the Lagna lord or the Moon, or the Sun strong in a kendra, gives favour; Easarapha loses it.", 0)
def _a1(c: C) -> Any:
    l10 = c.lord(10)
    if l10 != c.L and c.ith(c.L, l10):
        return "Ithasala between the Lagna lord and the 10th lord: favour"
    if l10 != "Moon" and c.ith("Moon", l10):
        return "Ithasala between the Moon and the 10th lord: favour"
    if c.strong("Sun") and c.hs("Sun") in KENDRA:
        return "strong Sun in a kendra: favour of authority"
    if l10 != c.L and c.eas(c.L, l10):
        return "Easarapha between the Lagna lord and the 10th lord: favour lost"
    return False


@rule("friendship", "Bhava Prasna 122-126", "Friendship (11th = friend): lasting if the Lagna lord and the 11th lord are in Ithasala or friendly aspect; broken if in hostile aspect or Easarapha.", 0)
def _fr1(c: C) -> Any:
    a, b = c.L, c.lord(11)
    if a == b:
        return False
    if c.ith(a, b) or T.tajika_aspect(c.sign(a), c.sign(b))["kind"] == "friendly":
        return "Lagna lord and 11th lord are friendly/Ithasala"
    if c.eas(a, b) or T.tajika_aspect(c.sign(a), c.sign(b))["kind"] == "hostile":
        return "Lagna lord and 11th lord are hostile/Easarapha"
    return False


# ---------------------------------------------------------------- return of a traveller (Vishesha 1-5, 19-35)
@rule("traveller", "Vishesha 1-2", "The traveller returns safely if the Lagna lord is in Ithasala with a planet in the Lagna or the 10th.", +2)
def _t1(c: C) -> Any:
    x = c.ith_with_planets_in(c.L, [1, 10])
    return f"Lagna lord in Ithasala with {_names(x)}" if x else False


@rule("traveller", "Vishesha 3", "He is already on the way back if the Lagna lord is in the 3rd or 9th in Ithasala with a planet in the Lagna.", +2)
def _t2(c: C) -> Any:
    if c.hs(c.L) in (3, 9) and c.ith_with_planets_in(c.L, [1]):
        return "Lagna lord in the 3rd/9th in Ithasala with a planet in the Lagna"
    return False


@rule("traveller", "Vishesha 4", "He is coming if the Lagna lord is in the 2nd or 8th in Ithasala with a planet in the 10th.", +1)
def _t3(c: C) -> Any:
    if c.hs(c.L) in (2, 8) and c.ith_with_planets_in(c.L, [10]):
        return "Lagna lord in the 2nd/8th in Ithasala with a planet in the 10th"
    return False


@rule("traveller", "Vishesha 5", "He does not return if the Lagna lord is in Ithasala with a planet in a kendra while the Lagna is unaspected.", -2)
def _t4(c: C) -> Any:
    if c.ith_with_planets_in(c.L, KENDRA) and not c.aspectors_of_house(1):
        return "Lagna lord in Ithasala with a kendra planet and the Lagna unaspected"
    return False


@rule("traveller", "Vishesha 19-20", "Quick return if the Lagna lord is retrograde and the Moon is in the Lagna in Ithasala with a retrograde planet.", +2)
def _t5(c: C) -> Any:
    if c.retro(c.L) and c.hs("Moon") == 1 and any(c.retro(p) and c.ith("Moon", p) for p in SEVEN if p != "Moon"):
        return "retrograde Lagna lord; Moon in the Lagna in Ithasala with a retrograde planet"
    return False


# ---------------------------------------------------------------- missing person, prisoner
@rule("missing_person", "Vishesha 6-16", "The absent person (7th lord, or the lord of that relation's house): well if a strong 7th lord links to the Moon or Lagna lord; in difficulty if the 7th lord is combust or afflicted in a dusthana. (The text also gives combinations it reads as death; they are not auto-announced here.)", 0)
def _mp1(c: C) -> Any:
    l7 = c.lord(7)
    out = []
    if c.strong(l7) and (c.ith("Moon", l7) or c.ith(c.L, l7)):
        out.append("+ strong 7th lord linked to the Moon/Lagna lord")
    if c.comb(l7) or (c.hs(l7) in D.DUSTHANA and c.afflicted(l7)):
        out.append("- 7th lord combust or afflicted in a dusthana (difficulty or detention)")
    return "; ".join(out) if out else False


@rule("prisoner", "Vishesha 161-171", "Release: the Moon in Ithasala with the lord of the 3rd or 9th in a kendra gives early release; Saturn or Mars in Aries or Libra early, in Cancer or Capricorn difficult; the Moon in a kendra with Saturn or Mars: long suffering.", 0)
def _pr1(c: C) -> Any:
    out = []
    if any(c.ith("Moon", c.lord(h)) and c.hs(c.lord(h)) in KENDRA for h in (3, 9) if c.lord(h) != "Moon"):
        out.append("+ Moon in Ithasala with the 3rd/9th lord in a kendra: early release")
    for p in ("Saturn", "Mars"):
        if c.sign(p) in (0, 6):
            out.append(f"+ {p} in Aries/Libra: early release")
        if c.sign(p) in (3, 9):
            out.append(f"- {p} in Cancer/Capricorn: release is difficult")
    if c.hs("Moon") in KENDRA and any(c.sign(p) == c.sign("Moon") for p in ("Saturn", "Mars")):
        out.append("- Moon in a kendra with Saturn/Mars: long suffering")
    return "; ".join(out) if out else False


# ---------------------------------------------------------------- lost property and thief (Vishesha 76-114)
@rule("lost_property", "Vishesha 76-80", "Lost property is recovered if the Lagna lord is in Ithasala with the 2nd lord or the Moon; it is lost for good if the 2nd lord is in the 12th or in Easarapha with the Lagna lord.", 0)
def _lp1(c: C) -> Any:
    L, l2 = c.L, c.lord(2)
    out = []
    if L != l2 and c.ith(L, l2):
        out.append("+ Ithasala between the Lagna lord and the 2nd lord")
    if c.ith(L, "Moon"):
        out.append("+ Lagna lord in Ithasala with the Moon")
    if c.hs(l2) == 12:
        out.append("- 2nd lord in the 12th")
    if L != l2 and c.eas(L, l2):
        out.append("- Easarapha between the Lagna lord and the 2nd lord")
    return "; ".join(out) if out else False


@rule("lost_property", "Vishesha 81-90", "Place of the lost article: by the Moon's house (Lagna/4th: in the house; 7th/10th: outside; apoklimas: far away) and the quarters of the Moon's sign and the 2nd lord's sign.", 0)
def _lp2(c: C) -> Any:
    h = c.hs("Moon")
    place = "inside the house" if h in (1, 4) else "outside the house or at the work place" if h in (7, 10) else "far away" if h in D.APOKLIMA else "near, among its own things"
    return f"Moon in house {h}: {place}; Moon in {D.SIGN_NAMES[c.sign('Moon')]} ({D.SIGN_DIRECTION[c.sign('Moon')]}); 2nd lord in {D.SIGN_NAMES[c.sign(c.lord(2))]} ({D.SIGN_DIRECTION[c.sign(c.lord(2))]})"


@rule("thief", "Vishesha 91-114", "Who is the thief: the 7th lord or the strongest planet in the 7th; its sign's gender and mode describe the thief (movable = an outsider, fixed = one of the household, dual = unclear); the thief's dwelling lies where the Moon is.", 0)
def _th1(c: C) -> Any:
    l7 = c.lord(7)
    cand = [x for x in c.occ(7) if x in c.ch.planets] or [l7]
    p = max(cand, key=lambda x: c.ch.p(x).dignity.get("score", 0))
    s = c.sign(p)
    kind = {"movable": "an outsider", "fixed": "one of the household", "dual": "a neighbour/someone ambiguous"}[D.SIGN_MODE[s]]
    return f"significator {p} in {D.SIGN_NAMES[s]}: {'male' if c.male_sign(s) else 'female'}, {kind}; direction {D.SIGN_DIRECTION[s]}; Moon in house {c.hs('Moon')} shows the thief's dwelling"


# ---------------------------------------------------------------- purchase/sale, crops, meals, dreams, hunting
@rule("trade", "Bhava Prasna 183-185", "Purchase: the Lagna lord is the buyer and the 7th lord the seller; the stronger side gains.", 0)
def _tr1(c: C) -> Any:
    L, l7 = c.L, c.lord(7)
    sL = A.strength(c.ch, L, c.ref)["score"]
    s7 = A.strength(c.ch, l7, c.ref)["score"]
    return f"buyer side {sL} vs seller side {s7}: " + ("buying favoured" if sL > s7 else "selling favoured" if s7 > sL else "balanced")


@rule("crops", "Bhava Prasna 186-191", "The direction of the crop/farm and its yield follow the 4th and 10th; a watery 4th or benefic aspect gives a good harvest.", 0)
def _cr1(c: C) -> Any:
    s4 = c.hsign(4)
    out = f"4th sign {D.SIGN_NAMES[s4]} ({D.SIGN_DIRECTION[s4]}, {D.SIGN_ELEMENT[s4]})"
    if D.SIGN_ELEMENT[s4] == "water" or any(c.ben(x) for x in c.aspectors_of_house(4)):
        return out + ": good yield indicated"
    return out


@rule("meals", "Bhava Prasna 127-143", "Meals: the planet in or ruling the Lagna gives the taste (Sun pungent, Moon salty, Mars bitter, Mercury mixed, Jupiter sweet, Venus sour, Saturn astringent).", 0)
def _me1(c: C) -> Any:
    p = (c.occ(1) or [c.L])[0]
    return f"{p} gives a {D.PLANET_INFO[p]['taste']} taste; {c.mode()} Lagna"


@rule("dreams", "Bhava Prasna 144-148", "Dreams: the planet in the Lagna tells what was seen (by its persons and things).", 0)
def _dr1(c: C) -> Any:
    p = c.occ(1) or [c.L]
    return f"{_names(p)} in/ruling the Lagna: " + "; ".join(f"{x}: {D.PLANET_INFO[x]['persons']}" for x in p if x in D.PLANET_INFO)


@rule("hunting", "Bhava Prasna 149-152", "Hunting/fishing/sport: success if the Lagna lord is in Ithasala with the 11th lord or the Moon; failure if in Easarapha.", 0)
def _hu1(c: C) -> Any:
    if c.ith(c.L, c.lord(11)) or c.ith(c.L, "Moon"):
        return "Lagna lord in Ithasala with the 11th lord/Moon: success"
    if c.eas(c.L, c.lord(11)):
        return "Easarapha with the 11th lord: failure"
    return False


@rule("nature_of_query", "Prakirnaka 25-34", "Nature of the query: the house in which the Moon stands names the subject.", 0)
def _nq1(c: C) -> Any:
    h = c.hs("Moon")
    return f"Moon in house {h}: {D.HOUSE_INFO[h]['prashna']}"


# ---------------------------------------------------------------- engine
TOPICS = sorted({r["topic"] for r in RULES})
_DEFAULT_KARYA = {"finance": 2, "siblings": 3, "land": 4, "children": 5, "disease": 6, "service": 6, "marriage": 7, "victory": 7,
                  "journey": 9, "authority": 10, "friendship": 11, "traveller": 7, "lost_property": 2, "thief": 7,
                  "missing_person": 7, "trade": 7, "prisoner": 12, "crops": 4, "meals": 4, "dreams": 1, "hunting": 11,
                  "nature_of_query": 1, "general": 11}


def evaluate(ch: A.Chart, topic: str, karya: Optional[int] = None, rule_orb: str = "half_sum",
             ref: Optional[int] = None) -> dict[str, Any]:
    topic = topic.strip().lower().replace(" ", "_")
    if topic == "all":
        use = RULES
    else:
        use = [r for r in RULES if r["topic"] == topic]
        if not use:
            raise A.PrashnaError(f"Unknown Prasna Tantra topic '{topic}'. Known: {TOPICS + ['all']}")
    c = C(ch, karya or _DEFAULT_KARYA.get(topic, 11), rule_orb, ref)
    fired, plus, minus, errors = [], 0, 0, 0
    for r in use:
        try:
            res = r["fn"](c)
        except Exception as exc:  # a rule must never break the whole reading
            errors += 1
            fired.append({"id": r["id"], "error": repr(exc)})
            continue
        if res:
            fired.append({"id": r["id"], "topic": r["topic"], "ref": f"Prasna Tantra, {r['ref']}", "rule": r["text"],
                          "detail": res if isinstance(res, str) else "", "effect": r["effect"]})
            if r["effect"] > 0:
                plus += r["effect"]
            elif r["effect"] < 0:
                minus += r["effect"]
    frac = None
    if topic in ("general", "all"):
        L = c.L
        ben_lagna = [x for x in SEVEN if c.ben(x) and c.aspects_h(x, 1)]
        ben_L = [x for x in SEVEN if c.ben(x) and x != L and c.asp(x, L)]
        if c.aspects_h(L, 1) or (not c.afflicted("Moon") and ben_lagna):
            frac = "full (the Lagna is aspected by its lord, or by benefics with an unafflicted Moon)"
        elif ben_lagna or ben_L:
            frac = "three quarters (a benefic aspects the Lagna or its lord)"
        elif any(c.ben(x) for x in c.aspectors_of(L)):
            frac = "one half (the Lagna lord is aspected by a benefic)"
        else:
            frac = "one quarter (neither the Lagna nor its lord is aspected by a benefic or its lord)"
    avs = {p: {"states": avasthas(ch, p), "results": [AVASTHA_RESULTS[s] for s in avasthas(ch, p) if s in AVASTHA_RESULTS]}
           for p in {c.L, c.K} if p in SEVEN}
    return {"topic": topic, "karya_house": c.karya, "lagnesha": c.L, "karyesha": c.K,
            "fired_count": len([f for f in fired if "error" not in f]), "rules_checked": len(use), "errors": errors,
            "positive_points": plus, "negative_points": minus, "fired": fired, "success_fraction": frac,
            "avasthas_of_lagnesha_and_karyesha": avs,
            "note": "Rules are paraphrased from Neelakantha's Prasna Tantra (B.V. Raman's translation). A fired rule is a classical "
                    "combination present in the chart, not a verdict; the Moon, dignity and the other tools still apply."}
