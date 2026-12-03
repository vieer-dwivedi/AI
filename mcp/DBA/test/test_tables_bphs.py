"""Run: python mcp/DBA/test/test_tables_bphs.py   (pure)

Pins the dignity and friendship tables of dba_context to BPHS chapter 3, read in the Devanagari on 2026-12-02
(enjoylearningsanskrit.com, Sanskrit numbering). The values below are typed from the verses, not from dba_context:
  3.49  exaltation signs, in the order Sun .. Saturn: Aries, Taurus, Capricorn, Virgo, Cancer, Pisces, Libra
  3.50  exaltation degrees: 10, 3, 28, 15, 5, bha-mita (27 = number of nakshatras), 20; debilitation = 7th sign, same degree
        (the site's English gloss says 9 for Venus; the word is the star count, and 27 is the standard value)
  3.51-54 moolatrikona: Sun 20 deg of Leo, Moon the rest of Taurus after its 3 deg of exaltation, Mars 12 deg of Aries,
        Mercury 5 deg of Virgo after its 15 of exaltation, Jupiter 10 deg of Sagittarius, Venus 15 deg of Libra,
        Saturn 20 deg of Aquarius; the rest of each of those signs is `svabha` (own)
  3.55  friends of a planet = lords of the 2nd, 4th, 5th, 8th, 9th, 12th signs from its moolatrikona sign and the lord of its
        exaltation sign; enemies = the other lords (3rd, 6th, 7th, 10th, 11th); a planet in both lists is neutral
Reading of 3.55 is mine (the compound sukha-sva-antya-dhi-dharma-ayuh-sva-tunga-pa); the derived table agrees with the
standard one for all seven planets, which is the evidence that the reading is the intended one.
"""
import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import dba_context as c

F = []
def check(n, ok, d=""):
    print("ok   " if ok else "FAIL ", n, "" if ok else d)
    if not ok: F.append(n)

SUN_ORDER = ("Sun", "Moon", "Mars", "Mercury", "Jupiter", "Venus", "Saturn")
ARIES, TAURUS, LEO, VIRGO, LIBRA, SAGITTARIUS, CAPRICORN, AQUARIUS, PISCES, CANCER = 0, 1, 4, 5, 6, 8, 9, 10, 11, 3
EX_SIGNS = dict(zip(SUN_ORDER, (ARIES, TAURUS, CAPRICORN, VIRGO, CANCER, PISCES, LIBRA)))            # 3.49
EX_DEGS = dict(zip(SUN_ORDER, (10, 3, 28, 15, 5, 27, 20)))                                           # 3.50
MT = {"Sun": (LEO, 0, 20), "Moon": (TAURUS, 3, 30), "Mars": (ARIES, 0, 12), "Mercury": (VIRGO, 16, 20),
      "Jupiter": (SAGITTARIUS, 0, 10), "Venus": (LIBRA, 0, 15), "Saturn": (AQUARIUS, 0, 20)}          # 3.51-54

check("exaltation signs equal BPHS 3.49", c.EXALT_SIGN == EX_SIGNS, c.EXALT_SIGN)
check("exaltation degrees equal BPHS 3.50 (Venus 27 = star count)", c.EXALT_DEG == EX_DEGS, c.EXALT_DEG)
check("moolatrikona ranges equal BPHS 3.51-54 (Moon from 3 deg: the rest of Taurus after the exaltation degrees)",
      c.MOOLATRIKONA == MT, c.MOOLATRIKONA)

def lon(sign, deg):
    return sign * 30 + deg
def ctx_with(planet, sign, deg):
    pos = {p: {"lon": 15.0 + 30 * i, "speed": 1.0} for i, p in enumerate(c.SEVEN + c.NODES)}
    pos[planet] = {"lon": lon(sign, deg), "speed": 1.0}
    return c.Context(pos, 5.0)
for p in SUN_ORDER:
    ex = c.EXALT_SIGN[p]
    check("%s: exalted sign gives 'exalted', the 7th sign from it 'debilitated' with the same degree (BPHS 3.50)" % p,
          (ctx_with(p, ex, 12.0).dignity(p)["state"] == "exalted" and ctx_with(p, (ex + 6) % 12, 12.0).dignity(p)["state"] == "debilitated"
           and ctx_with(p, (ex + 6) % 12, 12.0).dignity(p)["exact_debilitation_deg"] == EX_DEGS[p]))
for p, (s, a, b) in MT.items():
    if EX_SIGNS[p] == s:
        continue                          # the Moon: the exaltation sign decides first, so its moolatrikona range is never reported
    inside = ctx_with(p, s, (a + b) / 2).dignity(p)["state"]
    outside = ctx_with(p, s, min(29.5, b + 5) if b < 30 else a / 2).dignity(p)["state"]
    check("%s: inside %d-%d deg of its moolatrikona sign -> 'moolatrikona', the rest of the sign -> 'own sign'" % (p, a, b),
          inside == "moolatrikona" and outside in ("own sign", "own"), (inside, outside))

# ---- BPHS 3.55 derived friendships
def derived(p):
    s = MT[p][0]
    fr = {c.SIGN_LORD[(s + h - 1) % 12] for h in (2, 4, 5, 8, 9, 12)} | {c.SIGN_LORD[EX_SIGNS[p]]}
    en = {c.SIGN_LORD[(s + h - 1) % 12] for h in (3, 6, 7, 10, 11)}
    fr.discard(p); en.discard(p)
    return fr - en, en - fr
for p in SUN_ORDER:
    f, e = derived(p)
    check("%s: natural friends and enemies equal the BPHS 3.55 derivation" % p,
          set(c.NAT_FRIENDS[p]) == f and set(c.NAT_ENEMIES[p]) == e, (sorted(f), sorted(e), c.NAT_FRIENDS[p], c.NAT_ENEMIES[p]))
check("friendship is not always mutual in BPHS (Sun-Mercury, Moon-Mars): the table keeps one-way entries",
      "Sun" in c.NAT_FRIENDS["Mercury"] and "Mercury" not in c.NAT_FRIENDS["Sun"]
      and c.natural_relation("Mars", "Moon") == "friend" and c.natural_relation("Moon", "Mars") == "neutral")
print("\nALL PASSED" if not F else "\nFAILED: %s" % F)
sys.exit(1 if F else 0)
