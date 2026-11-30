"""Run: python test/test_systems.py  (pure, no ephemeris). Expected values are worked by hand from progress.md V3b/V3d."""
import os, sys
from fractions import Fraction as Q
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import dba_context as ctx
import dba_convergence as conv
import dba_systems as S
import dba_vimshottari as v
from dba_core import is_contiguous

F = []
def check(n, c, d=""):
    print("ok   " if c else "FAIL ", n, "" if c else d)
    if not c: F.append(n)

def raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

mid = lambda nak: Q(40, 3) * nak + Q(20, 3)       # middle of nakshatra nak (0 = Ashwini)
first = lambda s, nak: S.mahadashas(s, mid(nak))[0].lord

totals = {"yogini": 36, "shodashottari": 116, "dwadashottari": 112, "panchottari": 105, "shatabdika": 100,
          "chaturashiti_sama": 84, "dwisaptati_sama": 72, "shat_trimsha_sama": 36}
check("table totals", {n: d["total"] for n, d in S.SYSTEMS.items()} == totals)

for name, nak, lord in (
        ("yogini", 0, "Mars"), ("yogini", 4, "Rahu"), ("yogini", 5, "Moon"),      # (star+3) mod 8: 4, 0, 1
        ("shodashottari", 7, "Sun"), ("shodashottari", 8, "Mars"), ("shodashottari", 15, "Sun"),
        ("dwadashottari", 26, "Sun"), ("dwadashottari", 25, "Jupiter"), ("dwadashottari", 0, "Ketu"),
        ("panchottari", 16, "Sun"), ("panchottari", 17, "Mercury"), ("panchottari", 23, "Sun"),
        ("shatabdika", 26, "Sun"), ("shatabdika", 0, "Moon"),
        ("chaturashiti_sama", 14, "Sun"), ("chaturashiti_sama", 13, "Venus"),     # Chitra: count 27 -> 6th
        ("dwisaptati_sama", 18, "Sun"), ("dwisaptati_sama", 25, "Rahu"),
        ("shat_trimsha_sama", 21, "Moon"), ("shat_trimsha_sama", 22, "Sun")):
    check("start %s star %d -> %s" % (name, nak, lord), first(name, nak) == lord, first(name, nak))

for name, d in S.SYSTEMS.items():
    n = len(d["lords"])
    m = S.mahadashas(name, mid(3), "julian")
    check(name + ": half balance at mid-star, contiguous, one cycle",
          m[0].end == Q(d["years"][m[0].lord], 2) * Q("365.25") and m[0].start == -m[0].end and is_contiguous(m)
          and m[-1].end - m[0].start == d["total"] * Q("365.25"))
    for mode in S.SUB_STARTS:
        k = S.children(name, m[1], mode)
        exp = d["lords"][(d["lords"].index(m[1].lord) + (mode == "next")) % n]
        check("%s sub_start=%s: exact partition" % (name, mode),
              len(k) == n and is_contiguous(k) and k[0].start == m[1].start and k[-1].end == m[1].end and k[0].lord == exp
              and all(c.duration == m[1].duration * d["years"][c.lord] / d["total"] for c in k))
    lad = S.ladder_at(name, mid(3), m[0].end, depth=4)
    check(name + ": boundary belongs to the new period", lad[0].lord == m[1].lord and lad[0].start == m[0].end)
    far = S.ladder_at(name, mid(3), 130 * Q("365.25"), depth=2)
    check(name + ": later cycles", far[-1].contains(130 * Q("365.25")))

r = S.find_periods("yogini", mid(0), lambda p: p.lord == "Rahu", 1, 0, 36 * Q("365.25") * 3)
check("find_periods over 3 cycles", len(r["periods"]) == 3 and not r["truncated"])
check("find_periods truncated flag", S.find_periods("yogini", mid(0), lambda p: True, 2, 0, 20000, max_results=3)["truncated"])
check("vimshottari delegates to the exact core", S.mahadashas("vimshottari", 100) == v.mahadashas(100))
check("ashtottari timeline refused", raises(lambda: S.mahadashas("ashtottari", 1), NotImplementedError))
check("bad sub_start refused", raises(lambda: S.children("yogini", S.mahadashas("yogini", 1)[0], "x")))

# ---------- applicability
def chart(**signs):
    base = dict(Sun=0, Moon=1, Mars=2, Mercury=3, Jupiter=4, Venus=5, Saturn=6, Rahu=7, Ketu=1)
    base.update(signs)
    return {p: {"lon": s * 30 + 10, "speed": 1} for p, s in base.items()}

check("hora", [S.hora_of(x) for x in (1, 16, 31, 46)] == ["Sun", "Moon", "Moon", "Sun"])
check("dwadashamsa", S.dwadashamsa_sign(0) == 0 and S.dwadashamsa_sign(Q(15, 2)) == 3 and S.dwadashamsa_sign(98) == 6)
# Aries lagna 1 deg (Sun hora, Aries navamsa); Sun in lagna; Sun at 10 deg is just BELOW the horizon (not yet risen)
a = S.applicability_audit(chart(), 1)
y = a["systems"]
check("Sun in lagna -> shashtihayani; vargottama -> shatabdika",
      y["shashtihayani"]["verdict"] == "passes" and y["shatabdika"]["verdict"] == "passes")
check("Sun below horizon = night; Sun hora fails shat-trimsha", not a["inputs"]["day_birth"] and y["shat_trimsha_sama"]["verdict"] == "fails")
check("Shukla paksha + Sun hora -> shodashottari", a["inputs"]["paksha"] == "Shukla" and y["shodashottari"]["verdict"] == "passes")
# lagna lord Mars (Gemini), Rahu in Scorpio = 6th from it
check("ashtottari fails at 6th from lagna lord", y["ashtottari"]["verdict"] == "fails")
check("ashtottari passes in a trine", S.applicability_audit(chart(Rahu=6), 1)["systems"]["ashtottari"]["verdict"] == "passes")
check("ashtottari fails with Rahu in lagna", S.applicability_audit(chart(Rahu=0, Mars=0), 1)["systems"]["ashtottari"]["verdict"] == "fails")
check("panchottari readings disagree for non-Cancer lagna with Cancer D12",
      S.applicability_audit(chart(), 8)["systems"]["panchottari"]["verdict"] == "readings disagree")
check("10th lord in 10th", S.applicability_audit(chart(Saturn=9), 1)["systems"]["chaturashiti_sama"]["verdict"] == "passes")
check("7th lord in lagna -> dwisaptati", S.applicability_audit(chart(Venus=0), 1)["systems"]["dwisaptati_sama"]["verdict"] == "passes")
check("near-horizon warning", S.applicability_audit(chart(), Q(19, 2))["warnings"])

# ---------- convergence
cx = ctx.Context(chart(), 1)                      # Aries lagna; 7th = Libra (Saturn sits there, lord Venus in Virgo)
links = lambda p: {c["link"] for c in conv.connections(cx, p, [7])}
check("owns / occupies / aspects", "owns" in links("Venus") and "occupies" in links("Saturn") and "aspects" in links("Sun"))
check("with_house_lord", "with_house_lord" in {c["link"] for c in conv.connections(ctx.Context(chart(Mercury=5), 1), "Mercury", [7])})
m = conv.agreement_matrix(cx, {"a": ["Venus", "Moon"], "b": ["Moon"]}, [7], weights={"a": 1, "b": 3})
check("matrix counts and weights", m["systems"]["a"]["connects"] and m["weighted_share"] == (0.25 if not m["systems"]["b"]["connects"] else 1.0))
check("base rate matches qualifying list", m["share_of_grahas_connected"] == len(m["qualifying_grahas"]) / 9)
check("karaka only", conv.agreement_matrix(cx, {"a": ["Moon"]}, [], ["Moon"])["n_connecting"] == 1)
for kw in (dict(houses=[13]), dict(houses=[]), dict(houses=[7], karakas=["Pluto"]), dict(houses=[7], links=("x",)),
           dict(houses=[7], weights={"z": 1}), dict(houses=[7], weights={"a": 0})):
    check("matrix rejects %s" % kw, raises(lambda: conv.agreement_matrix(cx, {"a": ["Sun"]}, **kw)))
print("ALL PASSED" if not F else "FAILED %d" % len(F))
sys.exit(1 if F else 0)
