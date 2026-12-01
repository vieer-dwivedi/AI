"""Run: python mcp/DBA/test/test_nodes.py   (pure: no ephemeris needed)"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import dba_context as c
import dba_nodes as nd

F = []
def check(n, ok, d=""):
    print("ok   " if ok else "FAIL ", n, "" if ok else d)
    if not ok: F.append(n)

# Aries lagna (5 deg). Rahu Taurus 15 (45 deg) with Venus; Ketu Scorpio 15 (225 deg).
SPEC = {"Sun": 280, "Moon": 95, "Mars": 10, "Mercury": 290, "Jupiter": 200, "Venus": 50, "Saturn": 100,
        "Rahu": 45, "Ketu": 225}
def mk(**opts):
    pos = {p: {"lon": v, "speed": 1.0} for p, v in SPEC.items()}
    return c.Context(pos, 5.0, **opts)

cx = mk()
r = nd.node_agents(cx, "Rahu")
check("Rahu: Taurus, 2nd from Aries lagna, 11th from Cancer Moon",
      r["position"]["sign"] == "Taurus" and r["position"]["house_from_lagna"] == 2 and r["position"]["house_from_moon"] == 11, r["position"])
check("Rahu: Rohini pada 2, star lord Moon, dispositor Venus",
      r["position"]["nakshatra"] == "Rohini" and r["position"]["pada"] == 2 and r["dispositor"]["planet"] == "Venus"
      and r["star_lord"]["planet"] == "Moon", (r["position"], r["star_lord"]))
check("Rahu: Venus conjunct (same sign); dispositor brief carries sign and house",
      r["conjunct"] == ["Venus"] and r["dispositor"]["sign"] == "Taurus" and r["dispositor"]["house_from_lagna"] == 2, r["conjunct"])
check("Rahu: axis partner Ketu in Scorpio, 8th", r["axis"] == {"other_node": "Ketu", "sign": "Scorpio", "house_from_lagna": 8}, r["axis"])
check("default: no co-lordship, nothing unverified listed", r["co_lordship"] is None and r["unverified"] == [])
k = nd.node_agents(cx, "Ketu")
check("Ketu: Scorpio, dispositor Mars, star lord Saturn (Anuradha)",
      k["position"]["nakshatra"] == "Anuradha" and k["dispositor"]["planet"] == "Mars" and k["star_lord"]["planet"] == "Saturn")
check("candidates are marked as not ranked", r["candidate_order_is_not_a_ranking"] is True)

# star lord and dispositor: Ashwini in Aries gives Ketu / Mars; Bharani in Aries gives Venus / Mars
pos = {p: {"lon": v, "speed": 1.0} for p, v in SPEC.items()}
def rahu_at(lon):
    pos["Rahu"] = {"lon": lon, "speed": 1.0}
    return nd.node_agents(c.Context(pos, 5.0), "Rahu")
two = rahu_at(10.0)
check("Ashwini in Aries: star lord Ketu, dispositor Mars", two["star_lord"]["planet"] == "Ketu" and two["dispositor"]["planet"] == "Mars")
check("star lord different from dispositor is a full block", rahu_at(20.0)["star_lord"]["planet"] == "Venus")
# Uttara Phalguni pada 1 (Sun, 146.67-160) at 148 deg lies in Leo (lord Sun): same planet, reported once
one = rahu_at(148.0)
check("Uttara Phalguni in Leo: star lord = dispositor = Sun, reported once",
      one["dispositor"]["planet"] == "Sun" and one["star_lord"] == {"same_as": "dispositor", "planet": "Sun"}, one["star_lord"])

# aspects: nodes cast none by default
check("by default Rahu does not aspect Ketu's sign", "Rahu" not in nd.node_agents(cx, "Ketu")["aspected_by"])
kj = nd.node_agents(mk(node_aspects="jupiter_like"), "Ketu")
check("jupiter_like: Rahu (7th from Ketu's sign) aspects Ketu", "Rahu" in kj["aspected_by"] and kj["options_used"]["node_aspects"] == "jupiter_like", kj["aspected_by"])

# co-lordship options
a = nd.node_agents(cx, "Rahu", "aquarius_scorpio")
check("aquarius_scorpio: Rahu = Aquarius = 11th from Aries; badhaka lord for a movable lagna",
      a["co_lordship"]["signs"] == ["Aquarius"] and a["co_lordship"]["houses_from_lagna"] == [11]
      and any("badhaka" in t for t in a["co_lordship"]["functional_tags"]) and any("3/6/11" in t for t in a["co_lordship"]["functional_tags"]),
      a["co_lordship"])
ak = nd.node_agents(cx, "Ketu", "aquarius_scorpio")
check("aquarius_scorpio: Ketu = Scorpio = 8th, dusthana", ak["co_lordship"]["houses_from_lagna"] == [8]
      and any("dusthana" in t for t in ak["co_lordship"]["functional_tags"]))
check("the option is labelled unverified", a["unverified"] and "not checked" in a["co_lordship"]["status"])
v = nd.node_agents(cx, "Rahu", "virgo_pisces")
vk = nd.node_agents(cx, "Ketu", "virgo_pisces")
check("virgo_pisces: Rahu = Virgo = 6th, Ketu = Pisces = 12th",
      v["co_lordship"]["houses_from_lagna"] == [6] and vk["co_lordship"]["houses_from_lagna"] == [12])
check("owned houses of a node stay empty in the plain dossier (no lordship leaks into Context)",
      cx.facts("Rahu")["houses_owned_from_lagna"] == [] and cx.owned("Rahu") == [])

# functional_tags override does not change the planet default
h, t = cx.functional_tags("Venus")
h2, t2 = cx.functional_tags("Venus", None)
check("functional_tags default unchanged", (h, t) == (h2, t2) and cx.functional_tags("Venus", [5])[0] == [5])

for n, args in (("planet that is not a node", ("Sun",)), ("bad lordship", ("Rahu", "taurus"))):
    try:
        nd.node_agents(cx, *args); check("rejects " + n, False)
    except ValueError:
        check("rejects " + n, True)

print("\nALL PASSED" if not F else "\nFAILED: %s" % F)
sys.exit(1 if F else 0)
