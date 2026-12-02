"""Run: python mcp/bnn/test/test_data_rules.py   (pure: no ephemeris, no server)
Checks the knowledge base and the relational engine on manual charts, including Rao's chart 1 (hand-checked against the text)."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import bnn_data as D
import bnn_chart as C
import bnn_rules as R
import bnn_transit as T
import bnn_events as E

F = []
def check(n, c, d=""):
    print("ok   " if c else "FAIL ", n, "" if c else d)
    if not c: F.append(n)
def raises(n, fn, frag=""):
    try: fn(); check(n, False, "no error")
    except ValueError as e: check(n, frag.lower() in str(e).lower(), str(e))

# ---------------- data
check("12 signs, 9 planets", len(D.SIGNS) == 12 and len(D.PLANETS) == 9)
check("sign names/numbers/aliases", D.norm_sign("Capricorn") == 9 and D.norm_sign(1) == 0 and D.norm_sign("Makara") == 9 and D.norm_sign("sag") == 8 and D.norm_sign("12") == 11)
raises("bad sign", lambda: D.norm_sign("Foo"), "unknown sign")
raises("sign 13", lambda: D.norm_sign(13), "1-12")
check("planet aliases", D.norm_planet("Jupt") == "Jupiter" and D.norm_planet("dh") == "Rahu" and D.norm_planet("K2") == "Ketu" and D.norm_planet("guru") == "Jupiter")
raises("bad planet", lambda: D.norm_planet("Pluto"), "unknown planet")
ok = True
for a in range(12):
    for b in range(12):
        n, m = D.pos_from(a, b), D.pos_from(b, a)
        ok &= (n == 1 and m == 1) or (n + m == 14) or (n + m == 2 and False)
        ok &= D.sign_from_position(a, n) == b
check("position reciprocity (n + back = 14, same sign = 1) and inverse", ok)
check("5<->9, 2<->12, 3<->11, 7<->7", D.pos_from(0, 4) == 5 and D.pos_from(4, 0) == 9 and D.pos_from(0, 1) == 2 and D.pos_from(1, 0) == 12 and D.pos_from(0, 6) == 7 and D.pos_from(6, 0) == 7)
for name, w in D.WEIGHT_PROFILES.items():
    check("weight profile %s covers 1..12" % name, sorted(w) == list(range(1, 13)))
rp = D.WEIGHT_PROFILES["rao_percent"]
check("rao percent hierarchy 100/75/50/25/15", (rp[1], rp[5], rp[9], rp[7], rp[3], rp[11], rp[2], rp[12]) == (100, 75, 75, 50, 25, 25, 15, 15) and all(rp[n] == 0 for n in D.DEAD_POSITIONS))
check("related + dead positions partition 1..12", sorted(D.RELATED_POSITIONS + D.DEAD_POSITIONS) == list(range(1, 13)))
check("Nadi enemy table (Basic Rules)", D.NADI_ENEMIES["Jupiter"] == ["Moon"] and "Saturn" in D.NADI_ENEMIES["Sun"] and "Ketu" in D.NADI_ENEMIES["Venus"])
check("attitude is directional: Jupiter sees Moon enemy, Moon sees Jupiter friend", D.attitude("Jupiter", "Moon") == "enemy" and D.attitude("Moon", "Jupiter") == "friend")
check("parashari table has neutrals", D.attitude("Mars", "Venus", "parashari_natural") == "neutral" and D.attitude("Jupiter", "Venus", "parashari_natural") == "enemy")
raises("bad friendship school", lambda: D.enemies_of("Sun", "x"), "friendship")
check("karakas: gender picks spouse", D.karakas_for("spouse", "male")[0][1] == "Venus" and D.karakas_for("spouse", "female")[0][1] == "Mars"
      and {r[1] for r in D.karakas_for("spouse")} == {"Venus", "Mars"})
check("karakas: self by gender", D.karakas_for("self", "male")[0][1] == "Jupiter" and D.karakas_for("self", "female")[0][1] == "Venus")
check("karakas: Basic Rules list", [D.karakas_for(r)[0][1] for r in ("father", "mother", "profession", "education", "elder_brother", "younger_brother", "elder_sister", "paternal_grandfather", "maternal_grandfather", "maternal_uncle", "vehicles")]
      == ["Sun", "Moon", "Saturn", "Mercury", "Saturn", "Mars", "Moon", "Rahu", "Ketu", "Mercury", "Venus"])
check("landed property has two karaka traditions", {r[1] for r in D.karakas_for("landed_property")} == {"Mercury", "Mars"})
raises("unknown relation", lambda: D.karakas_for("pet dragon"), "unknown relation")
ids = [r[0] for r in D.RULES]
check("rule ids unique", len(ids) == len(set(ids)))
check("every rule source exists", all(r[3] in D.SOURCES for r in D.RULES))
check("tiers are A-D", {s["tier"] for s in D.SOURCES.values()} <= set("ABCD"))
check("nakshatra table: 27 and lords cycle", len(D.NAKSHATRAS) == 27 and D.NAK_LORD[0] == "Ketu" and D.NAK_LORD[8] == "Mercury" and D.NAK_LORD[9] == "Ketu")
check("S13 is tier C and says what is not imported", D.SOURCES["S13"]["tier"] == "C" and "none of that is imported" in D.SOURCES["S13"]["note"])
check("S14 abstract-only source is recorded as such", "Abstract only" in D.SOURCES["S14"]["note"])
check("school differences include the blended-system and axis claims", {d["id"] for d in D.SCHOOL_DIFFERENCES} >= {"DIFF-11", "DIFF-12"})
check("no longevity rule implemented", all("longevity" not in r[2].lower() or r[1] == "scope" for r in D.RULES))

# ---------------- manual chart validation
raises("empty positions", lambda: C.build_manual({}), "empty")
raises("nodes must oppose", lambda: C.build_manual({"Rahu": "Aries", "Ketu": "Taurus"}), "opposite")
raises("degree range", lambda: C.build_manual({"Sun": {"sign": "Aries", "degree": 31}}), "degree")
raises("degree needs sign", lambda: C.build_manual({"Sun": {"degree": 5}}), "sign")
raises("lon vs sign mismatch", lambda: C.build_manual({"Sun": {"sign": "Aries", "longitude": 45}}), "longitude")
ch0 = C.build_manual({"Rahu": "Gemini", "Sun": 1})
check("lone node gets its opposite", ch0.sign("Ketu") == 8 and ch0.retro("Ketu") and ch0.retro("Rahu"))
raises("missing planet", lambda: ch0.sign("Moon"), "no position")
raises("ChartInput needs exactly one source", lambda: C.build(C.ChartInput()), "exactly one")
raises("ChartInput both sources", lambda: C.build(C.ChartInput(birth="2000-01-01T00:00", timezone="UTC", positions={"Sun": 1})), "exactly one")

# ---------------- Rao chart 1 (signs as read from the text: Jupiter Capricorn; Moon and Ketu in Sagittarius; Rahu Gemini;
# Sun and Venus in Virgo; Saturn and Mercury in Libra; Mars Aries)
RAO1 = {"Sun": "Virgo", "Moon": "Sagittarius", "Mars": "Aries", "Mercury": "Libra", "Jupiter": "Capricorn", "Venus": "Virgo",
        "Saturn": "Libra", "Rahu": "Gemini", "Ketu": "Sagittarius"}
ch = C.build_manual(RAO1, "male")
o = R.Opt().validate()
check("chart1: Saturn is the 2nd from the Sun (Rao text)", D.pos_from(ch.sign("Sun"), ch.sign("Saturn")) == 2)
check("chart1: Mars is the 8th from the Sun's sign (Rao text)", D.pos_from(ch.sign("Sun"), ch.sign("Mars")) == 8)
pv = R.parivartana(ch)
check("chart1: Mercury-Venus exchange found (Rao text)", len(pv) == 1 and pv[0]["planets"] == ["Mercury", "Venus"], pv)
check("chart1: Sun and Saturn are third planets joined to the exchange", pv[0]["third_planets_joined"] == ["Sun", "Saturn"])
seq = R.sequence(ch, "Jupiter")
order = [x["planet"] for x in seq["ahead_order"]]
check("chart1: Jupiter meets Mars, Rahu, Sun/Venus, Mercury/Saturn in that order (Rao)", order[:2] == ["Mars", "Rahu"] and set(order[2:4]) == {"Sun", "Venus"} and set(order[4:6]) == {"Mercury", "Saturn"}, order)
check("chart1: Moon and Ketu are behind Jupiter", seq["planets_in_sign_behind"] == ["Moon", "Ketu"] and not seq["no_planet_behind"])
sib = E.siblings(ch, o)
yb = sib["younger_sibling_count_rao_chart1_method"]
check("chart1: five younger brothers and one younger sister (Rao)", yb["brothers"] == 5 and yb["sisters"] == 1 and set(yb["brother_planets"]) == {"Mars", "Rahu", "Sun", "Saturn", "Mercury"}, yb)
check("chart1: elder sister is the Moon (planet behind Jupiter)", sib["elder_sibling_indicators"][0]["planet"] == "Moon")
ax = R.rk_axis(ch)
check("chart1: Rahu side / Ketu side by sign", set(ax["rahu_side"]) == {"Sun", "Mercury", "Venus", "Saturn"} and set(ax["ketu_side"]) == {"Mars", "Jupiter"} and "Moon" in ax["in_node_signs_sign_only"], ax)
j = R.read_planet(ch, "Jupiter", o)
check("chart1: five-factor reading of Jupiter", j["sign"] == "Capricorn" and j["sign_lord_factor"]["lord"] == "Saturn" and j["rear_12th"] == ["Moon", "Ketu"] and j["seventh"] == [] and j["trine_5th"] == [] and j["trine_9th"] == ["Sun", "Venus"], j["trine_9th"])
check("chart1: Jupiter debilitated in Capricorn; Mars 4th, Mercury and Saturn 10th from it", j["dignity"]["state"] == "debilitated" and D.pos_from(ch.sign("Jupiter"), ch.sign("Mars")) == 4 and D.pos_from(ch.sign("Jupiter"), ch.sign("Saturn")) == 10)
check("chart1: Jupiter's sign lord Saturn is the 10th from Jupiter", j["sign_lord_factor"]["lord_position_from_planet"] == 10)
v = R.read_planet(ch, "Venus", o)
check("chart1: Venus debilitated in Virgo", v["dignity"]["state"] == "debilitated")
check("chart1: Saturn exalted in Libra", R.read_planet(ch, "Saturn", o)["dignity"]["state"] == "exalted")
m = E.marriage(ch, o)
check("chart1: male marriage sutra: Venus 9th from Jupiter = promised", m["readings"]["astroindus_sutra"]["promised"] and m["readings"]["astroindus_sutra"]["position_of_venus_from_jupiter"] == 9)
ages = [w["age_from"] for w in T.nadi_age_windows(ch, "Jupiter", "Venus", [1], 60)]
check("chart1: Jupiter meets Venus around 7, 19, 31, 43, 55 (marriage near 30 in Rao)", [round(a) for a in ages] == [7, 19, 31, 43, 55], ages)
ages = [w["age_from"] for w in T.nadi_age_windows(ch, "Jupiter", "Jupiter", [1], 60)]
check("chart1: Jupiter returns to its natal sign near 12, 24, 36, 48 (Rao: boy at 36); mean-motion estimate within 1.5 y", [a for a in ages if a > 0] and all(abs(a - 12 * (i + 1)) < 1.5 for i, a in enumerate([a for a in ages if a > 0])), ages)

# ---------------- kartari and friend rules on synthetic charts
def mk(**kw):
    base = {"Sun": "Aries", "Moon": "Aries", "Mars": "Aries", "Mercury": "Aries", "Jupiter": "Aries", "Venus": "Aries", "Saturn": "Aries", "Rahu": "Aries"}
    base.update(kw); return C.build_manual(base)
# Mars in Leo (index 4); Sun (friend to Mars) in 2nd=Virgo, Jupiter (friend) in 12th=Cancer
c = C.build_manual({"Mars": "Leo", "Sun": "Virgo", "Jupiter": "Cancer", "Rahu": "Taurus"})
k = R.kartari(c, "Mars", o)
check("friendly kartari: Sun in 2nd and Jupiter in 12th support Mars", k["tone"] == "support" and k["overall"] == "friendly kartari", k["overall"])
# Mars with Mercury (enemy) in 2nd and Saturn (enemy) in 12th
c = C.build_manual({"Mars": "Leo", "Mercury": "Virgo", "Saturn": "Cancer", "Rahu": "Taurus"})
k = R.kartari(c, "Mars", o)
check("enemy kartari: Mercury 2nd and Saturn 12th damage Mars", k["tone"] == "damage" and k["overall"].startswith("enemy kartari"), k)
c = C.build_manual({"Mars": "Leo", "Mercury": "Virgo", "Sun": "Cancer", "Rahu": "Taurus"})
check("mixed kartari", R.kartari(c, "Mars", o)["tone"] == "mixed")
c = C.build_manual({"Saturn": "Leo", "Sun": "Aquarius", "Rahu": "Taurus"})
k = R.kartari(c, "Saturn", o)
check("empty 2nd and 12th flagged (Rao chart 18 type)", k["tone"] == "none" and "nothing adjoining" in k["overall"])
check("no friend in 2/12/7/5/9 -> cannot give good results (K03)", not k["has_friend_support"] and "cannot give good results" in k["friend_support_note"])
c = C.build_manual({"Sun": "Aries", "Saturn": "Libra", "Rahu": "Taurus"})
k = R.kartari(c, "Sun", o)
check("enemy in the 7th = maraka damage (K02)", "maximum damage" in (k["seventh_note"] or ""), k["seventh_note"])
c = C.build_manual({"Sun": "Aries", "Mars": "Libra", "Rahu": "Cancer"})
check("exalted Sun with friend Mars in 7th: exaltation can show results", any("can show" in n for n in R.kartari(c, "Sun", o)["dignity_notes"]))
c = C.build_manual({"Sun": "Aries", "Rahu": "Cancer"})
check("exalted with nothing in 2/7/12: exaltation gives little (K04)", any("gives little" in n for n in R.kartari(c, "Sun", o)["dignity_notes"]))
c = C.build_manual({"Sun": "Libra", "Saturn": "Scorpio", "Rahu": "Taurus"})
check("debilitated Sun with enemy Saturn in 2nd: magnified (K05)", any("magnified" in n for n in R.kartari(c, "Sun", o)["dignity_notes"]))
c = C.build_manual({"Sun": "Libra", "Mars": "Scorpio", "Rahu": "Taurus"})
check("debilitated Sun with friend Mars in 2nd: reduced (K05)", any("reduced" in n for n in R.kartari(c, "Sun", o)["dignity_notes"]))
# friendship option changes the result: Jupiter sees Venus as friend (Nadi) but enemy (Parashari)
c = C.build_manual({"Jupiter": "Leo", "Venus": "Virgo", "Rahu": "Taurus"})
check("friendship option changes Jupiter/Venus", R.kartari(c, "Jupiter", R.Opt(friendship="nadi_saptarishis"))["front_2nd"]["state"] == "friends" and R.kartari(c, "Jupiter", R.Opt(friendship="parashari_natural"))["front_2nd"]["state"] == "enemies")

# ---------------- relation hierarchy
c = C.build_manual({"Jupiter": "Aries", "Venus": "Aries", "Mars": "Leo", "Saturn": "Libra", "Mercury": "Gemini", "Sun": "Taurus", "Moon": "Pisces", "Rahu": "Cancer"})
rel = {r["planet"]: r for r in R.relations(c, "Jupiter", o)}
check("hierarchy weights from Jupiter", rel["Venus"]["weight"] == 100 and rel["Mars"]["weight"] == 75 and rel["Saturn"]["weight"] == 50 and rel["Mercury"]["weight"] == 25 and rel["Sun"]["weight"] == 15 and rel["Moon"]["weight"] == 15 and rel["Rahu"]["weight"] == 0)
rel2 = {r["planet"]: r for r in R.relations(c, "Jupiter", R.Opt(weights="check_order"))}
check("check_order profile ranks 2nd/12th above same sign", rel2["Sun"]["weight"] > rel2["Venus"]["weight"])
lp = R.linked_pairs(c, o)
check("linked pairs strongest first and exclude dead positions", lp[0]["weight"] == 100 and all(p["weight"] > 0 for p in lp))
raises("bad weights profile raises", lambda: R.Opt(weights="x").validate(), "weights")

# ---------------- effective chart (parivartana as own sign)
eff = R.effective_chart(ch)
check("parivartana swap puts Mercury in Virgo and Venus in Libra", eff.sign("Mercury") == 5 and eff.sign("Venus") == 6)
check("use_parivartana changes relations but not the original chart", ch.sign("Mercury") == 6 and R.working(ch, R.Opt(use_parivartana=True)).sign("Mercury") == 5)

# ---------------- body signatures
c = C.build_manual({"Sun": "Libra", "Saturn": "Scorpio", "Venus": "Virgo", "Rahu": "Taurus"})
bs = E.body_signatures(c, o)
sun = next(r for r in bs["planets"] if r["planet"] == "Sun")
check("body signatures: debilitated Sun with enemy Saturn in 2nd and Venus in 12th is strained", sun["strained"] and {"Saturn", "Venus"} <= set(sun["enemy_planets_around"]), sun)
check("body signatures: strained planets are listed first", bs["planets"][0]["strained"])
check("body signatures state the not-a-diagnosis scope", "not a diagnosis" in bs["scope"] and "medical advice" in bs["scope"])
c = C.build_manual({"Mars": "Leo", "Sun": "Virgo", "Jupiter": "Cancer", "Rahu": "Taurus"})
check("body signatures: supported Mars (friends both sides) is not strained", not next(r for r in E.body_signatures(c, o)["planets"] if r["planet"] == "Mars")["strained"])
check("tier C pair notes never appear as the primary documented note", all(r["documented_note"] is None or r["documented_note"]["tier"] != "C" for r in R.pair_themes(ch, o)))

# ---------------- movement and node degrees
c = C.build_manual({"Mars": {"sign": "Leo", "degree": 10, "retro": True}, "Venus": {"sign": "Cancer", "degree": 25}, "Rahu": {"sign": "Aries", "degree": 5}})
mv = R.movement(c)
check("retro Mars moves toward the previous sign and Venus there", mv["per_planet"]["Mars"]["moving_toward"][0]["planet"] == "Venus")
check("nodes are retrograde and move to the previous sign", mv["per_planet"]["Rahu"]["moving_toward_sign"] == "Pisces")
c = C.build_manual({"Saturn": "Aquarius", "Venus": "Aquarius", "Mars": "Leo", "Ketu": "Pisces"})
mv = R.movement(c)
check("direct planet in the sign before Ketu approaches Ketu", any(x["planet"] == "Saturn" for x in mv["approaching_nodes"]["toward_ketu"]))
c = C.build_manual({"Sun": {"longitude": 41.0}, "Rahu": {"longitude": 40.0}, "Jupiter": {"longitude": 42.0}, "Moon": {"longitude": 130.5}})
ax = R.rk_axis(c)
dn = ax["degree_school"]
check("degree school: Sun and Jupiter within 3 deg of Rahu; Sun near Jupiter", {x["planet"] for x in dn["near_rahu_or_ketu"]} >= {"Sun", "Jupiter"} and any(x["planet"] == "Sun" for x in dn["near_jupiter"]))
check("degree school: Moon within 3 deg of the axis midpoint (Rahu+90)", any(x["planet"] == "Moon" for x in dn["near_axis_midpoint"]))
c = C.build_manual({"Sun": "Aries", "Moon": "Libra", "Rahu": "Gemini"})
sp = {tuple(p["pair"]): p["separated"] for p in R.rk_axis(c)["separated_pairs"]}
check("Sun and Moon on opposite sides of the axis are separated (Basic Rules)", sp[("Sun", "Moon")] is True)

# ---------------- Bhrigu Bindu formula
b = T.bhrigu_bindu(C.build_manual({"Moon": {"longitude": 70.0}, "Rahu": {"longitude": 10.0}}))
check("Bhrigu Bindu: Rahu 10, Moon 70 -> 40", abs(b["longitude"] - 40.0) < 1e-9 and b["arc_rahu_to_moon_deg"] == 60.0)
b = T.bhrigu_bindu(C.build_manual({"Moon": {"longitude": 50.0}, "Rahu": {"longitude": 350.0}}))
check("Bhrigu Bindu wraps through 0 (Rahu 350, Moon 50 -> 20)", abs(b["longitude"] - 20.0) < 1e-9)
b = T.bhrigu_bindu(C.build_manual({"Moon": {"longitude": 10.0}, "Rahu": {"longitude": 70.0}}))
check("Bhrigu Bindu uses the forward arc Rahu->Moon (Rahu 70, Moon 10 -> arc 300, BB 220)", abs(b["longitude"] - 220.0) < 1e-9)
raises("Bhrigu Bindu needs degrees", lambda: T.bhrigu_bindu(C.build_manual({"Moon": "Aries", "Rahu": "Gemini"})), "degrees")

# ---------------- progression helper
c = C.build_manual({"Jupiter": {"sign": "Capricorn", "degree": 0.0}, "Saturn": "Aries", "Rahu": "Gemini"})
check("progressed Jupiter: age 0 in natal sign, 1.0 -> next, 12 -> back", T.progressed_sign(c, "Jupiter", 0.0) == 9 and T.progressed_sign(c, "Jupiter", 1.2) == 10 and T.progressed_sign(c, "Jupiter", 12.5) == 9)
check("progressed Rahu moves backward", T.progressed_sign(c, "Rahu", 5.0) != c.sign("Rahu") and T.progressed_sign(c, "Rahu", 0.1) == c.sign("Rahu"))
raises("manual chart cannot get real transits", lambda: T.ctx_for(c), "birth data")

# ---------------- Rao chart 15 (positions spelled out in words in the text: Moon and Saturn in Aries, Ketu in Leo, Jupiter in Libra,
# Venus in Scorpio, Sun and Mercury in Sagittarius, Mars and Rahu in Aquarius)
RAO15 = {"Moon": "Aries", "Saturn": "Aries", "Ketu": "Leo", "Jupiter": "Libra", "Venus": "Scorpio", "Sun": "Sagittarius", "Mercury": "Sagittarius",
         "Mars": "Aquarius", "Rahu": "Aquarius"}
c15 = C.build_manual(RAO15, "male")
check("chart15: nodes oppose (Rahu Aquarius / Ketu Leo)", c15.sign("Ketu") == 4 and c15.sign("Rahu") == 10)
pv = R.parivartana(c15)
check("chart15: Saturn-Mars exchange (Saturn in Aries, Mars in Aquarius)", len(pv) == 1 and pv[0]["planets"] == ["Mars", "Saturn"], pv)
check("chart15: Saturn is the 7th from Jupiter (Rao: Saturn in the 7th)", D.pos_from(c15.sign("Jupiter"), c15.sign("Saturn")) == 7)
sb = E.siblings(c15, o)
check("chart15: no planet behind Jupiter -> eldest (Rao); Ketu in Leo does not count", sb["planets_behind_jupiter"] == [] and any("eldest" in f["finding"] for f in sb["findings"]), sb["planets_behind_jupiter"])
sj = R.read_planet(c15, "Jupiter", o)
check("chart15: Venus 2nd from Jupiter (between Jupiter and Sun) - Jupiter/Venus enemies in the Parashari table", sj["front_2nd"] == ["Venus"] and R.kartari(c15, "Jupiter", R.Opt(friendship="parashari_natural"))["front_2nd"]["state"] == "enemies")
check("chart15: Moon and Saturn share a sign", c15.sign("Moon") == c15.sign("Saturn"))
check("chart15: Sun and Mercury share a sign (dual Sagittarius)", c15.sign("Sun") == c15.sign("Mercury") and D.MODALITY[c15.sign("Sun")] == "dual")
check("chart15: Jupiter is Rao's lone Ketu-side/Rahu-side planet? sides computed", set(R.rk_axis(c15)["rahu_side"]) | set(R.rk_axis(c15)["ketu_side"]) | set(R.rk_axis(c15)["in_node_signs_sign_only"]) == {"Sun", "Moon", "Mars", "Mercury", "Jupiter", "Venus", "Saturn"})

print("ALL PASSED" if not F else "FAILED %d" % len(F))
sys.exit(1 if F else 0)
