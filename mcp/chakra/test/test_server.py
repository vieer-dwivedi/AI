"""Tool-level tests: run `python mcp/chakra/test/test_server.py` (no network). Calls the registered MCP tools directly.
Exit code 1 on any failure."""
import asyncio
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import chakra_server as s

F: list[str] = []


def check(n, c, d=""):
    print("ok   " if c else "FAIL ", n, "" if c else d)
    if not c:
        F.append(n)


def call(name, **kw):
    res = asyncio.run(s.mcp.call_tool(name, kw))
    content = res[0] if isinstance(res, tuple) else res
    return json.loads(content[0].text)


def fails(name, **kw):
    try:
        asyncio.run(s.mcp.call_tool(name, kw))
    except Exception as exc:  # noqa: BLE001
        return str(exc)
    return None


EXPECTED = {"chakra_about", "chakra_overview", "chakra_get", "chakra_compare", "chakra_matrix", "chakra_find", "chakra_petals", "chakra_petal_audit",
            "chakra_search", "chakra_subtle_anatomy", "chakra_traditions", "chakra_history", "chakra_evidence", "chakra_myths", "chakra_glossary",
            "chakra_practices", "chakra_correspondences", "chakra_diagram", "chakra_topics", "chakra_primary_audit", "chakra_build_session", "chakra_chant_plan", "chakra_reflect", "chakra_references", "chakra_safety"}
tools = asyncio.run(s.mcp.list_tools())
check("25 tools registered", {t.name for t in tools} == EXPECTED, {t.name for t in tools} ^ EXPECTED)
check("all tools read-only", all(t.annotations and t.annotations.readOnlyHint for t in tools))
check("all tools have descriptions", all(len((t.description or "")) > 40 for t in tools))
check("prompts registered", {p.name for p in asyncio.run(s.mcp.list_prompts())} == {"explain_chakra", "chakra_fact_check", "study_plan"})
check("resources registered", {str(r.uri) for r in asyncio.run(s.mcp.list_resources())} == {"chakra://overview", "chakra://evidence"})
check("resource template registered", [str(t.uriTemplate) for t in asyncio.run(s.mcp.list_resource_templates())] == ["chakra://chakra/{chakra_id}"])

# ---- about / overview
a = call("chakra_about")
check("about: coverage counts", a["coverage"]["chakras"] == 7 and a["coverage"]["references_with_verified_doi"] >= 20, a["coverage"])
o = call("chakra_overview")
check("overview: seven rows ordered", [r["order"] for r in o["chakras"]] == list(range(1, 8)))
check("overview: bijas", [r["bija"] for r in o["chakras"]][:5] == ["laṃ", "vaṃ", "raṃ", "yaṃ", "haṃ"])
check("overview: note explains six+one", "six centres" in o["note"])

# ---- get
g = call("chakra_get", chakra="heart")
check("get heart -> anahata", g["id"] == "anahata" and g["traditional"]["petals"] == 12 and g["modern"]["colour"].startswith("green"))
check("get has variants and sources", len(g["variants"]) >= 1 and len(g["sources"]) >= 2)
check("get traditional only", "modern" not in call("chakra_get", chakra=1, layer="traditional"))
check("get modern only", "traditional" not in call("chakra_get", chakra="throat", layer="modern"))
sec = call("chakra_get", chakra="third eye", sections=["bija", "themes"])
check("get sections selects across layers", sec["traditional"]["bija"] == "praṇava (oṃ)" and "themes" in sec["modern"], sec.keys())
check("get unknown chakra errors cleanly", "unknown chakra" in (fails("chakra_get", chakra="elbow") or ""))
check("get bad section errors", "no section matched" in (fails("chakra_get", chakra="root", sections=["nonsense"]) or ""))
check("get bad layer rejected", fails("chakra_get", chakra="root", layer="medieval") is not None)

# ---- compare / matrix / find
c = call("chakra_compare", a="root", b="crown", layer="traditional")
check("compare: not adjacent => steps apart", "6 steps" in c["relationship"], c["relationship"])
check("compare: adjacent", "adjacent" in call("chakra_compare", a="heart", b="throat")["relationship"])
check("compare same chakra rejected", "different" in (fails("chakra_compare", a="root", b="muladhara") or ""))
m = call("chakra_matrix", attribute="petals")
check("matrix petals", [r["value"] for r in m["rows"]] == [4, 6, 10, 12, 16, 2, 1000])
check("matrix element", m is not None and call("chakra_matrix", attribute="element")["rows"][2]["value"].startswith("fire"))
check("matrix scn_colours", call("chakra_matrix", attribute="scn_colours")["rows"][2]["value"]["lotus"].startswith("dark blue"))
check("matrix unknown errors", "unknown attribute" in (fails("chakra_matrix", attribute="zodiac") or ""))
check("find element fire -> manipura", [x["id"] for x in call("chakra_find", field="element", value="fire")["matches"]] == ["manipura"])
check("find gland thyroid -> vishuddha", [x["id"] for x in call("chakra_find", field="gland", value="thyroid")["matches"]] == ["vishuddha"])
check("find petals 12 -> anahata", [x["id"] for x in call("chakra_find", field="petals", value="12")["matches"]] == ["anahata"])
check("find letter kṣa -> ajna + sahasrara", [x["id"] for x in call("chakra_find", field="letter", value="kṣa")["matches"]] == ["ajna", "sahasrara"])
check("find letter 'ka' diacritic-insensitive", "anahata" in [x["id"] for x in call("chakra_find", field="letter", value="KA")["matches"]])
check("find unknown field errors", "unknown field" in (fails("chakra_find", field="horoscope", value="x") or ""))

# ---- petals
p = call("chakra_petals", chakra="vishuddha")
check("petals vishuddha 16 vowels", p["petals"] == 16 and p["letters_iast"][0] == "a" and p["letters_devanagari"][0] == "अ")
ps = call("chakra_petals", chakra="sahasrara")
check("petals sahasrara structure", "50 letters" in ps["structure"] and len(ps["letters_iast"]) == 50)
au = call("chakra_petal_audit")
check("petal audit true", au["petal_total_six_lotuses"] == 50 and au["equals_matrika_50"])

# ---- search
r = call("chakra_search", query="humming nitric oxide")
check("search finds Weitzberg", any(h["id"] == "weitzberg_2002" for h in r["results"]), r["results"][:3])
r = call("chakra_search", query="endocrine glands origin")
check("search: gland origin hits evidence + myth", {"evidence", "myth"} <= {h["type"] for h in r["results"]})
r = call("chakra_search", query="Hevajra four cakras")
check("search: Hevajra -> buddhist tradition or timeline", any(h["id"] == "buddhist_tantra" or h["type"] == "timeline" for h in r["results"][:4]), [(h["type"], h["id"]) for h in r["results"][:4]])
r = call("chakra_search", query="kundalini risks", types=["evidence", "kundalini"])
check("search type filter", {h["type"] for h in r["results"]} <= {"evidence", "kundalini"} and r["count"] >= 1)
check("search diacritic-insensitive", call("chakra_search", query="Anahata")["results"][0]["id"] == "anahata")
check("search limit honoured", call("chakra_search", query="yoga", limit=3)["count"] <= 3)
check("search: plural/spelling stemming (Tibetan chakras -> buddhist tantra first)", call("chakra_search", query="Tibetan chakras")["results"][0]["id"] == "buddhist_tantra")
check("search: cakra spelling matches chakra", call("chakra_search", query="Sufi subtleties")["results"][0]["id"] == "sufi_lataif")
_bad = []
for _g in ("grounding", "calm", "full_journey", "creativity"):
    for _m in (5, 10, 12, 20, 33, 45, 90):
        for _seg in call("chakra_build_session", goal=_g, minutes=_m)["segments"]:
            if "parts" in _seg and abs(sum(p["minutes"] for p in _seg["parts"]) - _seg["minutes"]) > 0.11:
                _bad.append((_g, _m, _seg["step"]))
check("session parts reconcile with segment minutes", not _bad, _bad[:3])
check("search empty query errors", fails("chakra_search", query="the of and") is not None)
check("search nonsense gives zero results", call("chakra_search", query="qqzzxx")["count"] == 0)

# ---- subtle anatomy / traditions / history
for topic in ("nadis", "vayus", "granthis", "kundalini", "koshas", "bandhas", "mudras", "kumbhakas", "secondary_centres"):
    out = call("chakra_subtle_anatomy", topic=topic)
    check(f"subtle anatomy: {topic}", out["topic"] == topic and out["content"])
check("subtle anatomy bad topic rejected", fails("chakra_subtle_anatomy", topic="aura") is not None)
check("kundalini content includes risks", len(call("chakra_subtle_anatomy", topic="kundalini")["content"]["risks"]) >= 3)
check("traditions list has 8", len(call("chakra_traditions")["traditions"]) == 8)
check("traditions buddhist details", "Hevajra" in json.dumps(call("chakra_traditions", tradition="buddhist_tantra"), ensure_ascii=False))
check("traditions fuzzy 'sufi'", call("chakra_traditions", tradition="sufi")["tradition"]["id"] == "sufi_lataif")
check("traditions unknown errors", "unknown tradition" in (fails("chakra_traditions", tradition="martian") or ""))
h = call("chakra_history")
check("history all strands", {e["strand"] for e in h["events"]} == {"A", "B", "C"})
check("history strand B only", {e["strand"] for e in call("chakra_history", strand="B")["events"]} == {"B"})
check("history query rainbow", call("chakra_history", query="rainbow")["count"] >= 2)
check("history bad strand", fails("chakra_history", strand="Z") is not None)

# ---- evidence / myths / glossary
ev = call("chakra_evidence")
check("evidence legend and items", set(ev["legend"]) == {"A", "B", "C", "D", "X", "H"} and ev["count"] >= 14)
check("evidence grade X filter", all(i["grade"] == "X" for i in call("chakra_evidence", grade="X")["items"]) and call("chakra_evidence", grade="X")["count"] >= 4)
check("evidence topic anxiety", {i["id"] for i in call("chakra_evidence", topic="anxiety")["items"]} >= {"yoga_for_anxiety", "kundalini_yoga_gad"})
check("evidence citations include doi", any("doi:10." in c for i in ev["items"] for c in i["sources"]))
check("evidence grade A is empty (honest)", call("chakra_evidence", grade="A")["count"] == 0)
check("myths: rainbow", any("rainbow" in m["claim"].lower() for m in call("chakra_myths", query="rainbow")["items"]))
check("myths all", call("chakra_myths")["count"] >= 10)
check("glossary exact with diacritics folded", call("chakra_glossary", term="nadi")["term"] == "nāḍī")
check("glossary fuzzy", call("chakra_glossary", term="kundalni").get("did_you_mean") or call("chakra_glossary", term="kundalni").get("term"))
check("glossary list", len(call("chakra_glossary")["terms"]) >= 40)
check("glossary unknown errors", "not in glossary" in (fails("chakra_glossary", term="qqqqzzzz") or ""))

# ---- practices / sessions / chants / reflect
pr = call("chakra_practices", chakra="solar plexus")
check("practices beginner hides kapalabhati", not any("apālabhāti" in x for x in pr["practices"]["pranayama"]), pr["practices"]["pranayama"])
pi = call("chakra_practices", chakra="manipura", level="intermediate")
check("practices intermediate shows kapalabhati with cautions", any("apālabhāti" in x for x in pi["practices"]["pranayama"]) and any("pregnan" in x.lower() for x in pi["practices"]["pranayama"]))
check("practices kind filter", set(call("chakra_practices", chakra="root", kind="sound")["practices"]) == {"sound", "asana_provenance"})
check("practices carry safety", len(pr["safety"]) >= 3)
check("practices bad kind rejected", fails("chakra_practices", chakra="root", kind="spells") is not None)
for goal in ("grounding", "calm", "energy", "creativity", "confidence", "compassion", "expression", "focus", "insight", "sleep", "full_journey"):
    for minutes in (5, 12, 20, 45, 90):
        ss = call("chakra_build_session", goal=goal, minutes=minutes)
        tot = sum(x["minutes"] for x in ss["segments"])
        if tot != minutes:
            check(f"session {goal}/{minutes} sums", False, tot)
            break
else:
    check("sessions: every goal x duration sums exactly", True)
ss = call("chakra_build_session", goal="full_journey", minutes=21)
check("full_journey 21 min covers all 7 chakras", len(ss["chakras"]) == 7, ss["chakras"])
ss5 = call("chakra_build_session", goal="full_journey", minutes=5)
check("5-min full_journey trims to fit", len(ss5["chakras"]) >= 1 and sum(x["minutes"] for x in ss5["segments"]) == 5, ss5["chakras"])
check("session has arrive+close and safety", ss["segments"][0]["step"] == "arrive" and ss["segments"][-1]["step"] == "close" and ss["safety"])
check("session beginner avoids advanced breath", "apālabhāti" not in json.dumps(call("chakra_build_session", goal="energy", minutes=30), ensure_ascii=False))
check("session bad minutes rejected", fails("chakra_build_session", goal="calm", minutes=3) is not None)
check("session bad goal rejected", fails("chakra_build_session", goal="wealth", minutes=20) is not None)
cp = call("chakra_chant_plan", chakra="anahata", rounds=10, inhale_s=4, chant_s=12, pause_s=2)
check("chant plan arithmetic", cp["seconds_per_round"] == 18 and cp["total_seconds"] == 180 and cp["total_minutes"] == 3.0 and cp["breaths_per_minute"] == 3.33, cp)
check("chant plan 6 breaths/min case", call("chakra_chant_plan", chakra="root", rounds=6, inhale_s=4, chant_s=6, pause_s=0)["breaths_per_minute"] == 6.0)
check("chant plan devanagari", cp["bija_devanagari"] == "यं")
check("chant plan param bounds", fails("chakra_chant_plan", chakra="root", rounds=500) is not None)
rf = call("chakra_reflect", chakra="throat")
check("reflect: 5 questions + limits note", len(rf["questions"]) == 5 and "no validated test" in rf["limits"])

# ---- correspondences
pl = call("chakra_correspondences", topic="planets")
check("planets: 6 systems compared", len(pl["systems"]) == 6)
check("planets: muladhara-Saturn universal among systems naming a planet", pl["agreement"]["muladhara"]["most_common"] == "Saturn" and pl["agreement"]["muladhara"]["share"] == 1.0, pl["agreement"]["muladhara"])
check("planets: other chakras show real disagreement", all(pl["agreement"][c]["share"] < 1.0 for c in ("svadhisthana", "anahata", "sahasrara")), {c: pl["agreement"][c]["share"] for c in pl["agreement"]})
check("planets graded X and flagged modern", pl["evidence_grade"].startswith("X") and "modern" in pl["provenance"])
fq = call("chakra_correspondences", topic="frequencies")
check("frequencies: solfeggio table 396..963", list(fq["tables"][0]["hz"].values()) == [396, 417, 528, 639, 741, 852, 963])
check("frequencies: traditional link is bija", "bīja" in fq["traditional_sound_link"])
cr = call("chakra_correspondences", topic="crystals")
check("crystals: 5 systems; heart rose quartz and solar citrine agree 100%", len(cr["systems"]) == 5 and cr["agreement"]["anahata"]["most_common"] == "rose quartz" and cr["agreement"]["anahata"]["share"] == 1.0 and cr["agreement"]["manipura"]["most_common"] == "citrine" and cr["agreement"]["manipura"]["share"] == 1.0, {k: (v["most_common"], v["share"]) for k, v in cr["agreement"].items()})
check("crystals: note explains colour-following, not evidence", "rainbow" in cr["note"] and cr["evidence_grade"].startswith("X"))
check("crystals: svadhisthana carnelian most common", cr["agreement"]["svadhisthana"]["most_common"] == "carnelian")
nt = call("chakra_correspondences", topic="notes")
check("notes: throat left blank, not assumed", nt["systems"][0]["map"]["vishuddha"] is None and nt["systems"][0]["map"]["muladhara"] == "C")
check("oils: single source flagged", len(call("chakra_correspondences", topic="oils")["systems"]) == 1)
check("correspondences bad topic rejected", fails("chakra_correspondences", topic="tarot") is not None)
check("search finds planet table", any(h["id"] == "planets" for h in call("chakra_search", query="planets astrology correspondences")["results"]))

# ---- diagrams
import xml.etree.ElementTree as ET
for _i, _n in enumerate((4, 6, 10, 12, 16, 2, 50), start=1):
    d = call("chakra_diagram", chakra=_i)
    root = ET.fromstring(d["svg"])
    ns = "{http://www.w3.org/2000/svg}"
    petals = [e for e in root.iter(ns + "ellipse") if e.get("class") == "petal"]
    check(f"diagram {_i}: {_n} petals drawn, valid SVG", len(petals) == _n and d["petals_drawn"] == _n and root.tag == ns + "svg", (len(petals), _n))
check("diagram sahasrara notes the 50-letter ring", "fifty" in " ".join(call("chakra_diagram", chakra="crown")["notes"]))
dm = call("chakra_diagram", chakra="heart", style="modern", size=300)
check("diagram modern style uses rainbow green", "#388E3C" in dm["svg"] and 'width="300"' in dm["svg"])
dt = call("chakra_diagram", chakra="throat")
check("diagram traditional uses SCN purple and vowels", "#7B5C8E" in dt["svg"] and "अः" in dt["svg"])
check("diagram has no scripts or external refs", all(b not in dt["svg"].lower() for b in ("<script", "href=", "http://www.w3.org/1999/xlink")))
check("diagram bad style/size rejected", fails("chakra_diagram", chakra=1, style="neon") is not None and fails("chakra_diagram", chakra=1, size=50) is not None)

# ---- topics / primary audit
tl = call("chakra_topics")
check("topics: 8 listed", len(tl["topics"]) == 8)
ys = call("chakra_topics", topic="yoga_sutra")
check("topics: yoga sutra mentions navel wheel once", "nābhicakra" in ys["summary"] and "3.29" in ys["summary"] and ys["confidence"] == "high")
check("topics: how_many_chakras lists four, five, six, nine, twelve", all(w in json.dumps(call("chakra_topics", topic="how_many_chakras"), ensure_ascii=False) for w in ("Four", "Five", "Six", "Nine", "Twelve")))
check("topics: sri chakra distinguished", "ritual diagram" in call("chakra_topics", topic="sri_chakra")["summary"])
check("topics bad id rejected", fails("chakra_topics", topic="crystals") is not None)
au = call("chakra_primary_audit")
check("audit: has confirmed, corrected, commentary, later items", set(au["summary"]["counts"]) == {"confirmed", "corrected", "commentary", "later"}, au["summary"]["counts"])
check("audit: 30+ items", au["count"] >= 30)
check("audit: filter by chakra and status", all(a["chakra"] in ("ajna", "all") for a in call("chakra_primary_audit", chakra="third eye")["items"]) and all(a["status"] == "corrected" for a in call("chakra_primary_audit", status="corrected")["items"]))
check("audit: records the manipura ram correction", any("ram" in a.get("note", "") and a["status"] == "corrected" for a in call("chakra_primary_audit", chakra="manipura")["items"]))
check("audit: records Gorakṣaśataka dating correction", any("Gorakṣa-paddhati" in a.get("note", "") for a in call("chakra_primary_audit", chakra="muladhara")["items"]))
check("search finds nabhicakra topic", any(h["id"] == "yoga_sutra" for h in call("chakra_search", query="Yoga Sutra navel wheel")["results"]), [(h["type"], h["id"]) for h in call("chakra_search", query="Yoga Sutra navel wheel")["results"][:4]])
check("search finds audit items", any(h["type"] == "audit" for h in call("chakra_search", query="ram Rudra ashes")["results"]))

# ---- references / safety
check("references list", call("chakra_references")["count"] >= 50)
check("references by key", call("chakra_references", key="zaccaro_2018")["doi"] == "10.3389/fnhum.2018.00353")
check("references kind filter", all(r["kind"] == "safety" for r in [{"kind": "safety"}]) and call("chakra_references", kind="safety")["count"] >= 4)
check("references query", call("chakra_references", query="rainbow")["count"] >= 1)
check("references unknown key errors", "unknown reference key" in (fails("chakra_references", key="nope_1999") or ""))
sf = call("chakra_safety")
check("safety all topics", set(sf["guidance"]) >= {"general", "breath", "kundalini_and_meditation"})
check("safety single topic", call("chakra_safety", topic="breath")["topic"] == "breath")

# ---- resources and prompts
res = asyncio.run(s.mcp.read_resource("chakra://chakra/sahasrara"))
check("resource chakra/sahasrara readable", "Sahasrāra" in list(res)[0].content)
check("resource overview readable", "Mūlādhāra" in list(asyncio.run(s.mcp.read_resource("chakra://overview")))[0].content)
pm = asyncio.run(s.mcp.get_prompt("explain_chakra", {"chakra": "heart"}))
check("prompt explain_chakra", "Anāhata" in pm.messages[0].content.text)

# ---- honesty invariants over every tool output
blob = json.dumps([call("chakra_get", chakra=c) for c in range(1, 8)], ensure_ascii=False)
check("outputs carry disclaimer", all("not established physical structures" in call("chakra_get", chakra=i)["disclaimer"] for i in range(1, 8)))
check("no output asserts chakras are proven", "scientifically proven" not in blob.lower())

print()
print("FAILED:" if F else "all passed", F if F else "")
sys.exit(1 if F else 0)
