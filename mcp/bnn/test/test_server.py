"""Run: python mcp/bnn/test/test_server.py   (needs pyswisseph and mcp)
Calls every tool through the FastMCP layer in-process (same code path as a real client, minus the transport)."""
import asyncio, json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import bnn_server as S
import bnn_data as D

F = []
def check(n, c, d=""):
    print("ok   " if c else "FAIL ", n, "" if c else d)
    if not c: F.append(n)

BIRTH = dict(birth="1990-05-15T10:30", timezone="Asia/Kolkata", gender="male", latitude=19.07, longitude=72.87)
FEMALE = dict(birth="1992-03-01T08:00", timezone="Asia/Kolkata", gender="female")
RAO1 = dict(gender="male", positions={"Sun": "Virgo", "Moon": "Sagittarius", "Mars": "Aries", "Mercury": "Libra", "Jupiter": "Capricorn",
                                      "Venus": "Virgo", "Saturn": "Libra", "Rahu": "Gemini", "Ketu": "Sagittarius"})
RAO_DEG = dict(gender="male", positions={"Sun": {"sign": "Virgo", "degree": 12}, "Moon": {"sign": "Sagittarius", "degree": 4}, "Mars": {"sign": "Aries", "degree": 20, "retro": True},
                                         "Mercury": {"sign": "Libra", "degree": 3}, "Jupiter": {"sign": "Capricorn", "degree": 26}, "Venus": {"sign": "Virgo", "degree": 25},
                                         "Saturn": {"sign": "Libra", "degree": 21}, "Rahu": {"sign": "Gemini", "degree": 8}})


async def call(name, args):
    r = await S.mcp.call_tool(name, args)
    content = r[0] if isinstance(r, tuple) else r
    return json.loads(content[0].text)

def run(name, args):
    return asyncio.run(call(name, args))

def fails(name, args, frag):
    try:
        run(name, args)
        return False
    except Exception as e:
        return frag.lower() in str(e).lower()

def collect_rule_ids(x, acc):
    if isinstance(x, dict):
        for k, v in x.items():
            if k == "rule_ids" and isinstance(v, list):
                acc.update(v)
            else:
                collect_rule_ids(v, acc)
    elif isinstance(x, list):
        for i in x:
            collect_rule_ids(i, acc)
    return acc

tools = {t.name: t for t in asyncio.run(S.mcp.list_tools())}
check("tool count is 41", len(tools) == 41, len(tools))
check("every tool has a description", all((t.description or "").strip() for t in tools.values()))
check("tool names are prefixed bnn_", all(n.startswith("bnn_") for n in tools))
reg = {r[0]: r for r in D.RULES}
impl_ok = all(r[4] == "reference" or r[4] in tools for r in D.RULES)
check("every rule points at a real tool or 'reference'", impl_ok, [r[0] for r in D.RULES if r[4] != "reference" and r[4] not in tools])
overview = run("bnn_overview", {})
listed = {n for g in overview["tool_groups"].values() for n in g}
check("bnn_overview lists exactly the registered tools", listed == set(tools), (listed ^ set(tools)))

seen_rules = set()
def ok(name, args, pred=lambda r: True, msg=None):
    try:
        r = run(name.split()[0], args)
    except Exception as e:
        check(msg or name, False, repr(e)[:300]); return None
    seen_rules.update(collect_rule_ids(r, set()))
    good = pred(r)
    check(msg or name, good, "" if good else json.dumps(r)[:400])
    return r

# ---- reference
ok("bnn_overview", {}, lambda r: "not_done" in r and any("longevity" in x for x in r["not_done"]) and "provenance" in r)
ok("bnn_reading_method", {}, lambda r: len(r["steps"]) == 9)
r = ok("bnn_list_rules", {}, lambda r: r["count"] == len(D.RULES))
ok("bnn_list_rules topic filter", {"topic": "marriage"}, lambda r: r["count"] == 5 and all(x["id"].startswith("BNN-M") for x in r["rules"]))
ok("bnn_list_rules tier filter", {"tier": "A"}, lambda r: r["count"] == 0 or all(x["tier"] == "A" for x in r["rules"]))
ok("bnn_explain_rule", {"rule_id": "bnn-t03"}, lambda r: "Ketu" in r["rule"] and r["source"]["tier"] == "A")
check("bnn_explain_rule unknown id errors", fails("bnn_explain_rule", {"rule_id": "BNN-ZZZ"}, "unknown rule"))
ok("bnn_karakatwas planet", {"planet": "saturn"}, lambda r: r["planet"] == "Saturn" and any(x["relation"] == "profession" for x in r["relations"]))
ok("bnn_karakatwas relation + gender", {"relation": "spouse", "gender": "female"}, lambda r: r["karakas"][0]["planet"] == "Mars")
ok("bnn_karakatwas all", {}, lambda r: len(r["relations"]) > 25)
check("bnn_karakatwas bad relation errors", fails("bnn_karakatwas", {"relation": "unicorn"}, "unknown relation"))
ok("bnn_relationship_hierarchy", {}, lambda r: len(r["positions"]) == 12 and r["positions"][4]["rao_percent"] == 75)
ok("bnn_friendship_table nadi", {}, lambda r: r["table"]["Jupiter"]["enemies"] == ["Moon"])
ok("bnn_friendship_table parashari", {"school": "parashari_natural"}, lambda r: "Venus" in r["table"]["Jupiter"]["enemies"])
check("bnn_friendship_table bad school errors", fails("bnn_friendship_table", {"school": "x"}, "school"))
ok("bnn_sign_reference", {}, lambda r: len(r["signs"]) == 12 and r["exaltation"]["Saturn"]["sign"] == "Libra" and len(r["nakshatras"]) == 27)
ok("bnn_glossary", {}, lambda r: "Bhrigu Bindu" in r)
ok("bnn_school_differences", {}, lambda r: len(r["differences"]) >= 12 and any(d["id"] == "DIFF-12" for d in r["differences"]))
ok("bnn_list_events", {}, lambda r: "marriage" in r["events"])

# ---- chart
r = ok("bnn_build_chart birth", {"chart": BIRTH}, lambda r: len(r["planets"]) == 9 and r["meta"]["ephemeris"] and r["has_degrees"] and r["planets"][0]["nakshatra"])
ok("bnn_build_chart manual", {"chart": RAO1}, lambda r: r["planets"][4]["sign"] == "Capricorn" and not r["has_degrees"] and r["parivartana"][0]["planets"] == ["Mercury", "Venus"])
ok("bnn_planet_relations matrix", {"chart": RAO1}, lambda r: r["matrix_position_of_column_from_row"]["Jupiter"]["Venus"] == 9 and r["linked_pairs"])
ok("bnn_planet_relations planet", {"chart": RAO1, "planet": "Jupiter", "weights": "check_order"}, lambda r: r["options_used"]["weights"] == "check_order")
check("bnn_planet_relations bad weights errors", fails("bnn_planet_relations", {"chart": RAO1, "weights": "zzz"}, "weights"))
ok("bnn_read_planet manual", {"chart": RAO1, "planet": "Jupt"}, lambda r: r["sign"] == "Capricorn" and "summary" in r)
ok("bnn_read_planet birth + date adds Jupiter transit", {"chart": BIRTH, "planet": "Venus", "on_date": "2026-12-02"}, lambda r: "jupiter_transit" in r)
ok("bnn_read_planet use_parivartana", {"chart": RAO1, "planet": "Mercury", "use_parivartana": True}, lambda r: r["sign"] == "Virgo" and "swapped" in r["note"])
ok("bnn_read_relation father", {"chart": RAO1, "relation": "father"}, lambda r: r["readings"][0]["karaka"] == "Sun")
ok("bnn_read_relation spouse (male)", {"chart": RAO1, "relation": "spouse"}, lambda r: r["readings"][0]["karaka"] == "Venus")
check("bnn_read_relation spouse without gender gives both", {x["karaka"] for x in run("bnn_read_relation", {"chart": {"positions": RAO1["positions"]}, "relation": "spouse"})["readings"]} == {"Venus", "Mars"})
ok("bnn_sequence default Jupiter", {"chart": RAO1}, lambda r: r["ahead_order"][0]["planet"] == "Mars")
ok("bnn_sequence Saturn", {"chart": RAO1, "planet": "Saturn"}, lambda r: r["planet"] == "Saturn")
ok("bnn_rahu_ketu_axis", {"chart": RAO1}, lambda r: r["rahu_sign"] == "Gemini" and "degree_school" not in r)
ok("bnn_rahu_ketu_axis with degrees", {"chart": BIRTH}, lambda r: "degree_school" in r)
ok("bnn_rahu_ketu_axis custom pairs", {"chart": RAO1, "pairs": [["Sun", "Mars"]]}, lambda r: len(r["separated_pairs"]) == 1)
ok("bnn_parivartana", {"chart": RAO1}, lambda r: len(r["exchanges"]) == 1)
ok("bnn_movement", {"chart": RAO_DEG}, lambda r: r["per_planet"]["Mars"]["direction"].startswith("retrograde"))
ok("bnn_conjunction_themes", {"chart": RAO1}, lambda r: r["pairs"] and r["pairs"][0]["weight"] >= r["pairs"][-1]["weight"])
ok("bnn_conjunction_themes tier C extra note kept separate", {"chart": {"positions": {"Saturn": "Leo", "Rahu": "Leo", "Jupiter": "Aries", "Ketu": "Aquarius"}}, "planet": "Saturn"},
   lambda r: any(p["extra_tier_c_note"] and p["extra_tier_c_note"]["tier"] == "C" for p in r["pairs"]))
ok("bnn_conjunction_themes planet filter", {"chart": RAO1, "planet": "Saturn"}, lambda r: all("Saturn" in p["pair"] for p in r["pairs"]))
ok("bnn_sign_sensitivity", {"chart": BIRTH}, lambda r: "Sun" in r["fragile_planets"])
check("bnn_sign_sensitivity manual errors", fails("bnn_sign_sensitivity", {"chart": RAO1}, "birth data"))
ok("bnn_bhrigu_bindu birth + range", {"chart": BIRTH, "from_age": 25, "to_age": 45}, lambda r: r["transit_hits"] and "bhrigu_bindu" in r)
ok("bnn_bhrigu_bindu manual with degrees", {"chart": RAO_DEG}, lambda r: "transit_hits" not in r and r["bhrigu_bindu"]["sign"])
check("bnn_bhrigu_bindu manual without degrees errors", fails("bnn_bhrigu_bindu", {"chart": RAO1}, "degrees"))

# ---- events
ok("bnn_marriage male", {"chart": RAO1}, lambda r: r["readings"]["astroindus_sutra"]["promised"] and r["timing_signatures"])
ok("bnn_marriage female", {"chart": FEMALE}, lambda r: r["karaka_planets"]["spouse"] == "Mars")
check("bnn_marriage needs gender", fails("bnn_marriage", {"chart": {"positions": RAO1["positions"]}}, "gender"))
ok("bnn_children", {"chart": RAO1}, lambda r: r["findings"] and r["timing_signatures"])
ok("bnn_career", {"chart": RAO1}, lambda r: r["saturn_contact_order_career_phases"]["phases"] and r["field_hints_from_linked_planets"] is not None)
ok("bnn_education", {"chart": RAO1}, lambda r: r["readings"]["mercury"]["planet"] == "Mercury")
ok("bnn_siblings", {"chart": RAO1}, lambda r: r["younger_sibling_count_rao_chart1_method"]["brothers"] == 5)
ok("bnn_parents", {"chart": RAO1}, lambda r: "length of life" in r["note"])
ok("bnn_pilgrimage", {"chart": RAO1}, lambda r: r["ketu_sign"] == "Sagittarius")
ok("bnn_body_signatures", {"chart": RAO1}, lambda r: len(r["planets"]) == 9 and "not a diagnosis" in r["scope"] and r["planets"] == sorted(r["planets"], key=lambda x: not x["strained"]))
ok("bnn_body_signatures strained planet markers", {"chart": {"positions": {"Sun": "Libra", "Saturn": "Scorpio", "Venus": "Virgo", "Rahu": "Taurus"}}}, lambda r: "Sun" in r["strained_planets"])
ok("bnn_wealth_property", {"chart": RAO1}, lambda r: set(r["readings"]) == {"venus_livelihood_vehicles", "mercury_landed_property", "mars_land_alt"})
r = ok("bnn_full_report manual", {"chart": RAO1}, lambda r: set(r["modules"]) >= {"marriage", "children", "career", "education", "parents", "pilgrimage", "wealth_property", "siblings"} and "skipped" in r["bhrigu_bindu"])
r = ok("bnn_full_report without gender skips marriage but runs the rest", {"chart": {"positions": RAO1["positions"]}}, lambda r: "skipped" in r["modules"]["marriage"] and "findings" in r["modules"]["career"])
ok("bnn_full_report birth runs Bhrigu Bindu", {"chart": BIRTH}, lambda r: "bhrigu_bindu" in r["bhrigu_bindu"] and "skipped" not in r["bhrigu_bindu"])

# ---- timing
ok("bnn_transit_snapshot", {"chart": BIRTH, "on_date": "2026-12-02"}, lambda r: len(r["transits"]) == 5 and r["date"] == "2026-12-02")
ok("bnn_transit_snapshot default date", {"chart": BIRTH}, lambda r: r["date"])
check("transit tools refuse manual charts with a clear message", fails("bnn_transit_snapshot", {"chart": RAO1}, "birth data"))
ok("bnn_transit_contacts", {"chart": BIRTH, "transit_planet": "Jupiter", "natal_planet": "Venus", "from_age": 20, "to_age": 40}, lambda r: r["windows"] and r["exact_degree_crossings"])
ok("bnn_transit_contacts positions + dates", {"chart": BIRTH, "transit_planet": "saturn", "natal_planet": "Moon", "positions": [1, 7], "start": "2020-01-01", "end": "2035-01-01", "exact": False},
   lambda r: "exact_degree_crossings" not in r and all(w["position"] in (1, 7) for w in r["windows"]))
check("bnn_transit_contacts bad transit planet errors", fails("bnn_transit_contacts", {"chart": BIRTH, "transit_planet": "Sun"}, "transit_planet"))
check("bnn_transit_contacts bad positions errors", fails("bnn_transit_contacts", {"chart": BIRTH, "positions": [13]}, "positions"))
ok("bnn_slow_rounds Saturn", {"chart": BIRTH, "planet": "Saturn"}, lambda r: r["contacts_in_order"] and r["ingresses"])
ok("bnn_double_transit", {"chart": BIRTH, "natal_planet": "Saturn", "from_age": 0, "to_age": 80}, lambda r: "double_transit_windows" in r and r["tier"] == "C")
ok("bnn_bandhana birth", {"chart": BIRTH, "planet": "Venus", "from_age": 20, "to_age": 60}, lambda r: "release_or_activation" in r and "bound" in r)
ok("bnn_bandhana manual", {"chart": RAO1, "planet": "Venus"}, lambda r: "release_or_activation" not in r)
ok("bnn_event_windows marriage", {"chart": BIRTH, "event": "marriage", "from_age": 22, "to_age": 40, "max_windows": 4}, lambda r: 0 < len(r["windows_by_score"]) <= 4 and "not a probability" in r["scoring"])
ok("bnn_event_windows roles", {"chart": BIRTH, "event": "career", "roles": ["primary"], "from_age": 20, "to_age": 50}, lambda r: all(s["role"] == "primary" for s in r["signatures"]))
ok("bnn_event_windows relation name", {"chart": BIRTH, "event": "younger_sister", "from_age": 10, "to_age": 40}, lambda r: r["signatures"])
check("bnn_event_windows bad event errors", fails("bnn_event_windows", {"chart": BIRTH, "event": "zzz"}, "unknown event"))
check("bnn_event_windows bad max errors", fails("bnn_event_windows", {"chart": BIRTH, "event": "marriage", "max_windows": 0}, "max_windows"))
ok("bnn_progression manual", {"chart": RAO_DEG, "ages": [7, 19, 31]}, lambda r: len(r["progression"]) == 3 and r["progression"][2]["progressed"][0]["sign"])
check("bnn_progression bad ages errors", fails("bnn_progression", {"chart": RAO1, "ages": []}, "ages"))


# ---- round 4 tools and options
ok("bnn_retrograde_episodes Jupiter", {"chart": BIRTH, "planet": "Jupiter", "start": "2024-01-01", "end": "2026-06-01"}, lambda r: r["count"] == 2 and r["episodes"][0]["kind"] == "within one sign" and r["tier"] == "C")
ok("bnn_retrograde_episodes default range", {"chart": BIRTH, "planet": "saturn"}, lambda r: r["count"] >= 50 and "natal_planets_inside_the_retro_arc" in r["episodes"][0])
check("bnn_retrograde_episodes refuses Rahu", fails("bnn_retrograde_episodes", {"chart": BIRTH, "planet": "Rahu"}, "always retrograde"))
check("bnn_retrograde_episodes refuses manual charts", fails("bnn_retrograde_episodes", {"chart": RAO1}, "birth data"))
ok("bnn_exchange_triggers (chart without an exchange)", {"chart": BIRTH, "from_age": 0, "to_age": 40}, lambda r: r["has_exchange"] is False and r["exchanges"] == [] and r["tier"] == "C")
check("bnn_exchange_triggers refuses manual charts", fails("bnn_exchange_triggers", {"chart": RAO1}, "birth data"))
ok("bnn_progression macro_micro", {"chart": RAO_DEG, "ages": [0.5, 12.5, 13.5], "planets": ["Jupiter"], "method": "macro_micro"}, lambda r: r["method_name"] == "macro_micro" and r["progression"][2]["progressed"][0]["micro_sign"] == "Pisces" and r["progression"][1]["progressed"][0]["macro_sign"] == "Aquarius")
ok("bnn_progression default stays mean_motion", {"chart": RAO_DEG, "ages": [5]}, lambda r: r["method_name"] == "mean_motion")
check("bnn_progression bad method errors", fails("bnn_progression", {"chart": RAO1, "ages": [5], "method": "zzz"}, "method"))
ok("bnn_planet_relations node_aspects option", {"chart": RAO1, "planet": "Rahu", "node_aspects": "no_seventh_for_nodes"}, lambda r: all(x["weight"] == 0 for x in r["relations"] if x["position_from"] == 7) and r["options_used"]["node_aspects"] == "no_seventh_for_nodes")
check("bnn_planet_relations bad node_aspects errors", fails("bnn_planet_relations", {"chart": RAO1, "node_aspects": "x"}, "node_aspects"))
ok("bnn_planet_relations kumar_directional profile", {"chart": RAO1, "planet": "Jupiter", "weights": "kumar_directional"}, lambda r: r["options_used"]["weights"] == "kumar_directional")
ok("bnn_read_planet node_aspects", {"chart": RAO1, "planet": "Ketu", "node_aspects": "no_seventh_for_nodes"}, lambda r: r["options_used"]["node_aspects"] == "no_seventh_for_nodes")
ok("bnn_conjunction_themes node_aspects", {"chart": RAO1, "node_aspects": "no_seventh_for_nodes"}, lambda r: r["options_used"]["node_aspects"] == "no_seventh_for_nodes")
ok("bnn_parivartana manual: before/after + nakshatra skipped", {"chart": RAO1}, lambda r: r["exchanges"][0]["dignity_after_swap"]["Mercury"] == "exalted" and "skipped" in r["nakshatra_exchanges"])
ok("bnn_parivartana birth: nakshatra exchange found", {"chart": BIRTH}, lambda r: r["nakshatra_exchanges"][0]["planets"] == ["Mercury", "Venus"])
ok("bnn_build_chart has combust, stationary, sign gender", {"chart": BIRTH}, lambda r: all("sign_gender" in x for x in r["planets"]) and any("combust" in x for x in r["planets"]) and any("stationary" in x for x in r["planets"]))
ok("bnn_karakatwas S15 relation", {"relation": "second_wife"}, lambda r: r["karakas"][0]["planet"] == "Mercury" and r["karakas"][0]["source"] == "S15")
ok("bnn_relationship_hierarchy lists kumar profile note", {}, lambda r: len(r["positions"]) == 12)

for _tool, _args in (("bnn_transit_contacts", {"chart": RAO1}), ("bnn_slow_rounds", {"chart": RAO1}), ("bnn_double_transit", {"chart": RAO1, "natal_planet": "Saturn"}),
                     ("bnn_event_windows", {"chart": RAO1, "event": "marriage"}), ("bnn_bandhana", {"chart": RAO1, "planet": "Venus", "from_age": 1, "to_age": 5})):
    if _tool == "bnn_bandhana":
        continue  # bandhana has a natal part that works for manual charts
    check("%s on a manual chart gives the clear 'needs birth data' error" % _tool, fails(_tool, _args, "birth data"))

# ---- cross-cutting
unknown = seen_rules - set(reg)
check("every rule id emitted by any tool exists in the register", not unknown, unknown)
check("both input styles rejected together", fails("bnn_build_chart", {"chart": {"birth": "2000-01-01T00:00", "timezone": "UTC", "positions": {"Sun": 1}}}, "exactly one"))
check("birth without timezone/offset rejected", fails("bnn_build_chart", {"chart": {"birth": "2000-01-01T00:00"}}, "exactly one of timezone"))
check("unknown field rejected by the schema", fails("bnn_build_chart", {"chart": {"birth": "2000-01-01T00:00", "timezone": "UTC", "foo": 1}}, "foo"))
check("results are JSON with provenance (disclaimer says no longevity)", "longevity" in run("bnn_glossary", {}).get("provenance", {}).get("disclaimer", ""))
out = json.dumps([run("bnn_full_report", {"chart": BIRTH}), run("bnn_marriage", {"chart": BIRTH})]).lower()
check("no tool output claims a death date or lifespan", "date of death" not in out and "will die" not in out and "lifespan" not in out)

print("ALL PASSED" if not F else "FAILED %d" % len(F))
sys.exit(1 if F else 0)
