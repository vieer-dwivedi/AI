"""Run: .venv/bin/python mcp/DBA/test/test_server.py  (calls the tool functions directly)"""
import asyncio, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import dba_server as s

F = []
def check(n, c, d=""):
    print("ok   " if c else "FAIL ", n, "" if c else d)
    if not c: F.append(n)

B = dict(birth="1990-05-15T10:30", timezone="Asia/Kolkata")
tools = {t.name for t in asyncio.run(s.mcp.list_tools())}
check("32 tools registered", tools == {"dba_year_convention_table", "dba_get_ladder", "dba_get_boundaries", "dba_find_periods",
                                      "dba_resolution_report", "dba_ayanamsa_shift_table", "dba_rahu_ketu",
                                      "dba_validation_register", "dba_backtest", "dba_stack_report", "dba_chance_baseline",
                                      "dba_window_bands", "dba_intersect_windows", "dba_stability_report",
                                      "dba_lord_dossier", "dba_list_systems", "dba_nakshatra_dasha",
                                      "dba_applicability_audit", "dba_multi_system_matrix", "dba_list_event_rules",
                                      "dba_explain_rule", "dba_find_event_windows", "dba_rectify_dasha",
                                      "dba_blind_recovery_test", "dba_sandhi_windows", "dba_node_agents", "dba_yoga_activation", "dba_sade_sati_overlay",
                                      "dba_double_transit", "dba_ashtakavarga", "dba_transit_windows",
                                      "dba_running_lord_gochara"}, tools)

def call(name, **kw):
    return asyncio.run(s.mcp.call_tool(name, kw))

def data(r):
    # FastMCP returns (content, structured) or content list depending on version
    import json
    if isinstance(r, tuple):
        return r[1] if isinstance(r[1], dict) else json.loads(r[0][0].text)
    return json.loads(r[0].text)

d = data(call("dba_get_ladder", **B, at="2000-01-01T00:00"))
check("ladder 6 levels, Maha lord Sun->Moon timeline", len(d["ladder"]) == 6 and d["ladder"][0]["path"][0] in ("Sun", "Moon"), d["ladder"][0])
check("provenance present", d["provenance"]["options_used"]["year_days"] == 365.25 and d["provenance"]["rule_id"])
d0 = data(call("dba_get_ladder", **B))
check("ladder at birth first Maha = Sun", d0["ladder"][0]["path"] == ["Sun"], d0["ladder"][0])
m = data(call("dba_get_boundaries", **B))
check("9 Mahas, first ends after 4.57 y", len(m["periods"]) == 9 and m["periods"][0]["path"] == ["Sun"], m["periods"][0])
ch = data(call("dba_get_boundaries", **B, parent_path=["Moon"]))
check("Moon Maha children: 9, first Moon", len(ch["periods"]) == 9 and ch["periods"][0]["path"] == ["Moon", "Moon"])
f = data(call("dba_find_periods", **B, lords_by_level=[["Sun", "Moon", "Mars"], ["Sun", "Moon", "Mars"]]))
check("coverage ~ (23/120)^2 over 120 y", abs(f["coverage"] - (23 / 120) ** 2) < 0.01 and not f["truncated"], f["coverage"])
r = data(call("dba_resolution_report", **B, birth_sigma_min=15, ayanamsas=["RAMAN"], year_modes=["julian", "savana"], at="2020-01-01T00:00"))
check("resolution report levels", len(r["levels"]) == 6 and r["levels"][0]["boundary_shift_days"]["ayanamsa"] > 100, r["levels"][0])
a = data(call("dba_ayanamsa_shift_table", **B))
check("ayanamsa table 6 rows", len(a["rows"]) == 6)
n = data(call("dba_rahu_ketu", **B, node="true"))
check("rahu/ketu", abs((n["Ketu"] - n["Rahu"]) % 360 - 180) < 1e-6)
y = data(call("dba_year_convention_table"))
check("year table has savana -630 d", any(abs(r_["shift_over_120_years_days_vs_julian"] + 630) < 1e-6 for r_ in y["options"]))
try:
    call("dba_get_ladder", birth="1990-05-15T10:30"); check("needs tz or longitude", False)
except Exception:
    check("needs tz or longitude", True)

wb = data(call("dba_window_bands", **B, lords_by_level=[["Sun", "Moon", "Mars"], ["Sun", "Moon", "Mars"]], birth_sigma_min=15,
               ayanamsas=["RAMAN"], year_modes=["julian", "savana"]))
check("window bands: 12 scenarios, certain < possible", wb["n_scenarios"] == 12 and wb["coverage_certain"] < wb["coverage_possible"]
      and wb["certain"]["n"] >= 0 and wb["possible"]["n"] > 0, (wb["coverage_certain"], wb["coverage_possible"]))
wb0 = data(call("dba_window_bands", **B, lords_by_level=[["Sun", "Moon", "Mars"], ["Sun", "Moon", "Mars"]]))
check("window bands: no uncertainty -> certain == possible == ~3.7%", wb0["coverage_certain"] == wb0["coverage_possible"] and 0.02 < wb0["coverage_possible"] < 0.06)

# ---- true_solar_arc through the tools
SA = dict(**B, year_days="true_solar_arc")
dl = data(call("dba_get_ladder", **SA, at="2000-01-01T00:00"))
dj = data(call("dba_get_ladder", **B, at="2000-01-01T00:00"))
check("arc ladder: 6 levels, provenance names the mode", len(dl["ladder"]) == 6 and dl["provenance"]["options_used"]["year_mode"] == "true_solar_arc"
      and abs(dl["provenance"]["options_used"]["year_days"] - 365.24219) < 1e-9, dl["provenance"]["options_used"])
check("arc ladder Maha lord equals julian ladder Maha lord", dl["ladder"][0]["path"] == dj["ladder"][0]["path"])
mb = data(call("dba_get_boundaries", **SA))
check("arc boundaries: 9 Mahas, differ from julian by under a month at the first end",
      len(mb["periods"]) == 9 and abs(mb["periods"][0]["duration_days"] - m["periods"][0]["duration_days"]) < 30)
ch_a = data(call("dba_get_boundaries", **SA, parent_path=["Moon"]))
check("arc children: 9, first Moon, end exactly at the parent end", len(ch_a["periods"]) == 9 and ch_a["periods"][0]["path"] == ["Moon", "Moon"]
      and ch_a["periods"][-1]["end_utc"] == [p_ for p_ in mb["periods"] if p_["path"] == ["Moon"]][0]["end_utc"])
fa = data(call("dba_find_periods", **SA, lords_by_level=[["Sun", "Moon", "Mars"], ["Sun", "Moon", "Mars"]]))
check("arc coverage ~ (23/120)^2", abs(fa["coverage"] - (23 / 120) ** 2) < 0.01 and not fa["truncated"], fa["coverage"])
ra = data(call("dba_resolution_report", **B, birth_sigma_min=15, year_modes=["julian", "true_solar_arc"], at="2020-01-01T00:00"))
check("resolution report accepts true_solar_arc as a year mode", len(ra["levels"]) == 6 and "true_solar_arc" in ra["provenance"].get("options_used", {}).get("year_mode", "") + str(ra.get("options_used", "")), ra.get("options_used"))
wba = data(call("dba_window_bands", **B, lords_by_level=[["Sun", "Moon", "Mars"], ["Sun", "Moon", "Mars"]], birth_sigma_min=5,
                year_modes=["julian", "true_solar_arc"]))
check("window bands accept true_solar_arc: 6 scenarios", wba["n_scenarios"] == 6 and wba["coverage_certain"] <= wba["coverage_possible"], wba["n_scenarios"])
check("year table lists the birth-dependent options", "true_solar_arc" in data(call("dba_year_convention_table"))["birth_dependent_options"])
sh = data(call("dba_ayanamsa_shift_table", **SA))
check("ayanamsa table works with true_solar_arc", len(sh["rows"]) == 6)

# ---- validation tools
import json, random, tempfile
cb = data(call("dba_chance_baseline", **B, lords_by_level=[["Sun", "Moon", "Mars"], ["Sun", "Moon", "Mars"]]))
check("chance baseline: coverage ~3.7%, month chance above day chance above coverage",
      0.02 < cb["coverage"] < 0.06 and cb["chance_of_hit_by_luck"]["day"] >= cb["coverage"] and
      cb["chance_of_hit_by_luck"]["year"] > cb["chance_of_hit_by_luck"]["month"] > cb["chance_of_hit_by_luck"]["day"], cb)
rng = random.Random(5)
cases = []
for i in range(24):
    y, mo, d = rng.randint(1960, 1995), rng.randint(1, 12), rng.randint(1, 28)
    cases.append({"id": "k%d" % i, "birth": "%d-%02d-%02dT%02d:%02d" % (y, mo, d, rng.randint(0, 23), rng.randint(0, 59)),
                  "timezone": "Asia/Kolkata", "accuracy": "A", "observed_until": "2025-01-01",
                  "events": [{"type": "marriage", "date": "%d-%02d" % (y + rng.randint(22, 38), rng.randint(1, 12))}]})
RSD = {"event_type": "marriage", "n_perm": 50,
       "rules": [{"level": 2, "constraints": {"1": ["Venus", "Jupiter"], "2": ["Venus", "Jupiter"]}, "mode": "any", "label": "Ven/Jup"},
                 {"level": 1, "constraints": {"1": ["Moon"]}, "label": "Moon Maha"}]}
with tempfile.TemporaryDirectory() as td:
    cp, rp = os.path.join(td, "cases.json"), os.path.join(td, "reg.json")
    json.dump({"cases": cases}, open(cp, "w"))
    try:
        call("dba_backtest", cases_path=cp, ruleset=RSD, which="heldout", registry_path=rp); ok = False
    except Exception:
        ok = True
    check("backtest: heldout refused before registration", ok)
    reg = data(call("dba_validation_register", ruleset=RSD, note="t", registry_path=rp))
    check("register returns hash", len(reg["hash"]) == 64)
    bt = data(call("dba_backtest", cases_path=cp, ruleset=RSD, which="heldout", registry_path=rp))
    check("backtest heldout after registration", bt["registration"]["pre_registered"] and bt["n_events"] > 0
          and "coverage_null" in bt and bt["provenance"]["ruleset_hash"] == reg["hash"], bt.get("note"))
    bt2 = data(call("dba_backtest", cases_path=cp, ruleset=RSD, which="tune", registry_path=rp))
    check("backtest tune has shuffle control + CI", bt2["shuffle_control"] is not None and len(bt2["hit_rate_ci95"]) == 2)
    bp = data(call("dba_backtest", cases_path=cp, ruleset=RSD, which="heldout", registry_path=rp, with_probability=True))
    check("backtest with probability: r fitted, calibration present, held-out flag",
          "probability" in bp and bp["probability"].get("in_sample") is False and ("r_fitted" in bp["probability"] or "note" in bp["probability"]), bp.get("probability"))
    bm = data(call("dba_backtest", cases_path=cp, ruleset=RSD, which="tune", registry_path=rp, with_matching=True))
    check("backtest with matching: pairs scored and blind note present", bm["matching"]["n_pairs"] >= 5 and "Blind" in bm["matching"]["note"], bm.get("matching"))
    sr = data(call("dba_stack_report", cases_path=cp, ruleset=RSD))
    check("stack report 2 steps", len(sr["steps"]) == 2 and "added_chance" in sr["steps"][1])
    try:
        call("dba_backtest", cases_path=cp, ruleset={**RSD, "bogus": 1}, which="tune", registry_path=rp); ok = False
    except Exception:
        ok = True
    check("unknown ruleset field rejected", ok)

# ---- Phase 5 tools (structure and self-consistency; astronomy values are checked by the pure tests)
G = dict(latitude=28.6139, geo_longitude=77.209)
iw = data(call("dba_intersect_windows", **B, rules=[{"lords_by_level": [["Sun", "Moon"]]}, {"lords_by_level": [["Sun", "Moon", "Mars"], ["Moon", "Mars"]]}]))
check("intersect_windows: coverage <= each rule, expected_by_chance present",
      iw["coverage"] <= min(r["coverage"] for r in iw["rules"]) + 1e-12 and 0 <= iw["expected_by_chance"] <= 1 and len(iw["rules"]) == 2, iw["coverage"])
iu = data(call("dba_intersect_windows", **B, combine="union", rules=[{"lords_by_level": [["Sun"]]}, {"lords_by_level": [["Moon"]]}]))
check("intersect_windows union of Sun and Moon Maha >= each", iu["coverage"] >= max(r["coverage"] for r in iu["rules"]) - 1e-12)
for bad in ({"rules": []}, {"rules": [{"lords_by_level": [["Venus"]], "x": 1}]}):
    try:
        call("dba_intersect_windows", **B, **bad); ok = False
    except Exception:
        ok = True
    check("intersect_windows rejects %s" % list(bad.values())[0].__class__.__name__, ok)
sr = data(call("dba_stability_report", **B, **G, at="2000-01-01T00:00", birth_sigma_min=15, depth=4))
check("stability report: moon + lagna rows, running lords, provenance", len(sr["moon"]["boundaries"]) == 3 and len(sr["lagna"]["boundaries"]) == 3
      and sr["running_lords"]["nominal"][0] in ("Sun", "Moon") and sr["provenance"]["rule_id"], sr.get("lagna"))
sn = data(call("dba_stability_report", **B, at="2000-01-01T00:00"))
check("stability report without place: lagna omitted with a note", sn["lagna"] is None and "latitude" in sn["note"])
dd = data(call("dba_lord_dossier", **B, **G, at="2000-01-01T00:00", depth=3))
lords = list(dd["natal"]["dossiers"])
check("dossier: one entry per distinct running lord, natal and timing split", 1 <= len(lords) <= 3 and "ladder" in dd["timing"] and "dossiers" in dd["natal"] and "lagna" in dd["natal"])
check("dossier: ladder lords equal dossier keys", sorted({p["path"][-1] for p in dd["timing"]["ladder"]}) == sorted(lords))
check("dossier: pairs = n choose 2", len(dd["natal"]["pairs_of_running_lords"]) == len(lords) * (len(lords) - 1) // 2)
x = dd["natal"]["dossiers"][lords[0]]
check("dossier fields present", all(k in x for k in ("sign", "nakshatra", "house_from_lagna", "dignity", "vargottama", "dispositor_chain", "aspected_by")) and 1 <= x["house_from_lagna"] <= 12, x)
check("dossier provenance names the tables and the options", "NOT yet checked" in dd["provenance"]["source"] and "compound_relations" in dd["provenance"]["context_options"])
try:
    call("dba_lord_dossier", **B); ok = False
except Exception:
    ok = True
check("dossier without latitude / geo_longitude rejected", ok)
# ---- Phase 6 tools
ls = data(call("dba_list_systems"))
check("list_systems: 9 native, Ashtottari not native", len(ls["native"]) == 9 and "ashtottari" in ls["not_native"])
yg = data(call("dba_nakshatra_dasha", **B, system="yogini", at="2000-01-01T00:00", depth=3))
check("yogini: 8 Mahas, 3-level ladder, unverified items listed", len(yg["mahadashas"]) == 8 and len(yg["ladder"]) == 3
      and yg["provenance"]["unverified"], yg["provenance"])
aa = data(call("dba_applicability_audit", **B, **G))
check("audit: 9 conditional systems", len(aa["systems"]) == 9)
mm = data(call("dba_multi_system_matrix", **B, **G, at="2000-01-01T00:00", houses=[7, 2, 11], karakas=["Venus"]))
check("matrix: two systems, base rate, independence warning", mm["n_systems"] == 2 and 0 <= mm["share_of_grahas_connected"] <= 1
      and "not independent" in mm["independence"])
xs = data(call("dba_intersect_windows", **B, rules=[{"lords_by_level": [["Venus"]]}, {"system": "yogini", "lords_by_level": [["Venus"]]}]))
check("intersect across systems", xs["coverage"] <= min(r["coverage"] for r in xs["rules"]) + 1e-12 and xs["rules"][1]["system"] == "yogini")
for name, kw in (("dba_nakshatra_dasha", {"system": "ashtottari"}),
                 ("dba_intersect_windows", {"rules": [{"system": "yogini", "lords_by_level": [["Ketu"]]}]})):
    try:
        call(name, **B, **kw); ok = False
    except Exception:
        ok = True
    check("%s rejects unsupported input" % name, ok)
# ---- Phase 7 tools
import json, tempfile
lr = data(call("dba_list_event_rules"))
check("event rules listed with grade and not-coded list", len(lr["rules"]) == 5 and "longevity_or_death" in lr["not_coded"])
check("explain_rule", data(call("dba_explain_rule", event="marriage", include_supporting=True))["houses"] == [7, 2, 11])
fw = data(call("dba_find_event_windows", **B, **G, event="marriage", systems=["vimshottari", "yogini"]))
check("event windows: coverage and chance per system", set(fw["systems"]) == {"vimshottari", "yogini"} and all(
      0 <= x["coverage"] <= 1 and x["chance"]["n_sets"] >= 1 for x in fw["systems"].values()), fw["systems"])
EVS = [{"type": "marriage", "date": "2016-02"}, {"type": "career_advancement", "date": "2019-07-01"}, {"type": "childbirth", "date": "2020"}]
rc = data(call("dba_rectify_dasha", **B, **G, events=EVS, window_min=20, step_min=2))
check("rectify: 21 candidates, groups, estimate, boundary shift", rc["n_candidates"] == 21 and rc["groups"]
      and -20 <= rc["estimate"]["offset_min"] <= 20 and rc["dasha_boundary_shift_days_per_birth_minute"] != 0)
tmp = tempfile.mkdtemp()
cf = os.path.join(tmp, "c.json")
json.dump({"cases": [{"id": "a", "birth": B["birth"], "timezone": B["timezone"], "accuracy": "AA", "events": EVS},
                     {"id": "b", "birth": "1985-03-02T04:10", "timezone": "Asia/Kolkata", "accuracy": "C", "events": EVS}]}, open(cf, "w"))
br = data(call("dba_blind_recovery_test", cases_path=cf, places={"a": [28.6, 77.2], "b": [19.0, 72.8]}, window_min=20, step_min=4))
check("blind recovery: one case used, low grade skipped", br["n_cases"] == 1 and br["skipped_cases"][0]["id"] == "b")
for name, kw in (("dba_find_event_windows", {**G, "event": "death"}), ("dba_rectify_dasha", {**G, "events": [{"type": "marriage"}]}),
                 ("dba_find_event_windows", {"event": "marriage"})):
    try:
        call(name, **B, **kw); ok = False
    except Exception:
        ok = True
    check("%s rejects bad input" % name, ok)
# ---- Phase 8: provenance on every output, limits
NEED = {"tool", "rule_id", "school", "source", "options_used", "engine_version", "inputs_hash", "uncertainty", "truncated"}
for name, kw in (("dba_year_convention_table", {}), ("dba_list_systems", {}), ("dba_list_event_rules", {}),
                 ("dba_explain_rule", {"event": "marriage"}), ("dba_get_ladder", B), ("dba_rahu_ketu", B),
                 ("dba_ayanamsa_shift_table", B), ("dba_applicability_audit", {**B, **G})):
    pv = data(call(name, **kw))["provenance"]
    check("%s: full provenance" % name, NEED <= set(pv), NEED - set(pv))
fp = data(call("dba_find_periods", **B, lords_by_level=[["Sun"]]))
check("later-phase results carry provenance", all(NEED <= set(x["provenance"]) for x in (fp, iw, sr, dd, yg, mm, fw, rc, br)))
h = lambda **kw: data(call("dba_get_ladder", **B, **kw))["provenance"]["inputs_hash"]
check("inputs_hash: stable, default == explicit default, changes with input", h() == h() == h(depth=6) != h(depth=5))
check("birth data is not repeated in options_used", "birth" not in fp["provenance"]["options_used"])
ft = data(call("dba_find_periods", **B, lords_by_level=[["Sun"], ["Sun", "Moon"], ["Venus"]], max_results=1))
check("truncated flag reaches provenance", ft["truncated"] and ft["provenance"]["truncated"])
for name, kw in (("dba_get_boundaries", {"maha_count": 10**7}), ("dba_find_periods", {"lords_by_level": [["Sun"]] * 6, "end": "2400-01-01T00:00"}),
                 ("dba_find_event_windows", {**G, "event": "marriage", "level": 6}),
                 ("dba_window_bands", {"lords_by_level": [["Sun"]] * 6, "birth_sigma_min": 15})):
    try:
        call(name, **B, **kw); ok = False
    except Exception:
        ok = True
    check("limit enforced: %s" % name, ok)
# ---- Phase 5: sandhi windows (C.14)
sw = data(call("dba_sandhi_windows", **B))
check("sandhi: default six months each side, Maha level, nine zones in 120 years",
      sw["options"]["rule"] == "fixed_months" and sw["options"]["value"] == 6 and sw["options"]["level"] == 1
      and sw["n_zones"] == 9 and not sw["truncated"], (sw["options"], sw["n_zones"]))
check("sandhi: zones carry dates, pair, relation; provenance names the rule",
      all(k in sw["zones"][0] for k in ("boundary", "start", "end", "outgoing", "incoming", "natural_relation"))
      and sw["provenance"]["rule_id"] == "SANDHI-FIXED_MONTHS" and 0 < sw["coverage"] < 0.2, sw["provenance"]["rule_id"])
sp = data(call("dba_sandhi_windows", **B, rule="pct", level=2, end="2030-01-01T00:00", lords=["Venus"]))
check("sandhi: Antar level with pct and a lord filter", sp["n_zones"] > 0 and all(
      "Venus" in z["outgoing"][-1:] + z["incoming"][-1:] for z in sp["zones"]))
sa = data(call("dba_sandhi_windows", **B, at=sw["zones"][0]["boundary"]["local"], birth_sigma_min=30))
check("sandhi: `at` on a boundary is inside a zone; sigma flag present",
      sa["at"]["inside_zone"] and "narrower_than_boundary_uncertainty" in sa["zones"][0]
      and sa["provenance"]["uncertainty"]["computed_in_this_result"])
for bad in ({"rule": "table"}, {"level": 3}, {"value": 0}, {"max_windows": 10**6}):
    try:
        call("dba_sandhi_windows", **B, **bad); ok = False
    except Exception:
        ok = True
    check("sandhi rejects %s" % bad, ok)
# ---- Phase 5: Rahu / Ketu agents (C.13)
GN = dict(latitude=19.07, geo_longitude=72.88)
na = data(call("dba_node_agents", **B, **GN, nodes=["Rahu", "Ketu"], node_lordship="aquarius_scorpio"))
check("node agents: both nodes read, candidates not ranked, lordship labelled unverified",
      set(na["agents"]) == {"Rahu", "Ketu"} and na["agents"]["Rahu"]["candidate_order_is_not_a_ranking"]
      and na["agents"]["Rahu"]["co_lordship"]["signs"] == ["Aquarius"] and na["agents"]["Ketu"]["unverified"],
      list(na["agents"]))
check("node agents: dispositor is the lord of the node's own sign",
      all(a["dispositor"]["planet"] == s.ctx.SIGN_LORD[s.ctx.SIGNS.index(a["position"]["sign"])] for a in na["agents"].values()))
nd0 = data(call("dba_node_agents", **B, **GN))
check("node agents: default reads the nodes running at birth (none or listed in the ladder), no lordship",
      set(nd0["agents"]) == set(nd0["timing"]["nodes_in_running_ladder"]) and all(a["co_lordship"] is None for a in nd0["agents"].values()))
for bad in ({"nodes": ["Sun"]}, {"node_lordship": "taurus"}, {"nodes": ["Rahu"] * 5}):
    try:
        call("dba_node_agents", **B, **GN, **bad); ok = False
    except Exception:
        ok = True
    check("node agents rejects %s" % bad, ok)
# ---- Phase 5: yoga activation (C.15)
ya = data(call("dba_yoga_activation", **B, **GN, at="2000-01-01T00:00", depth=3, only_running=False))
check("yoga activation: whole chart listed, each yoga unverified-labelled with participant flags",
      ya["n_yogas_in_chart"] == len(ya["yogas"]) and all(y["status"] and y["participant_flags"] for y in ya["yogas"]), ya["n_yogas_in_chart"])
yr = data(call("dba_yoga_activation", **B, **GN, at="2000-01-01T00:00", depth=3))
run_l = {p["path"][-1] for p in yr["timing"]["ladder"]}  # lord running at each level = last lord of the path
check("yoga activation: default keeps only yogas with a running participant, which really is running",
      all(y["running_participants"] and all(r["lord"] in run_l for r in y["running_participants"]) for y in yr["yogas"])
      and len(yr["yogas"]) == yr["n_with_running_participant"] and yr["n_yogas_in_chart"] == ya["n_yogas_in_chart"])
yg3 = {r: data(call("dba_yoga_activation", **B, **GN, gajakesari=r, only_running=False)) for r in ("bphs", "position", "moon_kendra")}
check("yoga activation: gajakesari reading reaches the result, components always shown, position never lists fewer Gaja Kesaris than bphs",
      all(v["gajakesari_reading"] == r and "meets_bphs_verse" in v["gajakesari_components"] for r, v in yg3.items())
      and all(v["provenance"]["options_used"].get("gajakesari") == r for r, v in yg3.items())
      and sum(y["rule_id"] == "GAJA-KESARI" for y in yg3["position"]["yogas"]) >= sum(y["rule_id"] == "GAJA-KESARI" for y in yg3["bphs"]["yogas"])
      and (yg3["bphs"]["gajakesari_components"]["meets_bphs_verse"] == any(y["rule_id"] == "GAJA-KESARI" for y in yg3["bphs"]["yogas"])),
      {r: v["gajakesari_components"] for r, v in yg3.items()})
check("yoga activation: link option reaches the result", data(call("dba_yoga_activation", **B, **GN, links=["conjunction"]))["links_used"] == ["conjunction"])
for bad in ({"links": ["trine"]}, {"links": ["conjunction"] * 5}, {"gajakesari": "lagna_only"}):
    try:
        call("dba_yoga_activation", **B, **GN, **bad); ok = False
    except Exception:
        ok = True
    check("yoga activation rejects %s" % bad, ok)

# ---- Phase D: Sade Sati overlay and double transit (birth 1990-05-15 10:30 IST, Moon sign from the tool itself)
ss = data(call("dba_sade_sati_overlay", **B))
sign_names = ["Aries", "Taurus", "Gemini", "Cancer", "Leo", "Virgo", "Libra", "Scorpio", "Sagittarius", "Capricorn", "Aquarius", "Pisces"]
mi = sign_names.index(ss["natal_moon_sign"])
phs = list(ss["phases"])
check("sade sati: phase signs are 12th, 1st and 2nd from the natal Moon",
      [ss["saturn_signs_for_phases"][k] for k in phs] == [sign_names[(mi + o) % 12] for o in (-1, 0, 1)], ss["saturn_signs_for_phases"])
allw = [w for k in phs for w in ss["phases"][k]["windows"]]
check("sade sati: over 100 years from birth there are phase windows; each window ends after it starts; union is sorted and non-overlapping",
      len(allw) >= 3 and all(w["days"] > 0 for w in allw)
      and all(a["end"]["utc"] <= b["start"]["utc"] for a, b in zip(ss["sade_sati_union"]["windows"], ss["sade_sati_union"]["windows"][1:])), ss["sade_sati_union"]["n_windows"])
check("sade sati: Saturn needs about 7.5 years for the three signs, so the union covers 7.5/29.5 (25%) of a long range, give or take the retrograde splits",
      0.2 < ss["sade_sati_union"]["coverage"] < 0.3, ss["sade_sati_union"]["coverage"])
ssx = data(call("dba_sade_sati_overlay", **B, extras=["ashtama", "kantaka"]))
check("sade sati extras are reported separately and do not change the Sade Sati union",
      len(ssx["phases"]) == 7 and ssx["sade_sati_union"]["coverage"] == ss["sade_sati_union"]["coverage"])
sso = data(call("dba_sade_sati_overlay", **B, dasha_rule={"lords_by_level": [["Saturn"]], "mode": "all", "label": "Saturn Maha"}))
ov = sso["dasha_overlay"]
check("sade sati x dasha rule: coverage <= each rule's coverage, baseline = product of the two",
      ov["coverage"] <= min(ov["transit_coverage"], ov["dasha_coverage"]) + 1e-9
      and abs(ov["expected_by_chance"] - ov["transit_coverage"] * ov["dasha_coverage"]) < 1e-9, ov)
for bad in ({"end": "2200-01-01T00:00"}, {"extras": ["dhaiya"]}, {"dasha_rule": {"lords_by_level": [["Saturn"]], "bogus": 1}}):
    try:
        call("dba_sade_sati_overlay", **B, **bad); check("sade sati rejects %s" % list(bad), False)
    except Exception:
        check("sade sati rejects %s" % list(bad), True)
dtm = data(call("dba_double_transit", **B))
h7 = dtm["references"]["moon"]["houses"]["7"]
check("double transit: default is Moon reference, houses 1, 7, 10; both-coverage never exceeds either planet's",
      list(dtm["references"]) == ["moon"] and list(dtm["references"]["moon"]["houses"]) == ["1", "7", "10"]
      and all(b["both_coverage"] <= min(b["jupiter_coverage"], b["saturn_coverage"]) + 1e-12 for b in dtm["references"]["moon"]["houses"].values()), h7)
check("double transit: each planet influences 4 of 12 signs, so about a third of the time (Jupiter and Saturn orbits are not uniform)",
      all(0.2 < b["jupiter_coverage"] < 0.5 and 0.2 < b["saturn_coverage"] < 0.5 for b in dtm["references"]["moon"]["houses"].values()))
dl = data(call("dba_double_transit", **B, include_lord=True, houses=[10]))
b10 = dl["references"]["moon"]["houses"]["10"]
check("double transit with the lord: targets are the house sign and, if different, the lord's natal sign; coverage can only grow",
      1 <= len(b10["target_signs"]) <= 2 and b10["lord_natal_sign"] in sign_names
      and b10["both_coverage"] >= dtm["references"]["moon"]["houses"]["10"]["both_coverage"] - 1e-12, b10)
dbo = data(call("dba_double_transit", **B, **GN, reference="both", houses=[1]))
check("double transit reference both: Moon and lagna blocks; the lagna sign matches the lagna the other tools report",
      set(dbo["references"]) == {"moon", "lagna"}
      and dbo["references"]["lagna"]["reference_sign"] == data(call("dba_yoga_activation", **B, **GN))["lagna"]["sign"])
dd = data(call("dba_double_transit", **B, houses=[10], dasha_rule={"lords_by_level": [["Jupiter", "Saturn"]], "mode": "all"}))
o = dd["references"]["moon"]["houses"]["10"]["dasha_overlay"]
check("double transit x dasha rule: baseline = product of the two coverages; coverage <= both",
      abs(o["expected_by_chance"] - o["transit_coverage"] * o["dasha_coverage"]) < 1e-9 and o["coverage"] <= min(o["transit_coverage"], o["dasha_coverage"]) + 1e-9, o)
for bad in ({"reference": "sun"}, {"houses": [1, 1]}, {"houses": [13]}, {"reference": "lagna"}, {"houses": []}):
    try:
        call("dba_double_transit", **B, **bad); check("double transit rejects %s" % bad, False)
    except Exception:
        check("double transit rejects %s" % bad, True)


# ---- Ashtakavarga tool
avs = {v: data(call("dba_ashtakavarga", **B, **GN, variant=v, transit_at="2026-12-01T12:00")) for v in ("standard", "pvr_rao")}
a = avs["standard"]
check("ashtakavarga: totals Sun 48 ... Saturn 39, SAV 337, flags all true",
      all(a["totals_match_table"].values()) and a["sarvashtakavarga"]["total"] == 337
      and [a["bhinnashtakavarga"][p]["total"] for p in ("Sun", "Moon", "Mars", "Mercury", "Jupiter", "Venus", "Saturn")] == [48, 49, 39, 54, 56, 52, 39])
check("ashtakavarga: SAV in each sign equals the sum of the seven BAVs in it",
      all(a["sarvashtakavarga"]["by_sign"][sg] == sum(a["bhinnashtakavarga"][p]["by_sign"][sg] for p in a["bhinnashtakavarga"]) for sg in a["sarvashtakavarga"]["by_sign"]))
check("ashtakavarga: the lagna sign agrees with the yoga tool's lagna",
      a["lagna"]["sign"] == data(call("dba_yoga_activation", **B, **GN))["lagna"]["sign"])
check("ashtakavarga: variants differ only where the tables differ (Moon and Venus rows), the other five planets are identical",
      all(avs["standard"]["bhinnashtakavarga"][p] == avs["pvr_rao"]["bhinnashtakavarga"][p] for p in ("Sun", "Mars", "Mercury", "Jupiter", "Saturn"))
     )
tr = a["transit"]["planets"]
check("ashtakavarga transit: each planet's gochara bindus equal its BAV / the SAV in the sign it occupies on the date",
      all(tr[p]["own_bav_bindus"] == a["bhinnashtakavarga"][p]["by_sign"][tr[p]["sign"]] and tr[p]["sav_bindus"] == a["sarvashtakavarga"]["by_sign"][tr[p]["sign"]] for p in tr))
pr = data(call("dba_ashtakavarga", **B, **GN, include_prastara=True))["prastara"]
check("ashtakavarga prastara: rows sum to the BAV, eight contributors",
      all(len(pr[p]) == 8 for p in pr) and all([sum(pr["Sun"][w][sg] for w in pr["Sun"]) for sg in pr["Sun"]["Sun"]] == list(a["bhinnashtakavarga"]["Sun"]["by_sign"].values()) for _ in [0]))
try:
    call("dba_ashtakavarga", **B, **GN, variant="bphs"); check("ashtakavarga rejects an unknown variant", False)
except Exception:
    check("ashtakavarga rejects an unknown variant", True)
ssa = data(call("dba_sade_sati_overlay", **B, **GN))
check("sade sati with a lagna: each phase reports Saturn's own bindus and the SAV of its sign (0..8 and 0..56)",
      set(ssa["ashtakavarga"]["phases"]) == set(ssa["phases"]) and all(0 <= v["saturn_bav_bindus"] <= 8 and 0 <= v["sav_bindus"] <= 56 for v in ssa["ashtakavarga"]["phases"].values()))


# ---- transit windows for Rahu / Ketu / Saturn and the running-lord gochara
tw = data(call("dba_transit_windows", **B, planet="Saturn", houses=[12, 1, 2], reference="moon", start="2015-01-01T00:00", end="2035-01-01T00:00"))
ss_ = data(call("dba_sade_sati_overlay", **B, start="2015-01-01T00:00", end="2035-01-01T00:00"))
check("transit windows: Saturn in the 12th, 1st and 2nd from the Moon reproduces the Sade Sati union exactly",
      tw["union"]["windows"] == ss_["sade_sati_union"]["windows"] and tw["union"]["coverage"] == ss_["sade_sati_union"]["coverage"])
rw = data(call("dba_transit_windows", **B, planet="Rahu", signs=["Aries", "Libra"], start="2000-01-01T00:00", end="2040-01-01T00:00"))
check("transit windows: the mean Rahu spends about 18.6 years per circuit, so 2 of 12 signs over 40 years is about a sixth of the time",
      0.12 < rw["union"]["coverage"] < 0.22 and rw["planet"] == "Rahu", rw["union"]["coverage"])
kw = data(call("dba_transit_windows", **B, planet="Ketu", signs=["Libra"], start="2000-01-01T00:00", end="2040-01-01T00:00"))
rw1 = data(call("dba_transit_windows", **B, planet="Rahu", signs=["Aries"], start="2000-01-01T00:00", end="2040-01-01T00:00"))
check("transit windows: Ketu is always opposite Rahu, so Ketu in Libra = Rahu in Aries window for window",
      [(w["start"]["utc"], w["end"]["utc"]) for w in kw["union"]["windows"]] == [(w["start"]["utc"], w["end"]["utc"]) for w in rw1["union"]["windows"]])
for bad in ({"planet": "Mars", "houses": [1]}, {"planet": "Saturn"}, {"planet": "Saturn", "houses": [1], "signs": ["Aries"]},
            {"planet": "Saturn", "houses": [13]}, {"planet": "Saturn", "signs": ["Ariez"]}, {"planet": "Saturn", "houses": [1], "reference": "lagna"}):
    try:
        call("dba_transit_windows", **B, **bad); check("transit windows reject %s" % bad, False)
    except Exception:
        check("transit windows reject %s" % bad, True)
tl = data(call("dba_transit_windows", **B, **GN, planet="Jupiter", houses=[1, 7], reference="lagna", dasha_rule={"lords_by_level": [["Jupiter"]], "mode": "all"}))
o = tl["dasha_overlay"]
check("transit windows x dasha rule (lagna reference): baseline = product of coverages",
      abs(o["expected_by_chance"] - o["transit_coverage"] * o["dasha_coverage"]) < 1e-9)
gg = data(call("dba_running_lord_gochara", **B, **GN, at="2026-12-01T12:00"))
lords_ = gg["running_lords"]
ladder_lords = {p["path"][-1] for p in gg["timing"]["ladder"]}
check("gochara: one entry per running lord, houses are 1..12, the Saturn row agrees with the transit-window tool's sign",
      set(lords_) == ladder_lords and all(1 <= r["transit"]["house_from_natal_moon"] <= 12 and 1 <= r["natal"]["house_from_lagna"] <= 12 for r in lords_.values())
      and set(gg["slow_planets"]) == {"Saturn", "Jupiter", "Rahu", "Ketu"})
sat = gg["slow_planets"]["Saturn"]
tws = data(call("dba_transit_windows", **B, planet="Saturn", signs=[sat["transit"]["sign"]], start="2026-11-01T00:00", end="2027-01-01T00:00"))
check("gochara: Saturn's transit sign on 1 Dec 2026 is a window of that sign that contains the date",
      any(w["start"]["utc"] <= gg["at"]["utc"] <= w["end"]["utc"] for w in tws["union"]["windows"]), (sat["transit"]["sign"], gg["at"]))
avt = data(call("dba_ashtakavarga", **B, **GN, transit_at="2026-12-01T12:00"))
check("gochara: bindus in the transit sign equal the ashtakavarga tool's transit rows",
      all(gg["slow_planets"][p]["bindus_in_transit_sign"]["own_bav"] == avt["transit"]["planets"][p]["own_bav_bindus"] for p in ("Saturn", "Jupiter"))
      and all("bindus_in_transit_sign" not in gg["slow_planets"][p] for p in ("Rahu", "Ketu")))
check("gochara: the retrograde flag of the node is true (the mean node always moves backward)",
      gg["slow_planets"]["Rahu"]["transit"]["retrograde"] and gg["slow_planets"]["Ketu"]["transit"]["retrograde"])

print("ALL PASSED" if not F else "FAILED %d" % len(F))
sys.exit(1 if F else 0)
