import pathlib
import re
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

import pytest

import pl_astro
import pl_eras
import pl_logic as L
import pl_methods
import pl_safety
import pl_science
import pl_themes
from pl_kb import STANCES

KB = L.load_kb()


# ------------------------------------------------------------------ data integrity
def test_size_and_categories():
    assert len(KB) >= 400
    cats = KB.categories()
    for c in ["history", "person", "tradition", "technique", "school", "science", "case", "safety", "theme", "era", "astro", "glossary", "book", "org", "faq"]:
        assert cats.get(c, 0) >= 5, c


def test_every_entry_well_formed():
    for e in KB.all():
        assert e.id and re.fullmatch(r"[a-z0-9_\-]+", e.id), e.id
        assert e.title.strip() and e.summary.strip(), e.id
        assert e.stance in STANCES
        assert len(e.summary) < 1500, e.id
        assert "\n\n\n" not in e.summary


def test_attributed_entries_have_sources():
    missing = [e.id for e in KB.all() if e.category in ("science", "person", "case", "history_x") and not e.sources]
    assert not missing, missing


def test_topic_map_ids_exist():
    for grp, ids in L.TOPIC_MAP.items():
        for i in ids:
            assert KB.get(i), (grp, i)


def test_no_unsupported_certainty_phrases():
    bad = re.compile(r"\b(proves? reincarnation|reincarnation is (?:real|true|proven)|scientifically proven)\b", re.I)
    for e in KB.all():
        text = " ".join((e.title, e.summary) + e.body)
        for m in bad.finditer(text):
            # allowed only when negated nearby
            ctx = text[max(0, m.start() - 40): m.end() + 10].lower()
            assert any(w in ctx for w in ("not ", "no ", "cannot", "never", "nor ", "doesn't", "does not", "claim")), (e.id, ctx)


def test_era_data_consistent():
    ids = set()
    for e in pl_eras.ERAS:
        assert e["id"] not in ids
        ids.add(e["id"])
        assert e["start"] < e["end"], e["id"]
        for key in ("clothing", "footwear", "food_drink", "housing", "money_trade", "tools_tech", "writing_language", "causes_of_death", "notes"):
            assert e[key].strip(), (e["id"], key)
        assert e["absent"] and e["regions"]
    for a in pl_eras.ANACHRONISMS:
        assert a["terms"] and isinstance(a["default"], int)
        for r in a.get("exempt", []):
            assert r in ("americas", "europe", "india", "east asia", "africa", "mideast")
        for r in a.get("regions", {}):
            assert r in ("americas", "europe", "india", "east asia", "africa", "mideast"), (a["id"], r)


def test_population_table_monotonic():
    years = [y for y, _, _ in pl_eras.POPULATION]
    assert years == sorted(years)
    for _, lo, hi in pl_eras.POPULATION:
        assert 0 < lo <= hi
    mids = [(lo + hi) / 2 for _, lo, hi in pl_eras.POPULATION]
    # growth never reverses by more than the 14th-century dip (Black Death)
    for a, b in zip(mids, mids[1:]):
        assert b >= a * 0.85


def test_screening_items_consistent():
    for k, (label, sev, advice) in pl_safety.SCREEN_ITEMS.items():
        assert sev in ("red", "amber", "info")
        assert label and advice
    assert sum(1 for v in pl_safety.SCREEN_ITEMS.values() if v[1] == "red") >= 6


def test_hypotheses_complete():
    assert len(pl_science.HYPOTHESES) == 9
    for h in pl_science.HYPOTHESES:
        for k in ("id", "name", "idea", "explains_well", "struggles_with", "needs_to_show"):
            assert h[k]


def test_themes_have_three_layers():
    assert len(pl_themes.THEMES) >= 25
    for t in pl_themes.THEMES:
        assert t["claim"] and t["conventional"] and t["care"], t["id"]


def test_timeline_sorted_and_dated():
    ys = [y for y, _, _ in __import__("pl_history").TIMELINE]
    assert len(ys) >= 30
    assert min(ys) < 0 and max(ys) >= 2020


def test_astro_tables_complete():
    assert set(pl_astro.KETU_IN_HOUSE) == set(range(1, 13))
    assert set(pl_astro.HOUSE_THEMES) == set(range(1, 13))
    assert len(pl_astro.WESTERN_SOUTH_NODE) == 12


# ------------------------------------------------------------------ search quality
@pytest.mark.parametrize("query,expected", [
    ("affect bridge", "tech_bridge_affect"),
    ("Bridey Murphy", "case_bridey_murphy"),
    ("Leininger", "case_james_leininger"),
    ("Wambach", "person_wambach"),
    ("Spanos hypnosis experiment", "sci_spanos_1991"),
    ("imagination inflation", "sci_imagination_inflation"),
    ("Tibetan book of the dead bardo", "trad_buddhism_tibetan"),
    ("Druze reincarnation", "trad_islam"),
    ("life between lives", "tech_lbl"),
    ("birthmarks matching wounds", "sci_birthmarks"),
    ("cryptomnesia", "sci_cryptomnesia"),
    ("who should not do regression", "safety_contraindications"),
    ("how to choose a practitioner", "safety_red_flags_practitioner"),
    ("population souls objection", "sci_population"),
    ("Ketu in 12th house", "astro_ketu_houses"),
    ("grounding after a session", "tech_closing_grounding"),
    ("Yoga Sutra past births", "trad_karma_samskara"),
    ("false fame effect", "sci_source_monitoring"),
    ("QHHT", "tech_qhht"),
    ("Woolger deep memory process", "tech_dmp"),
])
def test_search_golden(query, expected):
    ids = [h["id"] for h in KB.search(query, limit=3)]
    assert expected in ids, (query, ids)


def test_find_by_alias():
    assert KB.find("Stevenson").id == "person_stevenson"
    assert KB.find("dops") is not None
    assert KB.find("zzz-no-such-thing-qq") is None


# ------------------------------------------------------------------ screening
def test_screen_levels():
    full_false = {k: False for k in pl_safety.SCREEN_ITEMS}
    assert L.screen_client({})["level"] == "not_screened"
    assert L.screen_client(full_false)["level"] == "green"
    assert L.screen_client({**full_false, "pregnancy": True})["level"] == "amber"
    assert L.screen_client({**full_false, "pregnancy": True, "suicidal_thoughts": True})["level"] == "red"
    assert L.screen_client({**full_false, "strong_belief_or_disbelief": True})["level"] == "green"
    # partial or unrecognised answers can never produce a clean result
    assert L.screen_client({"suicidal_thoughts": False})["level"] == "incomplete"
    r = L.screen_client({"not_a_key": True})
    assert r["unknown_keys"] == ["not_a_key"] and r["level"] == "incomplete"
    assert L.screen_client({"suicidal_thoughts": True})["level"] == "red"
    assert L.screen_client({"suicidal_thoughts": True})["crisis_resources"]
    assert L.screen_client({})["items"]


def test_unscreened_plan_warns():
    p = L.build_session_plan("x", "standard")
    assert p["status"] == "ok" and p["screening_level"] == "unscreened"
    assert p["notes"][0].startswith("SCREENING NOT DONE")
    assert L.build_session_plan("x", "standard", None, "incomplete")["screening_level"] == "unscreened"
    assert not L.build_session_plan("x", "standard", None, "green")["notes"][0].startswith("SCREENING")


# ------------------------------------------------------------------ session plans
@pytest.mark.parametrize("approach", list(L.APPROACHES))
def test_plan_every_approach(approach):
    p = L.build_session_plan("test", approach, None, "green")
    assert p["status"] == "ok" and p["phases"]
    assert p["phases"][0]["key"] in ("intake", "induction")
    assert "no scientific evidence" in p["consent_statement"]
    assert p["total_minutes"] > 0


def test_plan_blocked_on_red_and_validation():
    assert L.build_session_plan("x", "standard", None, "red")["status"] == "blocked"
    assert "error" in L.build_session_plan("x", "nope")
    assert "error" in L.build_session_plan("x", "standard", 5)
    assert "error" in L.build_session_plan("x", "standard", None, "purple")


def test_plan_interlife_toggle():
    keys = lambda p: [ph["key"] for ph in p["phases"]]
    assert "interlife" in keys(L.build_session_plan("", "lbl", 240))
    assert "interlife" not in keys(L.build_session_plan("", "standard", 120))
    assert "interlife" in keys(L.build_session_plan("", "standard", 120, include_interlife=True))
    assert "interlife" not in keys(L.build_session_plan("", "lbl", 240, include_interlife=False))


def test_plan_scales_with_duration():
    a = L.build_session_plan("", "standard", 60)["total_minutes"]
    b = L.build_session_plan("", "standard", 180)["total_minutes"]
    assert b > a * 2


def test_plan_scripts_toggle():
    p = L.build_session_plan("", "standard", 120, include_scripts=False)
    assert not any("script" in ph for ph in p["phases"])
    p = L.build_session_plan("", "standard", 120, include_scripts=True)
    assert any("script" in ph for ph in p["phases"])


def test_scripts_do_not_assert_reality():
    for name, s in pl_methods.INDUCTION_SCRIPTS.items():
        assert not re.search(r"\b(past life|previous life|former life|you were)\b", s, re.I), name


def test_question_bank_is_neutral():
    for phase, qs in pl_methods.QUESTION_BANK.items():
        for q in qs:
            r = L.analyze_question(q)
            assert r["neutrality_score"] >= 65, (phase, q, r["flags"])


# ------------------------------------------------------------------ leading-question analyser
@pytest.mark.parametrize("q", [
    "Were you a soldier in the war?",
    "You are a woman in ancient Egypt, aren't you?",
    "Can you see who killed you?",
    "Surely you remember your husband?",
    "Isn't it true you drowned?",
])
def test_analyzer_flags_leading(q):
    assert L.analyze_question(q)["verdict"] != "neutral"


@pytest.mark.parametrize("q", ["What do you notice?", "What are you wearing, if anything?", "Describe what is around you."])
def test_analyzer_accepts_neutral(q):
    assert L.analyze_question(q)["verdict"] == "neutral", L.analyze_question(q)


def test_analyzer_empty():
    assert "error" in L.analyze_question("   ")


# ------------------------------------------------------------------ era plausibility
def names(r):
    return {f["item"] for f in r["anachronisms"]}


def test_potato_in_rome_flagged():
    r = L.check_era_plausibility("We ate boiled potatoes with bread", era_id="roman_empire")
    assert "Potato" in names(r)


def test_potato_in_andes_ok():
    r = L.check_era_plausibility("We planted potatoes on the terraces", year=1400, region="americas")
    assert not r["anachronisms"]


def test_potato_in_1800_england_ok():
    r = L.check_era_plausibility("Potatoes for supper", year=1800, region="europe")
    assert not r["anachronisms"]


def test_horse_in_americas_pre_contact_flagged_but_not_in_europe():
    assert "Horses in the Americas" in names(L.check_era_plausibility("riding a horse across the plain", year=1300, region="americas"))
    assert not L.check_era_plausibility("riding a horse across the plain", year=1300, region="europe")["anachronisms"]


def test_ad_bc_dates_flagged():
    r = L.check_era_plausibility("It was the year 1200 BC", year=-1200)
    assert any(f["item"].startswith("AD/BC") for f in r["anachronisms"])
    assert len([f for f in r["anachronisms"] if "calendar" in f["item"] or f["item"].startswith("AD/BC")]) == 1


def test_substring_false_positives_avoided():
    r = L.check_era_plausibility("The steady glass of water and a magical teacher", year=1200, region="europe")
    assert "Tea in Europe" not in names(r)
    assert "Glass windows in ordinary houses" not in names(r)


def test_case_sensitive_ad():
    r = L.check_era_plausibility("I felt sad and had an ad hoc plan", year=-500)
    assert not any(f["item"].startswith("AD/BC") for f in r["anachronisms"])


def test_era_lookup_errors():
    assert "error" in L.check_era_plausibility("x", era_id="atlantis")
    assert "error" in L.check_era_plausibility("x")
    assert "error" in L.check_era_plausibility("  ", year=100)


def test_region_guess():
    assert L.guess_region("a village near Delhi under the Mughals") == "india"
    assert L.guess_region("a farm in Ireland") == "europe"
    assert L.guess_region("nothing here") is None


def test_india_rail_1853_rule():
    assert "Railways" in names(L.check_era_plausibility("I took the train to the station", year=1840, region="india"))
    assert "Railways" not in names(L.check_era_plausibility("I took the train to the station", year=1860, region="india"))


# ------------------------------------------------------------------ population
def test_population_interpolation():
    r = L.population_history(1)
    assert r["estimate_millions"]["low"] == 170 and r["estimate_millions"]["high"] == 300
    mid = L.population_history(1650)["estimate_millions"]
    assert 545 <= mid["mid"] <= 680
    assert L.population_history(2022)["estimate_millions"]["mid"] == 8000
    assert L.population_history(-10000)["ratio_today_to_then"] > 500
    assert "error" in L.population_history(-20000)
    assert "error" in L.population_history(2100)


def test_population_range_consistent():
    for y in (-9000, -4000, 250, 1066, 1348, 1776, 1930, 1990):
        e = L.population_history(y)["estimate_millions"]
        assert e["low"] <= e["mid"] <= e["high"], y


# ------------------------------------------------------------------ claim assessment
def test_assess_extremes():
    strong = L.assess_claim(True, 5, 0, True, True, True, True)
    weak = L.assess_claim(prior_contact_between_families=True, prior_exposure_to_period=True, leading_questions_used=True, hypnosis_or_guided_imagery_used=True,
                          claims_famous_figure=True, anachronisms_found=3, incorrect_details=5)
    assert strong["score_0_100"] >= 65 and weak["score_0_100"] == 0
    assert weak["label"] == "very weak"
    assert strong["score_0_100"] <= 100


def test_assess_monotonic():
    base = L.assess_claim()["score_0_100"]
    assert L.assess_claim(recorded_before_verification=True)["score_0_100"] > base
    assert L.assess_claim(verified_specific_details=3)["score_0_100"] > base
    with_misses = L.assess_claim(verified_specific_details=3, incorrect_details=3)["score_0_100"]
    assert with_misses < L.assess_claim(verified_specific_details=3)["score_0_100"]


def test_assess_caps_and_negative_inputs():
    assert L.assess_claim(verified_specific_details=1000)["raw_points"] == 20
    assert L.assess_claim(verified_specific_details=-5)["raw_points"] == 0
    assert L.assess_claim(incorrect_details=1000)["raw_points"] == -20


def test_assess_notes_limits():
    r = L.assess_claim(True, 5, 0, True, True)
    assert "not whether reincarnation is true" in r["method_note"]
    assert r["alternative_explanations_to_rule_out"]


# ------------------------------------------------------------------ timeline / traditions / astro
def test_timeline_filters():
    assert L.timeline()["count"] > 30
    t = L.timeline(1950, 1960)
    assert t["count"] >= 2 and all(1950 <= e["year_sort"] <= 1960 for e in t["events"])
    assert L.timeline(3000)["count"] == 0
    ys = [e["year_sort"] for e in L.timeline()["events"]]
    assert ys == sorted(ys)


def test_compare_traditions():
    r = L.compare_traditions(["buddhism", "judaism"])
    assert {x["id"] for x in r["comparison"]} == {"trad_buddhism_theravada", "trad_judaism"}
    assert "error" in L.compare_traditions(["zzzz"])
    assert len(L.compare_traditions()["comparison"]) == len(L.TRADITION_MATRIX)
    for tid in L.TRADITION_MATRIX:
        assert KB.get(tid)


def test_astro_indicators():
    r = L.astro_indicators(ketu_house=12)
    assert r["rahu_house"] == 6
    r = L.astro_indicators(rahu_house=1)
    assert r["ketu_house"] == 7
    assert "error" in L.astro_indicators(ketu_house=3, rahu_house=7)
    assert "error" in L.astro_indicators(ketu_house=13)
    assert "error" in L.astro_indicators(south_node_sign="Dragon")
    assert "error" in L.astro_indicators()
    assert "error" in L.astro_indicators(planets_in_houses={"x": ["Saturn"]})
    ok = L.astro_indicators(planets_in_houses={"5": "Jupiter", "12": ["Saturn", "Ketu"]})
    assert len(ok["readings"]) == 2
    assert all(c in "123456789" or True for c in "1")
    assert "no empirical validation" in ok["tradition_note"]


# ------------------------------------------------------------------ second-pass additions
@pytest.mark.parametrize("query,expected", [
    ("Gretchen xenoglossy", "sci_xenoglossy_cases"),
    ("Ryan Hammons", "case_ryan_hammons"),
    ("Dalai Lama succession", "trad_tulku_recognition"),
    ("hypnosis brain imaging fMRI", "sci_hypnosis_neuroscience"),
    ("Visuddhimagga past lives recollection", "trad_buddhist_recollection_method"),
    ("unconscious plagiarism experiments", "sci_cryptomnesia_experiments"),
    ("AI chatbot past life reading", "safety_ai_and_apps"),
    ("Stanford hypnotic susceptibility scale", "sci_hypnosis_theories"),
    ("Imad Elawar", "case_imad_elawar"),
    ("Swarnlata Mishra", "case_swarnlata_mishra"),
    ("trauma flashbacks", "theme_trauma_flashbacks"),
    ("proposed mechanism psychophore", "sci_proposed_mechanisms"),
])
def test_search_golden_extra(query, expected):
    ids = [h["id"] for h in KB.search(query, limit=3)]
    assert expected in ids, (query, ids)


def test_extra_content_present_and_sourced():
    assert len(KB) >= 460
    for i in ("sci_hypnosis_theories", "sci_hypnosis_neuroscience", "sci_cryptomnesia_experiments", "sci_proposed_mechanisms", "sci_xenoglossy_cases",
              "trad_tulku_recognition", "trad_buddhist_recollection_method", "case_ryan_hammons", "case_imad_elawar", "safety_ai_and_apps"):
        e = KB.get(i)
        assert e and e.sources and e.body, i
    assert KB.categories()["case"] >= 18 and KB.categories()["person"] >= 38


def test_dalai_lama_entry_facts():
    body = " ".join(KB.get("trad_tulku_recognition").body)
    for fact in ("2 July 2025", "Gaden Phodrang", "2015", "1793", "2007"):
        assert fact in body, fact


def test_more_eras_and_rules():
    assert len(pl_eras.ERAS) >= 26 and len(pl_eras.ANACHRONISMS) >= 70
    for e in ("era_byzantine", "era_ottoman", "era_joseon_korea", "era_aboriginal_australia", "era_native_north_america", "era_polynesia_pacific"):
        assert KB.get(e)
    r = L.check_era_plausibility("We ate peanuts and sweet potatoes", year=1200, region="india")
    assert {"Peanut (groundnut) in the Old World", "Sweet potato in Asia"} <= names(r)
    assert not L.check_era_plausibility("We ate peanuts", year=1200, region="americas")["anachronisms"]
    assert "Revolver" in names(L.check_era_plausibility("He drew his revolver", year=1700))
    assert "Revolver" not in names(L.check_era_plausibility("He drew his revolver", year=1900))


# ------------------------------------------------------------------ transcript review
LEADING_T = """Therapist: You are standing in ancient Egypt. Were you a priest there?
Client: I'm not sure. I see sand.
Therapist: Come on, look again. You must see the temple.
Client: Okay, there is a temple. I'm a priest, I think. I'm eating a potato.
Therapist: What do you notice around you?
Client: Nothing more."""

NEUTRAL_T = """Therapist: What do you notice around you?
Client: A dusty road and some goats. I think the year is 1823.
Therapist: What are you wearing, if anything?
Client: A rough wool shirt, no shoes. A man called Rafiq is nearby."""


def test_transcript_leading_detected():
    r = L.review_transcript(LEADING_T, year=-1500, region="africa")
    assert r["suggestion_risk"] == "high suggestion risk"
    assert r["leading_items"] and r["pressure_after_uncertainty"]
    assert any(e["term"] == "priest" for e in r["contamination_echoes"])
    assert any(a["item"] == "Potato" for a in r["anachronism_check"]["anachronisms"])


def test_transcript_neutral_passes():
    r = L.review_transcript(NEUTRAL_T)
    assert r["suggestion_risk"] == "low suggestion risk"
    assert not r["leading_items"] and not r["contamination_echoes"] and not r["pressure_after_uncertainty"]
    assert "1823" in r["client_originated_specifics"] and "Rafiq" in r["client_originated_specifics"]
    assert isinstance(r["anachronism_check"], str)


def test_transcript_formats_and_errors():
    assert "error" in L.review_transcript("")
    assert "error" in L.review_transcript("just some text")
    assert "error" in L.review_transcript("Client: hello\nClient: more")
    multi = "Hypnotist: What do you see?\nthen what do you feel?\nSubject: Trees.\nand a river."
    r = L.review_transcript(multi)
    assert r["turns"] == {"practitioner": 1, "client": 1}
    assert r["word_counts"]["client"] == 4
    bad = L.review_transcript(NEUTRAL_T, era_id="atlantis")
    assert bad["anachronism_check"]["error"].startswith("unknown era_id")


def test_transcript_no_false_echo_for_client_first_terms():
    t = "Therapist: What can you see?\nClient: A priest by the temple.\nTherapist: What is the priest doing?\nClient: Praying. The priest is old."
    r = L.review_transcript(t)
    assert not r["contamination_echoes"]


# ------------------------------------------------------------------ verification plan
def test_verification_plan_extracts_and_warns():
    r = L.build_verification_plan("I was a miller called Henry in a village near Delhi. My wife Anna died in 1823 after the river flooded the mill.", year=1823)
    assert r["region_used"] == "india"
    assert {"Henry", "Anna", "Delhi", "1823"} <= set(r["freeze_list"]["specific_checkable"])
    assert r["freeze_list"]["death_or_injury_event_mentioned"]
    assert len(r["base_rate_warnings"]) == 2
    assert any(w["detail"] == "India-specific" for w in r["where_to_search"])
    assert len(r["protocol"]) == 7 and r["pitfalls"]
    assert 0 <= r["checkability_score_0_100"] <= 100


def test_verification_plan_vague_story_scores_low_and_errors():
    r = L.build_verification_plan("I was in a village near a river and there was a house with a well.")
    assert r["checkability_score_0_100"] == 0
    assert "error" in L.build_verification_plan("  ")


def test_shanti_devi_entry_verified_facts():
    body = " ".join(KB.get("case_shanti_devi").body)
    for fact in ("11 December 1926", "27 December 1987", "Nahata", "Lala Chand", "1936"):
        assert fact in body, fact
