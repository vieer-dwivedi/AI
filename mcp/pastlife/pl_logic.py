"""Deterministic logic behind the computed tools (no network, no randomness)."""

from __future__ import annotations

import math
import re
from typing import Optional

import pl_astro
import pl_eras
import pl_history
import pl_methods
import pl_safety
import pl_traditions
import pl_science
import pl_themes
import pl_misc
from pl_kb import KB, norm

_LOADED = False

DISCLAIMER = ("Information only: this server reports what traditions, practitioners and researchers say. It does not establish that "
              "reincarnation is real or unreal, and it is not medical or psychological advice.")


def load_kb():
    global _LOADED
    if _LOADED:
        return KB
    for mod in (pl_history, pl_traditions, pl_methods, pl_science, pl_safety, pl_eras, pl_themes, pl_astro, pl_misc):
        KB.add(mod.entries())
    _LOADED = True
    return KB


# --------------------------------------------------------------------------------------------------
# screening
# --------------------------------------------------------------------------------------------------
def screen_client(answers: dict) -> dict:
    items = pl_safety.SCREEN_ITEMS
    if not answers:
        return {"level": "not_screened", "recommendation": "No answers supplied, so no screening has been done. Answer the items below (true/false) before any regression; "
                "this result must not be read as 'safe'.",
                "items": {k: {"question": v[0], "severity_if_true": v[1]} for k, v in items.items()},
                "disclaimer": "A screening aid, not a clinical assessment. " + DISCLAIMER}
    unknown = [k for k in answers if k not in items]
    reds, ambers, infos = [], [], []
    for key, val in answers.items():
        if key in items and bool(val):
            label, sev, advice = items[key]
            row = {"key": key, "label": label, "advice": advice}
            (reds if sev == "red" else ambers if sev == "amber" else infos).append(row)
    if reds:
        level = "red"
        recommendation = ("Do not proceed with past-life regression or hypnosis imagery. Refer to a licensed mental-health professional first. "
                          "If there is any risk of harm to self or others, contact emergency or crisis services now.")
    elif ambers:
        level = "amber"
        recommendation = ("Proceed only with a licensed mental-health professional trained in hypnosis, with the precautions listed, slower pacing, "
                          "an observer stance, and clear aftercare. Consider evidence-based alternatives first.")
    elif unknown or len(answers) < len(items):
        level = "incomplete"
        recommendation = ("No contraindication was flagged by the answers given, but " + (f"these keys were not recognised and were ignored: {unknown}. " if unknown else "")
                          + (f"{len(items) - len([k for k in answers if k in items])} screening item(s) were not answered. " if len(answers) < len(items) else "")
                          + "Answer every item (true/false) before treating the screen as clear; do not proceed on an incomplete screen.")
    else:
        level = "green"
        recommendation = ("No contraindications flagged by these questions. Standard precautions still apply: informed consent that the experience is imagery of uncertain origin, "
                          "neutral questions, grounding and aftercare. This screen is not a clinical assessment.")
    return {
        "level": level,
        "red_flags": reds, "amber_flags": ambers, "info": infos,
        "recommendation": recommendation,
        "unknown_keys": unknown,
        "available_keys": sorted(items),
        "crisis_resources": pl_safety.CRISIS_RESOURCES if level == "red" else None,
        "disclaimer": "A screening aid, not a clinical assessment. " + DISCLAIMER,
    }


# --------------------------------------------------------------------------------------------------
# session planning
# --------------------------------------------------------------------------------------------------
APPROACHES = {
    "standard": {"label": "Standard hypnotic regression (neutral bridge)", "interlife": False, "default_minutes": 120},
    "affect_bridge": {"label": "Affect-bridge / Netherton-style", "interlife": False, "default_minutes": 120},
    "deep_memory": {"label": "Deep Memory Process (Woolger-style)", "interlife": True, "default_minutes": 150},
    "lbl": {"label": "Life Between Lives (Newton-style)", "interlife": True, "default_minutes": 240},
    "group": {"label": "Group guided imagery (Wambach-style)", "interlife": False, "default_minutes": 90},
    "self_guided": {"label": "Self-guided recording", "interlife": False, "default_minutes": 45},
}

CONSENT_STATEMENT = (
    "Before we begin, here is what to expect. This is a guided imagery or hypnosis exercise. You may see scenes, have feelings or body sensations, or notice nothing; all are normal. "
    "Scenes can feel vivid and real, and still be imagination, symbolism or blended memories from books, films and conversations. There is no scientific evidence that these experiences are memories of "
    "earlier lives, and mainstream psychology and psychiatry do not endorse regression as a treatment. You can stop at any time by raising your hand or saying so, and I will bring you back. "
    "Strong emotions can arise; I will help you ground afterwards. I would like your agreement to record the session for your own notes, and I will explain confidentiality and its limits. "
    "If you have a therapist or doctor, I encourage you to tell them. Do you have any questions before we start?"
)


def build_session_plan(goal: str = "", approach: str = "standard", duration_minutes: Optional[int] = None,
                       screening_level: str = "unscreened", include_scripts: bool = True, include_interlife: Optional[bool] = None) -> dict:
    if approach not in APPROACHES:
        return {"error": f"unknown approach '{approach}'", "available": sorted(APPROACHES)}
    if screening_level not in ("green", "amber", "red", "unscreened", "incomplete", "not_screened"):
        return {"error": "screening_level must be green, amber, red or unscreened (use the 'level' returned by screen_client)"}
    if screening_level in ("incomplete", "not_screened"):
        screening_level = "unscreened"
    if screening_level == "red":
        return {"approach": approach, "status": "blocked",
                "reason": "Screening flagged a red contraindication.",
                "next_steps": ["Do not begin regression.", "Refer to a licensed mental-health professional.", "Use screen_client for details and get_crisis_resources if there is risk of harm."],
                "disclaimer": DISCLAIMER}
    spec = APPROACHES[approach]
    total = duration_minutes if duration_minutes else spec["default_minutes"]
    if total < 30 or total > 360:
        return {"error": "duration_minutes should be between 30 and 360"}
    use_interlife = spec["interlife"] if include_interlife is None else include_interlife
    phases = [p for p in pl_methods.SESSION_PHASES if p["key"] != "interlife" or use_interlife]
    if approach == "self_guided":
        phases = [p for p in phases if p["key"] not in ("intake", "aftercare")] + []
    base_total = sum(p["minutes"] for p in phases)
    scale = total / base_total
    plan_phases = []
    for p in phases:
        mins = max(3, round(p["minutes"] * scale))
        entry = {"phase": p["title"], "key": p["key"], "minutes": mins, "purpose": p["purpose"], "steps": list(p["steps"])}
        if approach == "lbl" and p["key"] == "interlife":
            entry["steps"] += ["Frame the interlife scenes as imagery about meaning; avoid asserting facts about guides, councils or the future.",
                               "Keep to open prompts: 'What do you notice? What is it like? What would you like to understand?'"]
        if approach == "deep_memory" and p["key"] == "death_resolution":
            entry["steps"] += ["Use present-tense storytelling and body-based release with the observer stance; stop if the person loses contact."]
        if approach == "affect_bridge" and p["key"] == "bridge":
            entry["steps"] = ["Name the present feeling and where it sits in the body.", "Intensify slightly (comfort limit), then invite a scene connected to the feeling."] + entry["steps"][1:]
        if approach == "group" and p["key"] == "exploration":
            entry["steps"] += ["Use a written questionnaire (feet, clothing, food, housing, money) and collect before group discussion so reports are independent."]
        if include_scripts:
            key = {"induction": "grounded_imagery_opening", "deepening": "deepening_staircase", "bridge": "bridge_open_invitation",
                   "death_resolution": "observer_stance", "return_grounding": "return_and_ground"}.get(p["key"])
            if key:
                entry["script"] = pl_methods.INDUCTION_SCRIPTS[key]
        if p["key"] in ("exploration", "death_resolution", "integration"):
            qkey = {"exploration": "orientation", "death_resolution": "death", "integration": "meaning"}[p["key"]]
            entry["question_bank"] = pl_methods.QUESTION_BANK[qkey]
        plan_phases.append(entry)
    notes = []
    if screening_level == "unscreened":
        notes.insert(0, "SCREENING NOT DONE: run screen_client with every item answered before starting; do not begin until it returns green (or amber with a licensed clinician).")
    if screening_level == "amber":
        notes.append("Screening flagged amber cautions: involve a licensed clinician, slow the pacing, use the observer stance throughout and schedule a follow-up within 24 hours.")
    if goal:
        notes.append(f"Stated goal: '{goal}'. Check whether an evidence-based treatment for this goal should come first (see get_symptom_theme).")
    notes.append("Record specific, checkable details verbatim before any research, and note prior exposure to the period.")
    return {
        "status": "ok", "approach": spec["label"], "total_minutes": sum(p["minutes"] for p in plan_phases), "screening_level": screening_level,
        "consent_statement": CONSENT_STATEMENT, "phases": plan_phases, "notes": notes,
        "documentation_template": ["Date/time and duration", "Presenting goal", "Screening result", "Consent given and recording agreed", "Verbatim details: names, places, dates, objects (mark specific vs vague)",
                                   "Emotional response and grounding outcome", "Person's own description: memory / imagination / symbol / mixed", "Prior exposure to the period (books, films, travel, family stories)", "Follow-up plan"],
        "disclaimer": DISCLAIMER,
    }


# --------------------------------------------------------------------------------------------------
# question analysis (leading vs neutral)
# --------------------------------------------------------------------------------------------------
_PHASE_HINTS = [
    (r"\b(feel|feeling|emotion|afraid|scared|angry|sad)\b", "emotion"),
    (r"\b(die|died|death|dying|end of)\b", "death"),
    (r"\b(wear|wearing|clothes|feet|shoes|foot|surroundings|around|house|where)\b", "orientation"),
    (r"\b(connect|mean|lesson|learn|life now|understand)\b", "meaning"),
    (r"\b(real|imagin|memory|invent)\b", "reality_check"),
]


def analyze_question(question: str) -> dict:
    q = question.strip()
    if not q:
        return {"error": "empty question"}
    flags = []
    for pattern, label, advice in pl_methods.LEADING_PATTERNS:
        if re.search(pattern, q, flags=re.IGNORECASE):
            flags.append({"issue": label, "advice": advice})
    phase = "life_events"
    for pat, ph in _PHASE_HINTS:
        if re.search(pat, q, flags=re.IGNORECASE):
            phase = ph
            break
    leading = len(flags) > 0
    score = max(0, 100 - 25 * len(flags))
    if re.search(r"\?\s*$", q) is None and not re.match(r"^\s*(notice|describe|allow|let)", q, flags=re.IGNORECASE):
        flags.append({"issue": "not an invitation", "advice": "Phrase as an open question or invitation: 'What do you notice?'"})
        score = max(0, score - 10)
    return {"question": q, "neutrality_score": score, "verdict": "neutral" if score >= 90 else "mildly leading" if score >= 65 else "leading",
            "flags": flags, "guessed_phase": phase, "neutral_alternatives": pl_methods.QUESTION_BANK[phase][:4],
            "principle": "Let the person supply names, roles, eras, relationships and events; ask about perception and feeling; accept 'I don't know'.",
            "disclaimer": DISCLAIMER}


# --------------------------------------------------------------------------------------------------
# era plausibility
# --------------------------------------------------------------------------------------------------
REGION_WORDS = {
    "europe": ["europe", "european", "england", "english", "britain", "british", "uk", "france", "french", "germany", "german", "italy", "italian", "spain", "spanish",
               "rome", "roman", "greece", "greek", "ireland", "irish", "scotland", "wales", "norse", "viking", "scandinavia", "russia", "poland"],
    "india": ["india", "indian", "bombay", "mumbai", "delhi", "bengal", "punjab", "tamil", "mughal", "maratha", "hindu", "south asia", "ceylon", "sri lanka"],
    "east asia": ["china", "chinese", "japan", "japanese", "korea", "korean", "mongolia", "tibet", "vietnam", "east asia"],
    "africa": ["africa", "african", "egypt", "egyptian", "nubia", "ethiopia", "mali", "nigeria", "congo", "zimbabwe"],
    "mideast": ["middle east", "persia", "persian", "iran", "iraq", "mesopotamia", "babylon", "sumer", "assyria", "arabia", "arab", "ottoman", "turkey", "levant", "israel", "palestine"],
    "americas": ["america", "american", "mexico", "mexican", "maya", "aztec", "inca", "peru", "andes", "native american", "canada", "brazil", "caribbean"],
}


def guess_region(text: str) -> Optional[str]:
    t = norm(text)
    best, best_n = None, 0
    for region, words in REGION_WORDS.items():
        n = sum(1 for w in words if re.search(rf"\b{re.escape(w)}\b", t))
        if n > best_n:
            best, best_n = region, n
    return best


def _rule_regex(term: str, case_sensitive: bool):
    flags = 0 if case_sensitive else re.IGNORECASE
    return re.compile(rf"(?<![A-Za-z]){re.escape(term)}(?![A-Za-z])", flags)


def check_era_plausibility(text: str, year: Optional[int] = None, era_id: Optional[str] = None, region: Optional[str] = None) -> dict:
    era = None
    if era_id:
        era = next((e for e in pl_eras.ERAS if e["id"] == era_id), None)
        if not era:
            return {"error": f"unknown era_id '{era_id}'", "available": [e["id"] for e in pl_eras.ERAS]}
    if year is None and era:
        year = (era["start"] + era["end"]) // 2
    if year is None:
        return {"error": "provide year (negative for BCE) or era_id"}
    if not text.strip():
        return {"error": "empty text"}
    if region is None and era:
        region = era["regions"][0] if len(era["regions"]) == 1 else None
    region = (region or guess_region(text) or "").lower() or None
    findings, unflagged = [], []
    for rule in pl_eras.ANACHRONISMS:
        cs = rule.get("case_sensitive", False)
        hit_terms = [t for t in rule["terms"] if _rule_regex(t, cs).search(text)]
        if not hit_terms:
            continue
        if region and region in rule.get("exempt", []):
            unflagged.append({"item": rule["label"], "note": f"not anachronistic in region '{region}'"})
            continue
        earliest = rule.get("regions", {}).get(region, rule["default"]) if region else rule["default"]
        if year < earliest:
            findings.append({"item": rule["label"], "matched": hit_terms, "claimed_year": year, "earliest_about": earliest,
                             "years_too_early": earliest - year, "severity": "high" if earliest - year > 200 else "moderate", "note": rule["note"]})
        else:
            unflagged.append({"item": rule["label"], "note": f"plausible by {pl_eras._yr(earliest)}"})
    already = any(f["item"].startswith("AD/BC") for f in findings)
    for m in re.finditer(r"\b(\d{1,4})\s?(AD|A\.D\.|CE|BC|B\.C\.|BCE)\b", text):
        if year < 700 and not already:
            findings.append({"item": "Person states a calendar year", "matched": [m.group(0)], "claimed_year": year, "earliest_about": 525, "years_too_early": 525 - year,
                             "severity": "moderate", "note": "People in earlier societies did not number years in AD/BC terms; they used regnal years, local eras or no year at all."})
            already = True
    era_info = None
    if era:
        era_info = {"label": era["label"], "absent_in_this_era": era["absent"]}
    else:
        for e in pl_eras.ERAS:
            if e["start"] <= year <= e["end"] and (not region or region in e["regions"]):
                era_info = {"label": e["label"], "era_id": e["id"], "absent_in_this_era": e["absent"]}
                break
    verdict = ("no anachronisms detected by the rule set" if not findings else
               f"{len(findings)} possible anachronism(s) detected")
    return {"claimed_year": year, "region_used": region, "verdict": verdict, "anachronisms": findings, "plausible_or_exempt_items": unflagged,
            "era_context": era_info,
            "interpretation": ("A detected anachronism suggests the scene is built from modern knowledge or is partly imagined. Absence of anachronisms is weak evidence: "
                               "ordinary historical knowledge is easy to acquire, so only specific, verified, non-public details carry weight."),
            "limits": "Rule-based keyword scan: regional dates are approximate, and words can be used in other senses (e.g., 'pilot', 'tea', 'sugar'). Always check flagged items manually.",
            "disclaimer": DISCLAIMER}


# --------------------------------------------------------------------------------------------------
# population
# --------------------------------------------------------------------------------------------------
def population_history(year: int) -> dict:
    tab = pl_eras.POPULATION
    if year < tab[0][0] or year > tab[-1][0]:
        return {"error": f"year must be between {tab[0][0]} and {tab[-1][0]}"}
    for i, (y, lo, hi) in enumerate(tab):
        if y == year:
            low, high = lo, hi
            break
        if y > year:
            y0, lo0, hi0 = tab[i - 1]
            t = (year - y0) / (y - y0)
            low = math.exp(math.log(lo0) + t * (math.log(lo) - math.log(lo0)))
            high = math.exp(math.log(hi0) + t * (math.log(hi) - math.log(hi0)))
            break
    now = 8000.0
    mid = (low + high) / 2
    return {"year": year, "estimate_millions": {"low": round(low, 1), "high": round(high, 1), "mid": round(mid, 1)},
            "ratio_today_to_then": round(now / mid, 1), "world_population_2022_millions": 8000,
            "humans_ever_born_billion": {"low": pl_eras.HUMANS_EVER_BORN_BILLION[0], "high": pl_eras.HUMANS_EVER_BORN_BILLION[1]},
            "share_of_all_humans_alive_in_2022_pct_range": [round(8 / pl_eras.HUMANS_EVER_BORN_BILLION[1] * 100, 1), round(8 / pl_eras.HUMANS_EVER_BORN_BILLION[0] * 100, 1)],
            "note": pl_eras.POP_NOTES,
            "replies_to_population_objection": ["New souls may be created or the supply may not be fixed.", "Some rebirth may be among non-human animals (Hindu and Jain views).",
                                                "Some traditions treat rebirth as not universal.", "Critics say each reply adds an assumption without evidence."]}


# --------------------------------------------------------------------------------------------------
# claim assessment
# --------------------------------------------------------------------------------------------------
def assess_claim(recorded_before_verification: bool = False, verified_specific_details: int = 0, incorrect_details: int = 0,
                 details_unavailable_by_normal_means: bool = False, independent_investigator: bool = False,
                 birthmark_match_documented: bool = False, spontaneous_child_case: bool = False,
                 prior_contact_between_families: bool = False, prior_exposure_to_period: bool = False,
                 leading_questions_used: bool = False, hypnosis_or_guided_imagery_used: bool = False,
                 claims_famous_figure: bool = False, anachronisms_found: int = 0) -> dict:
    factors = []

    def add(label, pts, why):
        factors.append({"factor": label, "points": pts, "why": why})

    if recorded_before_verification:
        add("Statements recorded before verification", 20, "Prevents later reshaping of the story to fit the facts.")
    v = min(20, max(0, verified_specific_details) * 4)
    if v:
        add(f"{verified_specific_details} specific details verified", v, "Specific, checkable details (names, places, private facts) carry more weight than generalities. Capped at 20.")
    if incorrect_details:
        add(f"{incorrect_details} details incorrect", -min(20, incorrect_details * 4), "Misses must be counted alongside hits. Capped at -20.")
    if details_unavailable_by_normal_means:
        add("Details not available by normal means", 15, "Judged unavailable to the person through reading, media, family or travel.")
    if independent_investigator:
        add("Independent investigator", 10, "Reduces advocacy bias in data collection.")
    if birthmark_match_documented:
        add("Birthmark match documented by medical/autopsy records", 10, "Records, not witness memory, make the match checkable.")
    if spontaneous_child_case:
        add("Spontaneous child statements (no therapist)", 5, "Avoids therapist suggestion, though parental influence remains possible.")
    if prior_contact_between_families:
        add("Prior contact between the families", -20, "Allows normal transmission of information.")
    if prior_exposure_to_period:
        add("Prior exposure to the period (books, films, travel, family stories)", -15, "Opens the cryptomnesia route.")
    if leading_questions_used:
        add("Leading questions used", -15, "Content may reflect the questioner's suggestions (Spanos 1991).")
    if hypnosis_or_guided_imagery_used:
        add("Account produced under hypnosis or guided imagery", -10, "Raises confidence and errors without improving accuracy.")
    if claims_famous_figure:
        add("Claims to be a famous figure", -10, "Wish-fulfilment and common cultural knowledge.")
    if anachronisms_found:
        add(f"{anachronisms_found} anachronism(s)", -min(15, anachronisms_found * 5), "Suggests modern knowledge shaping the scene.")
    raw = sum(f["points"] for f in factors)
    score = max(0, min(100, round(raw / 80 * 100)))
    if score >= 65:
        label = "relatively strong (still not proof)"
    elif score >= 40:
        label = "moderate"
    elif score >= 15:
        label = "weak"
    else:
        label = "very weak"
    alternatives = [h["name"] for h in pl_science.HYPOTHESES if h["id"] != "reincarnation"]
    next_steps = []
    if not recorded_before_verification:
        next_steps.append("Locate and date any recording or notes made before the claim was checked.")
    if not details_unavailable_by_normal_means:
        next_steps.append("Check each detail against sources the person could have met (books, films, school, relatives, travel).")
    if hypnosis_or_guided_imagery_used or leading_questions_used:
        next_steps.append("Review the session recording for leading questions and prompts.")
    next_steps.append("Have a historian or independent investigator rate details blind, and report misses as well as hits.")
    return {"score_0_100": score, "label": label, "raw_points": raw, "max_possible_points": 80, "factors": factors,
            "alternative_explanations_to_rule_out": alternatives, "next_steps": next_steps,
            "method_note": "A transparent checklist created for this server, inspired by the logic of strength-of-case ratings (Tucker 2000) but not identical to it. "
                           "It rates the evidential quality of a claim, not whether reincarnation is true; even a high score does not exclude normal explanations.",
            "disclaimer": DISCLAIMER}


# --------------------------------------------------------------------------------------------------
# timeline
# --------------------------------------------------------------------------------------------------
def timeline(start_year: Optional[int] = None, end_year: Optional[int] = None) -> dict:
    items = sorted(pl_history.TIMELINE, key=lambda t: t[0])
    if start_year is not None:
        items = [t for t in items if t[0] >= start_year]
    if end_year is not None:
        items = [t for t in items if t[0] <= end_year]
    return {"count": len(items), "events": [{"when": label, "year_sort": y, "event": text} for y, label, text in items]}


# --------------------------------------------------------------------------------------------------
# traditions comparison
# --------------------------------------------------------------------------------------------------
TRADITION_MATRIX = {
    "trad_hinduism": {"rebirth": "core", "permanent_self": True, "recall_of_past_lives": "possible (jatismara, yogic attainment)", "goal": "moksha", "regression_attitude": "not traditional; caution about ego and curiosity"},
    "trad_buddhism_theravada": {"rebirth": "core", "permanent_self": False, "recall_of_past_lives": "possible as meditative abhinna", "goal": "nibbana", "regression_attitude": "cautious"},
    "trad_buddhism_tibetan": {"rebirth": "core", "permanent_self": False, "recall_of_past_lives": "expected of advanced practitioners/tulkus", "goal": "liberation or beneficial rebirth", "regression_attitude": "bardo teaching informs some Western practice; not traditional"},
    "trad_jainism": {"rebirth": "core", "permanent_self": True, "recall_of_past_lives": "possible (jatismarana)", "goal": "liberation of the jiva", "regression_attitude": "not traditional"},
    "trad_sikhism": {"rebirth": "core", "permanent_self": True, "recall_of_past_lives": "not emphasised", "goal": "union with God", "regression_attitude": "not traditional"},
    "trad_greek": {"rebirth": "core in Pythagorean/Orphic/Platonic strands", "permanent_self": True, "recall_of_past_lives": "anamnesis; exceptional persons recall", "goal": "purification", "regression_attitude": "n/a"},
    "trad_judaism": {"rebirth": "minority mystical (gilgul)", "permanent_self": True, "recall_of_past_lives": "rare, attributed to saintly figures", "goal": "tikkun", "regression_attitude": "mainstream does not endorse"},
    "trad_christianity": {"rebirth": "rejected by mainstream", "permanent_self": True, "recall_of_past_lives": "not accepted", "goal": "resurrection and salvation", "regression_attitude": "often viewed as occult or deceptive"},
    "trad_islam": {"rebirth": "rejected by mainstream; accepted by Druze, Alawites, some others", "permanent_self": True, "recall_of_past_lives": "accepted in Druze communities", "goal": "varies", "regression_attitude": "mainstream rejects"},
    "trad_spiritism": {"rebirth": "core", "permanent_self": True, "recall_of_past_lives": "accepted; often via mediumship", "goal": "moral progress", "regression_attitude": "open to it"},
    "trad_theosophy_anthroposophy": {"rebirth": "core", "permanent_self": True, "recall_of_past_lives": "clairvoyant or trained recall", "goal": "spiritual evolution", "regression_attitude": "open"},
    "trad_indigenous": {"rebirth": "common (clan/ancestor)", "permanent_self": True, "recall_of_past_lives": "recognised through dreams, birthmarks, child statements", "goal": "continuity of lineage", "regression_attitude": "not traditional"},
}


def compare_traditions(names: Optional[list] = None) -> dict:
    ids = list(TRADITION_MATRIX)
    if names:
        chosen = []
        for n in names:
            e = KB.find(n, "tradition")
            if e and e.id in TRADITION_MATRIX and e.id not in chosen:
                chosen.append(e.id)
        if not chosen:
            return {"error": "no matching traditions", "available": [KB.get(i).title for i in ids]}
        ids = chosen
    rows = []
    for i in ids:
        e = KB.get(i)
        rows.append({"id": i, "tradition": e.title, **TRADITION_MATRIX[i]})
    return {"comparison": rows, "common_concepts": KB.get("trad_common_concepts").to_dict(), "disclaimer": DISCLAIMER}


# --------------------------------------------------------------------------------------------------
# astrology bridge
# --------------------------------------------------------------------------------------------------
_SIGNS = ["aries", "taurus", "gemini", "cancer", "leo", "virgo", "libra", "scorpio", "sagittarius", "capricorn", "aquarius", "pisces"]


def astro_indicators(ketu_house: Optional[int] = None, rahu_house: Optional[int] = None, south_node_sign: Optional[str] = None,
                     planets_in_houses: Optional[dict] = None) -> dict:
    out = {"tradition_note": "Traditional interpretive lore with no empirical validation (see astro_overview).", "readings": []}
    if ketu_house and rahu_house:
        if (ketu_house - rahu_house) % 12 != 6:
            return {"error": "Rahu and Ketu must be in opposite houses (6 houses apart)."}
    if ketu_house is None and rahu_house is not None:
        ketu_house = ((rahu_house + 5) % 12) + 1
    if ketu_house is not None:
        if not 1 <= ketu_house <= 12:
            return {"error": "house must be 1-12"}
        out["ketu_house"] = ketu_house
        out["rahu_house"] = ((ketu_house + 5) % 12) + 1
        out["readings"].append({"placement": f"Ketu in house {ketu_house}", "reading": pl_astro.KETU_IN_HOUSE[ketu_house]})
        out["readings"].append({"placement": f"Rahu in house {out['rahu_house']}", "reading": f"House {out['rahu_house']} theme (growth focus): {pl_astro.HOUSE_THEMES[out['rahu_house']]}"})
    if south_node_sign:
        s = south_node_sign.strip().lower()
        if s not in pl_astro.WESTERN_SOUTH_NODE:
            return {"error": f"unknown sign '{south_node_sign}'", "valid_signs": _SIGNS}
        out["readings"].append({"placement": f"South node in {s.title()}", "reading": pl_astro.WESTERN_SOUTH_NODE[s]})
    if planets_in_houses:
        for h, planets in planets_in_houses.items():
            try:
                hn = int(h)
            except (TypeError, ValueError):
                return {"error": f"house key '{h}' is not a number 1-12"}
            if not 1 <= hn <= 12:
                return {"error": "house must be 1-12"}
            if isinstance(planets, str):
                planets = [planets]
            notes = [pl_astro.PLANET_NOTES.get(str(p).lower(), "") for p in planets]
            out["readings"].append({"placement": f"{', '.join(map(str, planets))} in house {hn}", "reading": f"House theme: {pl_astro.HOUSE_THEMES[hn]} " + " ".join(n for n in notes if n)})
    if not out["readings"]:
        return {"error": "provide ketu_house, rahu_house, south_node_sign or planets_in_houses"}
    out["karma_types"] = pl_astro.KARMA_TYPES
    out["disclaimer"] = DISCLAIMER
    return out


# --------------------------------------------------------------------------------------------------
# topic map
# --------------------------------------------------------------------------------------------------
TOPIC_MAP = {
    "What it is": ["tech_what_is_plr", "tech_hypnosis_basics", "faq_000"],
    "History and people": ["hist_overview", "person_stevenson", "person_wambach", "person_weiss"],
    "World traditions": ["trad_common_concepts", "trad_hinduism", "trad_buddhism_theravada", "trad_buddhism_tibetan"],
    "Techniques": ["tech_intake_consent", "tech_bridge_affect", "tech_dmp", "tech_lbl", "tech_closing_grounding"],
    "Evidence and critique": ["sci_overview", "sci_dops_data", "sci_stevenson_criticisms", "sci_spanos_1991", "sci_hypotheses_table"],
    "Cases": ["case_bridey_murphy", "case_james_leininger", "case_jane_evans", "case_kumkum_verma"],
    "Safety and ethics": ["safety_overview", "safety_contraindications", "safety_ethical_debate", "safety_crisis"],
    "Themes and symptoms": ["theme_common_content", "theme_phobia_water", "theme_relationship_patterns"],
    "Historical plausibility": ["era_anachronism_rules", "era_population", "era_roman_empire"],
    "Astrology": ["astro_overview", "astro_ketu_houses"],
    "Reference": ["gloss_cryptomnesia", "book_000", "org_000", "faq_001"],
}
