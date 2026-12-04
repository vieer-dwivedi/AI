"""End-to-end: every tool is called through the MCP layer (argument validation + JSON output)."""
import asyncio
import json

import pytest

import prashna_server as S

M = {"date": "2026-12-02", "time": "11:30", "place_name": "Mumbai"}

CALLS = [
    ("prashna_overview", {}), ("list_prashna_topics", {}), ("list_prashna_topics", {"group": "topics"}),
    ("get_prashna_topic", {"topic_id": "lost_articles"}), ("search_prashna_knowledge", {"query": "thief direction moon"}),
    ("list_classical_texts", {}), ("get_glossary", {}), ("get_glossary", {"term": "arudha"}), ("get_ethics_guidelines", {}),
    ("get_limitations", {}), ("get_prayer_procedure", {}), ("list_question_types", {}),
    ("get_question_type_guide", {"question_type": "marriage"}), ("get_house_info", {"house": 7}),
    ("get_planet_info", {"planet": "saturn"}), ("get_sign_info", {"sign": "Leo"}), ("get_nakshatra_info", {"nakshatra": "Rohini"}),
    ("get_remedies", {}), ("get_remedies", {"planet_or_cause": "Mars"}), ("get_remedies", {"planet_or_cause": "sarpa"}),
    ("read_omens", {}), ("read_omens", {"observed": ["crow cawing on the left", "empty pot", "a cow on the right"]}),
    ("swarodaya_reading", {"nostril": "left", "tattva": "apas", "weekday": "Wednesday"}),
    ("swarodaya_reading", {"nostril": "right", "tithi": 5, "dark_half": True}),
    ("dream_timing", {}), ("dream_timing", {"watch": "dawn"}),
    ("cast_prashna_chart", {"moment": M}),
    ("cast_prashna_chart", {"moment": M, "house_reference": "arudha", "arudha_sign": "Libra", "include_placidus": True}),
    ("prashna_panchanga", {"moment": M}), ("check_radicality", {"moment": M}), ("compute_sphutas", {"moment": M}),
    ("compute_sphutas", {"moment": M, "gulika_method": "start"}), ("multi_question_lagnas", {"moment": M}),
    ("moon_analysis", {"moment": M}), ("get_arudha", {"number": 59}), ("get_arudha", {"cowries": 29, "moment": M}),
    ("get_arudha", {"touched_part": "left knee", "direction": "NE", "moment": M}),
    ("get_arudha", {"first_letter": "ma", "number": 5, "moment": M}), ("pranakshara", {"letter": "ka"}),
    ("pranakshara", {"letter": "ट", "moment": M}), ("ashtamangala", {"piles": [40, 35, 17]}), ("root_number", {"n": 123}),
    ("analyze_prashna", {"moment": M, "question_type": "job"}),
    ("analyze_prashna", {"moment": M, "question_type": "health", "relation": "father"}),
    ("analyze_prashna", {"moment": M, "question_type": "marriage", "reference": "arudha", "arudha_sign": "5", "querist_gender": "male"}),
    ("judge_lost_article", {"moment": M}), ("judge_theft", {"moment": M}), ("judge_health", {"moment": M}),
    ("judge_pregnancy", {"moment": M}), ("judge_progeny", {"moment": M}), ("judge_marriage", {"moment": M, "querist_gender": "female"}),
    ("judge_journey", {"moment": M}), ("judge_return_of_traveller", {"moment": M, "relation": "spouse"}),
    ("judge_victory", {"moment": M}), ("judge_rainfall", {"moment": M}), ("judge_chinta", {"moment": M}),
    ("sex_of_child", {"moment": M}), ("tajika_pair", {"moment": M, "planet_a": "Moon", "planet_b": "Mercury"}),
    ("tajika_yogas", {"moment": M, "house": 7}), ("tajika_yogas", {"moment": M, "karyesha": "Venus", "lagnesha": "Saturn"}),
    ("compute_sahams", {"moment": M}), ("kp_number_info", {"number": 150}), ("kp_table", {"start": 1, "end": 10}),
    ("kp_horary_analysis", {"moment": M, "number": 150, "event": "marriage", "timing_days": 30}),
    ("kp_horary_analysis", {"moment": M, "number": 7, "favourable_houses": [2, 6, 10, 11]}),
    ("prashna_timing", {"moment": M, "question_type": "job"}), ("moon_ingress", {"moment": M, "sign": "Libra", "count": 2}),
    ("list_prasna_tantra_topics", {}), ("prasna_tantra_rules", {"moment": M, "topic": "general"}),
    ("prasna_tantra_rules", {"moment": M, "topic": "all"}), ("prasna_tantra_rules", {"moment": M, "topic": "job"}),
    ("planet_avasthas", {"moment": M}),
    ("natal_compatibility", {"moment": M, "natal_moon_sign": "Taurus", "natal_nakshatra": "Rohini", "natal_lagna_sign": "Leo"}),
    ("full_prashna_report", {"moment": M, "question_type": "job", "number_1_to_108": 59, "kp_number": 88}),
    ("full_prashna_report", {"moment": M, "question_type": "marriage", "touched_part": "head", "observed_omens": ["conch sound"],
                             "nostril": "left", "querist_gender": "male"}),
    ("full_prashna_report", {"moment": M}),
]


async def _call(name, args):
    res = await S.mcp.call_tool(name, args)
    content = res[0] if isinstance(res, tuple) else res
    txt = "".join(getattr(c, "text", "") for c in content)
    return txt


@pytest.mark.parametrize("name,args", CALLS, ids=[f"{n}-{i}" for i, (n, _a) in enumerate(CALLS)])
def test_tool_call(name, args):
    txt = asyncio.run(_call(name, args))
    assert txt
    data = json.loads(txt)
    assert isinstance(data, dict)


def test_every_registered_tool_is_exercised():
    registered = {t.name for t in asyncio.run(S.mcp.list_tools())}
    exercised = {n for n, _a in CALLS}
    assert registered == exercised, f"untested: {registered - exercised}; unknown: {exercised - registered}"


def test_errors_are_clean():
    for name, args in [("get_prashna_topic", {"topic_id": "nope"}), ("get_house_info", {"house": 13}),
                       ("get_arudha", {}), ("kp_number_info", {"number": 250}), ("analyze_prashna", {"moment": M, "question_type": "zzz"}),
                       ("pranakshara", {"letter": "?"}), ("swarodaya_reading", {"nostril": "up"})]:
        with pytest.raises(Exception) as ei:
            asyncio.run(_call(name, args))
        assert "Traceback" not in str(ei.value)


def test_bad_moment_rejected():
    with pytest.raises(Exception):
        asyncio.run(_call("cast_prashna_chart", {"moment": {"date": "2026-12-02", "time": "11:30"}}))
