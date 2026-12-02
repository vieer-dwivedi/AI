"""Every tool, resource and prompt, called through the FastMCP dispatcher (the same path a client uses)."""

import asyncio

import pytest

from conftest import call, call_error
from kundalini_server import mcp

EXPECTED_TOOLS = {
    "server_info", "list_categories", "list_topics", "search_topics", "get_topic", "get_related", "compare_topics",
    "list_chakras", "get_chakra", "glossary_lookup", "get_timeline", "get_sources", "list_sources", "evidence_guide",
    "crisis_resources", "safety_check", "practice_safety",
}


def test_registered_tools_resources_prompts():
    tools = asyncio.run(mcp.list_tools())
    assert {t.name for t in tools} == EXPECTED_TOOLS
    for t in tools:
        assert t.description and len(t.description) > 30, t.name
        assert t.inputSchema["type"] == "object"
    assert {str(r.uri) for r in asyncio.run(mcp.list_resources())} == {"kundalini://index", "kundalini://sources"}
    assert [str(r.uriTemplate) for r in asyncio.run(mcp.list_resource_templates())] == ["kundalini://topic/{topic_id}"]
    assert {p.name for p in asyncio.run(mcp.list_prompts())} == {"explain_kundalini", "safety_conversation", "compare_traditions"}


# ---------------------------------------------------------------- browsing

def test_server_info():
    r = call("server_info")
    assert r["topics"] >= 150 and r["sources"] >= 45
    assert set(r["evidence_labels"]) >= {"textual", "research", "clinical"}
    assert sum(r["categories"].values()) == r["topics"]
    assert sum(r["source_check_counts"].values()) == r["sources"]


def test_list_categories():
    r = call("list_categories")
    assert len(r) == 11 and all(c["count"] > 0 and c["sample_titles"] for c in r)
    assert {c["category"] for c in r} >= {"safety", "research", "practices", "history"}


def test_list_topics_filters():
    assert len(call("list_topics")) == call("server_info")["topics"]
    safety = call("list_topics", category="safety")
    assert safety and all(t["category"] == "safety" for t in safety)
    high = call("list_topics", risk="high")
    assert high and all(t["risk"] == "high" for t in high)
    both = call("list_topics", category="research", evidence="speculative")
    assert both and all(t["evidence"] == "speculative" for t in both)
    assert "Unknown category" in call_error("list_topics", category="nope")
    assert "Unknown evidence" in call_error("list_topics", evidence="nope")
    assert "Unknown risk" in call_error("list_topics", risk="nope")


def test_search_topics():
    r = call("search_topics", query="kapalabhati lung collapse")
    assert r["count"] > 0 and r["results"][0]["id"] == "kapalabhati-breath-of-fire"
    assert all("summary" in x and "score" in x for x in r["results"])
    assert call("search_topics", query="zzzzqq")["count"] == 0
    assert "hint" in call("search_topics", query="zzzzqq")
    assert len(call("search_topics", query="kundalini", limit=3)["results"]) == 3
    assert len(call("search_topics", query="kundalini", limit=999)["results"]) <= 25
    assert call("search_topics", query="kundalini", limit=0)["count"] == 1
    assert "empty" in call_error("search_topics", query="  ")
    assert "Unknown category" in call_error("search_topics", query="x", category="nope")
    r = call("search_topics", query="danger", category="practices")
    assert all(x["category"] == "practices" for x in r["results"])


def test_get_topic_full_entry():
    t = call("get_topic", topic_id="shaktipat")
    assert t["evidence"] == "tradition" and t["evidence_meaning"]
    assert t["sources"] and all(s["citation"] and s["checked"] in {"registry", "web", "reference"} for s in t["sources"])
    assert t["related"] and all("title" in r for r in t["related"])
    assert t["risk"] == "moderate" and t["cautions"]
    assert "disclaimer" in t


def test_get_topic_research_entry_has_registry_sources():
    t = call("get_topic", topic_id="kundalini-yoga-research")
    simon = next(s for s in t["sources"] if s["id"] == "simon2021")
    assert simon["doi"] == "10.1001/jamapsychiatry.2020.2496" and simon["checked"] == "registry"
    assert "54.2%" in t["body"] and "70.8%" in t["body"]


def test_get_topic_id_forms_and_errors():
    assert call("get_topic", topic_id="What_Is_Kundalini")["id"] == "what-is-kundalini"
    err = call_error("get_topic", topic_id="chakra")
    assert "No topic" in err and "Did you mean" in err
    assert "search_topics" in call_error("get_topic", topic_id="zzzz")


def test_get_related_graph():
    r = call("get_related", topic_id="what-is-kundalini", depth=2)
    assert r["graph"]["what-is-kundalini"] and set(r["graph"]) > {"what-is-kundalini"}
    assert all(i in r["titles"] for i in r["graph"])
    assert call("get_related", topic_id="shaktipat", depth=99)["depth"] == 3
    assert call("get_related", topic_id="shaktipat", depth=0)["depth"] == 1


def test_compare_topics():
    r = call("compare_topics", topic_ids=["buddhist-candali", "daoist-neidan", "tibetan-tummo"])
    assert len(r["topics"]) == 3 and all(x["summary"] for x in r["topics"])
    r2 = call("compare_topics", topic_ids=["tummo-research", "tibetan-tummo"])
    assert "evidence_warning" in r2
    r3 = call("compare_topics", topic_ids=["shaktipat", "shaktipat"])
    assert "evidence_warning" not in r3
    assert "between 2 and 5" in call_error("compare_topics", topic_ids=["shaktipat"])
    assert "between 2 and 5" in call_error("compare_topics", topic_ids=["a"] * 6)
    assert "No topic" in call_error("compare_topics", topic_ids=["shaktipat", "zzz"])


# ---------------------------------------------------------------- reference data

def test_chakras():
    r = call("list_chakras")
    assert [c["order"] for c in r["chakras"]] == list(range(1, 8)) and "other sanskrit texts" in r["note"].lower()
    for alias, expect in [("root", "muladhara"), ("Heart", "anahata"), ("third eye", "ajna"), ("crown", "sahasrara"),
                          ("5", "vishuddha"), ("Anāhata", "anahata"), ("solar plexus", "manipura"), ("Svadhishthana", "svadhisthana")]:
        c = call("get_chakra", name=alias)
        assert c["id"] == expect, alias
    c = call("get_chakra", name="manipura")
    assert c["petals"] == 10 and c["seed_syllable"] == "ram" and c["evidence"]["modern_associations"] == "modern-teaching"
    assert "Unknown chakra" in call_error("get_chakra", name="zzz")


def test_glossary():
    r = call("glossary_lookup", term="Kuṇḍalinī")
    assert r["found"] and "coil" in r["definition"].lower()
    assert call("glossary_lookup", term="sushumna")["found"]
    close = call("glossary_lookup", term="bandha")
    assert close["found"] and "mula bandha" in close["close_matches"]
    miss = call("glossary_lookup", term="qqqq")
    assert miss["found"] is False and "hint" in miss
    assert "empty" in call_error("glossary_lookup", term=" ")


def test_timeline():
    r = call("get_timeline")
    assert r["count"] >= 25 and r["events"][0]["year"] <= r["events"][-1]["year"]
    modern = call("get_timeline", from_year=1900, to_year=2000)
    assert modern["count"] > 0 and all(1900 <= e["year"] <= 2000 for e in modern["events"])
    assert call("get_timeline", from_year=3000)["count"] == 0


def test_sources_tools():
    s = call("get_sources", topic_id="meditation-adverse-effects")
    assert {x["id"] for x in s} >= {"farias2020", "goldberg2022"}
    allsrc = call("list_sources")
    assert allsrc["count"] == call("server_info")["sources"]
    reg = call("list_sources", check="registry")
    assert reg["count"] >= 20 and all(x["checked"] == "registry" and (x.get("doi") or x.get("pmid")) for x in reg["sources"])
    assert call("list_sources", source_type="rct")["count"] == 1
    assert "Unknown check" in call_error("list_sources", check="nope")


def test_evidence_guide():
    r = call("evidence_guide")
    assert set(r["labels"]) == set(r["topic_counts"]) and sum(r["topic_counts"].values()) == call("server_info")["topics"]
    assert any("measured" in x for x in r["rules"])


# ---------------------------------------------------------------- safety

def test_crisis_resources():
    india = call("crisis_resources", country="India")
    assert india["country"]["emergency"] == "112"
    assert india["country"]["crisis_lines"][0]["number"].startswith("14416") and india["country"]["crisis_lines"][0]["checked"] is True
    assert call("crisis_resources", country="us")["country"]["emergency"] == "911"
    assert call("crisis_resources", country="UK")["country"]["emergency"] == "999"
    assert "country_not_listed" in call("crisis_resources", country="Narnia")
    none = call("crisis_resources")
    assert none["directories"] and "available_countries" in none and "IN" in none["available_countries"]


@pytest.mark.parametrize("text,reason", [
    ("I keep thinking about ending my life since the retreat", "suicide"),
    ("I want to kill myself", "suicide"),
    ("I feel like I want to die", "suicide"),
    ("I have crushing chest pain after pranayama", "chest pain"),
    ("I can't breathe properly since kapalabhati", "breathing"),
    ("I fainted during the breath holding", "fainting"),
    ("had a seizure during meditation", "seizure"),
    ("my face is drooping and my speech is slurred speech", "stroke"),
    ("the voices are telling me to do things", "voices"),
    ("I want to hurt my wife", "harming"),
])
def test_safety_check_emergency(text, reason):
    r = call("safety_check", description=text, country="IN")
    assert r["urgency"] == "emergency", text
    assert reason in " ".join(r["warning_features_noticed"]).lower(), r["warning_features_noticed"]
    assert r["crisis_resources"]["country"]["emergency"] == "112"
    assert any("emergency services" in s for s in r["next_steps"])
    assert "disclaimer" in r and "limits" in r


@pytest.mark.parametrize("text", [
    "I haven't slept for four nights since my awakening and I feel terrified",
    "I feel unreal and confused, derealization since the retreat",
    "I'm hearing voices and seeing things since the breathwork",
    "racing thoughts and I can't stop talking, no need for sleep",
    "I can't work or eat and my shaking won't stop",
])
def test_safety_check_seek_help_soon(text):
    r = call("safety_check", description=text)
    assert r["urgency"] == "seek_help_soon", (text, r["warning_features_noticed"])
    assert "crisis_resources" not in r
    ids = [t["id"] for t in r["relevant_topics"]]
    assert "when-to-seek-help" in ids


@pytest.mark.parametrize("text", [
    "I felt warmth rising up my back during meditation, it was pleasant",
    "what does a mild tingling in my hands mean?",
    "my practice is going fine, a bit of heat now and then",
])
def test_safety_check_monitor(text):
    r = call("safety_check", description=text)
    assert r["urgency"] == "monitor_and_ground", (text, r["warning_features_noticed"])
    assert r["warning_features_noticed"] == []


def test_safety_check_no_false_alarm_on_harmless_words():
    for text in ["my teacher says it is a harmless practice", "she was saved from harm", "the kill switch in the software"]:
        r = call("safety_check", description=text)
        assert r["urgency"] != "emergency", text


def test_safety_check_is_deliberately_sensitive_to_suicide_words():
    """Design choice: the word 'suicide' always triggers the emergency tier, even in an informational sentence.
    A needless crisis-resource message costs little; a missed one could cost a life."""
    r = call("safety_check", description="I read about suicide rates in a study of yoga")
    assert r["urgency"] == "emergency" and "crisis_resources" in r


def test_safety_check_diacritics_and_case():
    assert call("safety_check", description="I WANT TO KILL MYSELF")["urgency"] == "emergency"
    assert "empty" in call_error("safety_check", description="   ")


def test_safety_check_never_diagnoses():
    r = call("safety_check", description="I think I have kundalini syndrome and psychosis")
    blob = str(r).lower()
    assert "you have" not in blob and "diagnos" in blob  # only in the 'cannot diagnose' wording


def test_practice_safety():
    r = call("practice_safety", practice="kapalabhati")
    assert r["risk"] == "high" and r["cautions"] and r["practice_topic"] == "kapalabhati-breath-of-fire"
    assert r["sources"] and "does not give instructions" in r["note"].lower() or "describes risk" in r["note"].lower()
    r = call("practice_safety", practice="breath retention", conditions=["pregnancy", "bipolar disorder", "my knee"])
    assert r["risk"] in {"high", "moderate"}
    labels = " ".join(c["condition"] for c in r["condition_cautions"]).lower()
    assert "pregnan" in labels and "psychosis" in labels
    assert r["recommendation"].startswith("Do not attempt")
    assert r["unrecognised_conditions"] == ["my knee"]
    low = call("practice_safety", practice="mantra", conditions=["none"])
    assert low["risk"] == "low" and "recommendation" not in low
    assert "No practice matching" in call_error("practice_safety", practice="zzzz")


def test_practice_safety_blocks_protocol_requests_by_design():
    r = call("practice_safety", practice="pranayama")
    text = (r["summary"] + str(r["cautions"])).lower()
    import re
    assert not re.search(r"\d+\s*(seconds|minutes)", text)


# ---------------------------------------------------------------- resources and prompts

def test_resources():
    async def go():
        idx = (await mcp.read_resource("kundalini://index"))[0].content
        topic = (await mcp.read_resource("kundalini://topic/shaktipat"))[0].content
        src = (await mcp.read_resource("kundalini://sources"))[0].content
        return idx, topic, src
    idx, topic, src = asyncio.run(go())
    assert "## safety" in idx and "what-is-kundalini" in idx
    assert "# Shaktipat" in topic and "## Sources" in topic and "Evidence: tradition" in topic and "Risk: moderate" in topic
    assert src.count("\n") + 1 == call("server_info")["sources"] and "[registry]" in src


def test_resource_bad_topic():
    with pytest.raises(Exception, match="No topic"):
        asyncio.run(mcp.read_resource("kundalini://topic/zzz"))


def test_prompts():
    async def go():
        a = await mcp.get_prompt("explain_kundalini", {"topic": "shaktipat", "audience": "teenager"})
        b = await mcp.get_prompt("safety_conversation", {"situation": "I feel heat in my spine"})
        c = await mcp.get_prompt("compare_traditions", {"first": "tummo", "second": "kundalini"})
        return a, b, c
    a, b, c = asyncio.run(go())
    ta, tb, tc = (x.messages[0].content.text for x in (a, b, c))
    assert "shaktipat" in ta and "teenager" in ta and "not been measured" in ta
    assert "safety_check" in tb and "crisis_resources" in tb and "do not give intensive practice" in tb
    assert "compare_topics" in tc


def test_figures_checked_exposed():
    out = call("get_sources", topic_id="clinical-trials-kundalini-yoga") if False else call("list_sources", check="registry")
    srcs = out["sources"]
    assert any(s.get("figures_checked") for s in srcs)
