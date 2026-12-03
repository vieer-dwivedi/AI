"""Karma & Reincarnation MCP server: a researched knowledge base on karma theory and rebirth across traditions.

Thin MCP wrapper over kr_api.py (all logic is there and is tested without MCP). Local and offline: the knowledge is plain Python data.
Complements (does not replace) the sibling `karma` server (three-kinds-of-karma doctrine in depth) and the `pastlife` server (regression practice).
"""

from __future__ import annotations

import json
import os
import sys
from typing import Any, Optional

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from mcp.server.fastmcp import FastMCP  # noqa: E402

import kr_api as api  # noqa: E402

INSTRUCTIONS = """\
A researched knowledge base on KARMA THEORY and REINCARNATION/REBIRTH across traditions: Hindu schools, Buddhism, Jainism, Sikhism, Greek, Jewish, Christian,
Middle-Eastern, indigenous and modern esoteric views; cosmology and the death-to-rebirth passage; children's past-life research and its critics; philosophy,
psychology, surveys; practices, misconceptions, thinkers, timeline and bibliography.

How to use it well
- Start with ask(question) or search_knowledge(query, kind=, tradition=). Open an entry with get_entry(id); resolve any foreign word with lookup_term(term).
- Every entry has a `confidence` label. 'textual' / 'tradition_internal' mean 'this is what the tradition teaches', NOT that it is true. 'empirical_claim' and
  'disputed' must be reported as contested. Report disagreement between schools instead of picking one view.
- compare_traditions(topic) gives side-by-side doctrine; get_framework(id) / karma_types() give numbered schemes; verify_claim(text) checks popular claims.
- Never tell a person that their suffering, illness or misfortune was deserved or has a specific karmic cause; use describe-and-compare, and when a user is
  hurting, be kind and note that the early Buddhist texts themselves reject 'everything is karma'.
- Do not present research on children's past-life reports as proof; do not present regression sessions as evidence (see the research entries).
- This server describes doctrine and evidence; it gives no medical, legal or end-of-life advice.
"""

mcp = FastMCP("karma-reincarnation", instructions=INSTRUCTIONS)


@mcp.tool()
def karma_reincarnation_overview() -> dict:
    """Scope, counts, confidence levels and a how-to-use guide for this knowledge base. Call first if unsure."""
    return api.overview()


@mcp.tool()
def ask(question: str, limit: int = 5) -> dict:
    """Retrieval-based answer outline for a natural-language question: best entries (with confidence labels), possible misconceptions and sources to cite."""
    return api.ask(question, limit)


@mcp.tool()
def search_knowledge(query: str, kind: Optional[str] = None, tradition: Optional[str] = None, confidence: Optional[str] = None,
                     tag: Optional[str] = None, limit: int = 8) -> dict:
    """Ranked search over all entries (title, aliases incl. Sanskrit/Pali/Tibetan/Hebrew/Arabic, tags, text).
    kind: concept|tradition|text|thinker|cosmology|practice|research|problem|story|myth|term. tradition: an id from list_traditions."""
    return api.search_knowledge(query, kind, tradition, confidence, tag, limit)


@mcp.tool()
def get_entry(entry_id: str) -> dict:
    """Full entry: summary, detail, confidence, traditions, related entries, and resolved bibliography."""
    return api.get_entry(entry_id)


@mcp.tool()
def list_entries(kind: Optional[str] = None, tradition: Optional[str] = None, tag: Optional[str] = None, offset: int = 0, limit: int = 40) -> dict:
    """Browse entries by kind, tradition and/or tag (paged)."""
    return api.list_entries(kind, tradition, tag, offset, limit)


@mcp.tool()
def list_traditions() -> dict:
    """All traditions covered (Hindu schools, Buddhist schools, Jainism, Sikhism, Greek, Jewish, Christian, Middle Eastern, indigenous, modern, scientific) with entry counts."""
    return api.list_traditions()


@mcp.tool()
def get_tradition(tradition_id: str) -> dict:
    """A tradition's profile plus every entry and framework that belongs to it, grouped by kind."""
    return api.get_tradition(tradition_id)


@mcp.tool()
def lookup_term(term: str, limit: int = 6) -> dict:
    """Resolve a technical word in any spelling (karma/kamma, prarabdha, anatta, gilgul, taqammus, bardo, nadar...) to its glossary and concept entries."""
    return api.lookup_term(term, limit)


@mcp.tool()
def list_comparison_topics() -> dict:
    """Topics available for compare_traditions (what is karma, what is reborn, role of God, intention, purification, goal, merit transfer, animal rebirth, interval, knowledge basis, suffering)."""
    return api.list_comparison_topics()


@mcp.tool()
def compare_traditions(topic: str, traditions: Optional[list[str]] = None) -> dict:
    """Side-by-side view of one question across traditions. traditions: optional list of ids (default: all with a recorded view)."""
    return api.compare_traditions(topic, traditions)


@mcp.tool()
def list_frameworks(category: Optional[str] = None, tradition: Optional[str] = None) -> dict:
    """Numbered schemes (twelve links, 14 gunasthanas, 31 planes, six bardos, ten courses...). category: karma_classification|cosmology|path|psychology|practice|text."""
    return api.list_frameworks(category, tradition)


@mcp.tool()
def get_framework(framework_id: str) -> dict:
    """One numbered scheme in full, with native terms, sources and related entries."""
    return api.get_framework(framework_id)


@mcp.tool()
def karma_types(tradition: Optional[str] = None) -> dict:
    """Every classification of karma (sanchita/prarabdha/agami, Theravada four groupings, Jain eight karmas and 148 types, Yoga four kinds, Lamrim four principles...)."""
    return api.karma_types(tradition)


@mcp.tool()
def get_realms(tradition: Optional[str] = None) -> dict:
    """Cosmology: realms, planes, bardos and afterlife states (optionally per tradition)."""
    return api.get_realms(tradition)


@mcp.tool()
def timeline(start_year: Optional[int] = None, end_year: Optional[int] = None, keyword: Optional[str] = None, tradition: Optional[str] = None) -> dict:
    """Chronology of the idea, from Vedic hymns to 2025. BCE years are negative. Filter by year range, keyword or tradition."""
    return api.timeline(start_year, end_year, keyword, tradition)


@mcp.tool()
def bibliography(query: Optional[str] = None, source_type: Optional[str] = None, limit: int = 30) -> dict:
    """Search the bibliography (primary texts, scholarship, surveys, references, popular books)."""
    return api.bibliography(query, source_type, limit)


@mcp.tool()
def cite(entry_id: str) -> dict:
    """Citation lines for an entry's sources, with its confidence label."""
    return api.cite(entry_id)


@mcp.tool()
def study_path(path_id: Optional[str] = None) -> dict:
    """Curated reading paths (call without an id to list: beginner overview, Buddhist, Hindu, Jain, comparative, critical inquiry, death and dying, everyday ethics, Western history)."""
    return api.study_path(path_id)


@mcp.tool()
def verify_claim(claim: str) -> dict:
    """Check a popular claim ('karma means fate', 'the Church removed reincarnation in 553', 'science proved reincarnation') against misconception entries."""
    return api.verify_claim(claim)


@mcp.tool()
def analyze_action(action: str, motivation: Optional[list[str]] = None, deliberate: Optional[bool] = None, harm_to_others: Optional[bool] = None,
                   repeated: bool = False, attached_to_result: Optional[bool] = None, regretted: Optional[bool] = None,
                   toward_benefactor_or_holy: bool = False) -> dict:
    """Apply Buddhist (roots, ten courses, weight), Jain (influx, passions), Hindu/Gita (gunas, attachment) and Sikh lenses to a described act.
    motivation: any of greed, hatred, delusion, non-greed/generosity, non-hatred/goodwill/loving-kindness, non-delusion/wisdom. Classifies; never predicts or judges a person."""
    return api.analyze_action(action, motivation, deliberate, harm_to_others, repeated, attached_to_result, regretted, toward_benefactor_or_holy)


@mcp.tool()
def coverage_report() -> dict:
    """Self-audit: which topics of a complete karma-and-reincarnation curriculum are covered, and what is deliberately left out."""
    return api.coverage_report()


@mcp.tool()
def study_card(seed: Optional[int] = None) -> dict:
    """A random concept, text, story, practice, problem or misconception to read (optional seed for repeatability)."""
    return api.random_study_card(seed)


# ------------------------------------------------------------------------------------------------ resources
@mcp.resource("karma-reincarnation://entry/{entry_id}")
def entry_resource(entry_id: str) -> str:
    """One knowledge-base entry as JSON."""
    return json.dumps(api.get_entry(entry_id), ensure_ascii=False, indent=1)


@mcp.resource("karma-reincarnation://tradition/{tradition_id}")
def tradition_resource(tradition_id: str) -> str:
    """A tradition profile with its entries, as JSON."""
    return json.dumps(api.get_tradition(tradition_id), ensure_ascii=False, indent=1)


@mcp.resource("karma-reincarnation://framework/{framework_id}")
def framework_resource(framework_id: str) -> str:
    """A numbered framework as JSON."""
    return json.dumps(api.get_framework(framework_id), ensure_ascii=False, indent=1)


# ------------------------------------------------------------------------------------------------ prompts
@mcp.prompt()
def explain_karma(level: str = "beginner", tradition: str = "all traditions") -> str:
    """Prompt: explain karma at a level for a tradition, grounded in the server."""
    return (f"Explain karma for a {level} reader, for {tradition}. Use search_knowledge and get_entry for sources, report each entry's confidence label, "
            "separate what the tradition teaches from what is claimed to be true, mention at least one misconception (verify_claim), and note disagreements between schools.")


@mcp.prompt()
def compare_views(topic: str = "what_is_reborn") -> str:
    """Prompt: compare traditions on a topic."""
    return (f"Call compare_traditions('{topic}') and write a fair comparison table plus a short paragraph on where the views conflict and why. "
            "Add the strongest sceptical or philosophical objection from the problem entries.")


@mcp.prompt()
def study_plan(goal: str = "understand karma and rebirth", hours: int = 4) -> str:
    """Prompt: build a study plan."""
    return (f"Build a {hours}-hour study plan to {goal}. Start with study_path() to pick a path, then list the entries to read in order with one-line reasons, "
            "including one entry from the critical-inquiry path so the plan is balanced.")
