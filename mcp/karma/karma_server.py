"""Karma MCP server: Sañcita, Prārabdha, Kriyamāṇa/Āgāmi karma knowledge base.

Tools return plain JSON-serialisable dicts. All logic lives in karma_engine.KarmaKB so it can be tested without MCP.
"""

from __future__ import annotations

import json
import os
import sys
from typing import Any

# make sibling modules importable regardless of the working directory
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from mcp.server.fastmcp import FastMCP  # noqa: E402

from karma_engine import KINDS, get_kb  # noqa: E402

INSTRUCTIONS = """\
Knowledge server on the Hindu/Indian doctrine of three kinds of karma: Sañcita (stored), Prārabdha (ripening, this life) and Kriyamāṇa/Āgāmi (being made now),
with the foundations, scriptural sources, school comparisons, debates, analogies, stories, practices and Jyotiṣa correlations.

How to use well:
- Start with karma_overview. For a definition use get_concept (depth brief|standard|deep); for side-by-side use compare_karma_types.
- For free-form questions use answer_question, or search_knowledge across all content (filter with kinds).
- Quote scripture only via get_scripture/list_scriptures and heed each passage's `verification` field (verified_online vs recalled_standard).
- Terms are used differently by different authors (kriyamāṇa/āgāmi especially) and schools disagree on e.g. whether a knower still has prārabdha: report such
  differences rather than a single answer (get_debate, compare_schools).
- Never use the framework to claim that a particular person's suffering was deserved or has a specific karmic cause. Jyotiṣa mappings are traditional reading
  frames, not validated predictions.
"""

mcp = FastMCP("karma", instructions=INSTRUCTIONS)
kb = get_kb()


@mcp.tool()
def karma_overview() -> dict:
    """Overview of the knowledge base: a one-paragraph summary of Sanchita, Prarabdha and Kriyamana/Agami karma, content counts, and how to use the tools."""
    return kb.overview()


@mcp.tool()
def list_topics() -> dict:
    """Index of everything available: concept ids by category, FAQ tags, story themes, scripture works/topics, schools, debates, situations, study levels."""
    return kb.list_topics()


@mcp.tool()
def list_concepts(category: str | None = None) -> dict:
    """List concept entries (id, term, one-line summary). Optional category: triad, foundation, classification, liberation, practice, free-will, mechanism."""
    return kb.list_concepts(category)


@mcp.tool()
def get_concept(concept: str, depth: str = "standard") -> dict:
    """Get a concept entry. `concept` accepts ids, Sanskrit spellings (prārabdha, prarabdh, प्रारब्ध), English names or aliases
    ('stored karma', 'fate'). Core ids: sanchita, prarabdha, kriyamana, agami, vartamana. depth: brief | standard | deep (deep adds scholarly nuance, etymology, Sanskrit text)."""
    return kb.get_concept(concept, depth)


@mcp.tool()
def compare_karma_types(dimensions: list[str] | None = None, types: list[str] | None = None) -> dict:
    """Side-by-side table of sanchita / prarabdha / kriyamana / agami. Dimensions: definition, time, control, exhaustion, knowledge_effect, analogy, yoga, jain, jyotisha,
    misconception, practice (omit for all). `types` can restrict the columns."""
    return kb.compare_karma_types(dimensions, types)


@mcp.tool()
def search_knowledge(query: str, kinds: list[str] | None = None, limit: int = 10) -> dict:
    """Ranked full-text search over all content (handles Sanskrit spelling variants and Devanagari). `kinds` filters to any of:
    concept, text, faq, story, analogy, school, debate, practice, situation, jyotisha, glossary, thinker, source."""
    return kb.search(query, kinds, limit)


@mcp.tool()
def answer_question(question: str) -> dict:
    """Answer a natural-language question about the three karmas by retrieving the best-matching FAQ answers plus related concepts, scripture and debates."""
    return kb.answer_question(question)


@mcp.tool()
def get_scripture(ref: str) -> dict:
    """Fetch one scripture passage (original text in IAST + paraphrase + verification status). `ref` can be an id (bs-4-1-15, tattvabodha-prarabdha, ys-2-13, bg-4-37)
    or a reference like 'BS 4.1.15'."""
    return kb.get_scripture(ref)


@mcp.tool()
def list_scriptures(work: str | None = None, topic: str | None = None, school: str | None = None) -> dict:
    """Browse scripture passages. Filter by work (tattvabodha, brahma-sutra, yoga-sutra, bhagavad-gita, chandogya...), topic (prarabdha, sancita, jnana, arrow...) or school."""
    return kb.list_scriptures(work, topic, school)


@mcp.tool()
def list_schools() -> dict:
    """List the schools covered: Advaita, Viśiṣṭādvaita, Dvaita, Yoga-Sāṃkhya, Nyāya-Vaiśeṣika, Mīmāṃsā, Śaiva Siddhānta, Buddhism, Jainism, Sikhism, Jyotiṣa."""
    return kb.list_schools()


@mcp.tool()
def get_school_view(school: str) -> dict:
    """How one school understands the three karmas: its counterpart terms, mechanism, role of God, what happens at liberation, free will, caveats and sources."""
    return kb.get_school_view(school)


@mcp.tool()
def compare_schools(question: str | None = None, schools: list[str] | None = None) -> dict:
    """Compare schools on a key question. Question ids: store, mechanism, selection, after_knowledge, means, god_role, free_will (or free text). Optionally restrict `schools`."""
    return kb.compare_schools(question, schools)


@mcp.tool()
def list_debates() -> dict:
    """List structured scholarly disputes (e.g. does a jñānī still have prārabdha; kriyamāṇa vs āgāmi; is everything prārabdha)."""
    return kb.list_debates()


@mcp.tool()
def get_debate(debate: str) -> dict:
    """Get one debate with each position, its basis and sources, plus a neutral assessment and open points."""
    return kb.get_debate(debate)


@mcp.tool()
def get_analogies(karma_type: str | None = None, origin: str | None = None) -> dict:
    """Classic and modern analogies (arrow already shot, potter's wheel, burnt seed, lotus leaf, granary, bank account...). Filter by karma type or origin (classical/popular/modern)."""
    return kb.get_analogies(karma_type, origin)


@mcp.tool()
def get_stories(theme: str | None = None, story: str | None = None) -> dict:
    """Narratives that illustrate the three karmas (Daśaratha, Māṇḍavya, Sāvitrī, Parīkṣit, Sīvaka Sutta...), each with textual basis, karma reading and confidence."""
    return kb.get_stories(theme, story)


@mcp.tool()
def get_practices(karma_type: str | None = None, tradition: str | None = None) -> dict:
    """Traditional practices by the karma type they address (sanchita, prarabdha, kriyamana, agami) or by tradition."""
    return kb.get_practices(karma_type, tradition)


@mcp.tool()
def apply_framework(situation: str | None = None) -> dict:
    """Reflective lenses (sanchita / prarabdha / kriyamana) for a situation: illness, loss-bereavement, harm-by-others, recurring-patterns, big-decision, windfall-success,
    practice-obstacles. Omit to list. Never assigns a karmic cause to anyone's suffering."""
    return kb.apply_framework(situation)


@mcp.tool()
def get_jyotisha_framework(aspect: str | None = None) -> dict:
    """Jyotiṣa (astrology) correlations with the three karmas, each flagged classical / interpretive / synthesis, plus a chart-reading checklist
    (aspect='checklist'). Filter by karma type or topic (d60, saturn, nodes, dasha, upachaya, remedies)."""
    return kb.get_jyotisha_framework(aspect)


@mcp.tool()
def lookup_term(term: str) -> dict:
    """Glossary lookup for Sanskrit/Pali/Jain terms (accepts IAST, plain ASCII or Devanagari)."""
    return kb.lookup_term(term)


@mcp.tool()
def get_sources(kind: str | None = None, with_url: bool = False) -> dict:
    """Source registry. kind: scripture, smriti, commentary, treatise, teacher, modern, reference. with_url=True limits to pages actually opened while building this server."""
    return kb.get_sources(kind, with_url)


@mcp.tool()
def get_source(source_id: str) -> dict:
    """One source with its notes and which concepts, passages and FAQs use it."""
    return kb.get_source(source_id)


@mcp.tool()
def get_thinkers(name: str | None = None) -> dict:
    """Thinkers and texts with approximate dates and their contribution to the doctrine."""
    return kb.get_thinkers(name)


@mcp.tool()
def get_reading_list(kind: str | None = None) -> dict:
    """Curated further reading: scholarship and translations, primary texts with online copies, and online studies used while building this server. kind: scholarship | primary | online."""
    return kb.get_reading_list(kind)


@mcp.tool()
def study_path(level: str | None = None) -> dict:
    """A guided curriculum of tool calls. level: beginner | intermediate | advanced | practitioner (omit to list)."""
    return kb.study_path(level)


@mcp.tool()
def verification_report() -> dict:
    """Transparency report: which passages were verified online vs recalled, which entries are below high confidence, and known gaps."""
    return kb.verification_report()


# ---------------------------------------------------------------- resources & prompts
@mcp.resource("karma://concept/{concept_id}")
def concept_resource(concept_id: str) -> str:
    """A concept entry as JSON (deep depth)."""
    return json.dumps(kb.get_concept(concept_id, "deep"), ensure_ascii=False, indent=2)


@mcp.resource("karma://overview")
def overview_resource() -> str:
    """Overview of the knowledge base as JSON."""
    return json.dumps(kb.overview(), ensure_ascii=False, indent=2)


@mcp.prompt()
def explain_triad(audience: str = "a curious newcomer") -> str:
    """Prompt: explain sanchita, prarabdha and kriyamana for a given audience, grounded in this server."""
    return (
        f"Explain Sañcita, Prārabdha and Kriyamāṇa/Āgāmi karma to {audience}. First call get_concept for each (depth=standard) and compare_karma_types. "
        "Mention the arrow analogy via get_analogies, flag that kriyamāṇa/āgāmi are used in different senses (get_debate 'kriyamana-vs-agami'), "
        "and state plainly that schools differ. Do not claim that anyone's suffering was deserved."
    )


@mcp.prompt()
def research_question(question: str) -> str:
    """Prompt: research a question on the three karmas with citations and verification flags."""
    return (
        f"Research this question using the karma server: {question}\n"
        "Use answer_question and search_knowledge, then fetch the supporting passages with get_scripture. Report the verification status of every passage you cite, "
        "contrast schools with compare_schools/get_debate where they disagree, and end with what remains uncertain (verification_report)."
    )


if __name__ == "__main__":
    mcp.run(transport="stdio")
