"""Chakra MCP server: a researched, source-labelled knowledge base on chakra science.

Run as a script (NOT `python -m`):  python mcp/chakra/main.py --http   (port 8004)

Design rules (also enforced by test/):
  * the traditional (Sanskrit-source) layer and the modern (Western/New-Age) layer are never merged;
  * every empirical claim carries an evidence grade and sources; every DOI in the bibliography is Crossref-checked;
  * disagreements between texts and schools are reported (`variants`), not hidden;
  * no diagnosis, no medical advice, no 'reading' of the user's own chakras.
"""

import functools
import inspect
from typing import Annotated, Any, Callable, Literal, Optional, Union

from mcp.server.fastmcp import FastMCP
from mcp.types import ToolAnnotations
from pydantic import Field

import chakra_data as D
import chakra_engine as E
import chakra_practices as P

INSTRUCTIONS = (
    "Knowledge base on chakra science: the classical Indian tantric/haṭha-yoga system (chiefly the Ṣaṭ-cakra-nirūpaṇa), parallel systems "
    "(Buddhist, Daoist, Sufi), the modern Western rainbow/gland/psychology layer, nāḍīs, prāṇa, kuṇḍalinī, practices, history, and a graded review of what research does and does not show. "
    "Always keep the 'traditional' and 'modern' layers distinct when answering, quote evidence grades (A-D, X, H) from chakra_evidence for any empirical question, "
    "and never present chakras as established anatomy or give medical advice. Start with chakra_overview, chakra_search or chakra_about."
)

mcp = FastMCP("chakra", instructions=INSTRUCTIONS)

RO = ToolAnnotations(readOnlyHint=True, destructiveHint=False, idempotentHint=True, openWorldHint=False)

ChakraName = Annotated[Union[str, int], Field(description="Chakra name, alias or number: muladhara/root/1, svadhisthana/sacral/2, manipura/solar plexus/3, anahata/heart/4, vishuddha/throat/5, ajna/third eye/6, sahasrara/crown/7")]
Layer = Literal["both", "traditional", "modern"]


def tool(fn: Callable[..., Any]) -> Callable[..., Any]:
    """Register fn as a read-only tool; turn engine errors into clean ValueErrors."""
    @functools.wraps(fn)
    def wrapper(*a: Any, **k: Any) -> Any:
        try:
            return fn(*a, **k)
        except E.ChakraError as exc:
            raise ValueError(str(exc)) from exc
    wrapper.__signature__ = inspect.signature(fn)  # keep the schema FastMCP derives from the original
    return mcp.tool(annotations=RO)(wrapper)


@tool
def chakra_about() -> dict:
    """Describe this server: coverage counts, method, principles, and the disclaimer. Call first to learn what is available."""
    return E.about()


@tool
def chakra_overview() -> dict:
    """List all seven chakras in ascending order with Sanskrit name, translation, location, petals, bīja, element, classical and modern colours, themes."""
    return E.list_chakras()


@tool
def chakra_get(chakra: ChakraName, layer: Layer = "both",
               sections: Annotated[Optional[list[str]], Field(description="Optional keys to return, e.g. ['bija','petals','deity'] (traditional) or ['plexus','themes'] (modern)")] = None) -> dict:
    """Full profile of one chakra: classical description (location, petals, letters, bīja, element, yantra, deity, śakti, vāhana) and modern layer (colour, plexus, gland, themes), plus variants and sources."""
    return E.get_chakra(chakra, layer, sections)


@tool
def chakra_compare(a: ChakraName, b: ChakraName, layer: Layer = "both") -> dict:
    """Side-by-side comparison of two chakras across every attribute."""
    return E.compare(a, b, layer)


@tool
def chakra_matrix(attribute: Annotated[str, Field(description="e.g. bija, element, petals, deity, shakti, yantra, tanmatra, loka (traditional); colour, gland, plexus, themes, balanced, excess (modern); name; scn_colours")]) -> dict:
    """One attribute across all seven chakras (e.g. all bīja syllables, all elements, all petal counts)."""
    return E.matrix(attribute)


@tool
def chakra_find(field: Annotated[str, Field(description="element, bija, deity, shakti, vahana, yantra, location, tanmatra, jnanendriya, loka, colour, gland, plexus, petals, or letter")],
                value: Annotated[Union[str, int], Field(description="value to match, e.g. 'fire', 'thyroid', '16', 'kṣa'")]) -> dict:
    """Reverse lookup: which chakra has a given element, deity, gland, petal count or petal letter?"""
    return E.find_by(field, value)


@tool
def chakra_petals(chakra: ChakraName) -> dict:
    """Petal count and the Sanskrit letters (IAST and Devanagari) on a chakra's lotus, per the Ṣaṭ-cakra-nirūpaṇa. Sahasrāra: 50 letters x 20 = 1000."""
    return E.petals_and_letters(chakra)


@tool
def chakra_petal_audit() -> dict:
    """Self-consistency check of the classical letter scheme: the six lower lotuses carry 4+6+10+12+16+2 = 50 petals = the 50 Mātṛkā letters, once each."""
    return E.petal_audit()


@tool
def chakra_search(query: Annotated[str, Field(description="free text, e.g. 'humming nitric oxide', 'endocrine origin', 'Hevajra four cakras', 'kundalini risks'")],
                  limit: Annotated[int, Field(ge=1, le=25)] = 8,
                  types: Annotated[Optional[list[str]], Field(description="optional filter: chakra, nadis, prana_vayus, granthi, kundalini, koshas, bandhas, mudras, pranayama, secondary_centre, tradition, timeline, glossary, myth, evidence, practice, reference")] = None) -> dict:
    """Ranked full-text search across the entire knowledge base (chakras, subtle anatomy, traditions, history, evidence, myths, glossary, practices, references)."""
    return E.search(query, limit, types)


@tool
def chakra_subtle_anatomy(topic: Annotated[Literal["nadis", "vayus", "granthis", "kundalini", "koshas", "bandhas", "mudras", "kumbhakas", "secondary_centres"], Field(description="subtle-body topic")]) -> dict:
    """Subtle-body framework: nāḍīs (iḍā/piṅgalā/suṣumnā, counts by text), five prāṇa-vāyus, granthis, kuṇḍalinī (textual anchors, psychology, risks), kośas, bandhas, Haṭha mudrās/kumbhakas, and secondary centres (bindu, soma, palm chakras...)."""
    return E.subtle_anatomy(topic)


@tool
def chakra_traditions(tradition: Annotated[Optional[str], Field(description="omit to list; or buddhist_tantra, kashmir_shaivism, hatha_nath, daoist_neidan, sufi_lataif, western_occult")] = None) -> dict:
    """Chakra systems and parallels beyond the Hindu seven: Buddhist tantra (4-5-6 wheels), Kashmir Śaivism/Kubjikā, Haṭha/Nāth, Daoist dāntián, Sufi laṭā'if, Western occult overlays."""
    return E.traditions(tradition)


@tool
def chakra_history(strand: Annotated[Optional[str], Field(description="A = Indian textual history, B = transmission to the West, C = research/critical scholarship; omit for all")] = None,
                   query: Annotated[Optional[str], Field(description="optional keyword filter, e.g. 'rainbow', 'Leadbeater', 'Hevajra'")] = None) -> dict:
    """Dated, sourced timeline: from Vedic 'cakra' and Upaniṣadic nāḍīs through Buddhist tantra, Kubjikā, the Ṣaṭ-cakra-nirūpaṇa, Theosophy (Leadbeater 1927), Jung (1932), the 1977 rainbow synthesis, and modern research."""
    return E.history(strand, query)


@tool
def chakra_evidence(topic: Annotated[Optional[str], Field(description="optional keyword, e.g. 'anxiety', 'aura', 'chanting', 'safety', 'plexus'")] = None,
                    grade: Annotated[Optional[Literal["A", "B", "C", "D", "X", "H"]], Field(description="optional evidence grade filter")] = None) -> dict:
    """Graded review of what science supports: chakras as structures (X), plexus/gland map (X), energy-field sensing (X), biofield therapy (C), slow breathing (B), mantra (C), yoga for anxiety (C), Kundalini yoga in GAD (B), adverse effects (B), with Crossref-verified citations."""
    return E.evidence(topic, grade)


@tool
def chakra_myths(query: Annotated[Optional[str], Field(description="optional keyword, e.g. 'rainbow', 'gland', 'frequency'")] = None) -> dict:
    """Common claims checked against sources: ancient-rainbow, gland-chakra link, 'science proved chakras', blocked-chakra disease, Hz-per-chakra, third eye = pineal, and more."""
    return E.myths(query)


@tool
def chakra_glossary(term: Annotated[Optional[str], Field(description="Sanskrit or technical term (diacritics optional); omit to list all terms")] = None) -> dict:
    """Definitions of chakra-related terms (cakra, nāḍī, bīja, granthi, tattva, interoception, vagal tone...), with fuzzy matching."""
    return E.glossary(term)


@tool
def chakra_practices(chakra: ChakraName,
                     kind: Annotated[Optional[Literal["sound", "asana", "pranayama", "mudra", "meditation", "reflection", "lifestyle"]], Field(description="omit for all kinds")] = None,
                     level: Literal["beginner", "intermediate"] = "beginner") -> dict:
    """Practices paired with a chakra (bīja sound, asana, breath, mudrā, classical dhāraṇā, reflection, lifestyle) with provenance (classical vs modern), evidence framing and safety notes. Beginner level omits forceful breathwork and advanced locks."""
    return E.practices(chakra, kind, level)


@tool
def chakra_build_session(goal: Annotated[Literal["grounding", "calm", "energy", "creativity", "confidence", "compassion", "expression", "focus", "insight", "sleep", "full_journey"], Field(description="session intention")],
                         minutes: Annotated[int, Field(ge=5, le=90)] = 20,
                         level: Literal["beginner", "intermediate"] = "beginner") -> dict:
    """Compose a timed meditation/breath/sound/movement session around the chakras suited to a goal; segments sum exactly to the requested minutes."""
    return E.build_session(goal, minutes, level)


@tool
def chakra_chant_plan(chakra: ChakraName,
                      rounds: Annotated[int, Field(ge=1, le=108)] = 7,
                      inhale_s: Annotated[int, Field(ge=2, le=10)] = 4,
                      chant_s: Annotated[int, Field(ge=4, le=30)] = 12,
                      pause_s: Annotated[int, Field(ge=0, le=10)] = 2) -> dict:
    """Bīja-chanting timer plan: syllable, Devanagari, pronunciation guide, total time and breaths per minute (6/min studied in slow-breathing research)."""
    return E.chant_plan(chakra, rounds, inhale_s, chant_s, pause_s)


@tool
def chakra_reflect(chakra: ChakraName) -> dict:
    """Self-reflection questions for a chakra's modern psychological themes. A journaling aid, not an assessment or diagnosis."""
    return E.reflect(chakra)


@tool
def chakra_correspondences(topic: Annotated[Literal["planets", "frequencies", "crystals", "notes", "oils"], Field(description="which popular correspondence table to compare")]) -> dict:
    """Popular planet, Hz/Solfeggio, crystal, musical-note and essential-oil attributions for chakras, with several published tables compared side by side and agreement computed. Planets disagree widely; crystals agree mostly because they follow the modern rainbow colours. All are modern, absent from the classical texts, and graded unsupported."""
    return E.correspondences(topic)


@tool
def chakra_diagram(chakra: ChakraName, style: Literal["traditional", "modern"] = "traditional",
                   size: Annotated[int, Field(ge=240, le=1200)] = 480) -> dict:
    """Schematic SVG of a chakra's lotus with the classical petal count, Devanagari petal letters, bīja and a simplified yantra; traditional colours from the Ṣaṭ-cakra-nirūpaṇa or the modern rainbow palette. Returns the SVG markup (save it as .svg)."""
    return E.diagram(chakra, style, size)


@tool
def chakra_topics(topic: Annotated[Optional[Literal["yoga_sutra", "upanishads", "how_many_chakras", "classical_uses", "sri_chakra", "ayurveda_marma", "reich_bioenergetics", "modern_schools"]], Field(description="omit to list all topics")] = None) -> dict:
    """Often-missed topics: whether the Yoga Sūtras mention chakras (once: nābhicakra 3.29), chakras in the Upaniṣads, how many chakras different sources count, classical uses (ṣaṭ-cakra-bheda, nyāsa, bhūta-śuddhi), Śrī Cakra versus body chakras, Āyurveda/marma, Reich and body psychotherapy, and the modern schools."""
    return E.topics(topic)


@tool
def chakra_primary_audit(chakra: Annotated[Optional[ChakraName], Field(description="optional chakra to filter")] = None,
                         status: Annotated[Optional[Literal["confirmed", "corrected", "commentary", "later"]], Field(description="optional status filter")] = None) -> dict:
    """What was verified against the full text of Avalon's 1919 translation of the Ṣaṭ-cakra-nirūpaṇa: confirmed verses, corrections made to this knowledge base, commentary-only claims, and later additions not in the text."""
    return E.primary_audit(chakra, status)


@tool
def chakra_references(key: Annotated[Optional[str], Field(description="exact reference key, e.g. 'zaccaro_2018'")] = None,
                      query: Annotated[Optional[str], Field(description="keyword filter over title/author/venue")] = None,
                      kind: Annotated[Optional[str], Field(description="primary_text, scholarship, modern_western, clinical, review, safety, tool")] = None) -> dict:
    """Bibliography with kinds and citations; DOIs are machine-verified against Crossref."""
    return E.references(key, query, kind)


@tool
def chakra_safety(topic: Annotated[Optional[Literal["general", "breath", "kundalini_and_meditation", "sound_and_voice", "headstand_inversions"]], Field(description="omit for all")] = None) -> dict:
    """Safety guidance for chakra, breath, kundalini and meditation practice, with when to seek professional help (includes India's Tele-MANAS 14416)."""
    return E.safety(topic)


# ------------------------------------------------------------------ resources & prompts
@mcp.resource("chakra://overview", mime_type="application/json")
def res_overview() -> dict:
    """Overview table of the seven chakras."""
    return E.list_chakras()


@mcp.resource("chakra://chakra/{chakra_id}", mime_type="application/json")
def res_chakra(chakra_id: str) -> dict:
    """Full profile of one chakra by id (muladhara ... sahasrara)."""
    try:
        return E.get_chakra(chakra_id)
    except E.ChakraError as exc:
        raise ValueError(str(exc)) from exc


@mcp.resource("chakra://evidence", mime_type="application/json")
def res_evidence() -> dict:
    """Graded evidence map."""
    return E.evidence()


@mcp.prompt()
def explain_chakra(chakra: str, audience: str = "curious beginner") -> str:
    """Prompt: explain one chakra with the traditional/modern layers separated and the evidence stated honestly."""
    c = E.resolve(chakra)
    return (f"Explain the {c['name']} chakra to a {audience}. Call chakra_get for '{c['id']}' and chakra_evidence. "
            "Separate what the Sanskrit tradition says from the modern Western additions, mention disagreements between sources, "
            "state the evidence grade for any empirical claim, and end with one safe, simple practice from chakra_practices. Do not give medical advice.")


@mcp.prompt()
def chakra_fact_check(claim: str) -> str:
    """Prompt: fact-check a chakra claim against the knowledge base."""
    return (f"Fact-check this claim: {claim!r}. Use chakra_search, chakra_myths, chakra_history and chakra_evidence. "
            "Report: (1) the verdict, (2) what the primary sources say, (3) when the idea entered the tradition, (4) the evidence grade, (5) citations from chakra_references.")


@mcp.prompt()
def study_plan(weeks: int = 4) -> str:
    """Prompt: a study plan through the knowledge base."""
    return (f"Design a {weeks}-week study plan on chakra science using this server: week 1 history (chakra_history, chakra_traditions), "
            "week 2 the six lotuses and bīja letters (chakra_get, chakra_petals), week 3 subtle anatomy and practice (chakra_subtle_anatomy, chakra_practices), "
            "week 4 evidence and critical thinking (chakra_evidence, chakra_myths). Cite references.")
