"""Tantra & Mantra Shastra MCP server.

A local, offline, dependency-light knowledge server covering Hindu (Shaiva, Shakta, Vaishnava), Buddhist (Vajrayana, Shingon), Jain, Nath and
regional Tantra, and the Mantra Shastra: ~700 curated entries with provenance and confidence labels, a bibliography, a Sanskrit
transliteration/syllable engine and calculators (mantra analysis, japa, purascharana, tara-bala, nitya-for-tithi, letter lookup).

Run as a script (NOT `python -m`) so the folder name `mcp` does not shadow the official `mcp` SDK:

    python mcp/tantra/main.py            # stdio
    python mcp/tantra/main.py --http     # streamable-http on 127.0.0.1:8070/mcp
"""

from __future__ import annotations

import datetime as _dt
import functools
from typing import Any, Callable, Optional

from mcp.server.fastmcp import FastMCP

import tantra_calc as calc
import tantra_sanskrit as sk
from tantra_core import brief, fold, get_kb, loose, render
from tdata.base import CATEGORIES
from tdata.nakshatras import NAKSHATRAS
from tdata.philosophy import TATTVAS
from tdata.sources import SOURCES

mcp = FastMCP(
    "tantra",
    instructions=(
        "Tantra and Mantra Shastra knowledge server. Use `tantra_overview` first, then `search_tantra`, `get_entry` or the domain getters "
        "(get_tradition, get_text, get_deity, get_mahavidya, get_mantra, get_bija, get_yantra, get_chakra, get_tattva, get_mudra, get_ritual, get_person, explain_term). "
        "Calculators: `analyze_mantra` (syllables, class, gender ending, bijas), `transliterate` (Devanagari/IAST/HK/ITRANS/informal), `japa_calculator`, "
        "`purascharana_plan`, `tara_bala`, `nitya_for_tithi`, `get_varna`, `find_mantras_for_purpose`. Every entry carries a confidence label "
        "(established / traditional / variant / uncertain) and sources. The server documents traditions: it does not authorise practice, does not give "
        "procedures for harming or controlling others, and is not medical, legal or financial advice. Tantric mantras are traditionally received from a guru."
    ),
)


def tool(fn: Callable[..., Any]) -> Callable[..., Any]:
    """Register `fn` as an MCP tool; lookup/validation errors become clean tool errors."""

    @functools.wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        try:
            return fn(*args, **kwargs)
        except (KeyError, ValueError) as exc:
            raise ValueError(str(exc).strip("'\"")) from exc

    return mcp.tool()(wrapper)


# ------------------------------------------------------------------ helpers
def _get(name: str, cat: Optional[str] = None):
    """Resolve an entry; prefer `cat`, but fall back to any category (e.g. Spanda is stored as a tradition)."""
    kb = get_kb()
    e = kb.resolve(name, cat)
    if e is None and cat is not None:
        e = kb.resolve(name, None)
    if e is None:
        sug = kb.suggest(name, cat=None, n=5)
        hint = ("Did you mean: " + "; ".join(sug)) if sug else "Try search_tantra."
        raise ValueError(f"No entry found for '{name}'. {hint}")
    return e


def _list(cat: str, tag: str = "", limit: int = 100, offset: int = 0) -> str:
    kb = get_kb()
    es = kb.by_cat.get(cat, [])
    if tag:
        t = loose(tag)
        es = [e for e in es if t in e["_blob_tags"] or t in e["_blob_title"]]
    total = len(es)
    es = sorted(es, key=lambda e: e["title"])[offset: offset + limit]
    lines = [f"{total} {cat} entries" + (f" matching '{tag}'" if tag else "") + f" (showing {len(es)} from offset {offset}):"]
    lines += [brief(e, 120) for e in es]
    return "\n".join(lines)


# ------------------------------------------------------------------ discovery
@tool
def tantra_overview() -> str:
    """Scope map of this server: categories with counts, how to use it, and the limits/disclaimers. Call this first."""
    kb = get_kb()
    counts = kb.counts()
    lines = ["# Tantra & Mantra Shastra MCP", "", f"{len(kb.entries)} curated entries, {len(SOURCES)} bibliography items.", "", "## Categories"]
    for c, d in CATEGORIES.items():
        lines.append(f"- **{c}** ({counts[c]}): {d}")
    lines += ["", "## Start here",
              "- `search_tantra(query)` full-text search (diacritic- and spelling-insensitive: shakti/sakti/śakti all work)",
              "- `get_entry(id)` or a domain getter (get_deity, get_mantra, get_chakra...)",
              "- `analyze_mantra(text)` syllable count, length class, gender ending, bijas, Devanagari/IAST/HK",
              "- `transliterate`, `japa_calculator`, `purascharana_plan`, `tara_bala`, `nitya_for_tithi`, `get_varna`",
              "- `learning_path(track)`: beginner, intermediate, advanced, buddhist, mantra",
              "", "## Confidence labels",
              "established = scholarly/textual consensus; traditional = as asserted by the tradition; variant = differs between schools/texts; uncertain = dating/attribution disputed.",
              "", "## Limits",
              "- Documents traditions; does not authorise practice. Tantric mantras are traditionally received from a guru.",
              "- No procedures for harming, controlling or coercing others (vashikarana, marana, etc.) are given.",
              "- Not medical, legal or financial advice. Verify important claims against the cited sources."]
    return "\n".join(lines)


@tool
def list_categories() -> dict:
    """List all knowledge categories with descriptions and entry counts."""
    kb = get_kb()
    c = kb.counts()
    return {k: {"description": v, "entries": c[k]} for k, v in CATEGORIES.items()}


@tool
def list_entries(category: str, tag: str = "", limit: int = 60, offset: int = 0) -> str:
    """List entries in a category (see list_categories), optionally filtered by a tag/keyword. Supports paging with limit/offset."""
    if category not in CATEGORIES:
        raise ValueError(f"unknown category '{category}'. Valid: {', '.join(CATEGORIES)}")
    return _list(category, tag, limit, offset)


@tool
def search_tantra(query: str, category: str = "", limit: int = 10) -> str:
    """Full-text search over all entries (titles, aliases, summaries, facts). Spelling-tolerant for Sanskrit transliteration (shri/śrī, hreem/hrīṃ). Optional category filter."""
    kb = get_kb()
    cat = category or None
    if cat and cat not in CATEGORIES:
        raise ValueError(f"unknown category '{cat}'")
    q = query
    if sk.has_deva(query):
        q = sk.to_iast(query, "devanagari")[0]
    res = kb.search(q, cat=cat, limit=max(1, min(limit, 40)))
    if not res:
        return f"No results for '{query}'. Try fewer words, another spelling, or list_categories."
    return f"{len(res)} results for '{query}':\n" + "\n".join(brief(e) for _, e in res)


@tool
def get_entry(entry_id: str, include_sources: bool = True, include_related: bool = True) -> str:
    """Full entry by id, exact title or alias (best match otherwise): summary, facts, notes, related entries and sources."""
    return render(get_kb(), _get(entry_id), related=include_related, sources=include_sources)


@tool
def related_entries(entry_id: str, depth: int = 1) -> str:
    """Entries linked from this entry; depth 1 or 2 follows the 'related' graph."""
    kb = get_kb()
    e = _get(entry_id)
    seen = {e["id"]}
    frontier = [e]
    lines = [f"Related to {e['title']} (`{e['id']}`):"]
    for d in range(1, max(1, min(depth, 2)) + 1):
        nxt = []
        for x in frontier:
            for r in x["related"]:
                if r in kb.by_id and r not in seen:
                    seen.add(r)
                    nxt.append(kb.by_id[r])
                    lines.append(("  " * (d - 1)) + brief(kb.by_id[r], 100))
        frontier = nxt
    if len(lines) == 1:
        lines.append("(no related entries)")
    return "\n".join(lines)


@tool
def explain_term(term: str) -> str:
    """Define a Sanskrit/Tibetan/Japanese term: glossary first, then other entries (deity, concept, bija...)."""
    kb = get_kb()
    e = kb.resolve(term, "glossary")
    if e is not None and (loose(term) in {loose(e["title"])} | {loose(a) for a in e["aliases"]}):
        txt = render(kb, e, related=False, sources=False)
        others = [x for _, x in kb.search(term, limit=4) if x["id"] != e["id"] and x["cat"] != "glossary"]
        if others:
            txt += "\n\nSee also:\n" + "\n".join(brief(x, 110) for x in others)
        return txt
    res = kb.search(term, limit=5)
    if not res:
        raise ValueError(f"No term found for '{term}'.")
    return "Closest matches:\n" + "\n".join(brief(x) for _, x in res)


@tool
def compare_entries(first: str, second: str) -> str:
    """Side-by-side comparison of two entries (e.g. 'Trika' vs 'Shaiva Siddhanta', 'Kali' vs 'Tara'): category, summary, shared fact labels."""
    kb = get_kb()
    a, b = _get(first), _get(second)
    lines = [f"# {a['title']}  vs  {b['title']}", ""]
    for e in (a, b):
        lines += [f"## {e['title']} (`{e['id']}`, {e['cat']}, {e['confidence']})", e["summary"], ""]
    shared = [k for k in a["facts"] if k in b["facts"]]
    if shared:
        lines.append("## Shared fact labels")
        for k in shared:
            lines += [f"**{k}**", f"- {a['title']}: {_short(a['facts'][k])}", f"- {b['title']}: {_short(b['facts'][k])}", ""]
    else:
        lines.append("(No identical fact labels; compare the summaries and facts above via get_entry.)")
    common = sorted(set(a["related"]) & set(b["related"]))
    if common:
        lines.append("Common related entries: " + ", ".join(common))
    return "\n".join(lines)


def _short(v: Any, n: int = 300) -> str:
    from tantra_core import _fmt
    s = _fmt(v).replace("\n", " ")
    return s if len(s) <= n else s[: n - 1] + "…"


@tool
def learning_path(track: str = "beginner") -> str:
    """Suggested reading/learning sequence. track: beginner | intermediate | advanced | buddhist | mantra."""
    kb = get_kb()
    ids = {"beginner": "learning-path-beginner", "intermediate": "learning-path-intermediate", "advanced": "learning-path-advanced", "buddhist": "learning-path-buddhist", "mantra": "learning-path-mantra"}
    t = track.strip().lower()
    if t not in ids:
        raise ValueError(f"track must be one of {', '.join(ids)}")
    e = kb.by_id[ids[t]]
    seq = e["facts"].get("Sequence", [])
    lines = [render(kb, e, related=False, sources=True), "", "## Entries in order"]
    for i, x in enumerate(seq, 1):
        if x in kb.by_id:
            lines.append(f"{i}. {brief(kb.by_id[x], 110)}")
    return "\n".join(lines)


@tool
def list_sources(kind: str = "") -> str:
    """Bibliography used by the knowledge base. Optional kind: scholarly | translation | primary | classic | practitioner | online."""
    items = [(k, v) for k, v in SOURCES.items() if not kind or v["kind"] == kind]
    if not items:
        raise ValueError("kind must be scholarly, translation, primary, classic, practitioner or online")
    return f"{len(items)} sources:\n" + "\n".join(f"- `{k}` [{v['kind']}] {v['cite']}" for k, v in sorted(items))


@tool
def topic_of_the_day(date: str = "") -> str:
    """A deterministic study topic for a date (YYYY-MM-DD, default today), chosen from non-glossary entries."""
    kb = get_kb()
    d = _dt.date.fromisoformat(date) if date else _dt.date.today()
    pool = sorted((e for e in kb.entries if e["cat"] not in ("glossary",)), key=lambda e: e["id"])
    e = pool[d.toordinal() % len(pool)]
    return f"Topic for {d.isoformat()}:\n\n" + render(kb, e, related=True, sources=True)


@tool
def kb_health() -> dict:
    """Self-check of the knowledge base: entry counts, validation problems (should be empty), confidence distribution."""
    kb = get_kb()
    from collections import Counter
    return {"entries": len(kb.entries), "counts": kb.counts(), "problems": kb.validate(), "confidence": dict(Counter(e["confidence"] for e in kb.entries)), "sources": len(SOURCES)}


# ------------------------------------------------------------------ domain getters
@tool
def get_tradition(name: str) -> str:
    """A tradition, school or lineage (e.g. 'Trika', 'Srividya', 'Vajrayana', 'Nath', 'Kaula')."""
    return render(get_kb(), _get(name, "tradition"))


@tool
def list_traditions(tag: str = "") -> str:
    """List traditions; tag examples: shaiva, shakta, buddhist, vaishnava, jain, nath, kashmir, bengal, south-india, nepal."""
    return _list("tradition", tag)


@tool
def get_text(name: str) -> str:
    """A scripture or treatise (e.g. 'Vijnana Bhairava', 'Tantraloka', 'Kularnava', 'Hevajra', 'Sharada Tilaka')."""
    return render(get_kb(), _get(name, "text"))


@tool
def list_texts(tradition: str = "") -> str:
    """List scriptures; filter by tradition/tag (shaiva, shakta, pancharatra, vajrayana, kashmir, srividya, bengal, compendium...)."""
    return _list("text", tradition)


@tool
def get_deity(name: str) -> str:
    """A deity or divine group (Kali, Tara, Ganapati, Bhairava, Chakrasamvara, 64 Yoginis, Nityas...)."""
    return render(get_kb(), _get(name, "deity"))


@tool
def list_deities(tag: str = "") -> str:
    """List deities; tags: mahavidya, srividya, buddhist, shiva, vaishnava, matrika, protector, goddess..."""
    return _list("deity", tag)


@tool
def list_mahavidyas() -> str:
    """The ten Mahavidyas in the standard (Kinsley) order, with seed syllables."""
    kb = get_kb()
    order = ["kali-mahavidya", "tara-mahavidya", "shodashi-mahavidya", "bhuvaneshvari-mahavidya", "bhairavi-mahavidya", "chinnamasta-mahavidya", "dhumavati-mahavidya", "bagalamukhi-mahavidya", "matangi-mahavidya", "kamala-mahavidya"]
    lines = ["The Ten Mahavidyas:"]
    for i, k in enumerate(order, 1):
        e = kb.by_id[k]
        lines.append(f"{i}. **{e['title']}** (`{k}`): seed {e['facts'].get('Seed syllable (bija)', '-')}; {e['summary'][:140]}…")
    lines.append("\nUse get_mahavidya(number or name) for full detail. Planet/direction assignments vary between texts.")
    return "\n".join(lines)


@tool
def get_mahavidya(name_or_number: str) -> str:
    """One Mahavidya by number 1-10 (Kali=1 ... Kamala=10) or name."""
    kb = get_kb()
    order = ["kali-mahavidya", "tara-mahavidya", "shodashi-mahavidya", "bhuvaneshvari-mahavidya", "bhairavi-mahavidya", "chinnamasta-mahavidya", "dhumavati-mahavidya", "bagalamukhi-mahavidya", "matangi-mahavidya", "kamala-mahavidya"]
    s = str(name_or_number).strip()
    if s.isdigit():
        n = int(s)
        if not 1 <= n <= 10:
            raise ValueError("number must be 1-10")
        return render(kb, kb.by_id[order[n - 1]])
    e = _get(s, "deity")
    if e["id"] not in order and e["id"] != "dasha-mahavidya":
        cand = kb.resolve(s + " mahavidya", "deity")
        if cand and cand["id"] in order:
            e = cand
    return render(kb, e)


@tool
def get_mantra(name: str) -> str:
    """A published mantra with IAST + Devanagari, source, meaning, traditional purpose and initiation status (Gayatri, Mahamrityunjaya, Navarna, Panchadashi, Om Mani Padme Hum...)."""
    e = _get(name, "mantra")
    out = render(get_kb(), e)
    a = calc.analyze_mantra(e["iast"], "iast")
    out += (f"\n\n**Analysis:** {a['syllable_counts']['all_syllables']} syllables (without Om: {a['syllable_counts']['without_pranava']}); "
            f"length class: {a['class_by_length']}; ending: {a['gender_by_ending']}")
    return out


@tool
def list_mantras(tag: str = "") -> str:
    """List mantras; tags: vedic, shiva, vaishnava, shakta, srividya, buddhist, healing, protection, gayatri, kali, tara, ganesha..."""
    return _list("mantra", tag)


@tool
def get_bija(name_or_syllable: str) -> str:
    """A seed syllable or terminal formula by syllable (hrim, śrīṃ, klim, krim, aim, hum, dum, gam, phat, svaha, namah...) or name."""
    kb = get_kb()
    s = name_or_syllable.strip()
    iast = sk.to_iast(s, "auto")[0] if s else s
    k = fold(iast)
    for e in kb.by_cat.get("bija", []):
        syl = e.get("syllable", "")
        if fold(syl) == k or k in [fold(x) for x in syl.split()]:
            return render(kb, e)
    return render(kb, _get(s, "bija"))


@tool
def list_bijas() -> str:
    """All seed syllables and terminal formulae in the knowledge base."""
    kb = get_kb()
    return "\n".join(f"- {e['syllable']}  — {e['title']} (`{e['id']}`)" for e in sorted(kb.by_cat["bija"], key=lambda e: e["title"]))


@tool
def get_yantra(name: str) -> str:
    """A yantra or mandala (Sri Yantra, Kali yantra, Buddhist mandala, Two Mandalas...)."""
    return render(get_kb(), _get(name, "yantra"))


@tool
def get_sri_yantra_avarana(number: int) -> str:
    """One of the nine enclosures (avaranas) of the Sri Chakra, numbered 1 (outermost, Trailokyamohana) to 9 (bindu, Sarvanandamaya)."""
    if not 1 <= number <= 9:
        raise ValueError("number must be 1-9")
    return render(get_kb(), get_kb().by_id[f"sri-yantra-avarana-{number}"])


@tool
def navavarana_walk(direction: str = "outer_to_inner") -> list:
    """The nine Sri Chakra avaranas in worship order: outer_to_inner (default, 1->9) or inner_to_outer (9->1, creation order)."""
    kb = get_kb()
    rng = range(1, 10) if direction.startswith("outer") else range(9, 0, -1)
    out = []
    for n in rng:
        e = kb.by_id[f"sri-yantra-avarana-{n}"]
        f = e["facts"]
        out.append({"avarana": n, "name": e["title"], "geometry": f["Geometry"], "presiding_goddess": f["Presiding Chakreshvari"], "yogini_class": f["Yogini class"], "mudra": f["Mudra"]})
    return out


@tool
def get_chakra(name: str) -> str:
    """A chakra (Muladhara...Sahasrara) or subtle-body topic (kundalini, nadis, granthis, bandhas, vayus, chakra systems)."""
    return render(get_kb(), _get(name, "chakra"))


@tool
def list_chakras() -> list:
    """The six chakras + Sahasrara (Shatchakranirupana scheme): petals, letters, bija, element, deity, Shakti."""
    kb = get_kb()
    out = []
    for e in kb.by_cat["chakra"]:
        if e["id"].endswith("-chakra") and "Petals" in e["facts"]:
            f = e["facts"]
            out.append({"id": e["id"], "name": e["title"], "location": f["Location"], "petals": f["Petals"], "letters": f["Petal letters"], "bija": f["Seed syllable (bija)"], "element": f["Element"], "deity": f["Deity"], "shakti": f["Shakti (Yogini)"]})
    return out


@tool
def get_tattva(number_or_name: str) -> str:
    """One of the 36 Shaiva tattvas by number (1 Shiva ... 36 Prithvi) or name; use '0' or 'all' for the full table."""
    kb = get_kb()
    s = str(number_or_name).strip().lower()
    if s in ("0", "all", "table"):
        return "The 36 tattvas:\n" + "\n".join(f"{t['n']:>2}. {t['name']} — {t['group']}: {t['role']}" for t in TATTVAS)
    if s.isdigit():
        n = int(s)
        if not 1 <= n <= 36:
            raise ValueError("number must be 1-36")
        e = [x for x in kb.by_cat["philosophy"] if x["id"].startswith(f"tattva-{n:02d}-")][0]
        return render(kb, e)
    for t in TATTVAS:
        if loose(t["name"]) == loose(s) or loose(t["name"].split()[0]) == loose(s):
            e = [x for x in kb.by_cat["philosophy"] if x["id"].startswith(f"tattva-{t['n']:02d}-")][0]
            return render(kb, e)
    raise ValueError(f"no tattva named '{number_or_name}'")


@tool
def get_philosophy(name: str) -> str:
    """A doctrine or concept (spanda, pratyabhijna, four upayas, shaktipat, vak levels, nada-bindu-kala, matrika, panchakritya...)."""
    return render(get_kb(), _get(name, "philosophy"))


@tool
def get_mantra_theory(name: str) -> str:
    """A Mantra Shastra theory topic (mantra anatomy, nyasa, japa, purascharana, samskaras, siddhi, classification, gender, faults, tara-bala...)."""
    return render(get_kb(), _get(name, "mantra-theory"))


@tool
def get_mudra(name: str) -> str:
    """A mudra (abhaya, varada, dhyana, bhumisparsha, Sri Vidya's ten mudras, puja mudras, Hatha mudras...)."""
    return render(get_kb(), _get(name, "mudra"))


@tool
def get_ritual(name: str) -> str:
    """A rite or practice (diksha, puja, bhuta-shuddhi, homa, navavarana puja, panchamakara, purascharana, ngondro, six yogas of Naropa...)."""
    return render(get_kb(), _get(name, "ritual"))


@tool
def get_person(name: str) -> str:
    """A teacher, author, siddha or scholar (Abhinavagupta, Bhaskararaya, Woodroffe, Kukai, Naropa, Lakshmanjoo...)."""
    return render(get_kb(), _get(name, "person"))


@tool
def list_people(tag: str = "") -> str:
    """List persons; tags: kashmir, srividya, bengal, nath, buddhist, japan, scholar, modern."""
    return _list("person", tag)


@tool
def get_sacred_time(name: str) -> str:
    """Sacred-time topics: tithis, Navaratri, Maha Shivaratri, Amavasya, weekday deities, navagraha table, nakshatras, brahma-muhurta, eclipses."""
    return render(get_kb(), _get(name, "calendar"))


@tool
def get_ethics_note(topic: str) -> str:
    """Ethics, safety, misconceptions and study-guidance notes (e.g. 'misconceptions', 'initiation needed', 'authenticity', 'mental health', 'responsible study')."""
    return render(get_kb(), _get(topic, "ethics"))


# ------------------------------------------------------------------ calculators
@tool
def transliterate(text: str, source_scheme: str = "auto", target_scheme: str = "iast") -> dict:
    """Convert between Devanagari, IAST, Harvard-Kyoto (hk), ITRANS and informal Roman ('Om Hreem Shreem Namah'). source_scheme: auto|devanagari|iast|hk|itrans|informal. target_scheme: devanagari|iast|hk|itrans."""
    return sk.transliterate(text, source_scheme, target_scheme)


@tool
def analyze_mantra(text: str, scheme: str = "auto") -> dict:
    """Analyze a mantra: IAST/Devanagari/HK, word and syllable (akshara) split with laghu/guru weights, three syllable counts (all / without Om / without Om and namah), length class (pinda/kartari/bija/mantra/mala), gender by ending (Woodroffe's rule), bijas found, phoneme classes, matching known mantras and the purascharana japa target."""
    return calc.analyze_mantra(text, scheme)


@tool
def japa_calculator(target_repetitions: int, beads: int = 108, counted_per_mala: Optional[int] = None, malas_per_day: Optional[float] = None,
                    minutes_per_day: Optional[float] = None, seconds_per_repetition: Optional[float] = None, mantra_text: Optional[str] = None) -> dict:
    """Plan japa arithmetic: malas needed (108-bead or 100-counted rule), time per mala, days needed for a daily mala count or daily minutes. Pass mantra_text to estimate pace, or seconds_per_repetition."""
    return calc.japa_calculator(target_repetitions, beads, counted_per_mala, malas_per_day, minutes_per_day, seconds_per_repetition, mantra_text)


@tool
def purascharana_plan(mantra_text: Optional[str] = None, syllables: Optional[int] = None, counting: str = "no_om", malas_per_day: Optional[float] = None, days: Optional[int] = None, effective_per_mala: int = 108) -> dict:
    """Arithmetic of the five-limbed purascharana: japa = 1 lakh per syllable; homa 1/10; tarpana 1/10 of homa; marjana 1/10 of tarpana; bhojana 1/10 of marjana. counting: all | no_om | no_om_namah. Give mantra_text or syllables; optionally days or malas_per_day."""
    return calc.purascharana_plan(mantra_text, syllables, counting, malas_per_day, days, effective_per_mala)


@tool
def tara_bala(person: str, mantra_text: str) -> dict:
    """Traditional nakshatra (tara) compatibility test between a person (nakshatra name like 'Rohini', or a name whose first syllable decides it) and a mantra's first syllable: count inclusive, divide by 9, report Janma/Sampat/Vipat/Kshema/Pratyak/Sadhaka/Vadha/Mitra/Ati-mitra. One traditional heuristic only."""
    return calc.tara_bala(person, mantra_text)


@tool
def nakshatra_for_syllable(syllable: str) -> list:
    """Which nakshatra(s) the starting syllable of a name or mantra belongs to (traditional 108-pada table)."""
    iast = sk.to_iast(syllable, "auto")[0]
    r = calc.nakshatra_for_syllable(iast)
    if not r:
        raise ValueError(f"no nakshatra found for '{syllable}'")
    return r


@tool
def list_nakshatras() -> list:
    """The 27 nakshatras with Vimshottari lords and their four name-syllables."""
    return [{"number": i + 1, "name": n[0], "lord": n[2], "syllables": n[3]} for i, n in enumerate(NAKSHATRAS)]


@tool
def nitya_for_tithi(tithi: int, paksha: str = "shukla") -> dict:
    """Srividya Nitya goddess for a tithi 1-15 (paksha shukla or krishna). Shukla sequence is standard; Krishna is flagged uncertain."""
    return calc.nitya_for_tithi(tithi, paksha)


@tool
def get_varna(letter: str) -> dict:
    """Info on a Sanskrit letter (Devanagari, IAST, HK or Roman): class (varga), place of articulation, chakra petal, and tattva correspondence for the 25 sparsha consonants."""
    return calc.varna_info(letter)


@tool
def matrika_chart() -> list:
    """The Sanskrit matrika (50 letters) with Devanagari, class, place of articulation and chakra petal."""
    return calc.matrika_chart()


@tool
def find_mantras_for_purpose(purpose: str) -> dict:
    """Traditional mantra associations for peaceful/spiritual aims (obstacles, learning, health, protection, prosperity, devotion, peace, compassion, purification, planets, Srividya...). Declines requests to control or harm others."""
    return calc.find_mantras_for_purpose(purpose)


# ------------------------------------------------------------------ resources and prompts
@mcp.resource("tantra://entry/{entry_id}")
def entry_resource(entry_id: str) -> str:
    """Any knowledge-base entry rendered as markdown."""
    return render(get_kb(), _get(entry_id))


@mcp.resource("tantra://sources")
def sources_resource() -> str:
    """The full bibliography."""
    return "\n".join(f"- [{v['kind']}] {v['cite']}" for _, v in sorted(SOURCES.items()))


@mcp.prompt()
def explain_mantra(mantra: str) -> str:
    """Prompt: explain a mantra with provenance, structure and cautions using this server's tools."""
    return (f"Explain the mantra '{mantra}'. Use analyze_mantra for its syllable structure, get_mantra / search_tantra for provenance, and get_bija for each seed syllable. "
            "State the tradition, source text, meaning, traditional purpose, initiation status and confidence labels; do not promise outcomes.")


@mcp.prompt()
def plan_study(focus: str = "Kashmir Shaivism", level: str = "beginner") -> str:
    """Prompt: build a study plan on a Tantra topic."""
    return (f"Build a {level} study plan for '{focus}'. Call learning_path, search_tantra and list_sources; give an ordered reading list with primary and scholarly sources, "
            "key terms (explain_term) and practices to learn only with a teacher.")
