# Kundalini MCP

An MCP server holding a researched, evidence-labelled knowledge base on kundalini awakening: 178 topics in 11 categories, 7 chakras, ~60 glossary terms, a timeline, 79 sources, and safety tools.

## Run

```
python main.py            # stdio
python main.py --http     # streamable-http at http://127.0.0.1:8004/mcp
python main.py --check    # validate the knowledge base
```

Env: `KUNDALINI_MCP_HOST`, `KUNDALINI_MCP_PORT`. Run as a script (not `python -m`): the parent folder is named `mcp` and would shadow the SDK.

## Tools (17)

server_info, list_categories, list_topics, search_topics, get_topic, get_related, compare_topics, list_chakras, get_chakra, glossary_lookup, get_timeline, get_sources, list_sources, evidence_guide, crisis_resources, safety_check, practice_safety.

Resources: `kundalini://index`, `kundalini://sources`, `kundalini://topic/{topic_id}`.
Prompts: `explain_kundalini`, `safety_conversation`, `compare_traditions`.

## Design rules

- Every topic has an evidence label (traditional claim, textual, historical, clinical, survey, etc.). Kundalini as an energy has never been measured; the server says so.
- Risk information only. No breath-retention, forceful-breathing or fasting protocols (enforced by a lint test).
- `safety_check` is keyword triage, never a diagnosis. Tiers: emergency / seek_help_soon / monitor_and_ground. It is deliberately over-sensitive (e.g. the word "suicide" always escalates).
- Each source records how it was checked: `registry` (DOI/PMID looked up), `web`, or `reference` (not checked).

## Tests

`python -m pytest test` — 173 tests: data consistency and lints, search golden queries, every tool, and real MCP protocol runs over stdio and HTTP (`test_protocol.py`). `test/lookup_refs.py` and `test/fetch_abstracts.py` re-check citations online.

## Known limits

- Reference-only sources (Mallinson, White, Sanderson, Padoux, Satyananda, Vivekananda, Leadbeater, Bentov, Katz) were not opened.
- India (Tele-MANAS) was checked against government pages; US, UK, AU, CA numbers were cross-checked only against a secondary source (Wikipedia list), not official sites.
- Later DSM wording changes for the religious/spiritual Z code are unverified; text is hedged.
- Fact-check done on key figures and dates (see each source `figures_checked`). Unverifiable with available tools: Woollacott 85% and the Yoga Sutras wording (both hedged in the text). Sat-cakra-nirupana is dated 1526/1577 (disputed).
- Educational only; not medical or spiritual advice.

Search is lexical with typo tolerance, a small everyday-word expansion table and match snippets; it is not embedding-based, so unusual wording can still miss.

Search also accepts Devanagari queries (e.g. कुण्डलिनी, सुषुम्ना नाडी) by romanising them first.

## Docker

`docker build -t kundalini-mcp .` then `docker run -p 8004:8004 kundalini-mcp` serves it at `/mcp`. The Dockerfile and `requirements.txt` here were not built or run in this session (no Docker available).
