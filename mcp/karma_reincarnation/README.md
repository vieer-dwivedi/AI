# Karma & Reincarnation MCP server

A researched, offline knowledge base on **karma theory and reincarnation/rebirth**, served over MCP.

| | |
|---|---|
| Entries | 320 (81 concepts, 25 problems/debates, 20 texts, 16 practices, 16 misconceptions, 15 research items, 34 thinkers, 25 tradition profiles, 9 cosmology, 6 stories, 73 glossary terms) |
| Traditions | 25: Vedic, Puranic/Smarta, Advaita, Vishishtadvaita, Dvaita, Samkhya-Yoga, Nyaya-Vaisheshika, Mimamsa, Early Buddhism, Theravada, Mahayana, Vajrayana, Jainism, Sikhism, Ajivika/Carvaka, Greek, Kabbalah, Christianity, Zoroastrian/Manichaean/Gnostic, Middle-Eastern heterodox, East Asian retribution, indigenous, modern esoteric, modern reformers, science and philosophy |
| Also | 23 numbered frameworks, 11 comparison topics, 58-event timeline, 9 study paths, 190 bibliography items, 22 tools, 3 resource templates, 3 prompts |
| Tests | 89, including a real MCP stdio round trip and a coverage audit (77/77 curriculum topics) |
| Dependencies | the `mcp` Python SDK only; no network, no database |

## Run

```bash
# separate HTTP server (default http://127.0.0.1:8006/mcp)
python mcp/karma_reincarnation/main.py --http
python mcp/karma_reincarnation/main.py --http --port 9006

# stdio (client launches it)
python mcp/karma_reincarnation/main.py
```

Environment: `KARMA_REINCARNATION_MCP_HOST`, `KARMA_REINCARNATION_MCP_PORT`. With `--host 0.0.0.0` there is no authentication.
Run it as a script (not `python -m`), because the parent folder is called `mcp` and would shadow the SDK.

Client config examples:

```json
{ "mcpServers": { "karma-reincarnation": { "command": "python", "args": ["/workspaces/AI/mcp/karma_reincarnation/main.py"] } } }
```
```json
{ "mcpServers": { "karma-reincarnation": { "url": "http://127.0.0.1:8006/mcp" } } }
```

## Tools (22)

| Tool | Purpose |
|---|---|
| `karma_reincarnation_overview` | scope, counts, confidence levels, how to use |
| `ask` | natural-language question → best entries with confidence labels, misconception hits, sources |
| `search_knowledge` | BM25 search; filters `kind`, `tradition`, `confidence`, `tag` |
| `get_entry` / `cite` | full entry with related entries and resolved sources / citation lines |
| `list_entries`, `list_traditions`, `get_tradition` | browse |
| `lookup_term` | any spelling (kamma, prarabdha, anatman, gilgul neshamot, tanasukh, sprul sku...) |
| `list_comparison_topics`, `compare_traditions` | side-by-side doctrine on 11 questions |
| `list_frameworks`, `get_framework`, `karma_types`, `get_realms` | twelve links, eight Jain karmas (148), 14 gunasthanas, 31 planes, bardos, etc. |
| `timeline`, `bibliography`, `study_path` | chronology, sources, reading paths |
| `verify_claim` | check popular claims ("karma is fate", "553 council", "science proved reincarnation") |
| `analyze_action` | apply Buddhist, Jain, Gita/Yoga and Sikh lenses to a described act (classifies; never predicts or judges) |
| `coverage_report`, `study_card` | self-audit; random entry |

Resources: `karma-reincarnation://entry/{id}`, `.../tradition/{id}`, `.../framework/{id}`. Prompts: `explain_karma`, `compare_views`, `study_plan`.

## How accuracy is handled

* Every entry has a **confidence** label: `textual`, `scholarly_consensus`, `tradition_internal`, `disputed`, `empirical_claim`, `empirical_critique`, `modern_interpretation`, `historical_fact`, `myth_busting`. "Textual" means *the tradition says so*, not that it is true.
* Every non-glossary entry cites sources from the bibliography (primary texts, scholarship, surveys); URLs are included only for pages actually opened during research (Pew 2021 and 2025, UVA, Britannica, SEP, Access to Insight, Dalai Lama statement, etc.).
* Contested areas (origins of the doctrine, children's past-life research, Pythagoras, Cathars, Sikh rebirth, tulku succession politics) present positions side by side and say so.
* The tests enforce integrity: unique ids, no dangling links, all sources resolve, numeric facts (5+9+2+28+4+93+2+5 = 148; 31 planes; 14 stages; 12 links), every tradition populated, search quality on 40+ queries.

## Layout

```
main.py               entry point (stdio / HTTP)
kr_server.py          MCP wrapper (tools, resources, prompts)
kr_api.py             all logic, pure Python, unit-tested
kr_taxonomy.py        curriculum checklist behind coverage_report + known gaps
kb_engine.py          Entry schema, validation, BM25 search, kind weights, ENRICH/ALIASES
data_*.py             the knowledge (sources, traditions, hindu, buddhist, jain_sikh, other_traditions, gaps_a/b,
                      cosmology, research, philosophy, practices, glossary, myths, frameworks, compare, timeline,
                      paths, thinkers, extra, enrich)
test/                 89 tests; try_client.py is a smoke client for a running server
```

## Extending

1. Add `E(id, kind, title, summary, body, traditions=, tags=, aliases=, related=, sources=, confidence=)` to a `data_*.py` list (new modules must be listed in `DATA_MODULES` in `kb_engine.py`).
2. Cite sources (add to a `SOURCES` dict; do not invent URLs).
3. Add the topic to `kr_taxonomy.TAXONOMY`, run `python -m pytest test -q`. Validation fails on dangling links or unknown sources.

## Siblings in `/mcp`

* `karma/` (port 8004): deep dive on the three kinds of karma (sanchita, prarabdha, kriyamana) in Hindu thought.
* `pastlife/`: past-life regression practice.

This server is the breadth layer: all traditions, rebirth, evidence and critique. It does not depend on them.

## Limits

Descriptions of doctrine, not endorsements; no medical, legal or end-of-life advice; early dates are approximate; popular numbers (e.g., Pew) are dated and should be re-checked; primary texts are cited and summarised, not reproduced.
