# Karma MCP server: Sañcita, Prārabdha and Kriyamāṇa/Āgāmi

A free, local, deterministic MCP server that covers **the three kinds of karma** end to end: definitions, scriptural roots (with Sanskrit/Pāli text and a
verification flag on every passage), how eleven traditions treat them, scholarly debates, analogies, stories, practices, situation lenses and Jyotiṣa
correlations. No web APIs at runtime, no randomness, no stored sessions.

```
python mcp/karma/main.py                 # stdio (for clients that launch the server)
python mcp/karma/main.py --http          # streamable-http on http://127.0.0.1:8060/mcp
python mcp/karma/main.py --http --port 9060 --host 127.0.0.1
```
Env: `KARMA_MCP_HOST`, `KARMA_MCP_PORT`. Run it as a script (not `python -m`): the folder name `mcp` would otherwise shadow the MCP SDK.
Interpreter used for development/tests: `/workspaces/AI/claude/.venv/bin/python` (has `mcp` and `pytest`).

A sibling server, `mcp/karma_reincarnation`, covers karma and rebirth across traditions more broadly; this one goes deep on the sañcita / prārabdha / kriyamāṇa triad.

## Stance (important)
* The server reports **what each tradition teaches** and flags where they disagree. It never asserts that karma or rebirth is true or false.
* It **never assigns a karmic cause to a particular person's suffering**. Situation lenses and FAQs say so explicitly.
* Jyotiṣa mappings are labelled `classical`, `interpretive` or `synthesis` and are not validated predictions.
* Not medical, legal, financial or psychological advice.

## What is inside
42 concepts | 79 scripture passages | 47 FAQs | 10 stories | 19 analogies | 11 schools + 7-question comparison matrix | 11 debates | 11 practices |
7 situation lenses | 13 Jyotiṣa mappings + 8-step chart-reading checklist | 88 glossary terms | 15 thinkers | 62 sources.

Verification of the 79 passages: **75 `verified_online`**, 1 `fragment_online`, 3 `recalled_standard` (check `verification_report`).
Gītā verses were machine-compared with an open Gītā dataset; Upaniṣad passages with an online edition; Brahma Sūtra, Yoga Sūtra, Tattvabodha, Manu,
Yoga Vāsiṣṭha, Mahābhārata and Buddhist passages against pages opened during the build. Translations are original paraphrases.

## Tools (26), 2 prompts, 2 resources
| purpose | tools |
|---|---|
| start | `karma_overview`, `list_topics`, `study_path(level)` |
| concepts | `list_concepts`, `get_concept(concept, depth=brief/standard/deep)`, `compare_karma_types`, `lookup_term` |
| ask / search | `answer_question`, `search_knowledge(query, kinds)` |
| texts and sources | `get_scripture`, `list_scriptures`, `get_sources`, `get_source`, `get_reading_list`, `get_thinkers`, `verification_report` |
| traditions | `list_schools`, `get_school_view`, `compare_schools`, `list_debates`, `get_debate` |
| illustration | `get_analogies`, `get_stories` |
| application | `get_practices`, `apply_framework(situation)`, `get_jyotisha_framework(aspect)` |

Prompts: `explain_triad`, `research_question`. Resources: `karma://overview`, `karma://concept/{id}`.
Concept lookup accepts ids, English names and spelling variants (prārabdha, prarabdh, praarabdha, प्रारब्ध, "fate", "stored karma").

## Layout
```
main.py            entry point (stdio / --http)
karma_server.py    FastMCP tools, prompts, resources
karma_engine.py    pure-Python knowledge base + BM25 search (no MCP dependency)
karma_util.py      Sanskrit/Devanagari normalisation, tokenizer, BM25
karma_concepts1/2.py, karma_extra2.py   concepts          karma_texts.py, karma_extra1.py   passages
karma_schools.py   schools, comparison matrix, debates     karma_faq.py, karma_extra3.py     FAQs
karma_analogies.py karma_stories.py karma_practices.py karma_jyotisha.py karma_compare.py karma_glossary.py karma_sources.py
test/              pytest suite (data integrity, engine behaviour, real MCP protocol over stdio and HTTP)
```

## Tests
```
/workspaces/AI/claude/.venv/bin/python -m pytest mcp/karma/test -q      # 237 passed
```
`test_data.py` checks every cross-reference, verification flag, and that the core triad passages are verified; `test_engine.py` checks spelling variants,
search ranking and each tool's logic; `test_mcp_protocol.py` starts the server as a subprocess and calls all 26 tools over stdio and over streamable HTTP.
