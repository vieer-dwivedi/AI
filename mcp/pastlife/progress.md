# Past-Life Regression (PLR) MCP: progress

Local, deterministic MCP server (FastMCP, stdio and `--http` on port 8023). Built 2026-12-02 in one session; no web APIs at runtime.

## Status: complete and tested
* 466 knowledge entries, 36 read-only tools, 3 prompts, 3 resources (second pass added 53 entries, 7 eras, 30 anachronism rules and `review_transcript`). See `README.md` for the tool table.
* `python -m pytest mcp/pastlife/test -q` -> 100 passed; `test/try_client.py` -> all 36 tools called through a real stdio MCP client, 0 failures; `test/try_http.py` -> passes over streamable HTTP.
* Interpreter used for tests: `/workspaces/AI/claude/.venv/bin/python` (has `mcp` and `pytest`).

## Research log (what was checked against sources)
* Tucker 2008 (UVA REI37) re-read in full: every number quoted for the child-case data and the American cases matches it.
* Pew belief figures replaced with verified values (24% 2009; 33% 2018 and 2021; 35-country median 33% and India/Nigeria/Thailand 48% in 2025).
* Hypnosis adverse events (Bollinger 2018: 0% serious, 0.47% other) verified.
* India helplines verified (Tele-MANAS 14416 / 1800-891-4416; KIRAN 1800-599-0019; 112).
* Wambach statistics: sources disagree on decimals; entry says "about even" and lists both.
* Bridey Murphy: biographical details differ across sources; entry keeps only the points that agree.

## Corrections made during testing
* Search ranking: person/case boost, reference categories (glossary, books, orgs) down-weighted, title-match weighting, minimum coverage for fuzzy `find`.
* Anachronism checker: word-boundary matching, case-sensitive AD/BC rule, duplicate AD/BC findings merged, train/railway phrasing.
* Screening safety: empty or unrecognised answers can no longer return "green" (`not_screened` / `incomplete`); the planner defaults to `unscreened` and opens with a warning.
* Removed claims that could not be verified (a Nigeria age-gap statistic, a study-by-study breakdown of Spanos 1991, Clancy et al. attribution wording).

## Ideas for later
* More eras (Aboriginal Australia, Polynesia, Ottoman, Joseon Korea) and more anachronism rules.
* Per-region cause-of-death and name-pattern data for the plausibility checker.
* Optional hook to the Jyotish MCP servers (compute Ketu/Rahu house, then call `astro_past_life_indicators`).
* Register the server in the root Readme command table (left untouched here because Readme.md has uncommitted edits).

## Second pass (more research and missing topics)
Researched and added: hypnosis theories and scales; Stanford fMRI findings (Hoeft 2012, Jiang 2017); cryptomnesia lab experiments (Brown & Murphy 1989, Marsh & Bower 1993);
reconstructive-memory basics; proposed (speculative) rebirth mechanisms; xenoglossy cases (Jensen, Gretchen) with Thomason/Samarin critique; Ayurvedic karma-disease note;
Theravada recollection method (Visuddhimagga XIII); tulku recognition and the 2 July 2025 Dalai Lama statement; 13 people; 8 cases (Imad Elawar, Swarnlata Mishra, Ravi Shankar,
Jasbir Lal Jat, Ryan Hammons, Cameron Macaulay, Gretchen, Jensen via xenoglossy entry); techniques (SUDS monitoring, ideomotor, ego-state, safe place, regression to cause);
a regression taxonomy; AI/apps safety; trauma-flashback theme; 8 FAQs; 7 new eras (Byzantine, Ottoman, Joseon Korea, Khmer, Polynesia, Aboriginal Australia, Native North America).
New tool: `review_transcript`.

Environment note: the file tool's root is `/workspaces/AI` (not `/workspaces/AI/mcp`) in this session; always use `mcp/pastlife/...` paths.

## Third pass (final)
* Shanti Devi entry rewritten from the Psi Encyclopedia and the 1936 reports (verified dates, the 15-member committee, the Nahata dissent, weaknesses).
* New tool `build_verification_plan`; MCP prompts and resources added; `test/try_prompts.py` added.
* Katsugoro (Japan) and Victor Vincent (Tlingit) cases were not added because they could not be verified in this session.

## Status: COMPLETE. Nothing pending.
