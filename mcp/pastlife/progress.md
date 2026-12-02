# Past-Life Regression (PLR) MCP: progress

Local, deterministic MCP server (FastMCP, stdio and `--http` on port 8023). Built 2026-12-02 in one session; no web APIs at runtime.

## Status: complete and tested
* 413 knowledge entries (about 147k characters), 34 read-only tools. See `README.md` for the tool table.
* `python -m pytest mcp/pastlife/test -q` -> 78 passed; `test/try_client.py` -> all 34 tools called through a real stdio MCP client, 0 failures; `test/try_http.py` -> passes over streamable HTTP.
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
