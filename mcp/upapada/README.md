# Upapada Lagna MCP

A Model Context Protocol server for everything about the **Upapada Lagna (UL, A12)** in Jaimini/Parasari Jyotisha: exact calculation, chart analysis against the classical rules, marriage-timing helpers, and a tier-labelled knowledge base.

## Run

```bash
# from /workspaces/AI
.venv/bin/python mcp/upapada/main.py --http            # http://127.0.0.1:8001/mcp
.venv/bin/python mcp/upapada/main.py --http --port 9000
.venv/bin/python mcp/upapada/main.py                   # stdio
```
Run it as a **script**, not `python -m` (the folder name `mcp` would shadow the MCP SDK). Env: `UPAPADA_MCP_HOST`, `UPAPADA_MCP_PORT`. Default port 8001 so it can sit beside the Dasha MCP (8000). No authentication: keep it on localhost/trusted networks.

Dependencies (already in the project venv): `mcp`, `pydantic`, `pyswisseph`. PyJHora is **not** required at runtime (only the optional differential test uses it). Without Swiss Ephemeris data files it falls back to the built-in Moshier ephemeris (arc-second accuracy, ample for sign-level work).

## The `state` argument
The server is stateless: chart tools take `state` every call, either birth data

```json
{"date_of_birth":"1990-05-15","time_of_birth":"10:30","latitude":19.076,"longitude":72.8777,"timezone":"Asia/Kolkata"}
```
or a manual chart `{"manual_lagna":"Leo","manual_planets":{"Sun":"Aries",...,"Rahu":"Gemini"}}` (Ketu derived; degrees optional, needed only for karakas/D9).
Options: `ayanamsa` (LAHIRI default, RAMAN, KP, ...), `node` (mean|true), `lordship` (`stronger_colord` | `classical`), `exceptions` (`classical` | `none`), `karaka_scheme` (7|8), `colord_override` (`{"Scorpio":"Ketu"}`).

## Tools (29)
| Group | Tools |
|---|---|
| Chart | `get_chart`, `calculate_upapada` (step trace), `all_arudha_padas` (A1-A12), `analyze_upapada` (rule engine), `upapada_house_map`, `argala_on_upapada`, `navamsa_upapada`, `alternate_upapadas` (UL from lagna/Moon/Sun), `compare_upapadas` |
| Timing | `marriage_activation_signs`, `upapada_timing` (Jupiter/Saturn timeline + double-transit windows, K.N. Rao DK rule), `chara_dasha` (K.N. Rao convention, with antardashas), `chara_marriage_windows`, `birth_time_sensitivity` |
| Chart-free | `upapada_from_signs`, `ul_in_house_from_lagna`, `explain_ul_sign`, `explain_planet_in_ul`, `explain_planet_in_ul2`, `explain_ul_lord_placement`, `explain_ul_al_relation` |
| Knowledge | `list_topics`, `get_topic`, `search_knowledge`, `sutra_catalogue`, `bphs_chapter30`, `glossary`, `list_sources`, `list_conventions` |

39 knowledge topics: definition, history, UL vs 7th/A7/D9, calculation, arudha exceptions, Scorpio/Aquarius co-lords, school differences, where UL can fall, sign/planet/house readings, 2nd from UL, UL lord, UL-AL and A7 relations, argala, Darakaraka/Navamsa, second marriage (UL2), divorce, delay/denial, in-laws, timing (Chara/Narayana, transits), women's charts, other bases, birth-time sensitivity, reading workflow, limitations, BPHS ch.30, Jaimini 1.4 catalogue, FAQ.

## Evidence tiers (every finding and table entry carries one)
`classical` (BPHS / Jaimini text) > `tradition` (PVR, Rath, K.N. Rao) > `derived` (follows from bhava/sign logic) > `popular` (contemporary heuristic, low confidence); `computational` = established by the engine's arithmetic. Contested readings are flagged `contested`; translation conflicts (Rath vs Rao vs Sastri) are listed in `sutra_catalogue`. Jaimini 1.4.x numbering is marked "confirmed" or "approximate" per sutra.

## Method notes
* **Pada rule**: count house -> lord (inclusive), repeat from lord; if raw pada is the house itself or its 7th, take the 10th from it (BPHS 29, Jaimini 1.1.29-31, PVR, Rath). Result: UL can only fall in houses 2, 3, 4, 8, 9, 10 from lagna.
* **Co-lords (Sagittarius/Pisces lagna)**: stronger of Mars/Ketu or Saturn/Rahu using the cascade documented in topic `dual_lordship`; the exact ordering of the lower-priority tests is the least settled part of the literature, so each result carries an audit trace and can be overridden.
* **Transit/timing output is heuristic**: candidate windows, not dates. Pair it with Chara/Narayana dasa from the Dasha MCP.
* Findings state which textual conditions hold in a chart; they are not predictions (see topic `limitations`).

## Tests
```bash
.venv/bin/python mcp/upapada/test/run_all.py
```
* `test_core.py` - pure logic, exhaustive 144-case check, Ketu-argala reversal, and differential tests vs PyJHora: 3,000+ pada computations, 4,000+ Scorpio/Aquarius co-lord decisions, Chara dasa sequence/sub-period order/years, Chandra/Surya arudhas.
* `test_book_chart.py` - reproduces all twelve padas of PVR's textbook Chart 1, from both manual signs and swisseph positions.
* `test_engine.py` - every tool function, validation errors, constructed charts for each classical rule, knowledge-base integrity and search relevance.
* `test_mcp_e2e.py` - launches the server and calls all 29 tools over the real MCP protocol, plus error paths.

## Known limits
Narayana dasa is not computed (use the Dasha MCP). Chara dasa follows the K.N. Rao convention with documented options; the marriage-window scorer is an over-generating checklist, not a prediction. Per-planet/sign spouse "texture" is largely interpretive; classical statements concern malefic/benefic influence, the 2nd from UL, and the lord. Birth-time errors can change the UL: use `birth_time_sensitivity`.
