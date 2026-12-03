# DBA MCP server (Dasha - Bhukti - Antara)

Local server for period-based timing in Jyotish. It states facts and the rule applied. Design, research notes and the
session log are in `progress.md`; how to run the tests is in `test/README.md`.

> **Status (2026-12-02):** all 19 test files pass with real Swiss Ephemeris. PyJHora comparisons pass for Vimshottari,
> the seven native nakshatra dashas (`diff_systems.py`, fixed and Sun-arc years) and the structural yogas
> (`diff_yogas.py`). Agreement with PyJHora shows two implementations read a rule the same way, not that the rule is
> right. **Still unverified:** the lord dossier against a trusted chart; its dignity and friendship tables are now checked against BPHS ch.3 (`test_tables_bphs.py`) but its combustion orbs, aspect counts and compound-relation table are not;
> rectification on real charts, and the accuracy of any rule. (HTTP check 2026-12-02: a real MCP client listed 29 tools and called `dba_yoga_activation`, `dba_sade_sati_overlay` and `dba_double_transit`.) Transit windows were checked against published Saturn ingress dates, not against a source for the rules.

**Install note:** use `mcp<2` (2.x removed `FastMCP`). For the PyJHora comparisons use `PyJHora==5.0.0` with
`--no-deps`; 5.0.6 needs an `h3` build that failed on Python 3.14. 5.0.0 also needs `timezonefinder`, `numpy`,
`python-dateutil`, `pytz`, `geopy`, `geocoder`, `requests`, `certifi`.

## What this does NOT claim
- It does not predict events and gives no good / bad verdicts, remedies or compatibility scores.
- A **window is not a forecast**. It is the time in which a stated rule is true. Always read `coverage` (share of the
  range marked) and, for event rules, the `chance` block.
- **No rule here has established accuracy.** No controlled evidence for dasha timing was found (progress.md R12).
- The **event rules** come from secondary websites (read as search excerpts), not from classical texts.
- **Agreement between dasha systems is not independent confirmation**: they start from the same birth Moon.
- **Rectification is a ranking, not a proof.** Its scores are not probabilities and its blind test has not been run on
  real charts.
- **Passing a conditional-dasha rule is necessary, not sufficient.**
- There is no longevity module and no date or age of death.

## Run
From the project root, with the requirements installed (`pyswisseph`, `mcp`):

    python mcp/DBA/main.py --http                # http://127.0.0.1:8003/mcp  (env DBA_MCP_HOST / DBA_MCP_PORT)
    python mcp/DBA/main.py                       # stdio

Restart a running server after code changes. The server has no authentication: keep it on `127.0.0.1`.

## Birth input
`birth` is local time `YYYY-MM-DDTHH:MM[:SS]`, with `timezone` (IANA name) or `longitude` (local mean time; used only
when `timezone` is absent). Chart tools also need `latitude` and `geo_longitude` (east positive).
Old time-zone records (pre-1906 India, war time) should be checked against a source.

## Tools (29)
| Group | Tools |
|---|---|
| Reference (no birth data) | `dba_year_convention_table`, `dba_list_systems`, `dba_list_event_rules`, `dba_explain_rule` |
| Vimshottari periods | `dba_get_ladder`, `dba_get_boundaries`, `dba_find_periods`, `dba_intersect_windows`, `dba_window_bands` |
| Uncertainty and input checks | `dba_resolution_report`, `dba_stability_report`, `dba_ayanamsa_shift_table`, `dba_rahu_ketu` |
| Chart context | `dba_lord_dossier`, `dba_sandhi_windows`, `dba_node_agents`, `dba_yoga_activation` |
| Transit | `dba_sade_sati_overlay` (Saturn from the natal Moon, optional dasha overlay), `dba_double_transit` (Jupiter and Saturn on a house, from Moon / lagna, optional lord and dasha overlay) |
| Other systems | `dba_nakshatra_dasha`, `dba_applicability_audit`, `dba_multi_system_matrix` |
| Event windows and rectification | `dba_find_event_windows`, `dba_rectify_dasha`, `dba_blind_recovery_test` |
| Measurement | `dba_chance_baseline`, `dba_validation_register`, `dba_backtest`, `dba_stack_report` |

**Limitation:** `dba_backtest` accepts only rules with the same lord sets for every chart. The event rules pick lords
per chart, so they cannot be backtested yet.

## Option glossary
Defaults come first. Not every tool takes every option.

| Option | Values | Meaning |
|---|---|---|
| `year_days` | `julian` (365.25), `savana` (360), `gregorian`, `tropical`, `sidereal`, `fixed:<n>`, `true_solar_arc`, `true_solar_arc_sidereal` | Length of a dasha year. The biggest silent source of date differences. |
| `ayanamsa` | `LAHIRI`, `KP_NEW`, `KP_OLD`, `RAMAN`, `FAGAN_BRADLEY`, `TRUE_CITRA` | Sidereal zero point; moves dasha dates through the Moon. |
| `node` | `mean`, `true` | Rahu / Ketu position. |
| `ambiguous` | `earlier`, `later`, `reject` | A local time that occurs twice. |
| `nonexistent` | `shift_forward`, `reject` | A local time skipped by a clock change. |
| `compound_relations` | `true`, `false` | Dignity uses five-fold or natural friendship. |
| `node_aspects` | `none`, `jupiter_like` | Whether Rahu / Ketu cast aspects. |
| `sub_start` | `own`, `next` | Non-Vimshottari systems: which lord opens the sub-periods. PyJHora uses `own` for all seven native systems (150-chart differential); not checked against a text. |
| `gajakesari` | `bphs`, `position`, `moon_kendra` | Gaja Kesari reading: the full verse BPHS 36.3 (default), Jupiter in a kendra from lagna or Moon only, or the popular Moon-only short form. |
| `mode` | `all`, `any`; also `last` for event windows | How lord conditions combine across levels. |
| `combine` | `intersect`, `union` | How several rules' windows combine. |
| `links` | `occupies`, `owns`, `aspects`, `with_house_lord`, `karaka` | How a lord connects to a house. Event windows default to occupies, owns, karaka; the matrix uses all. Rectification and the blind test use the event default. |
| `include_supporting`, `extra_karakas` | off; none | Widen an event rule (it then marks more time). |
| `strength` | `2.0` | Rectification scoring ratio. Assumed, not fitted. |
| `node_lordship` | `none` (default), `aquarius_scorpio`, `virgo_pisces` | Signs a node is said to rule, for `dba_node_agents` only. Both named options are conventions written from memory and **not checked against a classical text**; the plain dossier never gives a node any sign. The tool lists dispositor, star lord, conjunct and aspecting planets as candidates and does not rank them. |
| `rule` (sandhi) | `fixed_months` (default, `value` 6), `pct` (`value` 10), `table` | Size of the changeover zone around a period boundary. `table` needs `pair_months` such as `{"Sun>Moon": 9}` (months each side); no table is bundled because no verified figures exist. A convention: no source gives evidence of an effect. Vimshottari only, Maha or Antar level. |

Not options yet (not built): Chara school, sign-based drishti, Ashtakavarga and transit thresholds.

## Where schools or sources differ
| Topic | Difference | What the server does |
|---|---|---|
| Year length | 365.25, 360, Sun-return arc (PyJHora's default) and others | `year_days` option, default 365.25 |
| Ashtottari eligibility | Verse 17 kendra / trikona rule; verse 23 adds day / night with paksha | Reports both separately; no timeline |
| Panchottari eligibility | Cancer dwadashamsa only, or Cancer lagna too; verse text is defective | Reports both readings |
| Dwisaptati-sama | Translations differ on the condition; lord order unconfirmed | Condition follows the verse; order is flagged unverified |
| Shodashottari | A day / night with paksha reading is also recorded | Only the hora reading is coded |
| Dwadashottari | Some translations add a vargottama variant | Not coded |
| Ashtottari, Shashtihayani | Abhijit handling and birth balance | No native timeline |
| Rasi dashas (Chara and others) | Several schools | Not built; default school undecided (D3) |
| Marriage rule | Jupiter, Rahu, lagna lord, navamsa lords | Jupiter via `extra_karakas`; the rest not coded |
| Childbirth rule | 2nd / 11th lords, Putrakaraka, D7, 5th from Moon | Not coded |
| Career rule | Three karakas make it broad | Check the `chance` block |
| Foreign settlement rule | 3rd, 4th, 7th, 8th houses; Saturn | Not coded |
| Property rule | Saturn, Jupiter; 9th house | Saturn / Jupiter via `extra_karakas`; 9th not coded |

## Reading a result: `provenance`
Every result carries: `tool`, `rule_id`, `school`, `source`, `options_used`, `engine_version`, `inputs_hash`,
`uncertainty`, `truncated`.
- `uncertainty.computed_in_this_result` is `true` only for `dba_resolution_report`, `dba_window_bands` and
  `dba_stability_report`. Elsewhere dates assume the inputs are exact.
- `inputs_hash` fingerprints the arguments and the cases file, for comparing results. It is **not anonymisation**.
- `truncated: true` means some list in the result was cut.

## Limits
`maha_count` 1-108; `max_results` 1-5000; `max_windows` 1-2000; `max_groups` 1-200. At most 10 rules, 50 events,
6 ayanamsas, 6 year modes, 12 divisions, 5000 cases. Levels: event windows up to 4, rectification and blind test up to
3. Blind test: cases x candidate times up to 20,000. `n_perm` / `n_boot` up to 100,000. Period searches that would walk
more than 600,000 periods are refused (`dba_find_periods`, `dba_intersect_windows`, `dba_window_bands`,
`dba_chance_baseline`). These are guards on size, not a promise about run time.

## Not built
Transits of the running lords and nodes, Ashtakavarga; most other yogas (Dhana of BPHS 41.2-15 is built), Shadbala, Ashtakavarga and avasthas; Kalachakra,
rasi and annual dashas; Ashtottari and Shashtihayani timelines; dasha pairing; longevity module; more event rules;
orchestrator agent plugin.
