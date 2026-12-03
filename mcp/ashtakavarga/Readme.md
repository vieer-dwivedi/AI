# Ashtakavarga MCP server

A complete, tested MCP server for **Ashtakavarga** (the Parashari eight-fold bindu system): the tables, the reductions,
pindas, transits, kakshya, dasha overlay, muhurta, interpretation rules and a knowledge base of the whole subject.
44 tools. Built on the Swiss Ephemeris (`pyswisseph`); it does **not** need PyJHora.

## Run

```bash
python mcp/ashtakavarga/main.py --http                 # http://127.0.0.1:8005/mcp   (agents connect here)
python mcp/ashtakavarga/main.py --http --port 9005
python mcp/ashtakavarga/main.py                        # stdio, for clients that launch the server themselves
```
Env: `ASHTAKAVARGA_MCP_HOST`, `ASHTAKAVARGA_MCP_PORT`. Run it as a script (never `python -m`): the folder name `mcp` would shadow the SDK.
Dependencies: `mcp`, `pydantic`, `pyswisseph` (tests also need `pytest`).

Client config (stdio example):
```json
{"mcpServers": {"ashtakavarga": {"command": "/workspaces/AI/claude/.venv/bin/python", "args": ["/workspaces/AI/mcp/ashtakavarga/main.py"]}}}
```

## Describing a chart (`state`)
Every chart tool takes one `state`, in **one** of two modes:

* **Birth data** - `date_of_birth`, `time_of_birth`, `latitude`, `longitude`, and `timezone` (IANA, DST-aware) or `timezone_offset_hours`.
* **Typed-in signs** - `placements`: `{"Lagna":"Scorpio","Sun":"Capricorn","Moon":"Aries","Mars":..,"Mercury":..,"Jupiter":..,"Venus":..,"Saturn":..}`
  (+ optional `Rahu`,`Ketu`). Sign = name, abbreviation, Sanskrit name or 1-12. Works for any chart, including a divisional chart read from other software.
  (Dasha and divisional-chart selection need birth data, because they need degrees.)

`options`: `ayanamsa` (LAHIRI default), `divisional_chart_factor` (1, 2, 3, 4, 7, 9, 10, 12, 16, 20, 24, 27, 30, 40, 45, 60),
`tradition` (`standard` | `pvr`), and the individual switches `moon_table`, `rasimana`, `lagna_occupies`, `nodes_occupy`, `node_type`.
Times in tool arguments (`when`, `start`, `end`, `date`) are **local** to the chart's timezone: `YYYY-MM-DD` or `YYYY-MM-DDTHH:MM`.

## Tools (44)
| Group | Tools |
|---|---|
| knowledge (no chart) | `ashtakavarga_overview` `list_topics` `explain_topic` `get_glossary` `get_rules` `get_bav_contribution_rules` `get_reference_constants` `list_variants` `verify_tables` `get_worked_example` `interpret_bindus` `interpret_sav` `list_supported_vargas` `get_kakshya_table` |
| tables | `get_chart_positions` `get_bhinnashtakavarga` `get_prastarashtakavarga` `get_sarvashtakavarga` `render_ashtakavarga_chart` `get_lagna_ashtakavarga` |
| reductions & pindas | `get_trikona_shodhana` `get_ekadhipatya_shodhana` `get_shodhita_ashtakavarga` `get_sodhya_pinda` `get_pinda_nakshatra_rasi` |
| natal analysis | `get_special_points_sav` `get_sav_analysis` `get_planet_analysis` `get_bhava_report` `get_karaka_readings` `get_full_report` |
| transits & timing | `get_event_timing` `get_transit_ashtakavarga` `get_kakshya_for_position` `get_planet_transit_timeline` `get_strong_transit_windows` `get_slow_planet_outlook` `get_sade_sati_ashtakavarga` `get_dasha_ashtakavarga` |
| muhurta | `get_muhurta_support` `get_muhurta_windows` `get_sun_month_ratings` `get_moon_day_ratings` |
| validation | `compare_variants` `verify_tables` |

Start with `ashtakavarga_overview`; `explain_topic` covers: overview, history_sources, terminology, eight_contributors, bhinnashtakavarga,
prastara, sarvashtakavarga, trikona_shodhana, ekadhipatya_shodhana, shodhita_ashtakavarga, pinda, transit, kakshya, samudaya_rules,
karaka_effects, longevity, ashtakavarga_dasha_status, dasha_integration, gochara_connection, event_timing, special_points, compatibility, muhurta, varga_ashtakavarga, variants, limitations, workflow.

## Method and sources
* **Tables**: BPHS contribution tables. Self-checking: planet totals 48/49/39/54/56/52/39 and SAV 337 are verified on every computation.
* **Trikona Shodhana**: per trine, a zero present -> unchanged; all equal -> 0; else subtract the least.
* **Ekadhipatya Shodhana**: the occupied/empty rule was taken from the **Sanskrit** of the BPHS chapter (vv. 1-6): one occupied, the empty sign
  larger -> reduced to the occupied value, otherwise 0; both empty -> equal: 0, unequal: the smaller; both occupied or a zero present -> unchanged.
  Some English translations ("deduct the smaller from the bigger") read this differently; they were not followed.
* **Pinda**: Rasi Pinda + Graha Pinda = Sodhya Pinda, standard Rasimana/Grahamana multipliers.
* **Kakshya**: eight 3°45' parts per sign, lords Saturn, Jupiter, Mars, Sun, Venus, Mercury, Moon, Lagna.
* **SAV bands** (BPHS Samudaya chapter): >30 favourable, 25-30 medium, <25 adverse, >40 exceptional.
* **Event timing** (`get_event_timing`): transparent heuristic - Jupiter/Saturn over or aspecting the topic's natal significator signs with enough own bindus, plus Jupiter-Saturn double transit; every window lists its reasons. Health is deliberately not offered.
* **Special points** (`get_special_points_sav`): SAV of Arudha Lagna, A2/A7/A10/A11, Upapada and Karakamsa (a Jaimini+Ashtakavarga convention, labelled as such).
* **Classical gochara = Moon row of the tables**: the transit overview shows both views side by side (verified identity, see `gochara_connection`).
* **Ashtakavarga Dasa is deliberately not computed** (named in BPHS but no reliable rule survives in accessible translations; see `ashtakavarga_dasha_status`). **Compatibility scoring** is also left out (no classical method).
* **Longevity (Ayurdaya) is deliberately not computed**: the figures in the English BPHS are corrupted (units and values). The server explains the topic and exposes the ingredients.

### Documented variants (all selectable; `list_variants`, `compare_variants`)
| Variant | Default | Alternative | Affects |
|---|---|---|---|
| Moon table | standard (Raman/Santhanam: Moon from Mars 9, from Jupiter 12) | `pvr` (Moon from Moon 9, from Jupiter 2) | Moon BAV, SAV |
| Virgo Rasimana | 5 | 6 (`virgo6`) | pindas |
| lagna counts as occupant in Ekadhipatya | no (BPHS: planets) | yes | shodhita tables, pindas |
| Rahu/Ketu occupy | no | yes | shodhita tables, pindas |
`tradition="pvr"` = `moon_table=pvr` + `lagna_occupies=true` and reproduces the published PVR chart exactly.

## Verification (all re-runnable)
```bash
/workspaces/AI/claude/.venv/bin/python -m pytest mcp/ashtakavarga/test -q          # 65 unit tests, no PyJHora needed
python mcp/ashtakavarga/test/try_client.py                                         # every tool through a real MCP stdio client (100 calls, incl. error cases)
/workspaces/AI/.venv/bin/python mcp/ashtakavarga/test/crosscheck_pyjhora.py        # independent cross-check against PyJHora
```
* 600 random-chart comparisons with PyJHora (BAV, SAV, Trikona, Ekadhipatya, Sodhya Pinda): **0 mismatches**.
* PVR's published Chart 7 (SAV, Rasi/Graha/Sodhya pindas): **exact**.
* 960 position/divisional-chart comparisons (D1, D3-D60) with PyJHora: all match except 4 planets within 0.005° of a division boundary
  (sub-arcsecond time/ephemeris rounding). D2 uses the Parashari Sun/Moon hora (PyJHora's default D2 is another method).
* Ingress searches checked against astronomy in the unit tests (Sun into sidereal Aries on 13/14 April; Saturn into Aries in June 2027; retrograde re-entries detected).
* Vimshottari uses a fixed year (default 365.25 days, configurable `year_days`). PyJHora's default follows true solar returns, so its dates differ by about two days
  on the sample; the Moon longitudes agree to under one arcsecond.

## Known limits
* Rahu and Ketu have no ashtakavarga (traditional); they appear in transits with SAV only.
* Transits are always read on the Rasi zodiac, whatever divisional chart the tables were built on.
* The `get_bhava_report` support indicator and the severity hint in `get_sade_sati_ashtakavarga` are transparent heuristics, labelled as such, not classical verdicts.
* Rules carry a `confidence` tag (`classical`, `commentary`, `modern`, `thumb-rule`, ...); use `get_rules`.
* Output is a computational aid for study and consultation, not medical, legal or financial advice.
