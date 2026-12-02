# BNN MCP: Bhrigu Nandi Nadi

An MCP server that gives an agent the **facts and stated rules** of Bhrigu Nandi Nadi (BNN), computed on a chart, with the source and evidence tier of every rule. It does not predict, score probabilities, or reason about longevity. A later agent is meant to sit on top of it; **no agent exists yet** (by request).

39 tools, 281 automated checks, stdio and streamable-HTTP transports.

## Run

```bash
pip install -r mcp/bnn/requirements.txt        # mcp, pyswisseph, pydantic (already in this repo's venv)
python mcp/bnn/main.py --http                   # http://127.0.0.1:8004/mcp   (port 8004; env BNN_MCP_PORT)
python mcp/bnn/main.py                          # stdio
python mcp/bnn/test/run_all.py                  # every test suite (30-90 s; run suites one by one if your shell has a short timeout)
```

Run it as a script, not `python -m`: the folder is called `mcp` and would shadow the SDK. The server has no authentication; keep it on 127.0.0.1.

## What BNN is, as modelled here

BNN reads **planet to planet**, not house to house. Lagna is not primary. Jupiter (male) or Venus (female) stands for the native, Saturn is the karma karaka, and every matter has a karaka planet. For a karaka the reader looks at its sign, the sign lord, the planets in the same sign, the planets in the 7th and the 12th (and 2nd) **counted from that planet**, any exchange of signs, and Jupiter's transit. Timing is by transit of Jupiter, Saturn, Rahu, Ketu (Mars to some extent) over the natal planets. There is no Vimshottari dasha.

Relations between two planets by position (B counted from A, same sign = 1): 1-5-9 act together, 7 and 3-11 are attachments in the opposite direction, 2 and 12 are front and rear, 4-6-8-10 are no relation. Friend/enemy decides whether the planets in the 2nd and 12th support or damage (kartari), and an enemy in the 7th is the maximum-damage position.

## Input: one `chart` object for every chart tool

Birth data **or** manual sign positions (exactly one):

```json
{"birth": "1990-05-15T10:30", "timezone": "Asia/Kolkata", "gender": "male"}
{"gender": "male", "positions": {"Jupiter": "Capricorn", "Moon": {"sign": 9, "degree": 4.5}, "Rahu": "Gemini"}}
```

* Birth data: Swiss Ephemeris, sidereal. Ayanamsa `LAHIRI` (default), `RAMAN`, `KP_NEW`, `KP_OLD`, `FAGAN_BRADLEY`, `TRUE_CITRA`; node `mean` (default) or `true`. Needs `timezone` (IANA) or `utc_offset_hours`. Ambiguous and nonexistent local times are handled by explicit rules and reported as warnings. `latitude` and `longitude` only add a reference Lagna.
* Manual positions: signs by name or 1-12, optional `degree`, `longitude`, `retro`. Works for every reading tool and for `bnn_progression`; real transit dates need birth data. Rao's worked charts are given as signs only, which is why this path exists. If one node is given the other is placed opposite.
* `gender` is needed for the Jeeva karaka and for marriage.

Options on most tools: `weights` (`rao_percent` | `check_order` | `equal`), `friendship` (`nadi_saptarishis` | `parashari_natural`), `node_dignity`, `use_parivartana` (read exchanged planets as in their own signs).

## Tools

| Group | Tools |
|---|---|
| Reference | `bnn_overview` `bnn_reading_method` `bnn_list_rules` `bnn_explain_rule` `bnn_karakatwas` `bnn_relationship_hierarchy` `bnn_friendship_table` `bnn_sign_reference` `bnn_glossary` `bnn_school_differences` `bnn_list_events` |
| Chart | `bnn_build_chart` `bnn_planet_relations` `bnn_read_planet` `bnn_read_relation` `bnn_sequence` `bnn_rahu_ketu_axis` `bnn_parivartana` `bnn_movement` `bnn_conjunction_themes` `bnn_sign_sensitivity` `bnn_bhrigu_bindu` |
| Events | `bnn_marriage` `bnn_children` `bnn_career` `bnn_education` `bnn_siblings` `bnn_parents` `bnn_pilgrimage` `bnn_wealth_property` `bnn_body_signatures` `bnn_full_report` |
| Timing | `bnn_transit_snapshot` `bnn_transit_contacts` `bnn_slow_rounds` `bnn_double_transit` `bnn_bandhana` `bnn_event_windows` `bnn_progression` |

Start with `bnn_overview`, then `bnn_reading_method`. Suggested agent flow: `bnn_build_chart` (+ `bnn_sign_sensitivity`) → `bnn_read_relation` / `bnn_read_planet` → the event module → `bnn_event_windows`.

Every result carries `provenance` (tool, engine version, disclaimer). Every finding carries `rule_ids` that resolve in `bnn_explain_rule`, plus `source` and `tier`.

### Evidence tiers

| Tier | Meaning |
|---|---|
| A | R.G. Rao, *Jyotish Bhrigu Nandi Nadi* (full text read) |
| B | Saptarishis / Subramanya lineage notes |
| C | Commercial or practitioner pages, not checked against a text |
| D | General Jyotisha filler, always labelled |

Where sources disagree (strength order of relations, friend/enemy table, marriage karaka, landed-property karaka, Bhrigu Bindu formula, ...), the server exposes the choice as an option or returns all readings side by side. See `bnn_school_differences`.

## What it deliberately does not do

* No dasha (use the `dasha` / `DBA` servers if wanted).
* No longevity, no date of death. Rao's charts give ages of death; this server does not reproduce that. A test asserts no tool output claims a lifespan.
* No verdicts, no probabilities, no remedies. `bnn_event_windows` orders windows by how many stated links overlap; the score is explained in the output and is not a probability.
* Not modelled: the other Nadi systems (Saptarishi, Chandra Kala, Deva Keralam, leaf libraries) and Bhrigu Samhita.

## Accuracy notes

* Transit ingress dates are checked against known sidereal ingresses (Jupiter into Gemini 14 May 2025, Cancer 18 Oct 2025, Leo 31 Oct 2026; Saturn into Pisces 29 Mar 2025; mean Rahu into Aquarius 18 May 2025 and Capricorn 5 Dec 2026), within 2-3 days. Sign boundaries are refined by bisection to about 20 minutes; scan steps are 2 days (Jupiter), 3 (Saturn), 5 (Nodes), 1 (Mars), so a sign excursion shorter than a step would be missed.
* The container has no Swiss Ephemeris data files, so the built-in Moshier ephemeris is used (reported as `meta.ephemeris`); accuracy is far finer than BNN needs, but a planet within a few arc-minutes of a sign edge still deserves a `bnn_sign_sensitivity` check.
* `bnn_progression` and the Nadi age estimates are mean-motion approximations from the natal sign; they can differ from real ingress dates by a year or more.
* Rules marked tier C were not checked against Rao; some of Rao's own worked charts disagree with each other (for example the sibling counts in his charts 1 and 8). Those cases are labelled heuristic in the output.

## Layout

```
bnn/
  main.py            entry point (stdio / --http)
  bnn_server.py      FastMCP tools (39)
  bnn_data.py        knowledge base: signs, karakatwas, hierarchy, friendships, sources, rule register, school differences
  bnn_astro.py       time conversion, Swiss Ephemeris positions, nakshatra
  bnn_chart.py       ChartInput model, Chart object, birth and manual builders
  bnn_rules.py       relational engine: relations, kartari, five-factor reading, parivartana, node axis, movement, sequences
  bnn_events.py      event modules and transit signatures
  bnn_transit.py     sign segments, windows, exact crossings, interval algebra, Nadi age estimate, Bhrigu Bindu
  bnn_timing.py      snapshot, contacts, rounds, double transit, bandhana, event windows, progression, sign sensitivity
  progress.md        research log, decisions, open items
  test/              test_data_rules, test_transit, test_server, try_client, test_robustness, run_all
```
