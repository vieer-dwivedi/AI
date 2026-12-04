# Shodasha Varga MCP (sixteen divisional charts)

A local [Model Context Protocol](https://modelcontextprotocol.io) server for **Shodasha Varga**, the sixteen divisional charts of
*Brihat Parashara Hora Shastra* (BPHS, chapters 6-7): how each division is computed, what it signifies, how its presiding deities and names work, and
the strength systems built on top of it (Vimshopaka Bala, Saptavargaja Bala, Vargottama, named good-varga states, Shashtiamsa analysis).

Free and offline: Swiss Ephemeris (`pyswisseph`) for planetary positions + BPHS rule tables. No web APIs, no keys.

| Varga | Name | | Varga | Name |
|---|---|---|---|---|
| D1 | Rasi | | D20 | Vimsamsa |
| D2 | Hora | | D24 | Chaturvimsamsa (Siddhamsa) |
| D3 | Drekkana | | D27 | Saptavimsamsa (Bhamsa) |
| D4 | Chaturthamsa | | D30 | Trimsamsa |
| D7 | Saptamsa | | D40 | Khavedamsa |
| D9 | Navamsa | | D45 | Akshavedamsa |
| D10 | Dasamsa | | D60 | Shashtiamsa |
| D12 | Dwadasamsa | | D16 | Shodasamsa |

Also included: **D5 Panchamsa, D6 Shashthamsa, D8 Ashtamsa, D11 Rudramsa/Ekadasamsa** (not in Parashara's sixteen, widely used) and the extended research charts **D81 Nava-Navamsa, D108 Ashtottaramsa, D144 Dwadas-Dwadasamsa, D150 Nadiamsa** (Jagannatha Hora's set of 23 vargas plus D150), and related topics: **Pushkara Navamsa/Bhaga, Jaimini Chara Karakas with Karakamsa/Swamsa, and Gulika/Mandi + the solar upagrahas placed in the vargas**.

## Run

```bash
pip install -r requirements.txt
python main.py                    # stdio, for MCP clients that launch the server (Claude Desktop, Claude Code, Cursor ...)
python main.py --http             # standalone: http://127.0.0.1:8010/mcp  (--host / --port, or SHODASHA_MCP_HOST / SHODASHA_MCP_PORT)
```

Run it as a script (`python main.py` or `python mcp/shodasha/main.py`), not `python -m`, so the parent folder name `mcp` cannot shadow the MCP SDK.

Client config (stdio), e.g. `claude_desktop_config.json` / `.mcp.json`:

```json
{ "mcpServers": { "shodasha-varga": { "command": "python", "args": ["/workspaces/AI/mcp/shodasha/main.py"] } } }
```

Claude Code: `claude mcp add shodasha-varga -- python /workspaces/AI/mcp/shodasha/main.py`
(`python` must be an interpreter that has the requirements installed; use the venv's full path if needed.)

## Input: the birth `state`

Every chart tool takes the same `state`:

```json
{ "date": "1990-05-15", "time": "10:30", "latitude": 19.076, "longitude": 72.8777, "timezone": "Asia/Kolkata",
  "ayanamsa": "LAHIRI", "node_type": "mean", "true_positions": false }
```

* `timezone` is an IANA name (handles historical offsets) or give `utc_offset` in hours east.
* `ayanamsa`: LAHIRI (default), RAMAN, KP, KP_OLD, TRUE_CITRA, TRUE_PUSHYA, TRUE_REVATI, FAGAN_BRADLEY, YUKTESHWAR, JN_BHASIN, SURYASIDDHANTA, ARYABHATA, LAHIRI_ICRC.
* `node_type`: `mean` (default) or `true` Rahu/Ketu.
* `true_positions`: `false` = Swiss Ephemeris apparent positions (default); `true` = geometric positions without aberration/light-time (~20" different; the Jagannatha Hora / PyJHora convention).
* Or skip birth data and give **`manual_longitudes`**: sidereal degrees for `Lagna` (optional), Sun, Moon, Mars, Mercury, Jupiter, Venus, Saturn, Rahu (Ketu derived); optional `retrograde: [...]`.

`varga` arguments accept `9`, `"D9"` or a name such as `"navamsa"`, `"shashtiamsa"`, `"bhamsa"`.

## Tools (27)

**Knowledge (no birth data)**

| Tool | What it gives |
|---|---|
| `list_vargas` | The 16 (+4 extra) vargas: arc, BPHS signification, themes, Vimshopaka schemes |
| `explain_varga` | Calculation rule, signification, how to read it, deities/names, Vimshopaka weights, available alternate methods |
| `varga_deity_table` | Presiding deities / all 60 Shashtiamsa names with nature, odd vs even sign ordering |
| `shodasha_principles` | Reading principles, Vimshopaka schemes and thresholds, named states (Kimshuka ... Sri Vallabha), glossary, sources, known limits |
| `topic_to_vargas` | Which vargas to consult for marriage, career, children, education, karma, ... |
| `varga_for_longitude` | All divisional signs for one sidereal longitude (or sign + degree) |
| `explain_varga_calculation` | Step-by-step working of one placement |
| `pushkara_reference` | The 24 Pushkara Navamsa arcs and both Bhaga degree tables |

**Chart tools (take `state`)**

| Tool | What it gives |
|---|---|
| `calculate_chart` | Sidereal positions, retrogression, dignity, combustion |
| `get_varga_chart` | One divisional chart with part, phase (beginning/middle/end), deity, D60 name & nature |
| `get_varga_houses` | A varga read as its own chart: varga lagna, 12 houses, lords, occupants |
| `get_shodashavarga_table` | Lagna + grahas in all 16 vargas (or any list) |
| `get_vargottama` | Vargottama bodies and every varga repeating the D1 sign |
| `get_varga_dignities` | Dignity and compound relation of each graha in each varga |
| `get_vimshopaka_bala` | Score /20 for shadvarga, saptavarga, dashavarga or shodashavarga with per-varga breakdown, good-varga count and BPHS named state |
| `get_vimshopaka_all_schemes` | All four schemes side by side |
| `get_saptavargaja_bala` | Shadbala component in virupas |
| `get_shashtiamsa_analysis` | D60 number, name, nature, distance to the next boundary |
| `get_trimsamsa_analysis` | D30 lord, deity, segment |
| `get_hora_analysis` | D2 hora lord and BPHS 7.13-16 favourability |
| `get_planet_varga_report` | One graha across all 16 vargas + its scores |
| `get_bhava_lord_varga_check` | BPHS 7.7-8: house lords in malefic Shashtiamsa / good Shodashamsa |
| `compare_varga_methods` | The same varga under Parashara and the Parivritti schemes |
| `get_full_varga_report` | Compact all-in-one summary |
| `get_pushkara_analysis` | Lagna/grahas in Pushkara Navamsa and Pushkara Bhaga (two Bhaga tables), pushkara-and-vargottama flag |
| `get_chara_karakas` | Jaimini karakas (AK ... DK) in 4 schemes, Karakamsa, houses from Karakamsa in D9 and D1, Ishta Devata indicator |
| `get_upagrahas` | Gulika and Mandi (day/night Saturn portion) + Dhuma, Vyatipata, Parivesha, Indrachapa, Upaketu, each in the vargas |

## Conventions and options (where schools differ)

* **Default = BPHS**. `method` on varga tools selects an alternate scheme. Parivritti (Jaimini school): `cyclic`, `even_reversed`, `somanatha` (every division above D1).
  Division-specific variants (Jagannatha Hora): `jagannatha` (D3), `krishna_mishra` (D9), `raman` (D11), `even_backward` (D7, D10, D12, D60),
  `even_backward_end_7th` (D7), `even_reverse_9th` (D10), `from_sign` (D30), `from_aries` (D60). `explain_varga` lists what each division offers.
* **D81 / D108 / D144** are nested: D9 of D9, D12 of D9, D12 of D12. **D150** is the uniform 12-arc-minute division from the sign itself.
* **Karakas**: `eight` (Parashari, Rahu counted as 30° minus its degree; default), `seven`, `seven_pk_merged_mk`, `mixed`.
* **Gulika/Mandi**: Saturn's portion of the day (sunrise-sunset) or night (sunset-next sunrise; portions from the 5th weekday lord). Gulika at the beginning,
  Mandi at the middle by default (Jagannatha Hora); `begin | middle | end` selectable; `sunrise_convention` `hindu` (disc centre, no refraction) or `standard`.
* **D11** uses the Sanjay Rath / Jagannatha Hora rule. **D5, D6, D8** follow Jagannatha Hora.
* **Vimshopaka**: temporal friendship is taken from the Rasi chart by default (`friendship_basis="rasi"`; `"varga"` uses each varga's own placements).
  `exalted_as_own` (default true: exaltation scores 20 per BPHS 7.9-12; false scores it by sign-lord relation like Jagannatha Hora) and
  `debilitation_lowest` (default true: debilitation floors at 5; false uses the sign-lord relation).
  Combustion is reported alongside (`classical_good_vargas` is 0 for a combust graha per BPHS 6.53).
* **Saptavargaja**: `moolatrikona_by_degree` (default true: BPHS degree ranges; false: whole sign scores 45 like Jagannatha Hora).
* **Shashtiamsa**: names are BPHS's; the benefic/malefic labels are the commentarial tradition and **11 entries are flagged as disputed** in the output.
* Not included: Kalachakra Navamsa, Raman/Kashinatha hora, the unequal Chandra-Kala-Nadi D150, upagrahas other than Gulika/Mandi and the five solar ones, the BPHS "good varga via kendra lord from Arudha" extension, graha-yuddha/avastha exclusions.

Outputs are classical-rule calculations, not predictions. D16 and finer divisions need a birth time accurate to the minute (D60 parts are 0.5°, about 2 minutes of Lagna time).

## Verification

* `tests/` (82 pytest tests): arithmetic identities (D9 = absolute ninth harmonic with the movable/fixed/dual start rule, D81 = absolute 81st harmonic, D3/D4 trine/kendra rules,
  consecutive-sign property), hand-checked BPHS cases for every varga and variant, D30 boundaries, D60 name reversal, deity tables, dignities, compound friendship, Vimshopaka
  (weights sum to 20), combustion, Pushkara facts (24 arcs, 3 vargottama, lords 9/9/3/3), the classical Saturn-portion table for all seven weekdays by day and night,
  ephemeris reference values, input validation, and an **end-to-end MCP test** that launches the server over stdio and calls all 27 tools including error paths.
  Run: `python -m pytest tests -q`.
* **Cross-validation against PyJHora** (independent port of Jagannatha Hora; `tests/crosscheck_*.py`, optional, needs PyJHora):
  * divisional signs: D2-D60 (every Parashara rule) 0 mismatches over 2,000 random longitudes each;
  * 56 named variant/division pairs (D2-D150 incl. D81/D108/D144/D150, Jagannatha D3, Krishna-Mishra D9, ...) and 69 generic Parivritti combinations: 0 mismatches;
  * positions: Lagna, grahas and true nodes agree to 0.01" (with `true_positions=true`);
  * Vimshopaka: 224 planet x scheme comparisons over 8 charts, 0 mismatches (with the convention switches above);
  * Saptavargaja: 56/56 identical (with `moolatrikona_by_degree=false`);
  * Pushkara Navamsa/Bhaga: 400 random charts, 0 mismatches; Chara Karakas: 2,400 comparisons (4 schemes), 0 mismatches;
  * solar upagrahas: 2,500 comparisons, exact; Gulika/Mandi: 12 day births, exact (PyJHora's night-birth logic is simplified, so night births are verified against the classical Saturn-portion table instead).
  Cross-checking caught and fixed real errors: the Saptavarga weights (D7=1, D9=2.5, D12=4.5, D30=2) and my first reading of the Somanatha scheme.
* Not independently verifiable by software and therefore flagged: Shashtiamsa benefic/malefic labels, D9 deity order for dual signs (translations differ), D11 start rule (schools differ).

## Sources

BPHS ch.6-7 (Santhanam and G.C. Sharma translations, full text at archive.org `ParasharaHoraSastra`); Jagannatha Hora / PyJHora conventions; Jaimini commentary on Parivritti schemes
(Somanatha, as summarised by G.V. Prabhakara Murthy and I. Rangacharya); B.P. Lama's BPHS tables and Venkatesa-tradition variants for Shashtiamsa; Swiss Ephemeris.

## Layout

```
main.py             entry point (stdio / --http)
varga_server.py     the 27 MCP tools
varga_core.py       pure divisional arithmetic (all vargas, Parivritti schemes, deities)
varga_engine.py     dignity, Vimshopaka, Saptavargaja, vargottama, analyses
varga_tables.py     BPHS data tables (+ Pushkara and Karaka tables)
upagrahas.py        Gulika/Mandi and solar upagrahas
varga_knowledge.py  rule text, reading tips, glossary, sources
chart.py            birth state model + Swiss Ephemeris chart builder
tests/              pytest suite + optional PyJHora cross-checks
```
