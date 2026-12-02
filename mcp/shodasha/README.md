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

Also included: **D5 Panchamsa, D6 Shashthamsa, D8 Ashtamsa, D11 Rudramsa/Ekadasamsa** (not in Parashara's sixteen, widely used).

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

## Tools (23)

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

## Conventions and options (where schools differ)

* **Default = BPHS**. `method` on varga tools can select Parivritti schemes: `cyclic`, `even_reversed`, `somanatha` (defined for the divisions listed by `explain_varga`; D30 is Parashara only).
* **D11** uses the Sanjay Rath / Jagannatha Hora rule. **D5, D6, D8** follow Jagannatha Hora.
* **Vimshopaka**: temporal friendship is taken from the Rasi chart by default (`friendship_basis="rasi"`; `"varga"` uses each varga's own placements).
  `exalted_as_own` (default true: exaltation scores 20 per BPHS 7.9-12; false scores it by sign-lord relation like Jagannatha Hora) and
  `debilitation_lowest` (default true: debilitation floors at 5; false uses the sign-lord relation).
  Combustion is reported alongside (`classical_good_vargas` is 0 for a combust graha per BPHS 6.53).
* **Saptavargaja**: `moolatrikona_by_degree` (default true: BPHS degree ranges; false: whole sign scores 45 like Jagannatha Hora).
* **Shashtiamsa**: names are BPHS's; the benefic/malefic labels are the commentarial tradition and **11 entries are flagged as disputed** in the output.
* Not included: Gulika/Mandi and other upagrahas; the BPHS "good varga via kendra lord from Arudha" extension; graha-yuddha/avastha exclusions.

Outputs are classical-rule calculations, not predictions. D16 and finer divisions need a birth time accurate to the minute (D60 parts are 0.5°, about 2 minutes of Lagna time).

## Verification

* `tests/` (64 pytest tests): arithmetic identities (D9 = absolute ninth harmonic with the movable/fixed/dual start rule, D3/D4 trine/kendra rules, consecutive-sign property),
  hand-checked BPHS cases for every varga, D30 boundaries, D60 name reversal, deity tables, dignities, compound friendship, Vimshopaka (weights sum to 20), combustion,
  ephemeris reference values, input validation, and an **end-to-end MCP test** that launches the server over stdio and calls all 23 tools including error paths.
  Run: `python -m pytest tests -q`.
* **Cross-validation against PyJHora** (independent port of Jagannatha Hora; `tests/crosscheck_*.py`, optional, needs PyJHora):
  * divisional signs: D3-D60 (every Parashara rule) 0 mismatches over 2,000 random longitudes each; D2 matches PyJHora's "traditional Parasara" hora;
  * Parivritti `cyclic`, `even_reversed`, `somanatha`: 0 mismatches for every supported division;
  * positions: Lagna, grahas and true nodes agree to 0.01" (with `true_positions=true`);
  * Vimshopaka: 224 planet x scheme comparisons over 8 charts, 0 mismatches (with the convention switches above);
  * Saptavargaja: 56/56 identical (with `moolatrikona_by_degree=false`).
  Cross-checking caught and fixed one real error: the Saptavarga weights (D7=1, D9=2.5, D12=4.5, D30=2).
* Not independently verifiable by software and therefore flagged: Shashtiamsa benefic/malefic labels, D9 deity order for dual signs (translations differ), D11 start rule (schools differ).

## Sources

BPHS ch.6-7 (Santhanam and G.C. Sharma translations, full text at archive.org `ParasharaHoraSastra`); Jagannatha Hora / PyJHora conventions; Jaimini commentary on Parivritti schemes
(Somanatha, as summarised by G.V. Prabhakara Murthy and I. Rangacharya); B.P. Lama's BPHS tables and Venkatesa-tradition variants for Shashtiamsa; Swiss Ephemeris.

## Layout

```
main.py             entry point (stdio / --http)
varga_server.py     the 23 MCP tools
varga_core.py       pure divisional arithmetic (all vargas, Parivritti schemes, deities)
varga_engine.py     dignity, Vimshopaka, Saptavargaja, vargottama, analyses
varga_tables.py     BPHS data tables
varga_knowledge.py  rule text, reading tips, glossary, sources
chart.py            birth state model + Swiss Ephemeris chart builder
tests/              pytest suite + optional PyJHora cross-checks
```
