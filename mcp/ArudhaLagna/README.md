# Arudha Lagna MCP (Jaimini padas)

An MCP server for Arudha Lagna and the whole Jaimini pada system. 21 tools, sidereal, built on pyswisseph; the logic is
pure Python (`arudha_core.py`) and is covered by 70 tests, including cross-checks against PyJHora as an independent oracle.

## Run

```
# from /workspaces/AI (uses the project venv: mcp, pyswisseph, pydantic, timezonefinder)
.venv/bin/python mcp/ArudhaLagna/main.py            # stdio
.venv/bin/python mcp/ArudhaLagna/main.py --http     # http://127.0.0.1:8010/mcp  (--port / --host, or ARUDHA_MCP_PORT / ARUDHA_MCP_HOST)
```

Run it as a script (not `python -m`): the folder is called `mcp` and would shadow the MCP SDK.

Client config (stdio):
```json
{"mcpServers": {"arudha-lagna": {"command": "/workspaces/AI/.venv/bin/python", "args": ["/workspaces/AI/mcp/ArudhaLagna/main.py"]}}}
```

## Tools

| Tool | What it gives |
|---|---|
| `arudha_guide` | Methods, exceptions, lordship rules, options, sources |
| `calculate_arudhas_from_signs` | A1-A12 from a chart given only as signs (no birth time) |
| `get_chart` | Sidereal positions, nakshatra, dignity, karakas, houses |
| `get_arudha_lagna` | AL with full working, alternatives under other schools, warnings |
| `get_bhava_padas` | A1-A12 from lagna or any base (planet = Surya/Chandra arudhas, Karakamsa, Hora/Ghati/Sri/Indu/Varnada lagna, a sign); sensitivity; PVR pada longitudes |
| `get_graha_arudhas` | Planet padas (stronger owned sign; both signs shown) |
| `get_upapada` | UL, its lord, 2nd/7th/8th from UL, A7, Darakaraka, argala on UL |
| `get_arudha_relationships` | Pada-to-pada relations, houses from AL/UL, 11th/6th from AL, classical conditions present |
| `get_argala` | Argala/virodhargala on AL, UL, lagna, any pada, planet, sign |
| `get_rashi_drishti` | Jaimini sign aspects on/from any reference |
| `get_chara_karakas` | 7/8 karakas, Karakamsa and its surroundings |
| `get_arudha_vargas` | AL/A7/UL (or all) in D1-D60 |
| `get_special_lagnas` | Bhava, Hora, Ghati, Sri, Indu, Varnada |
| `get_arudha_transits` | Transits vs Lagna/AL/UL/A7/A10 (conjunction, rashi drishti, Jupiter+Saturn) |
| `analyze_dasha_vs_arudha` | Dasha signs/lords (from the Dasha MCP) vs AL/UL/A7 |
| `get_birth_time_sensitivity` | When lagna/AL/A7/UL or any pada changes within +-N minutes |
| `get_arudha_yogas` | Classical AL conditions (JS 1.3 etc.) with holds true/false, plus a benefic/malefic screen of A1/A2/A7/A10/A11/UL |
| `get_narayana_dasha` | Narayana Dasa (PVR or Rath antardasa rules), dates, paka rasi, bhoga arudha, links to AL/UL/A7 |
| `get_chara_dasha` | K.N. Rao Chara Dasa with dates and links to AL/UL/A7 |
| `get_arudha_ashtakavarga` | Bhinna/Sarva bindus at lagna, each pada and houses from AL |
| `get_arudha_report` | All of the above in one call |

Every tool takes the same `state` (date, time, lat/long, optional timezone, `options`). If no timezone is given it is looked up from the coordinates.

## Method

- **Pada**: count house -> lord, then the same count again from the lord. A pada can never be the house itself or its 7th: a raw result in the house goes to the 10th from it; a raw result in the 7th goes to the 10th from that (4th from the house). Result: AL is always the 3rd/4th/5th/9th/10th/11th from lagna, UL the 2nd/3rd/4th/8th/9th/10th (tested exhaustively over all 144 house/lord combinations).
- **Scorpio / Aquarius** (default `lordship: jaimini`): Mars/Ketu and Saturn/Rahu; first rule: a co-lord inside the sign is passed over for the one outside; then more conjoined planets; more of Mercury/Jupiter/dispositor conjoining or aspecting; exaltation; dual > fixed > movable; greater advancement (30 - degrees for nodes). `classical` uses Mars/Saturn only. Every result lists how the answer changes under the other choices.
- **Graha arudha**: planet's sign -> own sign -> same count again, same exceptions; two-sign owners use the stronger sign (BPHS 29.6-7). Rahu = Aquarius, Ketu = Scorpio.
- **Rashi drishti**: movable -> fixed except adjacent; fixed -> movable except adjacent; dual -> other duals.
- **Argala**: 2/4/11 (+5th) cause, 12/10/3 (+9th) obstruct, malefics in the 3rd cause argala, reverse count for a sign with Ketu; effective when causers outnumber obstructers. Options for 8th/6th and Ketu handling.
- **Vargas**: Parashara D1,2,3,4,7,9,10,12,16,20,24,27,30,40,45,60.
- **Pada longitudes**: PVR's degree-refined pada (A = 2L - B), informational.
- Outputs are chart facts and attributed classical conditions. No predictions.

Sources: Jaimini Upadesa Sutras 1.1 and 1.3 (Sanjay Rath's commentary), BPHS ch. 29-31, P.V.R. Narasimha Rao (*Vedic Astrology: An Integrated Approach*), K.N. Rao, P.S. Sastri.

## Defaults and where schools differ

Lahiri ayanamsa, mean node, Jaimini lordship, exceptions on, 7 karakas, 5th-house secondary argala on. All are options (`ArudhaOptions`). Ephemeris: pyswisseph with the built-in Moshier fallback (about 1 arc-second for planets, a few for the Moon); sunrise = centre of the Sun's disc on the true horizon.

Special lagnas: Bhava/Hora/Ghati use the Sun at sunrise (classical); PyJHora uses the Sun at birth time, which differs by up to about 1 degree.

## Tests

```
cd /workspaces/AI/mcp/ArudhaLagna
/workspaces/AI/.venv/bin/python -m unittest discover -s tests -v
```

- `test_core.py` pure logic: all 144 pada cases, literature examples (Rath: Gemini lagna / Mercury in Aries -> AL Aquarius, Matri pada Scorpio, etc.), lordship rules, argala, karakas, vargas, special-lagna maths.
- `test_oracle.py` against PyJHora on hundreds of random births (also Narayana/Chara dasas and ashtakavarga): ascendant (<0.001 deg), planets (<0.02 deg), bhava padas (exact outside Scorpio/Aquarius; classical-lordship mode exact everywhere), graha padas, all 16 vargas, Sri/Indu/Hora/Bhava/Ghati/Varnada lagnas.
- `test_engine.py` real-ephemeris invariants, timezones, every ayanamsa with both nodes, error handling, polar latitudes, birth-time scan verified by direct recomputation.
- `test_server.py` launches `main.py` over stdio and calls all 21 tools through the MCP protocol, plus error cases.

Known, documented divergence from PyJHora (about 0.5% of Scorpio/Aquarius decisions): PyJHora counts the lagna as a "planet" when comparing conjunctions of Mars/Ketu or Saturn/Rahu; this server does not. With that quirk emulated the mismatches fall from 27 to 8 in 4,800 padas.

Dashas: Narayana and K.N. Rao Chara are built in; with Mars/Saturn forced as Scorpio/Aquarius lords both match PyJHora in every tested chart (maha order and lengths, antardasa order, both Narayana schools). Other dashas belong to the Dasha MCP; feed their signs/lords to `analyze_dasha_vs_arudha`.

Also: `get_upapada` reports the BPHS ch. 30 combinations in the 2nd from UL and Rath's Ketu-on-UL observation. Ashtakavarga uses the standard BPHS tables (SAV 337; identical to PyJHora in all tested charts).

Sutra coverage: `get_arudha_yogas` now follows Jaimini 1.3 (Suryanarain Rao translation: 12th from Lagna/AL by planet, 2nd/6th from AL, AL and A7 position, padas in 6/8/12, rashi drishti to Hora/Ghati/Chandra/Navamsa/Drekkana lagnas, Venus-Moon and Venus-Mars-Ketu links, Rahu in the 5th from AL); `get_upapada` adds the Jaimini 1.4 conditions; `get_chara_karakas` adds curated Karakamsa readings (1.2: livelihood, ishta devata, learning, homes, character, courage, liberation). Health, bodily-defect and wife-defect sutras are left to the source text.

On the 1st/7th exception: the Suryanarain Rao translation of Jaimini 1.1.30-31 reads lord in the 4th = 7th, lord in the 7th = the lagna itself (no exception), while Rath's reading applies the exceptions. Both are supported: `use_exceptions` true (default, Rath) or false (Rao translation).

Not included: Jaimini rashi-bala tables, Sthira/Mandooka/Vimshottari dashas.

Files are written under `/workspaces/AI/mcp/ArudhaLagna/` (module list: `arudha_core`, `arudha_astro`, `arudha_state`, `arudha_engine`, `arudha_dasha`, `arudha_yogas`, `arudha_ashtaka`, `arudha_guide`, `arudha_server`, `main`).
