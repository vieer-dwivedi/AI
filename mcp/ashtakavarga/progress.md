# Ashtakavarga MCP - progress

## Status: complete and tested (44 tools)
- [x] Research: BPHS Ashtakavarga chapters (English full text; Ekadhipatya verses read in Sanskrit), Raman-style thresholds, JHora sample statistics,
      PyJHora source for cross-checking; textual variants identified (Moon table, Virgo multiplier, lagna/nodes occupancy, rekha/bindu vocabulary).
- [x] av_data.py - tables (checksummed), constants, variants.
- [x] av_core.py - BAV, prastara, SAV, Trikona/Ekadhipatya Shodhana, pindas (pure Python).
- [x] state.py - ChartState (birth data OR typed-in signs) + AVSettings.
- [x] av_astro.py - Swiss Ephemeris positions, ascendant, 16 divisional charts, kakshya, crossing search, Vimshottari.
- [x] av_engine.py - tables, analyses, rendering.   av_transit.py - transits, timelines, Sade Sati, dasha overlay, muhurta, ratings, variants.
- [x] av_knowledge.py - 27 topics, glossary, rule library with confidence tags, interpretations, worked example.
- [x] av_server.py / main.py - FastMCP server (stdio + streamable-http, default port 8005), tool-group registry self-check.

## Verification log
- pytest: 65 passed.   try_client.py (real MCP stdio client): 100 calls, 0 failures (incl. deliberate error cases).   HTTP mode verified (SAV total 337).
- PyJHora cross-check: 600/600 ashtakavarga comparisons identical; 960 position/varga comparisons identical (4 boundary cases within 0.005 deg tolerated).
- PVR Chart 7: SAV and Rasi/Graha/Sodhya pindas exact with tradition='pvr'.

## Decisions / findings worth remembering
- Ekadhipatya "one occupied, one empty" follows the Sanskrit: empty > occupied -> equal to occupied; else 0 (not "subtract"); matches PyJHora.
- PVR's published example only reproduces when the lagna sign counts as an occupant and the alternate Moon table is used -> `tradition='pvr'`.
- Longevity from Ashtakavarga is NOT computed: the English BPHS figures are corrupt; explained in topic `longevity`.
- Vimshottari year: fixed 365.25 days by default (`year_days` configurable); PyJHora's default uses true solar-return years (~2 days different on the sample).
- D2 = Parashari Sun/Moon hora (PyJHora's default D2 differs).
- Mars's karaka house (3rd) is conventional; BPHS text names the house for the other six planets.

## Possible future work
- Ayurdaya if a reliable edition of the BPHS figures is found; Jaimini-dasha overlay; synastry-style SAV comparison (non-classical, so left out).

## Second pass (gaps found by further research)
- Fixed: house-mean table (2nd house is 27.3, not 29.3; verified against 20,000 uniform random charts and published JHora means); Sade Sati severity thresholds
  (Saturn averages 3.25/sign -> 9.75 over three signs).
- Added: `get_event_timing` (topic windows from bindu-filtered Jupiter/Saturn transits, aspects, double transit), `get_special_points_sav` (arudhas, UL, Karakamsa),
  classical-gochara cross-check in the transit overview, topics gochara_connection / event_timing / special_points / compatibility / ashtakavarga_dasha_status, rules T8-T11, A1.
- Finding: classical gochara favourable houses from the Moon are exactly the Moon row of each planet's Ashtakavarga table.
- Deliberately NOT added: Ashtakavarga dasa (no reliable classical rule), compatibility score (no classical method), Ayurdaya (corrupt figures), health timing.
