# DBA tests: how to run and verify

Every test file runs on its own and does not need a running server (`test_server.py` calls the tool functions directly).
Use the Python that has the project requirements installed (`pyswisseph`, `mcp`, and for the `diff_*` scripts also PyJHora).
Below, `python` means that interpreter (for example `.venv/bin/python`). The paths work from any folder; the examples
assume you are in `mcp/DBA`.

## Quick start

```bash
cd mcp/DBA

# 1. Pure tests: no ephemeris needed (about 25 s, almost all of it test_vimshottari)
for f in test_algebra test_bands test_context test_events test_meta test_resolution test_rules_stability test_systems test_time test_vimshottari; do
  python test/$f.py > /tmp/$f.log 2>&1 && echo "PASS $f" || { echo "FAIL $f (see /tmp/$f.log)"; }
done

# 2. Tests that need pyswisseph
for f in test_astro test_solararc test_validate test_server; do
  python test/$f.py > /tmp/$f.log 2>&1 && echo "PASS $f" || { echo "FAIL $f (see /tmp/$f.log)"; }
done

# 3. Differential tests against PyJHora (need PyJHora and the mcp/dasha folder; slower)
python test/diff_vs_pyjhora.py
python test/diff_historical.py
python test/diff_solararc.py 25
python test/diff_systems.py 150            # native nakshatra dashas, fixed year
python test/diff_systems.py 40 solararc    # same, Sun-arc year
python test/diff_yogas.py 300              # structural yogas vs PyJHora
```

The `diff_*` scripts need the interpreter that has PyJHora (`/workspaces/AI/.venv/bin/python` here; the default `python` may be another venv).

Everything passed when each loop line says `PASS` and each `diff_*` script exits with code 0.

## What each file checks

| File | Needs | What it verifies |
|---|---|---|
| `test_vimshottari.py` | none | Exact Vimshottari core: table sums to 120, balance at birth, parent/child structure over many Moon points and year lengths, contiguous periods, 94.5-day Rahu and 630-day-per-cycle differences between 360 and 365.25, start-inclusive boundaries, second cycle, rendering to the second. About 20 s. |
| `test_algebra.py` | none | Period algebra: merge, union, intersect, gaps, exact coverage, `find_periods` with pruning and the `truncated` flag. |
| `test_resolution.py` | none | Resolution report: shift per minute of birth time (Venus 75.3 d, Saturn 71.6 d for 15 min), nakshatra-boundary flip warning, `below_resolution` flags, year-length and ayanamsa spread. |
| `test_bands.py` | none | Uncertainty bands: certain / possible windows, scenario coverage, `robust_hit` (all / some / none). |
| `test_time.py` | none (system time-zone data) | Local time to UTC per date: ambiguous and nonexistent times, local mean time, pre-1906 India warning, Kolkata 1943 = +6:30. |
| `test_context.py` | none | Phase 5 lord facts (`dba_context.py`): relations (natural, temporary, compound), ownership and yogakaraka / badhaka tags, every dignity case, combustion orbs, retrograde, navamsa / vargottama, aspects, dispositor chains, pair relations, option guards. |
| `test_rules_stability.py` | none | Phase 5 `lord_set_windows`, `combine_windows` (exact inclusion-exclusion, expected-by-chance) and the stability report (boundary minutes, first-Maha flip, running lords under birth-time shifts). |
| `test_systems.py` | none | Phase 6: start lord per native nakshatra dasha (hand-worked), exact sub-period partitions, boundaries, applicability audit, agreement matrix, input guards. Not yet compared with PyJHora. |
| `test_events.py` | none | Phase 7: event rules on synthetic charts, windows against the period algebra, exact chance block, rectification scoring / grouping / blind-test bookkeeping. Machinery only, not accuracy. |
| `test_meta.py` | none | Phase 8: size / work limits, input hash, truncation flag, provenance defaults. |
| `test_astro.py` | pyswisseph | Ayanamsa options (Lahiri, KP, Raman, Fagan-Bradley, True Citra), Moon, mean / true node, ayanamsa shift table. |
| `test_solararc.py` | pyswisseph | `true_solar_arc` and `true_solar_arc_sidereal` year modes: Sun-arc accuracy, monotone and contiguous periods, six levels, `find_periods`, fixed modes unaffected. |
| `test_validate.py` | pyswisseph | Validation harness: case store, pre-registration by hash, held-out refusal, hit rate / coverage / lift, controls, stacking guard, probability scoring, chart-matching test. |
| `test_nodes.py`, `test_sandhi.py`, `test_yogas.py` | none | Rahu/Ketu candidate lists, sandhi windows, and yogas (hand-worked charts: Gaja Kesari under the three readings, Khadga, Mahapurusha, kendra-trikona links, activation). |
| `test_tables_bphs.py` | none | Dignity and friendship tables pinned to BPHS ch.3 v.49-55 (values typed from the Devanagari; friendships re-derived from the v.55 rule). |
| `test_transit.py` | pyswisseph (pure part needs none) | Sign-visit search on synthetic motions against a brute-force scan (retrograde loops, a 0.005-degree excursion, wrap at 360), hand-worked influence signs, Sade Sati phases and double-transit windows, then real Saturn / Jupiter: ingress dates 2020-2025 within a day of published tables and the sign on 14,610 days of 2000-2040. |
| `test_server.py` | pyswisseph | The MCP tools called in-process: tool list (29), ladder, boundaries, `find_periods`, resolution, ayanamsa table, validation tools, and the Phase 5 tools (`dba_intersect_windows`, `dba_stability_report`, `dba_lord_dossier`). |
| `diff_vs_pyjhora.py` | pyswisseph, PyJHora, `mcp/dasha` | 50 random Indian charts, two fixed year modes: first Maha lord equal, Maha boundaries within about 0.1 d, first-Maha Antar lengths within about 0.005 d. |
| `diff_historical.py` | pyswisseph, PyJHora, `mcp/dasha` | 10 historical and non-India charts (war-time India, pre-1906, London, New York, Sydney, Tokyo, Los Angeles, Nairobi, Kathmandu): same UTC offset and same dasha boundaries as PyJHora. |
| `diff_solararc.py [N]` | pyswisseph, PyJHora, `mcp/dasha` | N random charts (default 25) x 2 modes: DBA `true_solar_arc` modes against PyJHora's true tropical and true sidereal year (boundaries within about 0.2 d). |

| `diff_systems.py [N] [fixed\|solararc]` | pyswisseph, PyJHora, `mcp/dasha` | Yogini, Shodashottari, Dwadashottari, Panchottari, Shatabdika, Dwisaptati-sama, Shat-trimsha-sama vs PyJHora: first lord, Maha boundaries, sub-period order (`own` vs `next`) and lengths. |
| `diff_yogas.py [N]` | pyswisseph, PyJHora, `mcp/dasha` | Ruchaka, Bhadra, Hamsa, Malavya, Shasha, Chandra-Mangala, Khadga on real charts and 20,000 random sign layouts (Khadga may differ only for Scorpio / Aquarius dual lordship); Gaja Kesari differences are listed with their cause, not failed. |

## Reading the results

- Unit tests print one line per check, `ok` or `FAIL`, then `ALL PASSED` (exit code 0) or `FAILED n` (exit code 1).
- `diff_*` scripts print a comparison table and end with `PASS` / `CHECK` (or just the exit code). A first-lord mismatch is always a real problem; differences of a few hundredths of a day are Moon-longitude noise.
- Re-run a single failing file to see its `FAIL` lines: `python test/test_context.py | grep FAIL`.

## Notes

- The tests only read and write temporary folders; they never touch your validation registry (`mcp/DBA/validation/`).
- A server started before a code change must be restarted to expose the new tools. The tests do not need that, since they import the code directly.
- If a test fails with `No module named 'swisseph'`, `pyswisseph` is missing in the interpreter you used. The pure tests in step 1 still run without it.
- 2026-11-30: all 14 test files and the three `diff_*` scripts passed with `/workspaces/AI/.venv/bin/python` (pyswisseph 2.10.3.2, mcp 1.30.0, PyJHora 5.0.0).
