# Chakra MCP

A researched, source-labelled MCP server on **chakra science**: the classical Indian system, its parallels in other traditions, the modern Western layer, the subtle-body framework around it, practices, history, and a graded review of what research does and does not show.

Folder: `/workspaces/AI/mcp/chakra/` · Server name: `chakra` · 22 tools, 3 resources/templates, 3 prompts.

## Run

```bash
python mcp/chakra/main.py --http            # http://127.0.0.1:8040/mcp  (separate server, like the other MCPs)
python mcp/chakra/main.py --http --port 9004 --host 0.0.0.0
python mcp/chakra/main.py                   # stdio
```

Run it as a script, not `python -m` (the folder name `mcp` would shadow the MCP SDK). Env overrides: `CHAKRA_MCP_HOST`, `CHAKRA_MCP_PORT`.

## Design rules

1. **Two layers, never merged.** `traditional` = what the Sanskrit source says (chiefly the *Ṣaṭ-cakra-nirūpaṇa*, 16th c., Avalon 1919 translation); `modern` = rainbow colours, plexus/gland links and psychological themes added by Western authors (1880s-1980s).
2. **Evidence grades on every empirical claim** (A strong · B moderate · C preliminary · D anecdotal · X unsupported · H historical). No claim about chakras themselves reaches A.
3. **Variants are shown**, not hidden (texts and schools disagree on colours, deities, vāyu pairings, counts).
4. **Bibliography is machine-checked**: every DOI is verified against Crossref (title, first author, year).
5. **No diagnosis, no medical advice, no "reading" of the user**; safety guidance and India's Tele-MANAS (14416) are included.

## Tools

| Tool | Purpose |
|---|---|
| `chakra_about` | coverage counts, method, principles |
| `chakra_overview` | the seven chakras at a glance |
| `chakra_get` | full profile (layer and section selectable) |
| `chakra_compare` | two chakras side by side |
| `chakra_matrix` | one attribute across all seven (bīja, element, petals, deity, gland...) |
| `chakra_find` | reverse lookup (which chakra has element X, gland Y, 16 petals, letter kṣa) |
| `chakra_petals` / `chakra_petal_audit` | petal letters (IAST + Devanagari); 4+6+10+12+16+2 = 50 = the Mātṛkā letters |
| `chakra_search` | ranked full-text search over everything (diacritic-insensitive) |
| `chakra_subtle_anatomy` | nāḍīs, prāṇa-vāyus, granthis, kuṇḍalinī, kośas, bandhas, mudrās, kumbhakas, secondary centres |
| `chakra_traditions` | Buddhist tantra, Kashmir Śaivism/Kubjikā, Haṭha/Nāth, Daoist dāntián, Sufi laṭā'if, Western occult |
| `chakra_history` | dated timeline in three strands (India · West · research) |
| `chakra_evidence` | graded evidence map with citations |
| `chakra_myths` | ten common claims checked against sources |
| `chakra_glossary` | 40+ terms, fuzzy matching |
| `chakra_practices` | sound, asana, breath, mudrā, dhāraṇā, reflection, lifestyle, with provenance (classical vs modern) and level (beginner hides forceful breathwork) |
| `chakra_build_session` | timed session for a goal (segments sum exactly to the minutes) |
| `chakra_chant_plan` | bīja chanting timer, pronunciation, breaths/min |
| `chakra_reflect` | journaling questions (not an assessment) |
| `chakra_correspondences` | popular planet and Hz/Solfeggio tables compared side by side with computed agreement (modern, no consensus, graded X) |
| `chakra_references` | bibliography (53 entries, 21 with verified DOIs) |
| `chakra_safety` | breath, kundalini/meditation, voice, inversions, when to seek help |

Resources: `chakra://overview`, `chakra://chakra/{id}`, `chakra://evidence`. Prompts: `explain_chakra`, `chakra_fact_check`, `study_plan`.

## Files

| File | Content |
|---|---|
| `chakra_data.py` | the seven chakras (traditional + modern + variants + sources), SCN colours, letter tables |
| `chakra_traditions.py` | nāḍīs, vāyus, granthis, kuṇḍalinī, kośas, bandhas, mudrās, secondary centres, other traditions |
| `chakra_history.py` | timeline, glossary, myth-vs-fact |
| `chakra_evidence.py` | graded evidence items and legend |
| `chakra_practices.py` | practices, goals, safety, context note |
| `chakra_correspondences.py` | planet and frequency tables with their disagreements |
| `chakra_refs.py` | bibliography (`verify_refs.py` checks DOIs) |
| `chakra_engine.py` | pure query logic (resolution, search, session builder) |
| `chakra_server.py` / `main.py` | FastMCP wiring / entry point |
| `test/` | `test_data.py`, `test_server.py`, `test_http.py`, `verify_refs.py`, `run_all.py` |

## Tests

```bash
python mcp/chakra/test/run_all.py            # offline: data integrity, tool behaviour, real HTTP + stdio transports
python mcp/chakra/test/run_all.py --online   # also re-verifies every DOI against Crossref
```

## Known limits

- Classical statements follow the SCN as translated by Avalon (1919) and secondary scholarship; verse numbers for some sections are approximate and flagged as such. Consult the translation before citing a verse.
- Dates for the SCN (1526 vs 1577), the Kubjikāmata, and the Buddhist tantras are scholarly estimates.
- Tibetan, Daoist and Sufi entries are structural summaries; lineages differ.
- Evidence entries summarise the cited papers' abstracts/conclusions; they are not a substitute for reading them.
