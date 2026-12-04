# Chakra MCP

A researched, source-labelled MCP server on **chakra science**: the classical Indian system, its parallels in other traditions, the modern Western layer, the subtle-body framework around it, practices, history, and a graded review of what research does and does not show.

Folder: `/workspaces/AI/mcp/chakra/` · Server name: `chakra` · 25 tools, 3 resources/templates, 3 prompts.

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
| `chakra_correspondences` | popular planet, Hz/Solfeggio, crystal, note and oil tables compared side by side with computed agreement (modern, graded X; crystals agree because they follow rainbow colours) |
| `chakra_diagram` | schematic SVG lotus (petal count, Devanagari letters, bīja, simplified yantra) in SCN or modern colours |
| `chakra_topics` | often-missed topics: Yoga Sūtra 3.29 navel wheel, Upaniṣads, how many chakras, classical uses (nyāsa, bhūta-śuddhi), Śrī Cakra, Āyurveda/marma, Reich, modern schools |
| `chakra_primary_audit` | what was checked against the full Avalon 1919 translation of the Ṣaṭ-cakra-nirūpaṇa: confirmed, corrected, commentary-only, later additions |
| `chakra_references` | bibliography (67 entries, 24 with verified DOIs) |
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
| `chakra_audit.py` | verse-level audit against the full SCN translation |
| `chakra_topics.py` | the often-missed topics |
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

## Primary-text audit

The full text of Avalon's 1919 translation of the Ṣaṭ-cakra-nirūpaṇa (archive.org scan) was downloaded and the translations of SCN 1-41 read against `chakra_data.py`. `chakra_primary_audit` lists every check: 
confirmed, corrected (errors in earlier drafts, e.g. Maṇipūra's verse number, Rudra on a ram not a bull, the Ājñā deity and fruit, Gorakṣaśataka's date and which text holds the element map), commentary-only, and later additions not in the text.

## Known limits

- The audit is of an English translation of an OCR'd scan; verses 10, 11 and 28 are partly lost in the OCR, and the Sanskrit manuscripts were not consulted. Dates for the SCN (1526 vs 1577), the Kubjikāmata and the Buddhist tantras are scholarly estimates.
- Netra Tantra, Siddha-Siddhānta-Paddhati and Vijñānabhairava counts were cross-checked against scholarly summaries (not the Sanskrit verses); the Abhinavagupta five-centre scheme and the Gorakṣa-paddhati element map rest on a single secondary source (Himalayan Institute) and are flagged `commentary` in the audit; Gichtel (1701) comes from a Wikipedia timeline.
- Nyāsa, bhūta-śuddhi, Āyurveda/marma and Reich entries are background scholarship and flagged `medium`; the Śrī Cakra figure was checked against Briggs (1938).
- Tibetan, Daoist and Sufi entries are structural summaries; lineages differ. Planet and frequency tables are web samples, not authorities.
- Evidence entries summarise abstracts and conclusions of the cited papers; they are not a substitute for reading them. Science coverage runs to 2025 (Mütze pranayama meta-analysis).
- Search is keyword-based with light stemming; there is no semantic search or audio, the SVG diagrams are schematic, and the HTTP server has no authentication.
