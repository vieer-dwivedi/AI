# Karma MCP (Sañcita / Prārabdha / Kriyamāṇa-Āgāmi): progress

Local, deterministic MCP server (FastMCP, stdio and `--http` on port 8060). Built 2026-12-04 in one session; no web APIs at runtime.

## Status: complete and tested
* 42 concepts, 79 scripture passages, 47 FAQs, 10 stories, 19 analogies, 11 schools, 11 debates, 11 practices, 7 situation lenses, 13 Jyotiṣa mappings,
  88 glossary terms, 15 thinkers, 62 sources; 26 tools, 2 prompts, 2 resources. See `README.md`.
* `python -m pytest mcp/karma/test -q` -> 237 passed (data integrity, engine behaviour, all 26 tools over a real stdio MCP client and over streamable HTTP).
* Interpreter used: `/workspaces/AI/claude/.venv/bin/python`.

## Research log (what was checked against sources)
* **Tattvabodha** (the textbook triad) Sanskrit verified from a list archive and Chinmaya notes. Found that its *āgāmi* is the post-knowledge action of the jñānī, not the popular "future karma"; the server documents all three usages of kriyamāṇa/āgāmi.
* **Brahma Sūtra** 2.1.34–36, 3.2.38–41, 4.1.13–19 wording verified (wisdomlib + commentary). **Yoga Sūtra** 2.10, 2.12–14, 2.33, 4.7, 4.30 and Vyāsa's husk-rice passage verified.
* **Bhagavad Gītā**: all 19 Gītā passages used were machine-compared with an open dataset (`gita/gita`); found the 13.29/13.30 numbering split and recorded it.
* **Upaniṣads**: Isha 2, Katha 2.2.7, Mundaka 1.2.12 and 2.2.8, Prashna 3.7, Chāndogya 5.10.7, 6.14.2, 8.1.6, Bṛhadāraṇyaka 3.2.13, 4.4.2–6 checked against an online edition. Corrected: the desire→resolve→action chain is in BU 4.4.5, not 4.4.6 (ids renamed accordingly).
* **Manu 4.172** verified (Jha edition). **Yoga Vāsiṣṭha** II.6.1 and II.9.2 verified; **Mahābhārata 13.6.7**, Hitopadeśa chariot-wheel and the definition "daiva = past karma" verified.
* **Buddhist**: AN 6.63 and AN 10.206 verified; Sīvaka Sutta prose verified; Ājīvika niyati report (DN 2) verified via quotations.
* **Ramana**: the 2 Aug 1939 exchange with Annamalai Swami (five examples: arrow, fan, burnt rope, felled trunk, roasted seed) verified from a list post.
* **Śaiva Siddhānta** three karmas and dīkṣā verified from a modern study of the Śivaprakāśam; **Jain** eight karmas verified from reference pages.
* **Corrected a common claim**: the verse "avaśyam eva bhoktavyam…" is often credited to the Brahmavaivarta Purāṇa; a 2015 scholars' thread found it in the Devī-bhāgavata, Nārada Purāṇa and Vyomavatī and no single origin, so no Purāṇa is claimed.
* Jyotiṣa: D60 birth-time sensitivity derived (ascendant moves ~1° per 4 min, so one D60 part ≈ 2 min); dṛḍha/adṛḍha and sañcita↔D60 flagged as modern pedagogy, not classical.

## Corrections made during testing
* Search: exact concept/alias in the query now ranks first; source/glossary/thinker kinds down-weighted; fuzzy scripture lookup requires token coverage.
* Devanagari input now transliterated with the inherent "a" so प्रारब्ध → prarabdha.
* Fixed literal-slug comparisons (checklist) that broke after ch→c folding.

## Known gaps (also in `verification_report`)
* Three short passages remain `recalled_standard` (Tattvārtha 9.3, Sīvaka verse, TS 8.5 wording); one `fragment_online` (Śaṅkara BSB 4.1.15 opening).
* Primary Mādhva, Śaiva Siddhānta and Sikh texts were not read; entries rest on secondary summaries.
* Vivekacūḍāmaṇi verse numbers on prārabdha not verified. Mahābhārata/Purāṇa story section numbers vary by edition.
* Reading-list books (Doniger, Bronkhorst, Obeyesekere, Neufeldt, Gambhirananda, Medhananda) were not opened.

## Ideas for later
* Verify the remaining recalled passages in a critical edition; add Śaṅkara's BSB 4.1.15 full passage from the Gambhirananda translation.
* Add Kashmir Śaivism (malas, śaktipāta) and Bhāgavata Purāṇa passages on karma (e.g. 10.24.13) once verified.
* More stories (Bhīṣma, Dhṛtarāṣṭra) once their textual sources are pinned down.
