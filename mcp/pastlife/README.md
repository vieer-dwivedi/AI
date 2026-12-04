# Past-Life Regression (PLR) MCP server

A free, local, deterministic MCP server that covers **past-life regression** end to end: history, world traditions, techniques and schools,
the evidence and its critics, notable cases, safety and ethics, common symptom themes, historical-plausibility checking, astrology lore,
glossary and reading list. No web APIs, no randomness, no stored sessions.

```
python mcp/pastlife/main.py              # stdio (for clients that launch the server)
python mcp/pastlife/main.py --http       # streamable-http on http://127.0.0.1:8023/mcp
python mcp/pastlife/main.py --http --port 9023 --host 127.0.0.1
```
Env: `PASTLIFE_MCP_HOST`, `PASTLIFE_MCP_PORT`. Run it as a script (not `python -m`): the folder name `mcp` would otherwise shadow the MCP SDK.

## Stance (important)
The server **never asserts that reincarnation is real or unreal**. Every entry carries a stance label so you can see who says what:

| stance | meaning |
|---|---|
| `fact` | documented event or empirical result |
| `claim` | asserted by practitioners or reincarnation researchers |
| `critique` | sceptical or experimental findings |
| `tradition` | what a religion or culture teaches |
| `method` | how practitioners work |
| `guidance` | recommended practice (safety, documentation) |
| `mixed` | several views presented together |

Not medical or psychological advice. Screening outputs are aids, not clinical assessments.

## What is inside (466 entries)
history 36 (dated timeline) | people 39 | traditions 21 | techniques 36 | schools 11 | science and evidence 34 | cases 18 | safety 15 |
themes 28 (claim / conventional / evidence-based care) | eras 28 (26 eras, 72 anachronism rules, population table) | astrology 7 |
glossary 89 | books 53 | organisations 16 | FAQ 35.

## Tools (36), 3 prompts, 3 resources
| purpose | tools |
|---|---|
| orientation | `plr_topic_map`, `kb_stats` |
| find | `search_knowledge`, `get_entry`, `list_entries`, `get_faq`, `get_glossary` |
| history, people | `get_timeline`, `get_person` |
| traditions | `get_tradition`, `compare_traditions` |
| practice | `get_technique`, `list_techniques`, `compare_approaches`, `get_session_scripts`, `get_question_bank`, `analyze_question`, `review_transcript`, `build_session_plan` |
| evidence | `get_evidence`, `get_hypotheses`, `get_case`, `list_cases`, `assess_claim`, `build_verification_plan` |
| plausibility | `list_eras`, `get_era`, `check_era_plausibility`, `population_history` |
| safety | `screen_client`, `get_safety_guidance`, `get_crisis_resources` |
| themes | `get_symptom_theme` |
| astrology | `astro_past_life_indicators` |
| reading | `get_reading_list`, `get_organizations` |

### Prompts and resources
Prompts: `evaluate_regression_story`, `plan_ethical_session`, `explain_past_life_regression` (ready-made workflows that call the tools in order). Resources: `plr://topic-map`, `plr://safety/overview`, `plr://glossary`.

### Computed tools
* **`screen_client`**: yes/no answers to contraindication items (suicidal thoughts, psychosis, mania, dissociative disorder, unprocessed trauma, intoxication, minors, wanting to prove accusations = red; pregnancy, seizure, depression, grief, ... = amber). Returns green / amber / red with reasons. `{}` returns `not_screened` plus the item list, and missing or unrecognised answers return `incomplete`: a clean result needs every item answered, so absence of answers is never read as safe.
* **`review_transcript`**: paste a session as `Therapist:` / `Client:` lines. Reports leading questions, terms the practitioner introduced that the client later repeated (contamination), pressure after "I don't know", talk share, details the client originated, and (with a year or era) anachronisms in the client's own statements. Gives a low / some / high suggestion-risk grade.
* **`build_session_plan`**: approach `standard | affect_bridge | deep_memory | lbl | group | self_guided`, duration 30-360 min, screening level. Produces phases with timings, steps, scripts (original wording, framed as imagery), question banks, consent statement, documentation template. The default `screening_level` is `unscreened` (the plan opens with a warning to run `screen_client` first); red returns a referral, not a plan.
* **`analyze_question`**: scores a practitioner's question for leading wording (yes/no openers, naming eras/roles/trauma, tag questions, presuppositions) and suggests neutral alternatives.
* **`check_era_plausibility`**: scans a regression description for anachronisms using 72 rules with region-specific earliest dates (potato, tomato, chilli, tea, coffee, forks, paper, printing, gunpowder, railways in India 1853, AD/BC dating, ...). Exemptions (e.g. potatoes in the Andes) are respected.
* **`build_verification_plan`**: turns a regression story into a freeze list of specific vs vague details, base-rate warnings for common names, where to search (people, places, dates, roles, death events, objects, language; India/Europe/Americas archives), a 7-step blind protocol and pitfalls. It searches nothing itself.
* **`assess_claim`**: transparent 0-100 checklist of evidential quality (recorded before verification, specific verified details, misses counted, independent investigator, prior contact/exposure, leading questions, hypnosis, anachronisms). It rates the quality of evidence, not whether reincarnation is true.
* **`population_history`**: world population (low/high/mid) for any year from 10,000 BCE to 2022, ratio to today and the standard replies to the "where do the souls come from?" objection.
* **`astro_past_life_indicators`**: traditional Jyotish / Western readings for placements you supply (Ketu or Rahu house, south-node sign, planets by house). Lore only: it does not compute charts, and the entry states that controlled tests of astrologers found chance-level results (Carlson 1985).

## Research basis
Built from web research plus the literature below (verified against the sources where numbers are quoted):
* Children's cases: Tucker, "Children's reports of past-life memories: a review", *EXPLORE* 4(4), 2008 (2,500+ cases; mean onset 35 months; median interval 16 months; 70% unnatural deaths; American-case figures); Stevenson's books; Pasricha, Keil, Tucker & Stevenson 2005 (birthmarks); Moraes et al. 2021 scoping review; criticisms (Psi Encyclopedia; Andrade 2017; Brody 1979; Sudduth 2021 and Tucker's 2022 reply on James Leininger).
* Experimental/sceptical: Spanos et al. 1991; Spanos, Burgess & Burgess 1994; Meyersburg et al. 2009; Peters et al.; Garry et al. 1996; Loftus & Pickrell 1995; Nash 1987; Lynn et al. 2020; Gruzelier 2006; Bollinger 2018 (hypnosis adverse events: 0% serious, 0.47% other in registered trials).
* History and cases: Bridey Murphy (Bernstein 1956; Gravitz 2002; Denver Public Library; press investigations), Flournoy 1900, Bloxham tapes (Harris), Wambach 1978 (secondary sources disagree on exact percentages, and the entry says so).
* Hypnosis and memory science: Jiang et al. 2017 and Hoeft et al. 2012 (fMRI), hypnosis theories and scales, Brown & Murphy 1989 and Marsh & Bower 1993 (cryptomnesia experiments), Loftus & Palmer 1974, Schacter 2001.
* Cases and xenoglossy: Psi Encyclopedia case articles (Imad Elawar, Swarnlata Mishra, Jasbir Lal Jat, Ryan Hammons, Cameron Macauley, Gretchen Gottlieb), Thomason 1987/1995 and Samarin 1976 on xenoglossy.
* Traditions: Visuddhimagga ch. XIII on recollecting past lives; the Dalai Lama's statement of 2 July 2025 on succession; Yoga Sutra 3.18, Pali canon, Jain, Greek, Kabbalistic, Druze, Spiritist, Tibetan and indigenous sources (scholarly overviews).
* Belief surveys: Pew 2009, 2018, 2021, 2023, 2025.
* Helplines (India): Tele-MANAS 14416 / 1800-891-4416, KIRAN 1800-599-0019, emergency 112; US 988; UK Samaritans 116 123. Verify locally.

Where sources disagree (Wambach's decimals, Bridey Murphy biographical details, Pew figures by year) the entries say so instead of picking one.

## Design notes
* `pl_kb.py`: Entry registry, BM25-style search with title/tag weighting, light stemming, synonyms (e.g. `plr`, `lbl`, `qhht`), category weights and alias resolution. Unknown names return `did_you_mean` suggestions, never a guess.
* Data modules: `pl_history, pl_traditions, pl_methods, pl_science, pl_safety, pl_eras, pl_themes, pl_astro, pl_misc`. Logic: `pl_logic.py`. Server: `pl_server.py` (every tool read-only and idempotent, exceptions become `{"error": ...}`).
* Scripts and question banks are original wording, deliberately framed as imagery with an explicit "or nothing at all" option; a test checks they never assert "you were / a past life".

## Tests
```
python -m pytest mcp/pastlife/test -q          # 100 tests: data integrity, search golden set, screening, planner, analyser, anachronisms, claims, astro
python mcp/pastlife/test/try_client.py         # real MCP client over stdio: lists tools, calls all 36
python mcp/pastlife/test/try_http.py           # starts --http on a spare port and calls tools over streamable HTTP
python mcp/pastlife/test/try_prompts.py        # lists and fetches the prompts and resources
```

## Limits
* Rule-based keyword scanning (`check_era_plausibility`) can false-positive on words with other senses ("pilot", "tea", "sugar"); output says to check flagged items by hand.
* Era sketches are broad; regional detail varies a great deal.
* The screening list is a sensible default, not a clinical instrument.
* No chart computation (use the Jyotish MCP servers for placements), no live web lookups.
