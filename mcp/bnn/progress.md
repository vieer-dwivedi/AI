# BNN: research log and progress

Status: **MCP server built and tested (39 tools). No agent yet (waiting for the go-ahead).**

## Research performed (2026-12-02)

Searched and read the following. Tier = how much the server trusts it (see Readme).

| # | Source | Tier | Used for |
|---|---|---|---|
| S1 | R.G. Rao, *Jyotish Bhrigu Nandi Nadi*, full text on archive.org | A | Method (five factors), Jupiter-first-round ordering, Ketu pilgrimage rule, worked charts 1, 15 etc. used as fixtures |
| S2 | "Basic Rules of Bhrigu Nadi" (Saptarishis-derived, PDFCoffee) | B | Friend/enemy table, kartari on 2nd/12th, 7th maraka, one-friend rule, exaltation/debilitation with neighbours, node-axis separation, relation-to-karaka list |
| S3 | H.N. Subramanya, *The Confluence of Nadi Astrology and Parashara* | B | Strength order 1-5-9, 7, 3-11, 2-12; "moving toward Ketu" reading |
| S4 | AstroIndus (sutras, marriage timing, how to read) | C | Percent hierarchy 100/75/50/25/15, male/female marriage sutras, 7-step method |
| S5 | AstroSight BNN techniques | C | Cross-checked; mixes in dasha, so little used |
| S6 | Selva Ganesh, planetary degrees (Saptarishis) | B | Degree school: near nodes, near Jupiter, axis midpoint |
| S7 | Udemy course descriptions | C | Jupiter/Saturn progression, bandhana, double transit (blurbs only) |
| S8-S9 | Sitharsa rules index, Lakshmi Varaha page | C | Confirms: no dasha, timing by gochar of Jupiter, Saturn, Rahu, Ketu |
| S10 | Scribd "Essence of Nadi" | C | Retro Jupiter, sign behind as 2nd (low confidence) |
| S11 | Bhrigu Bindu notes | C | Rahu-to-Moon midpoint formula |
| S12 | Vakri grahas (general) | B | Retrograde convention |

### Key findings that shaped the design

1. **It is a planet-centric system**: houses are counted from the planet studied. Hence every tool works on sign positions and relation numbers, and a chart can be given as signs only (Rao's charts are).
2. **Two orders of strength** exist (percent hierarchy vs "check 2nd, 12th, 7th first"). Both are implemented as `weights` profiles.
3. **Two friend/enemy conventions**: the Basic Rules table and the Parashari table. Rao's own charts follow a Parashari-like one for Jupiter/Venus. Both implemented.
4. **Marriage has three karaka readings** (Rao: Venus; Basic Rules: Venus wife / Mars husband; AstroIndus: Jupiter-Venus / Venus-Mars). Shown separately, none ranked.
5. **Timing is transit-only**; the server adds real ephemeris windows (Jupiter, Saturn, Rahu, Ketu, Mars) and a chart-only mean-motion estimate for manual charts.
6. Rao is **internally inconsistent** in places (sibling counts in charts 1 and 8; ages of events approximate). Such rules are tagged `S1x` (example-derived) and labelled heuristic.
7. **Bhrigu Bindu** (Rahu-to-Moon midpoint) is a separate Bhrigu concept used in transit work; included as a tool.

## Round 2 research (children / career / health follow-up)

Read: the AstroSight profession-combinations page (full), the Zenodo paper "Profession from Saturn in Nadi method" (abstract only: the PDF is blocked for automated access, so it was not worked around), exoticindia book blurbs, Udemy course outlines, and the Rao intro list again.

Findings:

1. **Rao's own five-point list is confirmed** from several independent quotations: Jupiter for births of children, Mercury for education, Saturn for profession, Venus for marriages, Jupiter's transit over Ketu's sign for pilgrimage. These are tier A and were already implemented.
2. **Many commercial "BNN" pages are not BNN.** The AstroSight page builds its method on the 10th house and lord, D10, Atmakaraka/Darakaraka, Raja/Dhana yogas, Pancha Mahapurusha and dasha, and quotes accuracy bands (60-80%, 20-40%, ...) with no source. That contradicts Rao's planet-centric, no-dasha method. Decision: **not imported**. Recorded as source S13 (tier C, with an explicit "none of that is imported" note) and as school differences DIFF-11 (shared-lordship "zodiacal axes", not found in Rao or lineage notes) and DIFF-12 (houses/D10/dasha blended in). The agent should treat web claims like these as another method.
3. Only the Saturn-pair profession table from that page was kept, as **extra tier C notes** (`extra_tier_c_note` in `bnn_conjunction_themes`), because it matches the karakatwas. They never replace a tier A/B note (tested).
4. The Udemy outlines list Venus-Rahu, Venus-Ketu and Saturn-Rahu/Ketu pairs under income, profession, health, spirituality and cinema. Only topic lists were available, so those are recorded as "taught, no rule text read" and not turned into rules.

Added:

* `bnn_body_signatures`: body areas by karakatwa plus which planets are strained by the Basic Rules (enemy kartari, enemy in the 7th, debilitated among enemies). Descriptive; states it is not a diagnosis or medical advice. (This closes the open "no health module" item in a deliberately limited way; no illness prediction.)
* Sources S13, S14; school differences DIFF-11, DIFF-12.

Operational note: the MCP file/command connector dropped a few times on commands longer than about 40 s (the full test run takes 30-70 s depending on machine load). Run the suites one by one if `run_all.py` is cut off.

## Round 3: robustness pass

Added `test/test_robustness.py` (seeded random charts and birth data). It found **one real bug**: with ayanamsa `TRUE_CITRA` and `node="true"`, Swiss Ephemeris raised "jd -0.001 outside Moshier planet range" (the star-based ayanamsa clashes with the true-node calculation when no data files are installed). Fix: the true node is computed tropically and the ayanamsa subtracted in `bnn_astro.node_lon_speed` (used by chart building and the transit engine). It agrees with Swiss Ephemeris's own sidereal true node to 0.002 degrees (nutation handling), irrelevant at sign level. Regression tests cover all 6 ayanamsas x 2 node types.

Also cleaned up: a deprecated `datetime.utcnow()` and a convoluted younger-sibling filter (behavior unchanged; the Rao chart 1 sibling counts still pass).

## Decisions

* **Facts, not verdicts.** Each finding has `polarity` (support / damage / caution / info) saying which way the stated rule points. No probabilities, no remedies.
* **No longevity module**, by design and by test.
* **Rule register** (`bnn_data.RULES`, 52 rules, 15 sources, 12 documented school differences) with source id and tier; a test checks every rule points to a real tool and every rule id emitted by any tool exists in the register.
* **Sign-level readings never use Lagna.** Lagna is returned only as reference when latitude/longitude are given.
* **Nodes**: always retrograde; Ketu is Rahu + 180. Mean node default (matches Drik-style ingress dates); true node optional.
* **Degrees optional**: relations are sign-level; degrees only refine order within a sign, exact crossings, node-degree notes and the Bhrigu Bindu.

## Verification done

* 281 automated checks (99 data/rules, 74 ephemeris/time, 89 server tools, 9 real-client protocol, 10 randomized robustness), all passing; run with `python mcp/bnn/test/run_all.py`.
* Rao chart 1 reproduced: Mercury-Venus exchange; Jupiter's order of contacts Mars, Rahu, Sun/Venus, Mercury/Saturn; Moon and Ketu behind Jupiter (elder sister); five younger brothers and one sister; Jupiter meets Venus at about 7, 19, 31 (marriage near 30), 43, 55. Chart 15: Mars-Saturn exchange, Saturn 7th from Jupiter, nothing behind Jupiter (eldest).
* Ingress dates match known Lahiri ingresses (see Readme). Exact crossings round-trip to within 0.01 degree.
* Stdio and streamable-HTTP (port 8004) verified with the MCP Python client.

## Known limits / open items

* Only two Rao charts are in the regression corpus (those whose planet positions are stated clearly in words). Adding more needs careful transcription from the book's chart diagrams.
* The source pages for children, career and health from commercial sites were not read in full (only search excerpts); those event modules rely mostly on Rao's worked-chart comments (`S1x`) and the Basic Rules. No health module was built (BNN texts give body-part karakatwas only; they are in `bnn_karakatwas`).
* Double transit and bandhana criteria come from course blurbs (tier C); exact teacher criteria are not published in what was read.
* Node aspect variants (5-7-9 / 12th) are not coded (DIFF-5).
* Planet-specific transit planet set is Jupiter, Saturn, Rahu, Ketu, Mars. Sun, Mercury, Venus, Moon transits are not offered.

## For the agent (when asked to start)

Suggested contract for the agent, not built yet:

1. Ask for birth data (date, time, place/timezone, gender) or sign positions; if time is uncertain, call `bnn_sign_sensitivity` and say which readings depend on fragile planets.
2. Follow `bnn_reading_method`; always quote rule ids, source tier and any school option used.
3. Present windows as "times when a stated rule is true", never as forecasts; mention conflicts from `bnn_school_differences` when they affect the answer.
4. Refuse longevity/death-date questions; point to the scope note.
5. Never combine dasha with these results unless the caller asks and states that it is a different system.
