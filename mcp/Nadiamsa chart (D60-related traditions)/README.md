# Nadiamsa chart (D60-related traditions)

MCP server for the **Nadiamsa (D150, Chandra-Kala-Amsa)** and **Ardha-Nadiamsa (D300)**, built beside the **D60 Shashtiamsa**
(the finest varga of BPHS) and every placement tradition found in the literature. 17 tools, Swiss Ephemeris, 124 tests.

## Run

```bash
# from /workspaces/AI  (run as a script, not `python -m`, so the folder name `mcp` does not shadow the MCP SDK)
python "mcp/Nadiamsa chart (D60-related traditions)/main.py" --http          # http://127.0.0.1:8030/mcp
python "mcp/Nadiamsa chart (D60-related traditions)/main.py"                 # stdio
# env: NADIAMSA_MCP_HOST / NADIAMSA_MCP_PORT.  --host 0.0.0.0 has no authentication.

cd "mcp/Nadiamsa chart (D60-related traditions)" && python -m pytest tests -q   # 124 tests
```
Needs `mcp`, `pyswisseph`, `pydantic`, `pytest` (already in the project's environment).

## What is computed

| Layer | Definition |
|---|---|
| **Uniform nadiamsa** | 150 parts of 12' (0.2°), ~48 s of Lagna time |
| **Chandra Kala Nadi (non-uniform)** | superimpose the boundaries of the 16 Parashari vargas: 285 divisions, 135 repeats, **exactly 150** parts of 1'40" to 30'. Derived with exact fractions, not typed in |
| **Nadi number & name** | movable 1→150; fixed 150→1 (from the sign's end); dual 76→150 then 1→75 (from the middle); 150 Chandra Kala Nadi names |
| **Purva / Uttara, eighth** | halves and the 1/8 sub-parts (Satyacharya) in counting direction |
| **D300 Ardha-Nadiamsa** | 6' parts; nine grahas in weekday order, 100 each across a movable-fixed-dual triplet |
| **D60** | BPHS name/nature/D60 sign, and how many nadiamsas share that D60 part (every D60 boundary is a nadiamsa boundary) |
| **D150 sign charts** | 8 placement rules, on uniform or non-uniform parts, houses counted from the D150 Lagna |

### Traditions (tool `nadiamsa_traditions`)
`rayudu` (the only rule published with a method and worked chart), `odd_even` (odd from Aries / even back from Pisces; = Somanatha "alternate"),
`self` (count from the sign itself, the BPHS D60 principle), `navamsa_style`, `panchamsa_style`, `aries` (JHora custom-D-N start options),
`cyclic`, `cyclic_even_reversed` (Parivritti rules extended to D150, **experimental**), `self_even_reversed` (D60 even-sign reversal carried to D150, derived). Each carries its status: documented / family-option / derived-extension.

## Tools
`nadiamsa_guide`, `nadiamsa_traditions`, `nadiamsa_of_point`, `get_nadiamsa_chart`, `get_d60_nadiamsa_chart`, `get_ardha_nadiamsa`,
`compare_nadiamsa_traditions`, `get_nadi_table`, `find_nadi`, `get_d60_nadiamsa_map`, `get_house_cusp_nadis`,
`get_birth_time_sensitivity` (exact seconds before/after birth time at which the Lagna changes rasi/D60/nadi/D300 part), `get_rectification_slots` (every consecutive Lagna nadiamsa slot in a window with local clock times, nadi, D60 and D150 Lagna sign: the candidates to test against life events), `get_d60_traditions` (BPHS / even-signs-reversed / literal-from-Aries D60, D60 lords, recension notes), `get_karaka_nadiamsa` (Jaimini 7/8 chara karakas with nadi, D60, D300, D150), `get_special_lagna_nadiamsa` (Bhava, Hora, Ghati and Chandra lagna, BPHS ch.4), `compare_births` (twins).

Birth data: `date`, `time` (HH:MM[:SS]), `latitude`, `longitude`, `timezone` (IANA) or `utc_offset`; 13 ayanamsas; mean/true node.
Or `manual_longitudes` (sidereal degrees) to analyse an existing chart.

## Verification (how it was tested)
* 150 parts reproduced from the sixteen vargas; same result for equal or Parashari-unequal Trimshamsa; min 1'40", max 30', per-degree counts 2/6/14/6/2 as printed.
* Compared with the published KAS/C.S. Patel boundary table: 147 of 150 match to 3"; the 3 differences are printing errors there (see `errata_found_while_verifying`).
* All 150 names compared with the KAS table (spelling-insensitive); numbering bijections and the triplet identity.
* **Rayudu's 12 worked placements and his complete example chart reproduce exactly**, including his reading (Saturn+Mercury in the 10th).
* Web-calculator examples (Taurus 15°23'45" → nadi 77 / Scorpio; Cancer 12°15'30" → nadi 62 / Aquarius); KAS example (Scorpio 25°44' → nadi 20 Mala).
* D60 names, benefic/malefic table and `self`-rule signs cross-checked against the sibling `shodasha` server over 1,500 random longitudes.
* BPHS special-lagna worked example (Sun 132 deg at sunrise, birth 12 gh 30 vi): Bhava 207 deg, Hora 282 deg reproduced; sunrise checked for Mumbai, pre-dawn births, three conventions and polar day.
* D60: even-reversed variant proved equal to the D150 `self_even_reversed` rule at 60 parts; recension conflicts (#16, #26, #27 nature; #36, #41 disputed; alternative names) surface as `recension_notes`.
* Ephemeris: Sun at J2000 (Lahiri) 256.52°; all 13 ayanamsas × mean/true node; house cusps in 9 systems; Lagna boundary times verified independently
  at ±0.05 s with a separate ascendant computation; finer divisions never change later than coarser ones.
* 150 random births (lat -66..66, years 1850-2099, all ayanamsas/nodes) through every tool with no failures; 100,000-point fuzz of the core; daylight-saving gaps/overlaps are flagged in `meta.notes`.
* Full MCP protocol test over stdio (every tool + error paths) and a live streamable-http check.

## Honest limits
* **No per-nadi predictive text is shipped.** Deva Keralam (Santhanam 2004, vols 2-3) lists Lagna-nadiamsa effects by ascendant class, nadiamsa name and Purva/Uttara half; the Lagna row returns exactly that lookup key (`deva_keralam_lookup_key`), but the translated text is copyrighted and not reproduced. Name, number, bounds and D60/D300 context are returned for use with the printed Nadi texts.
* The classics give nadi names/numbers, **not a rule for the D150 sign chart**; the placement rules differ by author. Use `compare_nadiamsa_traditions` to see how much the choice matters.
* Ardha-nadiamsa rulership: movable/fixed starts are from the source text (two orderings fit the fixed wording, selectable via `fixed_reading`); the dual start is inferred from the 100-each rule.
* JHora's alternative name sets (C.G. Rajan) are not reproduced; other spellings are in `NAME_VARIANTS`.
* A nadiamsa lasts seconds to ~a minute of Lagna time: results for the Lagna and Moon are only as good as the birth time (use `get_birth_time_sensitivity`).
* Built-in Moshier ephemeris is used unless Swiss Ephemeris files are found (`SE_EPHE_PATH` or `/usr/share/ephe`), accurate to ~1" for planets.

Sources are listed in `nadi_guide.py` (`nadiamsa_guide` topic `sources`).
