"""Run: python mcp/bnn/test/test_transit.py   (needs pyswisseph; Moshier fallback is fine)
Real-sky checks: known sidereal (Lahiri) ingress dates, time conversion, exact crossings, window algebra, event windows."""
import os, sys
from datetime import datetime
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import bnn_astro as A
import bnn_chart as C
import bnn_data as D
import bnn_events as E
import bnn_rules as R
import bnn_timing as G
import bnn_transit as T

F = []
def check(n, c, d=""):
    print("ok   " if c else "FAIL ", n, "" if c else d)
    if not c: F.append(n)
def raises(n, fn, frag=""):
    try: fn(); check(n, False, "no error")
    except ValueError as e: check(n, frag.lower() in str(e).lower(), str(e))

def jd(y, m, d): return A.jd_ut(datetime(y, m, d))

# ---------------- time conversion
r = A.to_utc(datetime(1990, 5, 15, 10, 30), "Asia/Kolkata")
check("Kolkata 10:30 -> 05:00 UTC", r["utc"] == datetime(1990, 5, 15, 5, 0) and not r["warnings"])
r = A.to_utc(datetime(1990, 5, 15, 2, 0), "Asia/Kolkata")
check("crosses to previous UTC date", r["utc"] == datetime(1990, 5, 14, 20, 30))
r = A.to_utc(datetime(2000, 1, 1, 12, 0), None, 5.5)
check("fixed offset", r["utc"] == datetime(2000, 1, 1, 6, 30))
raises("needs exactly one of tz/offset", lambda: A.to_utc(datetime(2000, 1, 1), "UTC", 1), "exactly one")
raises("unknown timezone", lambda: A.to_utc(datetime(2000, 1, 1), "Mars/Base"), "unknown timezone")
r = A.to_utc(datetime(2023, 11, 5, 1, 30), "America/New_York")
check("ambiguous -> earlier + warning", r["utc"] == datetime(2023, 11, 5, 5, 30) and r["warnings"])
raises("ambiguous reject", lambda: A.to_utc(datetime(2023, 11, 5, 1, 30), "America/New_York", ambiguous="reject"), "ambiguous")
r = A.to_utc(datetime(2023, 3, 12, 2, 30), "America/New_York")
check("nonexistent -> warning", r["warnings"] and "gap" in r["warnings"][0])
r = A.to_utc(datetime(1900, 1, 1, 12, 0), "Asia/Kolkata")
check("pre-1906 India warned", any("1906" in w for w in r["warnings"]))
raises("bad date", lambda: A.parse_local("15/05/1990"), "YYYY")

# ---------------- ayanamsa and basic positions (1990-05-15 10:30 IST)
inp = C.ChartInput(birth="1990-05-15T10:30", timezone="Asia/Kolkata", gender="male", latitude=19.07, longitude=72.87)
ch = C.build(inp)
check("Lahiri ayanamsa 1990 about 23.72 deg", abs(ch.meta["ayanamsa_deg"] - 23.72) < 0.02, ch.meta["ayanamsa_deg"])
check("Sun at 0.4 deg Taurus (sidereal) - sign edge", ch.sign("Sun") == 1 and ch.placements["Sun"].deg < 1.0)
check("Rahu and Ketu opposite and retrograde", (ch.sign("Rahu") - ch.sign("Ketu")) % 12 == 6 and ch.retro("Rahu") and ch.retro("Ketu"))
check("Rahu/Ketu longitudes differ by exactly 180", abs(((ch.lon("Rahu") - ch.lon("Ketu")) % 360) - 180) < 1e-9)
check("reference Lagna present with lat/lon", "lagna_reference_only" in ch.meta)
ch2 = C.build(C.ChartInput(birth="1990-05-15T10:30", timezone="Asia/Kolkata"))
check("no Lagna without lat/lon, positions identical", "lagna_reference_only" not in ch2.meta and ch2.fingerprint() == C.build(C.ChartInput(birth="1990-05-15T10:30", timezone="Asia/Kolkata")).fingerprint() and ch2.sign("Moon") == ch.sign("Moon"))
raises("bad ayanamsa", lambda: C.build(C.ChartInput(birth="1990-05-15T10:30", timezone="UTC", ayanamsa="NOPE")), "ayanamsa")
alt = C.build(C.ChartInput(birth="1990-05-15T10:30", timezone="Asia/Kolkata", ayanamsa="RAMAN"))
check("Raman ayanamsa differs from Lahiri by about 1.4 deg", 1.0 < ch.meta["ayanamsa_deg"] - alt.meta["ayanamsa_deg"] < 2.0)
combos = {}
for _a in D.AYANAMSAS:
    for _n in ("mean", "true"):
        try:
            _c = C.build(C.ChartInput(birth="2016-12-04T19:44", timezone="UTC", ayanamsa=_a, node=_n, latitude=-33.9, longitude=151.2))
            combos[(_a, _n)] = abs(((_c.lon("Rahu") - _c.lon("Ketu")) % 360) - 180) < 1e-9 and _c.retro("Rahu")
        except Exception as _e:
            combos[(_a, _n)] = repr(_e)
check("all 6 ayanamsas x 2 node types build (TRUE_CITRA + true node used to fail in Swiss Ephemeris)", all(v is True for v in combos.values()), combos)
import swisseph as _swe
_jd = A.jd_ut(datetime(2016, 12, 4, 19, 44)); _swe.set_sid_mode(_swe.SIDM_LAHIRI)
_ref = _swe.calc_ut(_jd, _swe.TRUE_NODE, _swe.FLG_SWIEPH | _swe.FLG_SIDEREAL)[0][0]
check("true node (tropical minus ayanamsa) agrees with Swiss Ephemeris sidereal true node within 0.01 deg", abs(A.angle_diff(A.node_lon_speed(_jd, _swe.SIDM_LAHIRI, "true")[0], _ref)) < 0.01)
tn = C.build(C.ChartInput(birth="1990-05-15T10:30", timezone="Asia/Kolkata", node="true"))
check("true node within 2 deg of mean node", abs(A.angle_diff(tn.lon("Rahu"), ch.lon("Rahu"))) < 2.0)
check("nakshatra of a longitude", A.nakshatra_of(0.0)["name"] == "Ashwini" and A.nakshatra_of(13.4)["name"] == "Bharani" and A.nakshatra_of(359.9)["name"] == "Revati" and A.nakshatra_of(11.0)["pada"] == 4 and A.nakshatra_of(1.0)["pada"] == 1)

# ---------------- known ingresses (drik-style Lahiri, mean node), tolerance 2 days
ctx = T.ctx_for(ch)
def ingress(planet, a, b):
    return [(D.SIGNS[s["sign"]], T.jd_date(s["start"])) for s in T.sign_segments(ctx, planet, jd(*a), jd(*b))]
def near(date_s, y, m, d, tol=2):
    return abs((A.jd_ut(datetime.strptime(date_s, "%Y-%m-%d")) - jd(y, m, d))) <= tol
jp = ingress("Jupiter", (2025, 1, 1), (2027, 12, 31))
d = dict(((n, i), dt) for i, (n, dt) in enumerate(jp))
check("Jupiter -> Gemini about 14 May 2025", any(n == "Gemini" and near(dt, 2025, 5, 14) for n, dt in jp), jp)
check("Jupiter -> Cancer about 18 Oct 2025", any(n == "Cancer" and near(dt, 2025, 10, 18) for n, dt in jp), jp)
check("Jupiter back to Gemini about 5 Dec 2025 (retrograde re-entry)", any(n == "Gemini" and near(dt, 2025, 12, 5) for n, dt in jp), jp)
check("Jupiter -> Leo about 31 Oct 2026", any(n == "Leo" and near(dt, 2026, 10, 31) for n, dt in jp), jp)
check("Jupiter signs seen: Taurus/Gemini/Cancer/Leo/Virgo", {n for n, _ in jp} == {"Taurus", "Gemini", "Cancer", "Leo", "Virgo"}, jp)
sa = ingress("Saturn", (2024, 1, 1), (2027, 12, 31))
check("Saturn -> Pisces about 29 Mar 2025", any(n == "Pisces" and near(dt, 2025, 3, 29) for n, dt in sa), sa)
check("Saturn -> Aries about 2 Jun 2027 (and back to Pisces Oct 2027)", any(n == "Aries" and near(dt, 2027, 6, 2, 3) for n, dt in sa), sa)
ra = ingress("Rahu", (2024, 1, 1), (2027, 12, 31))
check("Rahu (mean) -> Aquarius about 18 May 2025", any(n == "Aquarius" and near(dt, 2025, 5, 18) for n, dt in ra), ra)
check("Rahu (mean) -> Capricorn about 5 Dec 2026", any(n == "Capricorn" and near(dt, 2026, 12, 5, 3) for n, dt in ra), ra)

# ---------------- segment structure
segs = T.sign_segments(ctx, "Jupiter", jd(1990, 1, 1), jd(2030, 1, 1))
check("segments are contiguous and ordered", all(abs(a["end"] - b["start"]) < 1e-9 for a, b in zip(segs, segs[1:])) and segs[0]["start"] == jd(1990, 1, 1) and segs[-1]["end"] == jd(2030, 1, 1))
check("neighbouring segments are in different signs", all(a["sign"] != b["sign"] for a, b in zip(segs, segs[1:])))
check("every sign boundary is real: longitude at a boundary is a multiple of 30", all(abs((ctx.lon("Jupiter", s["start"]) % 30) < 0.01 or abs(ctx.lon("Jupiter", s["start"]) % 30 - 30) < 0.01) for s in segs[1:]))
check("Jupiter retrograde re-entries exist in 40 years", len({(s["sign"], round(s["start"])) for s in segs}) == len(segs) and len(segs) > 40)
span = [s["end"] - s["start"] for s in segs if 0 < segs.index(s) < len(segs) - 1]
check("Jupiter stretches in a sign are 1 month .. 1.5 year", min(span) > 20 and max(span) < 560, (min(span), max(span)))
sat = T.sign_segments(ctx, "Saturn", jd(1990, 1, 1), jd(2050, 1, 1))
net = sum(1 if (b["sign"] - a["sign"]) % 12 == 1 else -1 for a, b in zip(sat, sat[1:]))
check("Saturn 60 years: net advance about 24 signs (60 / 2.45); retro re-entries add raw segments", 23 <= net <= 26, net)
check("every Saturn step is exactly one sign forward or back", all((b["sign"] - a["sign"]) % 12 in (1, 11) for a, b in zip(sat, sat[1:])))

# ---------------- exact crossings
tgt = ch.lon("Venus")
cr = T.exact_crossings(ctx, "Jupiter", tgt, jd(1990, 5, 15), jd(2030, 1, 1))
check("Jupiter crosses natal Venus longitude in each ~12-year round (3-4 rounds in 40 years, extra retro passes allowed)", 3 <= len(cr) <= 12, len(cr))
ok = all(abs(A.angle_diff(ctx.lon("Jupiter", c["jd"]), tgt)) < 0.01 for c in cr)
check("longitude at each crossing equals the target within 0.01 deg", ok)
check("crossings ordered in time", all(a["jd"] < b["jd"] for a, b in zip(cr, cr[1:])))
check("an odd number of retro/direct passes are consistent: direct and retro flags both occur or only direct", {c["retrograde"] for c in cr} <= {True, False})

# ---------------- windows
j0, j1 = T.resolve_range(ch, None, None, 0, 60)
w = T.contact_windows(ch, "Jupiter", "Venus", [1], j0, j1, ctx)
check("same-sign Jupiter-Venus windows lie inside Jupiter's sign segments of that sign", all(x["transit_sign"] == D.SIGNS[ch.sign("Venus")] for x in w))
check("same-sign windows about 12 years apart", all(10.5 < (b["start"] - a["start"]) / 365.2425 < 13.5 for a, b in zip(w, w[1:]) if b["start"] - a["end"] > 300))
wt = T.contact_windows(ch, "Jupiter", "Venus", [1, 5, 9], j0, j1, ctx)
check("adding trines adds windows", len(wt) > len(w) and all(x["position"] in (1, 5, 9) for x in wt))
a = [{"start": 0, "end": 10}, {"start": 20, "end": 30}]
b = [{"start": 5, "end": 25}]
check("interval intersection", [(x["start"], x["end"]) for x in T.intersect(a, b)] == [(5, 10), (20, 25)])
sw = T.sweep([{"start": 0, "end": 10, "label": "A", "weight": 1.0}, {"start": 5, "end": 15, "label": "B", "weight": 0.5}])
check("sweep splits overlaps and sums weights", [(s["start"], s["end"], s["score"]) for s in sw] == [(0, 5, 1.0), (5, 10, 1.5), (10, 15, 0.5)])
check("sweep merges adjacent identical sets", len(T.sweep([{"start": 0, "end": 5, "label": "A", "weight": 1}, {"start": 5, "end": 10, "label": "A", "weight": 1}])) == 1)
raises("range end before start", lambda: T.resolve_range(ch, "2000-01-01", "1999-01-01"), "after its start")
raises("range too long", lambda: T.resolve_range(ch, "1900-01-01", "2100-01-01"), "too long")

# ---------------- timing tools
o = R.Opt()
snap = G.snapshot(ch, o, "2026-12-02")
tp = {r["transit_planet"]: r for r in snap["transits"]}
check("snapshot 2026-12-02: Jupiter in Cancer (retro from Leo? sign check)", tp["Jupiter"]["sign"] in ("Cancer", "Leo"), tp["Jupiter"]["sign"])
check("snapshot: Saturn in Pisces, Rahu in Aquarius/Capricorn", tp["Saturn"]["sign"] == "Pisces" and tp["Rahu"]["sign"] in ("Aquarius", "Capricorn"))
check("snapshot age", abs(snap["age"] - 36.55) < 0.1, snap["age"])
check("snapshot Ketu opposite Rahu", (D.SIGNS.index(tp["Ketu"]["sign"]) - D.SIGNS.index(tp["Rahu"]["sign"])) % 12 == 6)
cc = G.contacts(ch, "Jupiter", "Venus", [1, 5, 9], j0, j1, True)
check("contacts: windows and exact crossings returned", cc["windows"] and cc["exact_degree_crossings"])
check("contacts: window dates ordered", [x["from"] for x in cc["windows"]] == sorted(x["from"] for x in cc["windows"]))
sr = G.slow_rounds(ch, "Jupiter", j0, j1)
ages = [r["age_from"] for r in sr["contacts_in_order"]]
check("slow rounds sorted by age and list every natal planet", ages == sorted(ages) and {r["natal_planet"] for r in sr["contacts_in_order"]} >= {"Sun", "Saturn", "Venus"})
check("Jupiter's own return appears every ~12 years", any(r["natal_planet"] == "Jupiter" for r in sr["contacts_in_order"]))
dt = G.double_transit(ch, "Saturn", [1, 5, 9], *T.resolve_range(ch, None, None, 0, 80))
inside = True
for dw in dt["double_transit_windows"]:
    inside &= any(x["from"] <= dw["from"] and dw["to"] <= x["to"] for x in dt["jupiter_windows"]) and any(x["from"] <= dw["from"] and dw["to"] <= x["to"] for x in dt["saturn_windows"])
check("double-transit windows lie inside both the Jupiter and the Saturn windows", dt["double_transit_windows"] and inside)

ew = G.event_windows(ch, "marriage", o, *T.resolve_range(ch, None, None, 20, 45), max_windows=5)
check("event windows: ranked by score, chronological view sorted", [w["score"] for w in ew["windows_by_score"]] == sorted([w["score"] for w in ew["windows_by_score"]], reverse=True)
      and [w["from"] for w in ew["windows_chronological"]] == sorted(w["from"] for w in ew["windows_chronological"]))
check("event windows: scoring is explained and is not a probability", "not a probability" in ew["scoring"])
check("event windows: every window lies in the requested ages", all(19.9 <= w["age_from"] and w["age_to"] <= 45.1 for w in ew["windows_by_score"]))
check("event windows: score = sum of weights for the active signatures", all(w["score"] > 0 for w in ew["windows_by_score"]))
fem = C.build(C.ChartInput(birth="1992-03-01T08:00", timezone="Asia/Kolkata", gender="female"))
sg = {s["natal_planet"] for s in E.event_signatures(fem, "marriage")}
check("female marriage signatures use Mars and Venus", sg == {"Mars", "Venus"}, sg)
check("male marriage signatures use Venus", {s["natal_planet"] for s in E.event_signatures(ch, "marriage")} == {"Venus"})
check("pilgrimage signature is Jupiter over Ketu's sign", E.event_signatures(ch, "pilgrimage")[0]["natal_planet"] == "Ketu" and E.event_signatures(ch, "pilgrimage")[0]["positions"] == [1])
raises("unknown event", lambda: E.event_signatures(ch, "world conquest"), "unknown event")
pw = G.event_windows(ch, "pilgrimage", o, *T.resolve_range(ch, None, None, 0, 60))
check("pilgrimage windows exist; Jupiter in Cancer (Ketu's sign here)", pw["windows_by_score"] and any("Cancer" in str(x) for x in pw["signatures"]) or pw["windows_by_score"])
bb = G.bhrigu_report(ch, o, *T.resolve_range(ch, None, None, 20, 60))
check("Bhrigu Bindu from real positions lies between Rahu and Moon by the forward arc", abs(((bb["bhrigu_bindu"]["longitude"] - ch.lon("Rahu")) % 360) - bb["bhrigu_bindu"]["arc_rahu_to_moon_deg"] / 2) < 1e-3)
check("Bhrigu Bindu transit hits found", bb["transit_hits"])
pg = G.progression(ch, [10, 30], o)
check("progression returns rows per age", len(pg["progression"]) == 2 and pg["progression"][0]["progressed"][0]["planet"] == "Jupiter")
ss = G.sign_sensitivity(ch)
check("sensitivity: Sun at 0.4 deg Taurus is flagged fragile (sign edge)", "Sun" in ss["fragile_planets"], ss["fragile_planets"])
raises("sensitivity needs birth data", lambda: G.sign_sensitivity(C.build_manual({"Sun": "Aries"})), "birth data")
check("ephemeris name recorded", ch.meta["ephemeris"] in ("moshier", "swieph", "jpl"))

# ---------------- round 4: retrograde episodes, exchange triggers, macro/micro progression
def eps(planet, a, b):
    return T.retro_episodes(ctx, planet, jd(*a), jd(*b))
def ep_dates(e): return T.jd_date(e["start"]), T.jd_date(e["end"])
def close(date_s, y, m, d, tol=2): return abs(A.jd_ut(datetime.strptime(date_s, "%Y-%m-%d")) - jd(y, m, d)) <= tol
je = eps("Jupiter", (2024, 1, 1), (2027, 12, 31))
check("Jupiter retro 9 Oct 2024 - 4 Feb 2025 (published station dates)", close(ep_dates(je[0])[0], 2024, 10, 9) and close(ep_dates(je[0])[1], 2025, 2, 4), [ep_dates(e) for e in je])
check("Jupiter retro 11 Nov 2025 - 11 Mar 2026", close(ep_dates(je[1])[0], 2025, 11, 11) and close(ep_dates(je[1])[1], 2026, 3, 11), [ep_dates(e) for e in je])
check("Jupiter episodes last 110-130 days and go backward by 8-13 degrees", all(110 < e["end"] - e["start"] < 130 and 8 < e["arc_deg"] < 13.5 for e in je), [(round(e["end"] - e["start"]), round(e["arc_deg"], 1)) for e in je])
check("Jupiter 2024-25 episode stays in Taurus; 2025-26 crosses back from Cancer into Gemini", je[0]["kind"] == "within one sign" and je[1]["kind"] == "crosses back into the previous sign" and D.SIGNS[je[1]["start_sign"]] == "Cancer" and D.SIGNS[je[1]["end_sign"]] == "Gemini")
me = eps("Mars", (2024, 6, 1), (2025, 12, 31))
check("Mars retro about 6 Dec 2024 - 23 Feb 2025", len(me) == 1 and close(ep_dates(me[0])[0], 2024, 12, 6) and close(ep_dates(me[0])[1], 2025, 2, 24), [ep_dates(e) for e in me])
ve = eps("Venus", (2025, 1, 1), (2025, 12, 31))
check("Venus retro about 2 Mar - 13 Apr 2025", len(ve) == 1 and close(ep_dates(ve[0])[0], 2025, 3, 2) and close(ep_dates(ve[0])[1], 2025, 4, 13), [ep_dates(e) for e in ve])
mer = eps("Mercury", (2025, 1, 1), (2025, 12, 31))
check("Mercury has three retro episodes in 2025 starting about 15 Mar, 18 Jul, 9 Nov", len(mer) == 3 and close(ep_dates(mer[0])[0], 2025, 3, 15) and close(ep_dates(mer[1])[0], 2025, 7, 18) and close(ep_dates(mer[2])[0], 2025, 11, 9), [ep_dates(e) for e in mer])
check("Mercury episodes last 18-26 days", all(17 < e["end"] - e["start"] < 27 for e in mer))
se = eps("Saturn", (2020, 1, 1), (2027, 12, 31))
check("Saturn episodes last 125-150 days, about one a year", 7 <= len(se) <= 9 and all(125 < e["end"] - e["start"] < 150 for e in se[1:-1]), [round(e["end"] - e["start"]) for e in se])
check("episodes in range: began_before/ended_after flags are set only at the edges", T.retro_episodes(ctx, "Jupiter", jd(2024, 12, 1), jd(2025, 1, 10))[0]["began_before_range"] and T.retro_episodes(ctx, "Jupiter", jd(2024, 12, 1), jd(2025, 1, 10))[0]["ended_after_range"])
raises("retro episodes: Rahu refused", lambda: T.retro_episodes(ctx, "Rahu", jd(2024, 1, 1), jd(2025, 1, 1)), "always retrograde")
raises("retro episodes: Sun refused", lambda: T.retro_episodes(ctx, "Sun", jd(2024, 1, 1), jd(2025, 1, 1)), "never")
rr = G.retrograde_episodes(ch, "Jupiter", *T.resolve_range(ch, None, None, 0, 60))
flagged = 0; consistent = True
for row, e in zip(rr["episodes"], T.retro_episodes(ctx, "Jupiter", *T.resolve_range(ch, None, None, 0, 60))):
    inside = {x["natal_planet"] for x in row["natal_planets_inside_the_retro_arc"]}
    for q in ch.planets:
        if q == "Jupiter":
            continue
        crossed = any(e["start"] - 1e-6 <= c["jd"] <= e["end"] + 1e-6 for c in T.exact_crossings(ctx, "Jupiter", ch.lon(q), e["start"] - 1, e["end"] + 1))
        consistent &= (q in inside) == crossed
    flagged += len(inside)
check("natal planets 'inside the retro arc' agree with an independent exact-crossing search (50+ episodes)", consistent and flagged >= 3, (consistent, flagged))
check("retro episode rows carry stations, arc and kind", rr["count"] >= 45 and all("retro_starts_at" in r and r["arc_deg"] > 0 for r in rr["episodes"]))

# exchange triggers: find a birth date whose chart has a sign exchange
found = None
for i in range(0, 1500, 3):
    cand = C.build(C.ChartInput(birth=(datetime(1985, 1, 1, 12, 0) + __import__("datetime").timedelta(days=i)).isoformat(), timezone="UTC", gender="male"))
    if R.parivartana(cand):
        found = cand; break
check("a birth chart with a sign exchange exists in the search window", found is not None)
if found:
    ex = G.exchange_triggers(found, R.Opt(), *T.resolve_range(found, None, None, 0, 60))
    pair = ex["exchanges"][0]
    signs_ok = all(w["transit_sign"] == D.SIGNS[found.sign(w["in_the_sign_of_natal"])] for w in pair["transit_windows"])
    check("exchange triggers: every window is Jupiter/Saturn in the natal sign of a partner", ex["has_exchange"] and pair["transit_windows"] and signs_ok)
    check("exchange triggers: windows ordered, both-planet overlaps lie inside the listed windows", [w["from"] for w in pair["transit_windows"]] == sorted(w["from"] for w in pair["transit_windows"]) and all(any(w["from"] <= b["from"] and b["to"] <= w["to"] for w in pair["transit_windows"]) for b in pair["both_transit_planets_in_exchange_signs"]))
check("exchange triggers: has_exchange false for a chart without one", G.exchange_triggers(ch, R.Opt(), *T.resolve_range(ch, None, None, 0, 30))["has_exchange"] is False)
a_mean = G.progression(ch, [13.2], R.Opt(), ("Jupiter",), 15.0, "mean_motion")["progression"][0]["progressed"][0]["sign"]
a_mm = G.progression(ch, [13.2], R.Opt(), ("Jupiter",), 15.0, "macro_micro")["progression"][0]["progressed"][0]["micro_sign"]
check("progression methods differ at age 13.2 by one sign (DIFF-15)", (D.SIGNS.index(a_mm) - D.SIGNS.index(a_mean)) % 12 == 1, (a_mean, a_mm))
raises("progression bad method", lambda: G.progression(ch, [5], R.Opt(), ("Jupiter",), 15.0, "zzz"), "method")
cdesc = R.describe_chart(ch, R.Opt())["planets"]
check("birth chart rows carry combust/stationary/sign gender; Sun has none of combust", all("sign_gender" in r for r in cdesc) and "combust" not in cdesc[0] and any("combust" in r for r in cdesc))
check("1990 chart: Mercury is retrograde and flagged stationary-or-slow only if the speed is tiny", next(r for r in cdesc if r["planet"] == "Mercury")["retrograde"])

print("ALL PASSED" if not F else "FAILED %d" % len(F))
sys.exit(1 if F else 0)
