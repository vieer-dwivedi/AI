"""Panchang MCP server. Every tool takes a `location` (and optional `options`) and returns JSON.

Run as a script (NOT with `python -m`), so this folder, not the project root, is on sys.path and the folder
name `mcp` does not shadow the official `mcp` SDK:

    python mcp/panchang/main.py            # stdio
    python mcp/panchang/main.py --http     # streamable-http on 127.0.0.1:8003/mcp

All calculation is local (pyswisseph). No network access is used at run time.
"""

from __future__ import annotations

import functools
from datetime import date as Date, datetime as DateTime, timedelta
from typing import Any, Callable, Literal, Optional, Union

from mcp.server.fastmcp import FastMCP

import astro
import data
import eclipses as ecl
import elements
import festivals as fe
import finder as fi
import hindu_calendar as hc
import muhurta as mu
import panchang_day as pd
import planets as pl
import render
import special
from places import known_places, lookup_place
from state import AYANAMSA_NAMES, Location, PanchangError, PanchangOptions, date_range, parse_date, parse_datetime

mcp = FastMCP("panchang")

LOC_HELP = ("Place. Either {'place_name': 'Mumbai'} (offline gazetteer), or {'latitude': 19.07, 'longitude': 72.87} "
            "(+ optional 'timezone' e.g. 'Asia/Kolkata'). Sunrise-based day boundaries depend on it.")
DATE_HELP = "Local calendar date YYYY-MM-DD at the location. Omit for today."
LimbName = Literal["tithi", "nakshatra", "yoga", "karana"]

_EPHEMS: dict[str, astro.Ephem] = {}


def _ephem(options: PanchangOptions) -> astro.Ephem:
    e = _EPHEMS.get(options.ayanamsa)
    if e is None:
        e = _EPHEMS[options.ayanamsa] = astro.Ephem(options.ayanamsa)
    return e


def _ctx(location: Union[Location, dict, str], options: Union[PanchangOptions, dict, None]) -> tuple[Location, PanchangOptions, astro.Ephem]:
    try:
        loc = location if isinstance(location, Location) else Location.model_validate(location)
        opt = options if isinstance(options, PanchangOptions) else PanchangOptions.model_validate(options or {})
    except Exception as exc:  # pydantic ValidationError -> clean message
        msgs = getattr(exc, "errors", None)
        if callable(msgs):
            text = "; ".join(f"{'.'.join(str(p) for p in e['loc']) or 'input'}: {e['msg']}" for e in exc.errors())
            raise PanchangError(text) from exc
        raise PanchangError(str(exc)) from exc
    return loc, opt, _ephem(opt)


def tool(fn: Callable[..., Any]) -> Callable[..., Any]:
    """Register `fn` as an MCP tool; calculation errors become clean tool errors."""

    @functools.wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        try:
            return fn(*args, **kwargs)
        except PanchangError as exc:
            raise ValueError(str(exc)) from exc

    return mcp.tool()(wrapper)


def _meta(loc: Location, opt: PanchangOptions) -> dict[str, Any]:
    return {"location": loc.summary(), "ayanamsa": opt.ayanamsa, "sunrise_definition": opt.sunrise_definition}


# ================================================================================================
# daily Panchang
# ================================================================================================
@tool
def get_panchang(location: Location, date: Optional[str] = None, options: Optional[PanchangOptions] = None,
                 sections: Optional[list[str]] = None) -> dict:
    """Complete Panchang for one day (sunrise to next sunrise): tithi, nakshatra (with padas), yoga, karana with exact
    start/end times, weekday, sun/moon rise-set, lunar month (amanta + purnimanta, adhika flag), Vikram/Shaka/Kali
    years, samvatsara, ritu, ayana, Tamil/Malayalam/Bengali/Odia dates, auspicious & inauspicious muhurtas, special
    yogas (Sarvartha Siddhi, Amrit Siddhi, Ravi, Pushkar, Guru Pushya...), Anandadi yoga, Bhadra, Panchaka, Gandmool.

    A 'summary' text block (Drik-style) is always included. `sections` limits the JSON to some of:
    sun_moon, panchang, moon_sign, calendar, timings, special (default all).
    Times are local ISO strings; `end_ghati_pala` gives the traditional time since sunrise.
    """
    loc, opt, E = _ctx(location, options)
    d = parse_date(date, loc.tz)
    rec = pd.full_day(E, loc, opt, d)
    if sections:
        keep = {"date", "weekday", "location", "ayanamsa", "summary"} | set(sections)
        unknown = set(sections) - {"sun_moon", "panchang", "moon_sign", "calendar", "timings", "special"}
        if unknown:
            raise PanchangError(f"Unknown sections {sorted(unknown)}")
        rec = {k: v for k, v in rec.items() if k in keep}
    return rec


@tool
def get_panchang_at(location: Location, datetime: Optional[str] = None, options: Optional[PanchangOptions] = None) -> dict:
    """Panchang at one exact moment (e.g. a birth or an event): the five limbs with the running division's start/end,
    Moon and Sun sidereal position, nakshatra pada, lunar month, years, ghati since sunrise and birth doshas
    (Gandmool, Vishti, Amavasya, Panchaka...). `datetime` is local time at the place: YYYY-MM-DDTHH:MM[:SS]."""
    loc, opt, E = _ctx(location, options)
    dt = parse_datetime(datetime, loc.tz)
    return pd.at_moment(E, loc, opt, dt)


@tool
def get_sun_moon_times(location: Location, date: Optional[str] = None, options: Optional[PanchangOptions] = None) -> dict:
    """Sunrise, sunset, solar noon, civil/nautical/astronomical twilight, moonrise, moonset, day/night length,
    muhurta length, moon phase and illumination for one Panchang day."""
    loc, opt, E = _ctx(location, options)
    d = parse_date(date, loc.tz)
    f = astro.day_frame(d, loc, opt)
    tw = {}
    for kind in ("civil", "nautical", "astronomical"):
        dawn = astro.rise_set(astro.SUN, "rise", f.sunrise - 0.6, loc, twilight=kind)
        dusk = astro.rise_set(astro.SUN, "set", f.sunset - 0.1, loc, twilight=kind)
        tw[kind] = {"dawn_jd": dawn, "dusk_jd": dusk}
    sm = pd.sun_moon_block(E, loc, opt, f)
    sm["twilight"] = tw
    sm["moon_longitude"] = round(E.moon(f.sunrise), 4)
    msign = astro.sign_of(E.moon(f.sunrise))
    sm["moon_sign_at_sunrise"] = astro.SIGNS[msign]
    sm["sun_sign_at_sunrise"] = astro.SIGNS[astro.sign_of(E.sun(f.sunrise))]
    return {"date": d.isoformat(), "weekday": pd.weekday_block(f.weekday), **_meta(loc, opt),
            **render.humanize({"sun_moon": sm}, loc.tz)}


@tool
def get_limb_timeline(location: Location, limb: LimbName, start_date: Optional[str] = None, days: int = 3,
                      options: Optional[PanchangOptions] = None) -> dict:
    """Exact start/end times of every tithi, nakshatra (with padas), yoga or karana over several days
    (from the sunrise of `start_date`, up to 31 days)."""
    loc, opt, E = _ctx(location, options)
    if not 1 <= days <= 31:
        raise PanchangError("days must be 1..31")
    d = parse_date(start_date, loc.tz)
    f0 = astro.day_frame(d, loc, opt)
    f1 = astro.day_frame(d + timedelta(days=days - 1), loc, opt)
    segs = elements.segments(E, limb, f0.sunrise, f1.next_sunrise)
    return {"limb": limb, "from_sunrise": render.iso(f0.sunrise, loc.tz), "to_sunrise": render.iso(f1.next_sunrise, loc.tz),
            **_meta(loc, opt), "segments": render.humanize(segs, loc.tz, f0.sunrise)}


# ================================================================================================
# muhurtas and time divisions
# ================================================================================================
@tool
def get_muhurtas(location: Location, date: Optional[str] = None, options: Optional[PanchangOptions] = None,
                 include_grid: bool = False) -> dict:
    """Auspicious (Brahma, Pratah/Sayahna Sandhya, Abhijit, Vijaya, Godhuli, Nishita, Amrit Kalam) and inauspicious
    (Rahu Kala, Yamaganda, Gulika, Dur Muhurta, Varjyam) timings plus Pradosh Kala. include_grid=true adds the 15 day
    and 15 night muhurtas with their classical names."""
    loc, opt, E = _ctx(location, options)
    d = parse_date(date, loc.tz)
    f = astro.day_frame(d, loc, opt)
    out = {"date": d.isoformat(), "weekday": pd.weekday_block(f.weekday), **_meta(loc, opt),
           **pd.timings_for_day(E, loc, f)}
    if include_grid:
        grid = {"day": [], "night": []}
        for i in range(15):
            s, e = mu.day_muhurta(f, i + 1)
            grid["day"].append({"number": i + 1, "name": mu.DAY_MUHURTA_NAMES[i], "start_jd": s, "end_jd": e})
            s, e = mu.night_muhurta(f, i + 1, "following")
            grid["night"].append({"number": i + 1, "name": mu.NIGHT_MUHURTA_NAMES[i], "start_jd": s, "end_jd": e})
        out["muhurta_grid"] = grid
    return render.humanize(out, loc.tz)


@tool
def get_choghadiya(location: Location, date: Optional[str] = None, options: Optional[PanchangOptions] = None) -> dict:
    """Day (8) and night (8) Choghadiya periods with quality: Amrit, Shubh, Labh, Char are good; Udveg, Kaal, Rog are bad."""
    loc, opt, _ = _ctx(location, options)
    d = parse_date(date, loc.tz)
    f = astro.day_frame(d, loc, opt)
    return render.humanize({"date": d.isoformat(), "weekday": pd.weekday_block(f.weekday), **_meta(loc, opt), **mu.choghadiya(f)}, loc.tz)


@tool
def get_hora(location: Location, date: Optional[str] = None, options: Optional[PanchangOptions] = None) -> dict:
    """Planetary hours (Hora): 12 by day and 12 by night, ruled in Chaldean order starting with the weekday lord."""
    loc, opt, _ = _ctx(location, options)
    d = parse_date(date, loc.tz)
    f = astro.day_frame(d, loc, opt)
    return render.humanize({"date": d.isoformat(), "weekday": pd.weekday_block(f.weekday), **_meta(loc, opt), **mu.hora(f)}, loc.tz)


@tool
def get_lagna_table(location: Location, date: Optional[str] = None, options: Optional[PanchangOptions] = None) -> dict:
    """Rising sign (lagna / ascendant) periods from sunrise to next sunrise with exact change times. Sidereal signs."""
    loc, opt, E = _ctx(location, options)
    d = parse_date(date, loc.tz)
    f = astro.day_frame(d, loc, opt)
    rows = mu.lagna_table(E, loc, f.sunrise, f.next_sunrise)
    return render.humanize({"date": d.isoformat(), "weekday": pd.weekday_block(f.weekday), **_meta(loc, opt), "lagnas": rows}, loc.tz)


@tool
def get_special_yogas(location: Location, date: Optional[str] = None, options: Optional[PanchangOptions] = None) -> dict:
    """Special yogas and doshas of the day with time windows: Sarvartha Siddhi, Amrit Siddhi, Ravi Yoga, Dwipushkar,
    Tripushkar, Guru/Ravi Pushya, Anandadi yoga, Bhadra (Vishti, with loka), Panchaka, Gandmool."""
    loc, opt, E = _ctx(location, options)
    d = parse_date(date, loc.tz)
    f = astro.day_frame(d, loc, opt)
    return render.humanize({"date": d.isoformat(), "weekday": pd.weekday_block(f.weekday), **_meta(loc, opt), **pd.special_for_day(E, f)}, loc.tz)


@tool
def get_chandra_tara_balam(location: Location, date: Optional[str] = None, birth_moon_sign: Optional[str] = None,
                           birth_nakshatra: Optional[str] = None, options: Optional[PanchangOptions] = None) -> dict:
    """Chandrabalam (day's Moon sign vs your natal Moon sign) and Tarabalam (day's nakshatra vs your birth nakshatra)
    through the day, with favourable/unfavourable flags. Give either or both: birth_moon_sign ('Mesha'/'Aries'/1-12),
    birth_nakshatra ('Rohini'/1-27)."""
    loc, opt, E = _ctx(location, options)
    if birth_moon_sign is None and birth_nakshatra is None:
        raise PanchangError("Give birth_moon_sign and/or birth_nakshatra")
    d = parse_date(date, loc.tz)
    f = astro.day_frame(d, loc, opt)
    bs = special.parse_sign(birth_moon_sign) if birth_moon_sign else None
    bn = special.parse_nakshatra(birth_nakshatra) if birth_nakshatra else None
    out = {"date": d.isoformat(), "weekday": pd.weekday_block(f.weekday), **_meta(loc, opt),
           "birth_moon_sign": astro.SIGNS[bs] if bs is not None else None,
           "birth_nakshatra": data.NAKSHATRA[bn] if bn is not None else None,
           **special.balam_for_day(E, f, bs, bn)}
    return render.humanize(out, loc.tz)


# ================================================================================================
# calendar
# ================================================================================================
@tool
def get_hindu_calendar(location: Location, date: Optional[str] = None, options: Optional[PanchangOptions] = None) -> dict:
    """Hindu calendar facts for a date: amanta/purnimanta month with adhika/kshaya flags and month start/end,
    paksha, Vikram Samvat (Chaitradi + Gujarati), Shaka, Kali year, samvatsara (north & south), Vedic & Drik ritu, ayana,
    Sun sign, and the Tamil/Malayalam/Bengali/Odia solar month and day."""
    loc, opt, E = _ctx(location, options)
    d = parse_date(date, loc.tz)
    f = astro.day_frame(d, loc, opt)
    tn = int(E.elongation(f.sunrise) // 12.0) + 1
    cal = hc.calendar_for_day(E, loc, opt, d, f, tn)
    return render.humanize({"date": d.isoformat(), "weekday": pd.weekday_block(f.weekday), **_meta(loc, opt),
                            "tithi_at_sunrise": data.tithi_name(tn), **cal}, loc.tz)


@tool
def get_month_panchang(location: Location, year: int, month: int, options: Optional[PanchangOptions] = None) -> dict:
    """Month table: for every day the tithi, nakshatra, yoga and karana holding at sunrise with end times, moon sign,
    sunrise/sunset and moonrise."""
    loc, opt, E = _ctx(location, options)
    if not 1 <= month <= 12 or not 1000 <= year <= 3000:
        raise PanchangError("month must be 1..12 and year 1000..3000")
    first = Date(year, month, 1)
    last = (Date(year + (month == 12), month % 12 + 1, 1) - timedelta(days=1))
    rows = [pd.brief_day(E, loc, opt, d) for d in date_range(first, last, 31)]
    return {"year": year, "month": month, **_meta(loc, opt), "days": render.humanize(rows, loc.tz)}


@tool
def get_new_full_moons(location: Location, start_date: str, end_date: str, options: Optional[PanchangOptions] = None) -> dict:
    """Exact times of new moons (Amavasya) and full moons (Purnima) between two dates (max 400 days), each with the lunar
    month it belongs to (adhika flagged), the Moon's nakshatra and sign."""
    loc, opt, E = _ctx(location, options)
    a, b = parse_date(start_date, loc.tz), parse_date(end_date, loc.tz)
    date_range(a, b, 400)
    ja, jb = astro.local_midnight_jd(a, loc.tz), astro.local_midnight_jd(b + timedelta(days=1), loc.tz)
    rows = []
    for ev in hc.new_and_full_moons(E, ja, jb):
        jd = ev["jd"]
        month = hc.lunar_month_at(E, jd - 0.01 if ev["kind"] == "new" else jd)
        n, p = astro.nakshatra_of(E.moon(jd))
        sign = astro.sign_of(E.moon(jd))
        labels = hc.month_labels(month, 30 if ev["kind"] == "new" else 15)
        rows.append({"kind": "Amavasya (new moon)" if ev["kind"] == "new" else "Purnima (full moon)", "time_jd": jd,
                     "amanta_month": labels["amanta"], "purnimanta_month": labels["purnimanta"],
                     "moon_nakshatra": data.NAKSHATRA[n], "pada": p, "moon_sign": astro.SIGNS[sign]})
    return {**_meta(loc, opt), "events": render.humanize(rows, loc.tz)}


@tool
def get_sankrantis(location: Location, start_date: str, end_date: str, options: Optional[PanchangOptions] = None) -> dict:
    """Sun's entry into each sidereal sign (sankranti) between two dates (max 800 days): exact time, ghati-pala from
    sunrise, the observed day by the sunset rule, and the first day of the Tamil/Malayalam/Bengali/Odia month."""
    loc, opt, E = _ctx(location, options)
    a, b = parse_date(start_date, loc.tz), parse_date(end_date, loc.tz)
    date_range(a, b, 800)
    ja, jb = astro.local_midnight_jd(a, loc.tz), astro.local_midnight_jd(b + timedelta(days=1), loc.tz)
    rows = []
    for s in hc.sankrantis(E, ja, jb):
        dt = astro.jd_to_dt(s["jd"], loc.tz)
        d = dt.date()
        f = astro.day_frame(d, loc, opt)
        sign = s["sign_index"]
        rows.append({
            "sun_enters": astro.SIGNS[sign], "sun_enters_en": astro.SIGNS_EN[sign], "time_jd": s["jd"],
            "tamil_month": data.TAMIL_MONTH[sign],
            "observed_date_sunset_rule": (d + timedelta(days=1) if s["jd"] >= f.sunset else d).isoformat(),
            "month_first_day": {k: hc._solar_month_start_date(s["jd"], k, loc, opt).isoformat() for k in ("tamil", "malayalam", "bengali", "odia")},
            "ayana_event": "Uttarayana begins" if sign == 9 else ("Dakshinayana begins" if sign == 3 else None),
        })
    return {**_meta(loc, opt), "sankrantis": render.humanize(rows, loc.tz)}


# ================================================================================================
# search and conversion
# ================================================================================================
@tool
def find_hindu_date(location: Location, month: str, paksha: str, tithi: str, start_date: Optional[str] = None, count: int = 1,
                    adhika: Literal["nija", "adhika", "any"] = "nija", month_system: Literal["amanta", "purnimanta"] = "amanta",
                    options: Optional[PanchangOptions] = None) -> dict:
    """Gregorian date(s) of a Hindu lunar date (month + paksha + tithi), on/after start_date. The civil day is the one on
    which the tithi holds at sunrise (a kshaya tithi is flagged). month: Chaitra..Phalguna (named in `month_system`).
    tithi: 1-15 or a name (Ekadashi, Purnima, Amavasya = 15 in the paksha). count 1..20."""
    loc, opt, E = _ctx(location, options)
    if not 1 <= count <= 20:
        raise PanchangError("count must be 1..20")
    start = parse_date(start_date, loc.tz)
    rows = fi.find_hindu_date(E, loc, opt, fi.parse_month(month), fi.parse_paksha(paksha), fi.parse_tithi(tithi), start, count, adhika, month_system)
    return {**_meta(loc, opt), "query": {"month": month, "paksha": paksha, "tithi": tithi, "month_system": month_system, "adhika": adhika},
            "dates": render.humanize(rows, loc.tz)}


@tool
def get_tithi_birthday(location: Location, birth_datetime: str, from_year: Optional[int] = None, years: int = 1,
                       options: Optional[PanchangOptions] = None) -> dict:
    """Janma tithi (Hindu-calendar birthday): the Gregorian dates in coming years when the lunar month, paksha and tithi of
    the birth moment recur at sunrise. `location` is the BIRTH place. years 1..30."""
    loc, opt, E = _ctx(location, options)
    if not 1 <= years <= 30:
        raise PanchangError("years must be 1..30")
    dt = parse_datetime(birth_datetime, loc.tz)
    y = from_year or DateTime.now(loc.tz).year
    return {**_meta(loc, opt), **render.humanize(fi.tithi_birthday(E, loc, opt, dt, y, years), loc.tz)}


@tool
def find_element(location: Location, limb: LimbName, name: str, start_date: str, end_date: str,
                 options: Optional[PanchangOptions] = None) -> dict:
    """All time intervals in a date range (max 400 days) in which a tithi, nakshatra, yoga or karana is running, e.g.
    limb='nakshatra', name='Pushya' or limb='tithi', name='Ekadashi' (both pakshas) or 'Shukla Panchami'.
    Useful for finding Pushya days, Vishti karanas, Vyatipata yoga, Ekadashis..."""
    loc, opt, E = _ctx(location, options)
    a, b = parse_date(start_date, loc.tz), parse_date(end_date, loc.tz)
    date_range(a, b, 400)
    key = name.strip().lower()
    wanted: set[int] = set()
    if limb == "nakshatra":
        wanted = {special.parse_nakshatra(key)}
    elif limb == "yoga":
        names = [y.lower() for y in data.YOGA]
        if key not in names:
            raise PanchangError(f"Unknown yoga '{name}'. Options: {data.YOGA}")
        wanted = {names.index(key)}
    elif limb == "karana":
        if key in ("vishti", "bhadra"):
            wanted = {i for i in range(60) if data.karana_is_vishti(i + 1)}
        else:
            wanted = {i for i in range(60) if data.karana_name(i + 1).lower() == key}
            if not wanted:
                raise PanchangError(f"Unknown karana '{name}'")
    else:
        parts = key.split()
        paksha = None
        if len(parts) == 2 and parts[0] in ("shukla", "krishna"):
            paksha, key = parts[0], parts[1]
        if key in ("purnima",):
            wanted = {14}
        elif key in ("amavasya",):
            wanted = {29}
        else:
            t = fi.parse_tithi(key)
            wanted = {t - 1, t + 14}
            if t == 15:
                wanted = {14, 29}
        if paksha == "shukla":
            wanted = {i for i in wanted if i < 15}
        elif paksha == "krishna":
            wanted = {i for i in wanted if i >= 15}
    ja, jb = astro.local_midnight_jd(a, loc.tz), astro.local_midnight_jd(b + timedelta(days=1), loc.tz)
    rows = fi.element_matches(E, loc, opt, limb, wanted, ja, jb)
    return {**_meta(loc, opt), "limb": limb, "name": name, "matches": render.humanize(rows, loc.tz), "count": len(rows)}


@tool
def get_planet_positions(location: Location, datetime: Optional[str] = None, true_node: bool = True,
                         options: Optional[PanchangOptions] = None) -> dict:
    """Sidereal positions of Sun, Moon, Mars, Mercury, Jupiter, Venus, Saturn, Rahu, Ketu: sign, degree, nakshatra, pada,
    speed, retrograde and combust flags. Panchang-style graha sthiti (no house/chart calculation)."""
    loc, opt, E = _ctx(location, options)
    dt = parse_datetime(datetime, loc.tz)
    jd = astro.dt_to_jd(dt)
    return {"datetime": dt.isoformat(), **_meta(loc, opt), "ayanamsa_value_deg": round(E.ayanamsa_value(jd), 6),
            "node": "true" if true_node else "mean", "planets": pl.positions(E, jd, true_node)}


# ================================================================================================
# festivals, vratas, eclipses, muhurta finder
# ================================================================================================
@tool
def get_festivals(location: Location, start_date: str, end_date: str, categories: Optional[list[str]] = None,
                  search: Optional[str] = None, options: Optional[PanchangOptions] = None) -> dict:
    """Festivals and vratas between two dates (max 400 days) for the location, with the observance rule used and tithi
    times. categories (default major, jayanti, vrat, sankranti, regional): major, jayanti, vrat, ekadashi (Smarta &
    Vaishnava dates + Parana window), pradosh, sankashti, vinayaka_chaturthi, masik_shivaratri, purnima, amavasya,
    skanda_shashthi, sankranti, regional, eclipse. `search` filters by name (e.g. 'diwali', 'ekadashi')."""
    loc, opt, E = _ctx(location, options)
    a, b = parse_date(start_date, loc.tz), parse_date(end_date, loc.tz)
    date_range(a, b, 400)
    cats = set(categories) if categories else {"major", "jayanti", "vrat", "sankranti", "regional"}
    bad = cats - set(fe.CATEGORIES)
    if bad:
        raise PanchangError(f"Unknown categories {sorted(bad)}. Choose from {fe.CATEGORIES}")
    rows = fe.build_calendar(E, loc, opt, a, b, cats - {"eclipse"}, search)
    if "eclipse" in cats:
        ja, jb = astro.local_midnight_jd(a, loc.tz), astro.local_midnight_jd(b + timedelta(days=1), loc.tz)
        for ev in ecl.eclipses(E, loc, ja, jb):
            if ev.get("religiously_observed", True):
                d = astro.jd_to_dt(ev["maximum_jd"], loc.tz).date()
                rows.append({"name": ev["body"], "category": "eclipse", "date": d.isoformat(), "weekday": data.VARA_EN[astro.weekday_index(d)],
                             "type": ev["type"], "visible_here": ev["visible_here"], "maximum_jd": ev["maximum_jd"]})
        rows.sort(key=lambda r: (r["date"], r["name"]))
    return {**_meta(loc, opt), "month_system_note": "Lunar months are shown in both amanta and purnimanta names.",
            "count": len(rows), "events": render.humanize(rows, loc.tz)}


@tool
def get_eclipses(location: Location, start_date: str, end_date: str, options: Optional[PanchangOptions] = None) -> dict:
    """Solar (Surya) and lunar (Chandra) eclipses between two dates (max 1500 days): type, maximum time, contacts, magnitude,
    visibility at the location, Sutak start where visible, and the Moon's nakshatra/sign at maximum."""
    loc, opt, E = _ctx(location, options)
    a, b = parse_date(start_date, loc.tz), parse_date(end_date, loc.tz)
    date_range(a, b, 1500)
    ja, jb = astro.local_midnight_jd(a, loc.tz), astro.local_midnight_jd(b + timedelta(days=1), loc.tz)
    rows = ecl.eclipses(E, loc, ja, jb)
    return {**_meta(loc, opt), "count": len(rows), "eclipses": render.humanize(rows, loc.tz)}


@tool
def find_muhurta(location: Location, activity: str, start_date: str, end_date: str, birth_moon_sign: Optional[str] = None,
                 birth_nakshatra: Optional[str] = None, top_n: int = 10, include_night: bool = False,
                 options: Optional[PanchangOptions] = None) -> dict:
    """Rank the best days and time windows for an activity in a date range (max 90 days). Scores weekday, tithi, nakshatra,
    yoga, Abhijit/Amrit Kalam and special yogas; excludes Rahu Kala, Yamaganda, Gulika, Dur Muhurta, Varjyam, Vishti and
    hard blocks (adhika, Kharmas, Chaturmas, Pitru Paksha, Guru/Shukra asta, Panchaka as relevant). Give birth_moon_sign
    and/or birth_nakshatra to add Chandrabalam/Tarabalam. See list_muhurta_activities for activity ids."""
    loc, opt, E = _ctx(location, options)
    a, b = parse_date(start_date, loc.tz), parse_date(end_date, loc.tz)
    date_range(a, b, 90)
    if not 1 <= top_n <= 50:
        raise PanchangError("top_n must be 1..50")
    bs = special.parse_sign(birth_moon_sign) if birth_moon_sign else None
    bn = special.parse_nakshatra(birth_nakshatra) if birth_nakshatra else None
    res = fi.find_muhurta(E, loc, opt, activity.strip().lower().replace(" ", "_"), a, b, bs, bn, top_n, include_night)
    return {**_meta(loc, opt), **render.humanize(res, loc.tz),
            "disclaimer": "Heuristic scoring of classical Muhurta Chintamani-style rules for planning help; for weddings and other major rites consult a qualified priest for lagna and local custom."}


@tool
def list_muhurta_activities() -> dict:
    """Activities supported by find_muhurta with the rules each one uses."""
    return {"activities": fi.activity_list()}


# ================================================================================================
# utilities
# ================================================================================================
@tool
def find_place(query: str) -> dict:
    """Resolve a place name in the offline gazetteer to latitude, longitude and time zone. Pass '?' to list all known names."""
    if query.strip() == "?":
        return {"known_places": known_places()}
    hit = lookup_place(query)
    if hit is None:
        raise PanchangError(f"'{query}' is not in the offline gazetteer. Pass latitude/longitude directly (time zone is detected automatically).")
    name, lat, lon = hit
    loc = Location(place_name=name, latitude=lat, longitude=lon)
    return loc.summary()


@tool
def list_ayanamsas() -> dict:
    """Supported ayanamsa (sidereal zodiac) options with their current values."""
    jd = astro.dt_to_jd(DateTime.now(astro.UTC))
    return {"ayanamsas": [{"name": n, "value_deg_now": round(astro.Ephem(n).ayanamsa_value(jd), 6)} for n in AYANAMSA_NAMES],
            "default": "LAHIRI"}


@tool
def explain_term(term: str) -> dict:
    """Short definition of a Panchang term (tithi, nakshatra, adhika masa, rahu kala, choghadiya, ekadashi...). Use 'list' for all terms."""
    key = term.strip().lower()
    if key == "list":
        return {"terms": sorted(data.TERMS)}
    if key in data.TERMS:
        return {"term": key, "meaning": data.TERMS[key]}
    close = [k for k in data.TERMS if key in k or k in key]
    if close:
        return {"term": close[0], "meaning": data.TERMS[close[0]], "also_see": close[1:5]}
    raise PanchangError(f"No entry for '{term}'. Call explain_term('list') for the available terms.")


@tool
def get_server_info() -> dict:
    """Server capabilities, ephemeris in use, defaults and conventions."""
    return {
        "name": "panchang", "version": "1.0.0", "ephemeris": astro.ephemeris_in_use(),
        "ephemeris_note": "'moshier' = built-in analytical ephemeris (about 1 arc-second Sun, 3 arc-seconds Moon: tithi/nakshatra times within seconds). "
                          "Install Swiss Ephemeris files for 'swiss'.",
        "defaults": {"ayanamsa": "LAHIRI", "month_system": "amanta (both names always returned)", "sunrise": "upper limb with refraction (Drik/newspaper standard)"},
        "conventions": ["Panchang day = sunrise to next sunrise at the place; weekday is that of the sunrise.",
                        "Times are local to the place; DST handled through the IANA zone. Clock strings may use the Drik 24+ style in summaries.",
                        "Adhika masa is detected astronomically; ordinary festivals are placed in the nija month.",
                        "Muhurta tables differ between traditions; each rule's source is stated in the field notes."],
        "limitations": ["Polar day/night places have no sunrise, so Panchang days are not defined there.",
                        "Date range supported: years 1000-3000 (accuracy best within 1800-2200)."],
        "tools": sorted(t for t in _tool_names()),
    }


def _tool_names() -> list[str]:
    try:
        return [t.name for t in mcp._tool_manager.list_tools()]
    except Exception:  # pragma: no cover
        return []
