"""Assemble complete Panchang records: a full day, a brief day (for tables), and an instant (for births/events)."""

from __future__ import annotations

from datetime import date, datetime, timedelta
from typing import Any, Optional

import astro
import data
import elements
import hindu_calendar as hc
import muhurta as mu
import render
import special
from astro import DayFrame, Ephem
from state import Location, PanchangError, PanchangOptions


def make_ephem(options: PanchangOptions) -> Ephem:
    return Ephem(options.ayanamsa)


def weekday_block(w: int) -> dict[str, Any]:
    return {"index": w, "name": data.VARA_EN[w], "sanskrit": data.VARA[w], "name_hi": data.VARA_HI[w], "lord": data.VARA_LORD[w]}


def sun_moon_block(E: Ephem, loc: Location, options: PanchangOptions, frame: DayFrame) -> dict[str, Any]:
    ev = astro.moon_events(frame, loc, options.sunrise_definition)
    mid = frame.midday
    return {
        "sunrise_jd": frame.sunrise,
        "sunset_jd": frame.sunset,
        "solar_noon_jd": astro.rise_set(astro.SUN, "transit", frame.sunrise, loc),
        "madhyahna_jd": mid,
        "moonrise_jd": ev["moonrise"],
        "moonset_jd": ev["moonset"],
        "next_sunrise_jd": frame.next_sunrise,
        "day_length": render.duration_text(frame.day_len),
        "night_length": render.duration_text(frame.night_len),
        "day_muhurta_minutes": round(frame.day_len * 1440.0 / 15.0, 2),
        "night_muhurta_minutes": round(frame.night_len * 1440.0 / 15.0, 2),
        "moon_phase": E.moon_phase_info(frame.sunrise),
    }


def limbs_for_day(E: Ephem, frame: DayFrame) -> dict[str, Any]:
    a, b = frame.sunrise, frame.next_sunrise
    tstat = elements.tithi_status_in_day(E, a, b)
    tithis = elements.segments(E, "tithi", a, b)
    for i, t in enumerate(tithis):
        t["holds_at_sunrise"] = i == 0
        t["kshaya"] = (t["number"] - 1) in tstat["kshaya_indices"]
    naks = elements.segments(E, "nakshatra", a, b)
    for i, n in enumerate(naks):
        n["holds_at_sunrise"] = i == 0
    yogas = elements.segments(E, "yoga", a, b)
    for i, y in enumerate(yogas):
        y["holds_at_sunrise"] = i == 0
    karanas = elements.segments(E, "karana", a, b)
    for i, k in enumerate(karanas):
        k["holds_at_sunrise"] = i == 0
    return {
        "tithi": {"at_sunrise": tithis[0]["number"], "list": tithis,
                  "kshaya_tithi_in_day": [data.tithi_name(i + 1) for i in tstat["kshaya_indices"]],
                  "vriddhi_tithi": tstat["vriddhi"]},
        "nakshatra": {"at_sunrise": naks[0]["name"], "list": naks},
        "yoga": {"at_sunrise": yogas[0]["name"], "list": yogas},
        "karana": {"at_sunrise": karanas[0]["name"], "list": karanas},
    }


def timings_for_day(E: Ephem, loc: Location, frame: DayFrame) -> dict[str, Any]:
    nak_win = mu.nakshatra_windows(E, frame)
    auspicious = [mu.brahma_muhurta(frame), *mu.sandhyas(frame)[:1], mu.abhijit(frame), mu.vijaya_muhurta(frame),
                  mu.godhuli(frame), mu.sandhyas(frame)[2], mu.nishita_muhurta(frame), *nak_win["amrit_kalam"]]
    inauspicious = [mu.rahu_kala(frame), mu.yamaganda(frame), mu.gulika_kala(frame), *mu.dur_muhurta(frame), *nak_win["varjyam"]]
    auspicious.sort(key=lambda r: r["start_jd"])
    inauspicious.sort(key=lambda r: r["start_jd"])
    return {"auspicious": auspicious, "inauspicious": inauspicious, "pradosh_kala": mu.pradosh_kala(frame)}


def special_for_day(E: Ephem, frame: DayFrame) -> dict[str, Any]:
    return {
        "yogas": special.special_yogas(E, frame),
        "anandadi_yoga": special.anandadi(E, frame),
        "bhadra": special.bhadra(E, frame),
        "panchaka": special.panchaka(E, frame),
        "gandmool": special.gandmool(E, frame),
    }


def full_day(E: Ephem, loc: Location, options: PanchangOptions, d: date) -> dict[str, Any]:
    frame = astro.day_frame(d, loc, options)
    limbs = limbs_for_day(E, frame)
    tnum = limbs["tithi"]["list"][0]["number"]
    cal = hc.calendar_for_day(E, loc, options, d, frame, tnum)
    moon_signs = elements.moon_sign_timeline(E, frame.sunrise, frame.next_sunrise)
    rec = {
        "date": d.isoformat(),
        "weekday": weekday_block(frame.weekday),
        "location": loc.summary(),
        "ayanamsa": {"name": options.ayanamsa, "value_deg": round(E.ayanamsa_value(frame.sunrise), 6),
                     "ephemeris": astro.ephemeris_in_use()},
        "sun_moon": sun_moon_block(E, loc, options, frame),
        "panchang": {"vara": data.VARA_EN[frame.weekday], **limbs},
        "moon_sign": moon_signs,
        "calendar": cal,
        "timings": timings_for_day(E, loc, frame),
        "special": special_for_day(E, frame),
    }
    rec["summary"] = summary_text(rec, loc, frame, d)
    out = render.humanize(rec, loc.tz, frame.sunrise)
    return out


def _clk(jd: Optional[float], tz, d: date, frame: Optional[DayFrame] = None) -> str:
    if jd is None:
        return "-"
    if frame is not None and jd > frame.next_sunrise + 1e-6:
        return astro.jd_to_dt(jd, tz).strftime("%b %d %H:%M")  # beyond this Panchang day: show the date
    return render.clock(jd, tz, d) or "-"


def summary_text(rec: dict[str, Any], loc: Location, frame: DayFrame, d: date) -> str:
    """Drik-style plain text digest. Hours past midnight show as 24+ with a '+' (same Panchang day)."""
    tz = loc.tz
    P = rec["panchang"]
    cal = rec["calendar"]
    lm = cal["lunar_month"]
    sm = rec["sun_moon"]
    lines = [
        f"{rec['weekday']['name']} {d.isoformat()} - {loc.place_name}",
        f"{lm['amanta']} (amanta) / {lm['purnimanta']} (purnimanta), {cal['paksha']} paksha, "
        f"Vikram Samvat {cal['years']['vikram_samvat']} ({cal['years']['samvatsara_north']})",
        f"Sunrise {_clk(frame.sunrise, tz, d)}  Sunset {_clk(frame.sunset, tz, d)}  "
        f"Moonrise {_clk(sm['moonrise_jd'], tz, d)}  Moonset {_clk(sm['moonset_jd'], tz, d)}",
    ]
    for key, label in (("tithi", "Tithi"), ("nakshatra", "Nakshatra"), ("yoga", "Yoga"), ("karana", "Karana")):
        lines.append(f"{label}: " + _seg_line(P[key]["list"], tz, d, key, frame))
    rk = next((w for w in rec["timings"]["inauspicious"] if w["name"] == "Rahu Kala"), None)
    if rk:
        lines.append(f"Rahu Kala {_clk(rk['start_jd'], tz, d)}-{_clk(rk['end_jd'], tz, d)}")
    ab = next((w for w in rec["timings"]["auspicious"] if w["name"] == "Abhijit Muhurta"), None)
    if ab:
        lines.append(f"Abhijit {_clk(ab['start_jd'], tz, d)}-{_clk(ab['end_jd'], tz, d)}"
                     + ("" if ab.get("effective", True) else " (not used on Wednesday)"))
    return "\n".join(lines)


def _seg_line(segs: list[dict[str, Any]], tz, d: date, key: str, frame: Optional[DayFrame] = None) -> str:
    out = []
    for s in segs:
        name = s["name"]
        if key == "tithi":
            name = f"{s['paksha']} {name}"
        out.append(f"{name} till {_clk(s['end_jd'], tz, d, frame)}")
    return "; then ".join(out)


# ------------------------------------------------------------------------------------------------
# brief day for tables
# ------------------------------------------------------------------------------------------------
def brief_day(E: Ephem, loc: Location, options: PanchangOptions, d: date) -> dict[str, Any]:
    frame = astro.day_frame(d, loc, options)
    out: dict[str, Any] = {"date": d.isoformat(), "weekday": data.VARA_EN[frame.weekday][:3],
                           "sunrise_jd": frame.sunrise, "sunset_jd": frame.sunset}
    for kind in ("tithi", "nakshatra", "yoga", "karana"):
        idx, s, e = elements.span(E, kind, frame.sunrise)
        desc = elements.DESCRIBE[kind](idx)
        row = {"name": desc["name"], "number": desc["number"], "end_jd": e}
        if kind == "tithi":
            row["paksha"] = desc["paksha"]
        out[kind] = row
    ev = astro.moon_events(frame, loc, options.sunrise_definition)
    out["moonrise_jd"] = ev["moonrise"]
    out["moon_sign"] = astro.SIGNS[astro.sign_of(E.moon(frame.sunrise))]
    return out


# ------------------------------------------------------------------------------------------------
# instant panchang (birth moment)
# ------------------------------------------------------------------------------------------------
def at_moment(E: Ephem, loc: Location, options: PanchangOptions, dt_local: datetime) -> dict[str, Any]:
    jd = astro.dt_to_jd(dt_local)
    d_vedic = astro.vedic_date_of(dt_local, loc, options)
    frame = astro.day_frame(d_vedic, loc, options)
    limbs = elements.moment_limbs(E, jd)
    moon = E.moon(jd)
    sun = E.sun(jd)
    msign = astro.sign_of(moon)
    month = hc.lunar_month_at(E, jd)
    labels = hc.month_labels(month, limbs["tithi"]["number"])
    years = hc.year_info(month["number0"], dt_local.date())
    tithi_n = limbs["tithi"]["number"]
    doshas = []
    nak_i = limbs["nakshatra"]["number"] - 1
    if nak_i in data.GANDMOOL:
        doshas.append({"name": "Gandmool", "detail": f"Born in {data.NAKSHATRA[nak_i]}, a junction nakshatra; shanti (pacification) is customary."})
    if limbs["karana"]["vishti_bhadra"]:
        doshas.append({"name": "Vishti (Bhadra) karana", "detail": "Birth in Bhadra karana."})
    if tithi_n in (30,):
        doshas.append({"name": "Amavasya birth", "detail": "Born on the new moon day."})
    if limbs["yoga"]["number"] - 1 in data.YOGA_INAUSPICIOUS:
        doshas.append({"name": "Inauspicious yoga", "detail": f"{limbs['yoga']['name']} is among the nine inauspicious yogas."})
    if msign in (10, 11):
        doshas.append({"name": "Panchaka", "detail": "Moon in Kumbha/Meena at that moment."})
    rec = {
        "datetime": dt_local.isoformat(),
        "weekday": weekday_block(astro.weekday_index(d_vedic)),
        "panchang_day": d_vedic.isoformat(),
        "before_sunrise_note": (d_vedic != dt_local.date()) and "Moment is before sunrise: the Panchang day (and weekday) is the previous civil date." or None,
        "location": loc.summary(),
        "ayanamsa": {"name": options.ayanamsa, "value_deg": round(E.ayanamsa_value(jd), 6)},
        "panchang": limbs,
        "moon": {"longitude": round(moon, 6), "sign": astro.SIGNS[msign], "sign_en": astro.SIGNS_EN[msign],
                 "degrees_in_sign": round(moon - msign * 30.0, 6), "nakshatra": data.NAKSHATRA[nak_i],
                 "pada": limbs["nakshatra"]["pada"], "nakshatra_lord": data.NAKSHATRA_LORD[nak_i]},
        "sun": {"longitude": round(sun, 6), "sign": astro.SIGNS[astro.sign_of(sun)],
                "nakshatra": special.sun_nakshatra(E, jd)},
        "lunar_month": {**labels, "primary": labels["purnimanta"] if options.month_system == "purnimanta" else labels["amanta"]},
        "years": years,
        "sunrise_jd": frame.sunrise,
        "sunset_jd": frame.sunset,
        "elapsed_since_sunrise": render.ghati_pala(jd, frame.sunrise),
        "doshas": doshas,
    }
    return render.humanize(rec, loc.tz)
