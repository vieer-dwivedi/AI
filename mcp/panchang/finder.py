"""Finders: Hindu date <-> Gregorian, tithi birthday, element search, and the rule-based muhurta finder."""

from __future__ import annotations

from datetime import date, datetime, timedelta
from typing import Any, Optional

import astro
import data
import elements
import festivals as fe
import hindu_calendar as hc
import muhurta as mu
import special
from astro import Ephem
from state import Location, PanchangError, PanchangOptions


# ------------------------------------------------------------------------------------------------
# helpers
# ------------------------------------------------------------------------------------------------
def parse_month(value: str) -> int:
    v = value.strip().lower().replace("-", "").replace(" ", "")
    aliases = {"margshirsha": "margashirsha", "agrahayana": "margashirsha", "aghan": "margashirsha", "margasira": "margashirsha",
               "poush": "pausha", "pous": "pausha", "phalgun": "phalguna", "falgun": "phalguna", "baisakh": "vaishakha",
               "vaisakha": "vaishakha", "vaishakh": "vaishakha", "jeth": "jyeshtha", "jyestha": "jyeshtha", "ashad": "ashadha",
               "asadha": "ashadha", "sawan": "shravana", "shravan": "shravana", "bhadon": "bhadrapada", "bhadra": "bhadrapada",
               "ashwin": "ashwina", "aswin": "ashwina", "kartik": "kartika", "karthika": "kartika", "magh": "magha"}
    v = aliases.get(v, v)
    for i, m in enumerate(data.MASA):
        if m.lower() == v:
            return i
    if v.isdigit() and 1 <= int(v) <= 12:
        return int(v) - 1
    raise PanchangError(f"Unknown lunar month '{value}'. Use Chaitra, Vaishakha, Jyeshtha, Ashadha, Shravana, Bhadrapada, Ashwina, Kartika, Margashirsha, Pausha, Magha or Phalguna (or 1-12 from Chaitra).")


def parse_paksha(value: str) -> str:
    v = value.strip().lower()
    if v.startswith(("s", "w", "bright")) or v == "shukla":
        return "S"
    if v.startswith(("k", "d", "v")) or v == "krishna":
        return "K"
    raise PanchangError("paksha must be 'Shukla' or 'Krishna'")


def parse_tithi(value: Any) -> int:
    """1..15 within a paksha. Accepts numbers or names ('Ekadashi', 'Purnima', 'Amavasya')."""
    if isinstance(value, int):
        if 1 <= value <= 15:
            return value
        raise PanchangError("tithi number must be 1..15 (within the paksha; 15 = Purnima/Amavasya)")
    v = str(value).strip().lower()
    if v.isdigit():
        return parse_tithi(int(v))
    if v in ("purnima", "poornima", "full moon", "amavasya", "amavas", "new moon"):
        return 15
    for i, n in enumerate(data.TITHI_BASE):
        if n.lower() == v:
            return i + 1
    aliases = {"dwitiya": 2, "dvitiya": 2, "tritiya": 3, "chaturthi": 4, "panchami": 5, "shashthi": 6, "shasthi": 6,
               "saptami": 7, "ashtami": 8, "navami": 9, "dashami": 10, "ekadashi": 11, "dwadashi": 12, "dvadashi": 12,
               "trayodashi": 13, "chaturdashi": 14, "pratipada": 1, "padwa": 1}
    if v in aliases:
        return aliases[v]
    raise PanchangError(f"Unknown tithi '{value}'")


def _rec_for_date(E: Ephem, loc: Location, options: PanchangOptions, d: date) -> dict[str, Any]:
    f = astro.day_frame(d, loc, options)
    tn = int(E.elongation(f.sunrise) // 12.0) + 1
    cal = hc.calendar_for_day(E, loc, options, d, f, tn)
    return {"tithi_at_sunrise": data.tithi_name(tn), "paksha": cal["paksha"], "amanta_month": cal["lunar_month"]["amanta"],
            "purnimanta_month": cal["lunar_month"]["purnimanta"], "vikram_samvat": cal["years"]["vikram_samvat"]}


# ------------------------------------------------------------------------------------------------
# Hindu date -> Gregorian
# ------------------------------------------------------------------------------------------------
def find_hindu_date(E: Ephem, loc: Location, options: PanchangOptions, month_no0: int, paksha: str, tithi: int, start: date,
                    count: int = 1, adhika: str = "nija", month_system: str = "amanta", horizon_years: float = 25.0) -> list[dict[str, Any]]:
    """Next `count` Gregorian dates (on/after `start`) for a lunar date. month_system says how `month_no0` is named."""
    if month_system == "purnimanta" and paksha == "K":
        am_no0 = (month_no0 - 1) % 12
    else:
        am_no0 = month_no0
    jd_a = astro.local_midnight_jd(start, loc.tz) - 33.0
    jd_b = astro.local_midnight_jd(start, loc.tz) + 366.25 * horizon_years
    out: list[dict[str, Any]] = []
    cur = jd_a
    while cur < jd_b and len(out) < count:
        chunk_end = min(cur + 800.0, jd_b)
        for month in fe.month_chain(E, cur, chunk_end):
            if month["number0"] != am_no0:
                continue
            if adhika == "nija" and month["adhika"]:
                continue
            if adhika == "adhika" and not month["adhika"]:
                continue
            ts, te = fe.tithi_interval(E, month, paksha, tithi)
            d, info = fe.observance_day(E, loc, options, ts, te, "sunrise", "first")
            if d >= start:
                n = tithi if paksha == "S" else 15 + tithi
                labels = hc.month_labels(month, n)
                kshaya = info["rule_used"].startswith("day")
                row = {"date": d.isoformat(), "weekday": data.VARA_EN[astro.weekday_index(d)],
                       "lunar": {"amanta_month": labels["amanta"], "purnimanta_month": labels["purnimanta"],
                                 "paksha": "Shukla" if paksha == "S" else "Krishna", "tithi": data.tithi_name(n)},
                       "tithi_start_jd": ts, "tithi_end_jd": te,
                       "tithi_at_sunrise_on_date": not kshaya,
                       "vikram_samvat": hc.year_info(month["number0"], d)["vikram_samvat"]}
                if kshaya:
                    row["note"] = "This tithi is a kshaya tithi here (it never holds at a sunrise); the date given is the day it occurs."
                out.append(row)
        cur = chunk_end
        out.sort(key=lambda r: r["date"])
    return out[:count]


# ------------------------------------------------------------------------------------------------
# Gregorian -> Hindu date at a moment, and tithi birthday
# ------------------------------------------------------------------------------------------------
def tithi_birthday(E: Ephem, loc: Location, options: PanchangOptions, birth_dt: datetime, from_year: int, years: int = 1) -> dict[str, Any]:
    jd = astro.dt_to_jd(birth_dt)
    month = hc.lunar_month_at(E, jd)
    tn = int(E.elongation(jd) // 12.0) + 1
    paksha = "S" if tn <= 15 else "K"
    t = tn if tn <= 15 else tn - 15
    labels = hc.month_labels(month, tn)
    rows = []
    for y in range(from_year, from_year + years):
        found = find_hindu_date(E, loc, options, month["number0"], paksha, t, date(y, 1, 1), count=1, adhika="nija", month_system="amanta", horizon_years=2.0)
        if found and found[0]["date"].startswith(str(y)):
            rows.append({"year": y, **found[0]})
        else:  # the date of the lunar year may begin in the previous Gregorian year; take the first in this year
            more = find_hindu_date(E, loc, options, month["number0"], paksha, t, date(y, 1, 1), count=3, adhika="nija", month_system="amanta", horizon_years=3.0)
            hit = next((m for m in more if m["date"].startswith(str(y))), None)
            if hit:
                rows.append({"year": y, **hit})
    return {
        "birth": {"datetime": birth_dt.isoformat(), "amanta_month": labels["amanta"], "purnimanta_month": labels["purnimanta"],
                  "paksha": "Shukla" if paksha == "S" else "Krishna", "tithi": data.tithi_name(tn), "tithi_number": tn,
                  "born_in_adhika_month": month["adhika"]},
        "tithi_birthdays": rows,
        "notes": ["The tithi birthday is the day the same lunar month, paksha and tithi hold at sunrise (Udaya tithi).",
                  "If you were born in an adhika (leap) month, the regular (nija) month of the same name is used."],
    }


# ------------------------------------------------------------------------------------------------
# element search
# ------------------------------------------------------------------------------------------------
def element_matches(E: Ephem, loc: Location, options: PanchangOptions, kind: str, wanted: set[int], jd_a: float, jd_b: float, limit: int = 400) -> list[dict[str, Any]]:
    """Intervals inside [jd_a, jd_b] when the element's index is in `wanted` (0-based)."""
    out = []
    for seg in elements.timeline(E, kind, jd_a, jd_b):
        if seg["index"] in wanted and seg["end_jd"] > jd_a and seg["start_jd"] < jd_b:
            d = elements.DESCRIBE[kind](seg["index"])
            out.append({**d, "start_jd": seg["start_jd"], "end_jd": seg["end_jd"]})
            if len(out) >= limit:
                break
    return out


# ------------------------------------------------------------------------------------------------
# muhurta finder
# ------------------------------------------------------------------------------------------------
_NAKS = {n.lower(): i for i, n in enumerate(data.NAKSHATRA)}


def _nk(*names: str) -> set[int]:
    return {_NAKS[n.lower()] for n in names}


GOOD_WD = {1, 3, 4, 5}  # Mon, Wed, Thu, Fri
ACTIVITIES: dict[str, dict[str, Any]] = {
    "marriage": {
        "label": "Marriage (Vivaha)", "weekdays": {1, 3, 4, 5}, "bad_weekdays": {0, 2, 6},
        "tithis": {2, 3, 5, 7, 10, 11, 12, 13}, "bad_tithis": {4, 8, 9, 14, 15, 30},
        "nakshatras": _nk("Rohini", "Mrigashira", "Magha", "Uttara Phalguni", "Hasta", "Swati", "Anuradha", "Mula", "Uttara Ashadha", "Uttara Bhadrapada", "Revati"),
        "bad_nakshatras": set(), "blocks": {"adhika", "kharmas", "chaturmas", "pitru_paksha", "guru_asta", "shukra_asta", "panchaka"},
    },
    "griha_pravesh": {
        "label": "House warming (Griha Pravesh)", "weekdays": {1, 3, 4, 5}, "bad_weekdays": {0, 2, 6},
        "tithis": {2, 3, 5, 7, 10, 11, 13}, "bad_tithis": {4, 8, 9, 14, 15, 30},
        "nakshatras": _nk("Rohini", "Mrigashira", "Uttara Phalguni", "Chitra", "Anuradha", "Uttara Ashadha", "Dhanishta", "Shatabhisha", "Uttara Bhadrapada", "Revati", "Punarvasu", "Pushya"),
        "bad_nakshatras": set(), "blocks": {"adhika", "kharmas", "chaturmas", "pitru_paksha", "guru_asta", "shukra_asta", "panchaka"},
    },
    "vehicle_purchase": {
        "label": "Vehicle purchase", "weekdays": {1, 3, 4, 5}, "bad_weekdays": {2, 6},
        "tithis": {2, 3, 5, 7, 10, 11, 13, 15}, "bad_tithis": {4, 8, 9, 14, 30},
        "nakshatras": _nk("Ashwini", "Rohini", "Mrigashira", "Punarvasu", "Pushya", "Hasta", "Chitra", "Anuradha", "Shravana", "Dhanishta", "Revati"),
        "bad_nakshatras": set(), "blocks": {"adhika", "pitru_paksha"},
    },
    "business_start": {
        "label": "Starting a business / shop opening", "weekdays": {1, 3, 4, 5}, "bad_weekdays": {2, 6},
        "tithis": {2, 3, 5, 7, 10, 11, 13}, "bad_tithis": {4, 8, 9, 14, 30},
        "nakshatras": _nk("Ashwini", "Rohini", "Mrigashira", "Pushya", "Uttara Phalguni", "Hasta", "Chitra", "Anuradha", "Uttara Ashadha", "Shravana", "Dhanishta", "Uttara Bhadrapada", "Revati"),
        "bad_nakshatras": set(), "blocks": {"adhika", "pitru_paksha"},
    },
    "travel": {
        "label": "Starting a journey (Yatra)", "weekdays": {1, 3, 4, 5}, "bad_weekdays": {2, 6},
        "tithis": {2, 3, 5, 7, 10, 11, 13}, "bad_tithis": {4, 8, 9, 14, 30},
        "nakshatras": _nk("Ashwini", "Mrigashira", "Punarvasu", "Pushya", "Hasta", "Anuradha", "Shravana", "Dhanishta", "Revati"),
        "bad_nakshatras": _nk("Bharani", "Krittika", "Ardra", "Ashlesha", "Magha"), "blocks": set(),
    },
    "naming_ceremony": {
        "label": "Naming ceremony (Namkaran)", "weekdays": {1, 3, 4, 5}, "bad_weekdays": {2, 6},
        "tithis": {2, 3, 5, 7, 10, 11, 12, 13}, "bad_tithis": {4, 8, 9, 14, 30},
        "nakshatras": _nk("Ashwini", "Rohini", "Mrigashira", "Punarvasu", "Pushya", "Uttara Phalguni", "Hasta", "Chitra", "Swati", "Anuradha", "Uttara Ashadha", "Shravana", "Dhanishta", "Shatabhisha", "Uttara Bhadrapada", "Revati"),
        "bad_nakshatras": set(), "blocks": {"adhika", "pitru_paksha"},
    },
    "mundan": {
        "label": "First haircut (Mundan / Chudakarma)", "weekdays": {1, 3, 4, 5}, "bad_weekdays": {0, 2, 6},
        "tithis": {2, 3, 5, 7, 10, 11, 13}, "bad_tithis": {4, 8, 9, 14, 15, 30},
        "nakshatras": _nk("Ashwini", "Mrigashira", "Punarvasu", "Pushya", "Hasta", "Chitra", "Swati", "Jyeshtha", "Shravana", "Dhanishta", "Shatabhisha"),
        "bad_nakshatras": set(), "blocks": {"adhika", "kharmas", "chaturmas", "pitru_paksha", "guru_asta", "shukra_asta"},
    },
    "upanayana": {
        "label": "Sacred thread (Upanayana)", "weekdays": {1, 3, 4, 5}, "bad_weekdays": {0, 2, 6},
        "tithis": {2, 3, 5, 10, 11, 12, 13}, "bad_tithis": {4, 8, 9, 14, 15, 30},
        "nakshatras": _nk("Ashwini", "Mrigashira", "Punarvasu", "Pushya", "Hasta", "Chitra", "Swati", "Shravana", "Dhanishta", "Shatabhisha"),
        "bad_nakshatras": set(), "blocks": {"adhika", "kharmas", "chaturmas", "pitru_paksha", "guru_asta", "shukra_asta"},
    },
    "education_start": {
        "label": "Starting education (Vidyarambha)", "weekdays": {1, 3, 4, 5}, "bad_weekdays": {2, 6},
        "tithis": {2, 3, 5, 7, 10, 11, 12}, "bad_tithis": {4, 8, 9, 14, 30},
        "nakshatras": _nk("Ashwini", "Rohini", "Mrigashira", "Punarvasu", "Pushya", "Hasta", "Chitra", "Swati", "Anuradha", "Shravana", "Dhanishta", "Revati"),
        "bad_nakshatras": set(), "blocks": {"adhika", "pitru_paksha"},
    },
    "gold_purchase": {
        "label": "Buying gold / jewellery", "weekdays": {4, 5, 1}, "bad_weekdays": {2, 6},
        "tithis": {2, 3, 5, 7, 10, 11, 13, 15}, "bad_tithis": {4, 8, 9, 14, 30},
        "nakshatras": _nk("Pushya", "Rohini", "Hasta", "Anuradha", "Revati", "Shravana", "Ashwini", "Punarvasu"),
        "bad_nakshatras": set(), "blocks": {"pitru_paksha"},
    },
    "property_purchase": {
        "label": "Buying property / land", "weekdays": {1, 3, 4, 5}, "bad_weekdays": {2, 6},
        "tithis": {2, 3, 5, 7, 10, 11, 13}, "bad_tithis": {4, 8, 9, 14, 30},
        "nakshatras": _nk("Rohini", "Mrigashira", "Uttara Phalguni", "Hasta", "Chitra", "Anuradha", "Uttara Ashadha", "Shravana", "Dhanishta", "Uttara Bhadrapada", "Revati", "Pushya"),
        "bad_nakshatras": set(), "blocks": {"adhika", "pitru_paksha", "chaturmas"},
    },
    "general": {
        "label": "General auspicious start", "weekdays": {1, 3, 4, 5}, "bad_weekdays": {2, 6},
        "tithis": {2, 3, 5, 7, 10, 11, 13}, "bad_tithis": {4, 8, 9, 14, 30},
        "nakshatras": _nk("Ashwini", "Rohini", "Mrigashira", "Punarvasu", "Pushya", "Uttara Phalguni", "Hasta", "Chitra", "Anuradha", "Uttara Ashadha", "Shravana", "Dhanishta", "Uttara Bhadrapada", "Revati"),
        "bad_nakshatras": set(), "blocks": {"adhika"},
    },
}


def activity_list() -> list[dict[str, Any]]:
    return [{"id": k, "label": v["label"], "good_weekdays": [data.VARA_EN[i] for i in sorted(v["weekdays"])],
             "good_tithis": sorted(v["tithis"]), "avoid_tithis": sorted(v["bad_tithis"]),
             "good_nakshatras": [data.NAKSHATRA[i] for i in sorted(v["nakshatras"])],
             "avoid_nakshatras": [data.NAKSHATRA[i] for i in sorted(v["bad_nakshatras"])],
             "hard_blocks": sorted(v["blocks"])} for k, v in ACTIVITIES.items()]


def _day_blocks(E: Ephem, frame: astro.DayFrame, wanted: set[str]) -> list[str]:
    """Day-level hard blocks active for this Panchang day."""
    out = []
    mid = frame.midday
    month = hc.lunar_month_at(E, frame.sunrise)
    tn_sr = int(E.elongation(frame.sunrise) // 12.0) + 1
    if "adhika" in wanted and month["adhika"]:
        out.append("Adhika (leap) month")
    if "kharmas" in wanted and astro.sign_of(E.sun(mid)) in (8, 11):
        out.append("Kharmas (Sun in Dhanu or Meena)")
    if "chaturmas" in wanted:
        m = month["number0"]
        if (m == 3 and tn_sr >= 11) or m in (4, 5, 6) or (m == 7 and tn_sr < 11):
            if not month["adhika"]:
                out.append("Chaturmas (Devshayani to Prabodhini Ekadashi)")
    if "pitru_paksha" in wanted and month["number0"] == 5 and not month["adhika"] and tn_sr > 15:
        out.append("Pitru Paksha")
    sun_t = E.tropical(astro.SUN, mid)[0]
    for key, body, orb, nm in (("guru_asta", astro.JUPITER, 11.0, "Guru (Jupiter) asta"), ("shukra_asta", astro.VENUS, 10.0, "Shukra (Venus) asta")):
        if key in wanted:
            diff = abs(astro.wrap180(E.tropical(body, mid)[0] - sun_t))
            if diff < orb:
                out.append(f"{nm}: combust within {orb:g} degrees of the Sun")
    return out


def find_muhurta(E: Ephem, loc: Location, options: PanchangOptions, activity: str, start: date, end: date,
                 birth_sign: Optional[int] = None, birth_nak: Optional[int] = None, top_n: int = 10,
                 include_night: bool = False, min_window_minutes: float = 24.0) -> dict[str, Any]:
    if activity not in ACTIVITIES:
        raise PanchangError(f"Unknown activity '{activity}'. Choose one of {sorted(ACTIVITIES)}")
    rules = ACTIVITIES[activity]
    days_out: list[dict[str, Any]] = []
    d = start
    while d <= end:
        frame = astro.day_frame(d, loc, options)
        blocks = _day_blocks(E, frame, rules["blocks"])
        a = frame.sunrise
        b = frame.next_sunrise if include_night else frame.sunset
        entry: dict[str, Any] = {"date": d.isoformat(), "weekday": data.VARA_EN[frame.weekday], "blocked": bool(blocks), "blocked_by": blocks, "windows": []}
        if blocks:
            days_out.append(entry)
            d += timedelta(days=1)
            continue
        # breakpoints from all moving elements
        cuts = {a, b}
        for kind in ("tithi", "nakshatra", "yoga", "karana", "moon_sign"):
            for seg in elements.timeline(E, kind, a, b):
                for t in (seg["start_jd"], seg["end_jd"]):
                    if a < t < b:
                        cuts.add(t)
        bad_windows = [mu.rahu_kala(frame), mu.yamaganda(frame), mu.gulika_kala(frame), *mu.dur_muhurta(frame),
                       *mu.nakshatra_windows(E, frame)["varjyam"]]
        for w in bad_windows:
            for t in (w["start_jd"], w["end_jd"]):
                if a < t < b:
                    cuts.add(t)
        pts = sorted(cuts)
        wd = frame.weekday
        amrit = mu.nakshatra_windows(E, frame)["amrit_kalam"]
        abh = mu.abhijit(frame)
        sp_yogas = [y for y in special.special_yogas(E, frame) if y["quality"] == "auspicious"]
        ivs = []
        for s, e in zip(pts[:-1], pts[1:]):
            if (e - s) * 1440.0 < 1.0:
                continue
            m = 0.5 * (s + e)
            reasons_p: list[str] = []
            reasons_n: list[str] = []
            hard: list[str] = []
            score = 50.0
            # weekday
            if wd in rules["weekdays"]:
                score += 12
                reasons_p.append(f"{data.VARA_EN[wd]} is a recommended weekday")
            elif wd in rules["bad_weekdays"]:
                score -= 18
                reasons_n.append(f"{data.VARA_EN[wd]} is a discouraged weekday")
            ti = int(E.elongation(m) // 12.0)
            tn = ti + 1
            ptn = tn if tn <= 15 else tn - 15
            if tn in rules["bad_tithis"] or ptn in rules["bad_tithis"] and ptn not in (15,) or (tn == 30 and 30 in rules["bad_tithis"]):
                score -= 20
                reasons_n.append(f"{data.tithi_name(tn)} tithi is discouraged")
            elif ptn in rules["tithis"]:
                score += 12
                reasons_p.append(f"{data.tithi_name(tn)} tithi is recommended")
            if tn <= 15:
                score += 3
            nk = astro.nakshatra_of(E.moon(m))[0]
            if nk in rules["nakshatras"]:
                score += 14
                reasons_p.append(f"{data.NAKSHATRA[nk]} nakshatra is recommended")
            elif nk in rules["bad_nakshatras"]:
                score -= 18
                reasons_n.append(f"{data.NAKSHATRA[nk]} nakshatra is discouraged")
            yi = int(E.yoga_sum(m) // astro.NAK_SPAN)
            if yi in data.YOGA_INAUSPICIOUS:
                score -= 16
                reasons_n.append(f"{data.YOGA[yi]} yoga is inauspicious")
                if yi in (16, 26):
                    hard.append(f"{data.YOGA[yi]} yoga (Vyatipata/Vaidhriti) is avoided for all auspicious work")
            ki = int(E.elongation(m) // 6.0)
            if data.karana_is_vishti(ki + 1):
                hard.append("Vishti (Bhadra) karana")
            msign = astro.sign_of(E.moon(m))
            if "panchaka" in rules["blocks"] and msign in (10, 11):
                hard.append("Panchaka (Moon in Kumbha/Meena)")
            if msign in (7,) and activity in ("marriage",):
                pass
            if birth_sign is not None:
                house = (msign - birth_sign) % 12 + 1
                if house in data.CHANDRABALA_GOOD_HOUSES:
                    score += 8
                    reasons_p.append(f"Chandrabalam good (Moon in house {house} from your Moon sign)")
                else:
                    score -= 12
                    reasons_n.append(f"Chandrabalam weak (Moon in house {house} from your Moon sign)")
            if birth_nak is not None:
                tara = special.tara_of(birth_nak, nk)
                if tara["favourable"]:
                    score += 8
                    reasons_p.append(f"Tarabalam good ({tara['tara']})")
                else:
                    score -= 12
                    reasons_n.append(f"Tarabalam weak ({tara['tara']})")
            for w in bad_windows:
                if w["start_jd"] <= m < w["end_jd"]:
                    hard.append(w["name"])
            if abh["effective"] and abh["start_jd"] <= m < abh["end_jd"]:
                score += 6
                reasons_p.append("Abhijit Muhurta")
            for w in amrit:
                if w["start_jd"] <= m < w["end_jd"]:
                    score += 6
                    reasons_p.append("Amrit Kalam")
            yoga_sp = [y["name"] for y in sp_yogas if y["start_jd"] <= m < y["end_jd"]]
            if yoga_sp:
                score += 8
                reasons_p.append(", ".join(yoga_sp))
            ivs.append({"start_jd": s, "end_jd": e, "score": max(0.0, min(100.0, round(score, 1))), "hard": hard,
                        "plus": reasons_p, "minus": reasons_n})
        good = [i for i in ivs if not i["hard"]]
        # merge adjacent intervals with identical reasons into windows
        merged: list[dict[str, Any]] = []
        for iv in good:
            if merged and abs(merged[-1]["end_jd"] - iv["start_jd"]) < 1e-7 and merged[-1]["plus"] == iv["plus"] and merged[-1]["minus"] == iv["minus"]:
                merged[-1]["end_jd"] = iv["end_jd"]
            else:
                merged.append(dict(iv))
        merged = [w for w in merged if (w["end_jd"] - w["start_jd"]) * 1440.0 >= min_window_minutes]
        merged.sort(key=lambda w: (-w["score"], w["start_jd"]))
        entry["windows"] = [{"start_jd": w["start_jd"], "end_jd": w["end_jd"], "minutes": round((w["end_jd"] - w["start_jd"]) * 1440.0, 1),
                             "score": w["score"], "why_good": w["plus"], "cautions": w["minus"]} for w in merged[:3]]
        entry["best_score"] = entry["windows"][0]["score"] if entry["windows"] else 0.0
        if not entry["windows"]:
            reason = sorted({h for iv in ivs for h in iv["hard"]})
            entry["blocked"] = True
            entry["blocked_by"] = reason or ["no clean window of the minimum length"]
        days_out.append(entry)
        d += timedelta(days=1)
    ranked = sorted([x for x in days_out if not x["blocked"]], key=lambda x: (-x["best_score"], x["date"]))
    return {"activity": activity, "label": rules["label"], "range": [start.isoformat(), end.isoformat()],
            "personalised": {"moon_sign": astro.SIGNS[birth_sign] if birth_sign is not None else None,
                             "nakshatra": data.NAKSHATRA[birth_nak] if birth_nak is not None else None},
            "best_days": ranked[:top_n], "blocked_days": [{"date": x["date"], "weekday": x["weekday"], "blocked_by": x["blocked_by"]}
                                                          for x in days_out if x["blocked"]],
            "days_examined": len(days_out)}
