"""Hindu luni-solar calendar: lunar months, adhika masa, years, seasons, sankrantis, regional solar months.

Rules used (all validated against Drik Panchang for 2026, including the Adhika Jyeshtha of 17 May - 15 Jun 2026):

* A lunar month (amanta) runs new moon to new moon. Its name comes from the sidereal sign the Sun is in at the START
  of the month: Sun in Meena -> Chaitra, Mesha -> Vaishakha, ..., Kumbha -> Phalguna.
* A lunar month in which the Sun does not change sign (same sign at both new moons) is ADHIKA (leap) and carries the
  name of the regular month that follows it. A month holding two sankrantis is KSHAYA (very rare: flagged).
* Purnimanta naming: the Krishna paksha of amanta month N is called month N+1. Adhika months keep their "Adhika X"
  label for both pakshas (as Drik Panchang shows them).
* Years: Vikram Samvat (Chaitradi) = Gregorian + 57 from Chaitra, else + 56. Gujarati (Kartikadi) VS rolls over at
  Kartika Shukla Pratipada. Shaka = VS - 135. Kali = Shaka + 3179.
* Samvatsara (60 year cycle): South = (Shaka + 12) mod 60; North = (VS + 10) mod 60.
"""

from __future__ import annotations

from datetime import date, datetime, timedelta
from typing import Any, Optional

import astro
import data
from astro import DayFrame, Ephem, find_crossing, norm360
from state import Location, PanchangError


# ------------------------------------------------------------------------------------------------
# new moons, full moons, sankrantis
# ------------------------------------------------------------------------------------------------
def new_moon_before(E: Ephem, jd: float) -> float:
    return find_crossing(E.elongation, 0.0, jd, -1, 0.5)


def new_moon_after(E: Ephem, jd: float) -> float:
    return find_crossing(E.elongation, 0.0, jd, +1, 0.5)


def full_moon_after(E: Ephem, jd: float) -> float:
    return find_crossing(E.elongation, 180.0, jd, +1, 0.5)


def new_and_full_moons(E: Ephem, jd_a: float, jd_b: float) -> list[dict[str, Any]]:
    """All new and full moons in [jd_a, jd_b], sorted."""
    out = []
    for target, kind in ((0.0, "new"), (180.0, "full")):
        t = jd_a - 1e-6
        while True:
            t = find_crossing(E.elongation, target, t + 1e-6, +1, 0.5)
            if t > jd_b:
                break
            out.append({"kind": kind, "jd": t})
    out.sort(key=lambda r: r["jd"])
    return out


def sankrantis(E: Ephem, jd_a: float, jd_b: float) -> list[dict[str, Any]]:
    """Every instant the Sun enters a sidereal sign between jd_a and jd_b."""
    out = []
    s = astro.sign_of(E.sun(jd_a))
    t = jd_a
    while True:
        nxt = (s + 1) % 12
        t = find_crossing(E.sun, nxt * 30.0, t, +1, 1.0, limit_days=40)
        if t > jd_b:
            break
        out.append({"sign_index": nxt, "jd": t})
        s = nxt
    return out


def last_sankranti_before(E: Ephem, jd: float) -> dict[str, Any]:
    s = astro.sign_of(E.sun(jd))
    t = find_crossing(E.sun, s * 30.0, jd, -1, 1.0, limit_days=40)
    return {"sign_index": s, "jd": t}


# ------------------------------------------------------------------------------------------------
# lunar month
# ------------------------------------------------------------------------------------------------
def lunar_month_at(E: Ephem, jd: float) -> dict[str, Any]:
    """The amanta lunar month (new moon to new moon) that contains `jd`."""
    nm0 = new_moon_before(E, jd)
    nm1 = new_moon_after(E, nm0 + 1.0)
    r0 = astro.sign_of(E.sun(nm0))
    r1 = astro.sign_of(E.sun(nm1))
    adhika = r0 == r1
    kshaya = ((r1 - r0) % 12) == 2
    no0 = (r0 + 1) % 12  # 0 = Chaitra
    return {
        "number0": no0,
        "name": data.MASA[no0],
        "adhika": adhika,
        "kshaya": kshaya,
        "start_jd": nm0,
        "end_jd": nm1,
        "sun_sign_at_start": r0,
        "sun_sign_at_end": r1,
    }


def month_labels(month: dict[str, Any], tithi_number: int) -> dict[str, Any]:
    """Amanta and purnimanta names for a date with the given tithi number (1..30)."""
    krishna = tithi_number > 15
    no0 = month["number0"]
    amanta = ("Adhika " if month["adhika"] else "") + data.MASA[no0]
    if month["adhika"]:
        purn = amanta
        purn_no0 = no0
    elif krishna:
        purn_no0 = (no0 + 1) % 12
        purn = data.MASA[purn_no0]
    else:
        purn_no0 = no0
        purn = data.MASA[no0]
    return {
        "amanta": amanta,
        "amanta_hi": ("अधिक " if month["adhika"] else "") + data.MASA_HI[no0],
        "amanta_number": no0 + 1,
        "purnimanta": purn,
        "purnimanta_hi": ("अधिक " if month["adhika"] else "") + data.MASA_HI[purn_no0],
        "purnimanta_number": purn_no0 + 1,
        "adhika": month["adhika"],
        "kshaya": month["kshaya"],
    }


# ------------------------------------------------------------------------------------------------
# years
# ------------------------------------------------------------------------------------------------
def vikram_year(month_number0: int, greg: date) -> int:
    """Chaitradi Vikram Samvat. month_number0: amanta month index of the date (0 = Chaitra)."""
    if month_number0 >= 9 and greg.month <= 4:  # Pausha, Magha, Phalguna seen in Jan-Apr
        return greg.year + 56
    return greg.year + 57


def year_info(month_number0: int, greg: date) -> dict[str, Any]:
    vs = vikram_year(month_number0, greg)
    shaka = vs - 135
    gujarati = vs if month_number0 >= 7 else vs - 1  # Kartika (index 7) onwards
    s_idx = (shaka + 12) % 60
    n_idx = (vs + 10) % 60
    return {
        "vikram_samvat": vs,
        "vikram_samvat_gujarati": gujarati,
        "shaka_samvat": shaka,
        "kali_yuga_year": shaka + 3179,
        "samvatsara_south": data.SAMVATSARA[(s_idx - 1) % 60],
        "samvatsara_south_number": s_idx if s_idx else 60,
        "samvatsara_north": data.SAMVATSARA[(n_idx - 1) % 60],
        "samvatsara_north_number": n_idx if n_idx else 60,
    }


# ------------------------------------------------------------------------------------------------
# seasons and ayana
# ------------------------------------------------------------------------------------------------
def ritu_info(E: Ephem, jd: float, lunar_month_number0: int) -> dict[str, Any]:
    """Vedic ritu (from the Sun's sidereal sign, as Drik shows it) and Drik/tropical ritu (from the Sun's tropical longitude)."""
    vedic = ((astro.sign_of(E.sun(jd)) + 1) % 12) // 2  # Meena+Mesha = Vasanta ... Kumbha+Meena handled by the shift
    trop = E.tropical(astro.SUN, jd)[0]
    drik = int(norm360(trop) // 60)
    return {
        "vedic": {"name": data.RITU[vedic], "english": data.RITU_EN[vedic], "name_hi": data.RITU_HI[vedic]},
        "drik": {"name": data.RITU[drik], "english": data.RITU_EN[drik], "name_hi": data.RITU_HI[drik]},
    }


def ayana_info(E: Ephem, jd: float) -> dict[str, Any]:
    sid = astro.sign_of(E.sun(jd))
    vedic = "Uttarayana" if sid in (9, 10, 11, 0, 1, 2) else "Dakshinayana"
    trop = norm360(E.tropical(astro.SUN, jd)[0])
    drik = "Uttarayana" if (trop >= 270.0 or trop < 90.0) else "Dakshinayana"
    return {"vedic": vedic, "drik": drik}


# ------------------------------------------------------------------------------------------------
# regional solar calendars
# ------------------------------------------------------------------------------------------------
def _solar_month_start_date(S_jd: float, kind: str, loc: Location, options: Any) -> date:
    """First civil date of the solar month that began at sankranti time S_jd, by regional rule."""
    tz = loc.tz
    dt = astro.jd_to_dt(S_jd, tz)
    # Panchang day P that contains S
    d = dt.date()
    if S_jd < astro.day_frame(d, loc, options).sunrise:
        d -= timedelta(days=1)
    f = astro.day_frame(d, loc, options)
    if kind == "odia":
        return d
    if kind == "tamil":
        return d if S_jd < f.sunset else d + timedelta(days=1)
    if kind == "malayalam":
        return d if S_jd < f.sunrise + 0.6 * f.day_len else d + timedelta(days=1)
    if kind == "bengali":
        return d + timedelta(days=1) if S_jd < f.midnight else d + timedelta(days=2)
    raise PanchangError("unknown solar calendar")


def solar_dates(E: Ephem, loc: Location, options: Any, d: date, frame: DayFrame) -> dict[str, Any]:
    """Tamil / Malayalam / Bengali / Odia month and day number for a civil date."""
    out: dict[str, Any] = {}
    names = {"tamil": data.TAMIL_MONTH, "malayalam": data.MALAYALAM_MONTH, "bengali": data.BENGALI_MONTH, "odia": data.ODIA_MONTH}
    for kind in ("tamil", "malayalam", "bengali", "odia"):
        S = last_sankranti_before(E, frame.next_sunrise)
        start = _solar_month_start_date(S["jd"], kind, loc, options)
        if start > d:
            S = last_sankranti_before(E, S["jd"] - 1.0)
            start = _solar_month_start_date(S["jd"], kind, loc, options)
        out[kind] = {"month": names[kind][S["sign_index"]], "day": (d - start).days + 1,
                     "month_started": start.isoformat(), "sun_sign": astro.SIGNS[S["sign_index"]]}
    # regional year numbers
    g = d
    out["malayalam"]["kollam_year"] = g.year - 824 if (g.month, g.day) >= (8, 17) else g.year - 825
    out["bengali"]["bangabda_year"] = g.year - 593 if (g.month, g.day) >= (4, 15) else g.year - 594
    return out


# ------------------------------------------------------------------------------------------------
# full calendar record for a Panchang day
# ------------------------------------------------------------------------------------------------
def calendar_for_day(E: Ephem, loc: Location, options: Any, d: date, frame: DayFrame, tithi_number_at_sunrise: int) -> dict[str, Any]:
    month = lunar_month_at(E, frame.sunrise)
    labels = month_labels(month, tithi_number_at_sunrise)
    years = year_info(month["number0"], d)
    sun_sign = astro.sign_of(E.sun(frame.sunrise))
    primary = labels["purnimanta"] if options.month_system == "purnimanta" else labels["amanta"]
    return {
        "lunar_month": {
            **labels,
            "primary_system": options.month_system,
            "primary": primary,
            "start_jd": month["start_jd"],
            "end_jd": month["end_jd"],
        },
        "paksha": "Shukla" if tithi_number_at_sunrise <= 15 else "Krishna",
        "years": years,
        "ritu": ritu_info(E, frame.sunrise, month["number0"]),
        "ayana": ayana_info(E, frame.sunrise),
        "sun_sign_at_sunrise": {"name": astro.SIGNS[sun_sign], "name_en": astro.SIGNS_EN[sun_sign], "name_hi": data.RASHI_HI[sun_sign]},
        "solar_calendars": solar_dates(E, loc, options, d, frame),
    }
