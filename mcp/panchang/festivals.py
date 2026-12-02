"""Festival and vrata calendar engine.

A festival is defined by (amanta month, paksha, tithi, observance rule). The engine finds the lunar month, the exact
tithi interval and then picks the civil date by the rule used in the Dharmashastra / Drik tradition:

  sunrise    tithi holds at sunrise (Udaya tithi)            purvahna   first half of the day
  madhyahna  3rd of 5 day parts                               aparahna   4th of 5 day parts
  pradosh    sunset to sunset+2h24m                           nishita    8th night muhurta (midnight)
  moonrise   tithi holds at moonrise                          arunodaya  96 minutes before sunrise

The day with the largest overlap between the tithi and the rule window wins; exact ties go to the first or last day
as the festival's `tie` says. When the tithi never touches the window (kshaya), the day with the most overlap with the
whole Panchang day is used.

Adhika months: ordinary festivals are celebrated only in the regular (nija) month, which is the shastric rule.
Ekadashi (Padmini / Parama), Pradosh, Sankashti, Purnima and Amavasya vratas are also listed in the adhika month.
Known difference: Drik Panchang observes a few festivals (e.g. Ganga Dussehra in 2026) in the Shukla paksha of the
adhika month; this engine follows the nija-month rule and says so in `notes`.
"""

from __future__ import annotations

from datetime import date, timedelta
from typing import Any, Optional

import astro
import data
import elements
import hindu_calendar as hc
import muhurta as mu
from astro import DayFrame, Ephem
from state import Location, PanchangError, PanchangOptions

# month index 0 = Chaitra (amanta). paksha 'S' = Shukla, 'K' = Krishna. tithi is 1..15 inside the paksha.
FESTIVALS: list[dict[str, Any]] = [
    # ---- Chaitra ----
    {"id": "ugadi", "name": "Ugadi / Gudi Padwa (Hindu New Year, Chaitra Navratri begins)", "cat": "major", "m": 0, "p": "S", "t": 1, "rule": "sunrise", "tie": "first"},
    {"id": "rama_navami", "name": "Rama Navami", "cat": "major", "m": 0, "p": "S", "t": 9, "rule": "madhyahna", "tie": "first"},
    {"id": "mahavir_jayanti", "name": "Mahavir Jayanti", "cat": "jayanti", "m": 0, "p": "S", "t": 13, "rule": "sunrise", "tie": "first"},
    {"id": "hanuman_jayanti", "name": "Hanuman Jayanti (Chaitra Purnima)", "cat": "jayanti", "m": 0, "p": "S", "t": 15, "rule": "sunrise", "tie": "first"},
    # ---- Vaishakha ----
    {"id": "akshaya_tritiya", "name": "Akshaya Tritiya", "cat": "major", "m": 1, "p": "S", "t": 3, "rule": "purvahna", "tie": "first", "sel": "first_touch"},
    {"id": "parashurama_jayanti", "name": "Parashurama Jayanti", "cat": "jayanti", "m": 1, "p": "S", "t": 3, "rule": "pradosh", "tie": "first"},
    {"id": "shankaracharya_jayanti", "name": "Adi Shankaracharya Jayanti", "cat": "jayanti", "m": 1, "p": "S", "t": 5, "rule": "madhyahna", "tie": "first"},
    {"id": "narasimha_jayanti", "name": "Narasimha Jayanti", "cat": "jayanti", "m": 1, "p": "S", "t": 14, "rule": "pradosh", "tie": "first"},
    {"id": "buddha_purnima", "name": "Buddha Purnima", "cat": "major", "m": 1, "p": "S", "t": 15, "rule": "sunrise", "tie": "first"},
    {"id": "shani_jayanti", "name": "Shani Jayanti", "cat": "jayanti", "m": 1, "p": "K", "t": 15, "rule": "aparahna", "tie": "first"},
    {"id": "vat_savitri", "name": "Vat Savitri Vrat", "cat": "vrat", "m": 1, "p": "K", "t": 15, "rule": "aparahna", "tie": "first"},
    # ---- Jyeshtha ----
    {"id": "ganga_dussehra", "name": "Ganga Dussehra", "cat": "major", "m": 2, "p": "S", "t": 10, "rule": "sunrise", "tie": "first"},
    # ---- Ashadha ----
    {"id": "rath_yatra", "name": "Jagannath Rath Yatra", "cat": "major", "m": 3, "p": "S", "t": 2, "rule": "sunrise", "tie": "first"},
    {"id": "guru_purnima", "name": "Guru Purnima (Vyasa Purnima)", "cat": "major", "m": 3, "p": "S", "t": 15, "rule": "sunrise", "tie": "first"},
    # ---- Shravana ----
    {"id": "nag_panchami", "name": "Nag Panchami", "cat": "major", "m": 4, "p": "S", "t": 5, "rule": "madhyahna", "tie": "first"},
    {"id": "raksha_bandhan", "name": "Raksha Bandhan (Shravana Purnima)", "cat": "major", "m": 4, "p": "S", "t": 15, "rule": "aparahna", "tie": "first", "bhadra": {"fallback_rule": "day"},
     "note": "Rakhi is tied after Bhadra (Vishti karana) ends; check the `bhadra` windows of that day."},
    {"id": "janmashtami", "name": "Krishna Janmashtami (Smarta)", "cat": "major", "m": 4, "p": "K", "t": 8, "rule": "nishita", "tie": "first",
     "note": "Smarta rule: Ashtami at midnight. Vaishnava (ISKCON) observance usually falls on the next day."},
    # ---- Bhadrapada ----
    {"id": "hartalika_teej", "name": "Hartalika Teej", "cat": "vrat", "m": 5, "p": "S", "t": 3, "rule": "purvahna", "tie": "first"},
    {"id": "ganesh_chaturthi", "name": "Ganesh Chaturthi", "cat": "major", "m": 5, "p": "S", "t": 4, "rule": "madhyahna", "tie": "first"},
    {"id": "rishi_panchami", "name": "Rishi Panchami", "cat": "vrat", "m": 5, "p": "S", "t": 5, "rule": "madhyahna", "tie": "first"},
    {"id": "radha_ashtami", "name": "Radha Ashtami", "cat": "jayanti", "m": 5, "p": "S", "t": 8, "rule": "madhyahna", "tie": "first"},
    {"id": "anant_chaturdashi", "name": "Anant Chaturdashi (Ganesh Visarjan)", "cat": "major", "m": 5, "p": "S", "t": 14, "rule": "purvahna", "tie": "first"},
    {"id": "sarva_pitru_amavasya", "name": "Sarva Pitru Amavasya (Mahalaya)", "cat": "major", "m": 5, "p": "K", "t": 15, "rule": "aparahna", "tie": "first"},
    # ---- Ashwina ----
    {"id": "sharad_navratri", "name": "Sharad Navratri begins (Ghatasthapana)", "cat": "major", "m": 6, "p": "S", "t": 1, "rule": "sunrise", "tie": "first"},
    {"id": "durga_ashtami", "name": "Durga Ashtami", "cat": "major", "m": 6, "p": "S", "t": 8, "rule": "sunrise", "tie": "first"},
    {"id": "maha_navami", "name": "Maha Navami", "cat": "major", "m": 6, "p": "S", "t": 9, "rule": "madhyahna", "tie": "first"},
    {"id": "vijayadashami", "name": "Vijayadashami (Dussehra)", "cat": "major", "m": 6, "p": "S", "t": 10, "rule": "aparahna", "tie": "first"},
    {"id": "sharad_purnima", "name": "Sharad Purnima (Kojagari)", "cat": "major", "m": 6, "p": "S", "t": 15, "rule": "nishita", "tie": "first"},
    {"id": "karwa_chauth", "name": "Karwa Chauth", "cat": "vrat", "m": 6, "p": "K", "t": 4, "rule": "moonrise", "tie": "first"},
    {"id": "ahoi_ashtami", "name": "Ahoi Ashtami", "cat": "vrat", "m": 6, "p": "K", "t": 8, "rule": "pradosh", "tie": "first"},
    {"id": "dhanteras", "name": "Dhanteras (Dhanatrayodashi)", "cat": "major", "m": 6, "p": "K", "t": 13, "rule": "pradosh", "tie": "first"},
    {"id": "naraka_chaturdashi", "name": "Naraka Chaturdashi (Choti Diwali)", "cat": "major", "m": 6, "p": "K", "t": 14, "rule": "arunodaya", "tie": "first"},
    {"id": "diwali", "name": "Diwali (Lakshmi Puja)", "cat": "major", "m": 6, "p": "K", "t": 15, "rule": "pradosh", "tie": "last"},
    # ---- Kartika ----
    {"id": "govardhan_puja", "name": "Govardhan Puja / Annakut (Gujarati New Year)", "cat": "major", "m": 7, "p": "S", "t": 1, "rule": "aparahna", "tie": "first"},
    {"id": "bhai_dooj", "name": "Bhai Dooj (Yama Dwitiya)", "cat": "major", "m": 7, "p": "S", "t": 2, "rule": "aparahna", "tie": "first"},
    {"id": "chhath", "name": "Chhath Puja (Sandhya Arghya)", "cat": "major", "m": 7, "p": "S", "t": 6, "rule": "pradosh", "tie": "first"},
    {"id": "tulsi_vivah", "name": "Tulsi Vivah", "cat": "vrat", "m": 7, "p": "S", "t": 12, "rule": "sunrise", "tie": "first"},
    {"id": "kartik_purnima", "name": "Kartik Purnima / Dev Diwali / Guru Nanak Jayanti", "cat": "major", "m": 7, "p": "S", "t": 15, "rule": "pradosh", "tie": "first"},
    {"id": "kalabhairava_jayanti", "name": "Kalabhairava Jayanti (Kalashtami)", "cat": "jayanti", "m": 7, "p": "K", "t": 8, "rule": "pradosh", "tie": "first"},
    # ---- Margashirsha ----
    {"id": "vivah_panchami", "name": "Vivah Panchami", "cat": "vrat", "m": 8, "p": "S", "t": 5, "rule": "madhyahna", "tie": "first"},
    {"id": "datta_jayanti", "name": "Datta Jayanti (Margashirsha Purnima)", "cat": "jayanti", "m": 8, "p": "S", "t": 15, "rule": "pradosh", "tie": "first"},
    # ---- Pausha ----
    {"id": "mauni_amavasya_pausha", "name": "Pausha Amavasya", "cat": "vrat", "m": 9, "p": "K", "t": 15, "rule": "sunrise", "tie": "first"},
    # ---- Magha ----
    {"id": "vasant_panchami", "name": "Vasant Panchami (Saraswati Puja)", "cat": "major", "m": 10, "p": "S", "t": 5, "rule": "purvahna", "tie": "first"},
    {"id": "ratha_saptami", "name": "Ratha Saptami", "cat": "major", "m": 10, "p": "S", "t": 7, "rule": "sunrise", "tie": "first"},
    {"id": "bhishma_ashtami", "name": "Bhishma Ashtami", "cat": "vrat", "m": 10, "p": "S", "t": 8, "rule": "madhyahna", "tie": "first"},
    {"id": "maha_shivaratri", "name": "Maha Shivaratri", "cat": "major", "m": 10, "p": "K", "t": 14, "rule": "nishita", "tie": "first"},
    # ---- Phalguna ----
    {"id": "holika_dahan", "name": "Holika Dahan", "cat": "major", "m": 11, "p": "S", "t": 15, "rule": "pradosh", "tie": "first", "bhadra": {"fallback": "next_day"},
     "note": "Holika Dahan should be done in Pradosh after Bhadra ends; check the `bhadra` windows."},
]

# Ekadashi names by purnimanta month number0 (0 = Chaitra): (Krishna, Shukla)
EKADASHI = [
    ("Papmochani", "Kamada"), ("Varuthini", "Mohini"), ("Apara", "Nirjala"), ("Yogini", "Devshayani"),
    ("Kamika", "Shravana Putrada"), ("Aja", "Parivartini"), ("Indira", "Papankusha"), ("Rama", "Devutthana (Prabodhini)"),
    ("Utpanna", "Mokshada"), ("Saphala", "Pausha Putrada"), ("Shattila", "Jaya"), ("Vijaya", "Amalaki"),
]

CATEGORIES = ["major", "jayanti", "vrat", "ekadashi", "pradosh", "sankashti", "vinayaka_chaturthi", "masik_shivaratri",
              "purnima", "amavasya", "skanda_shashthi", "sankranti", "regional", "eclipse"]

_PRADOSH_NAME = ["Ravi", "Soma", "Bhauma", "Budha", "Guru", "Shukra", "Shani"]


# ------------------------------------------------------------------------------------------------
# lunar month chain
# ------------------------------------------------------------------------------------------------
def month_chain(E: Ephem, jd_a: float, jd_b: float) -> list[dict[str, Any]]:
    nm0 = hc.new_moon_before(E, jd_a)
    out = []
    guard = 0
    while nm0 < jd_b and guard < 400:
        guard += 1
        nm1 = hc.new_moon_after(E, nm0 + 1.0)
        r0 = astro.sign_of(E.sun(nm0))
        r1 = astro.sign_of(E.sun(nm1))
        out.append({"number0": (r0 + 1) % 12, "adhika": r0 == r1, "kshaya": ((r1 - r0) % 12) == 2,
                    "start_jd": nm0, "end_jd": nm1})
        nm0 = nm1
    return out


def tithi_interval(E: Ephem, month: dict[str, Any], paksha: str, t: int) -> tuple[float, float]:
    """Exact (start, end) JD of the tithi in the amanta month. t = 1..15 inside the paksha."""
    n = t if paksha == "S" else 15 + t  # 1..30
    nm0, nm1 = month["start_jd"], month["end_jd"]
    if n == 1:
        ts = nm0
    else:
        ts = astro.find_crossing(E.elongation, (n - 1) * 12.0, nm0, +1, 0.1)
    te = nm1 if n == 30 else astro.find_crossing(E.elongation, (n * 12.0) % 360.0, ts + 1e-6, +1, 0.1)
    return ts, te


# ------------------------------------------------------------------------------------------------
# observance day selection
# ------------------------------------------------------------------------------------------------
def rule_window(rule: str, f: DayFrame, loc: Location, options: PanchangOptions) -> tuple[float, float]:
    dl = f.day_len
    if rule == "sunrise":
        return f.sunrise, f.sunrise + 1e-6
    if rule == "purvahna":
        return f.sunrise, f.midday
    if rule == "madhyahna":
        return f.sunrise + 0.4 * dl, f.sunrise + 0.6 * dl
    if rule == "aparahna":
        return f.sunrise + 0.6 * dl, f.sunrise + 0.8 * dl
    if rule == "pradosh":
        s = mu.pradosh_kala(f)
        return s["start_jd"], s["end_jd"]
    if rule == "nishita":
        return mu.night_muhurta(f, 8, "following")
    if rule == "arunodaya":
        return f.sunrise - 96.0 / 1440.0, f.sunrise
    if rule == "moonrise":
        mr = astro.moon_events(f, loc, options.sunrise_definition)["moonrise"]
        if mr is None:
            return f.sunrise, f.sunrise + 1e-6  # no moonrise this day: never selected unless nothing else
        return mr, mr + 1e-6
    if rule == "day":
        return f.sunrise, f.next_sunrise
    raise PanchangError(f"unknown rule {rule}")


def _overlap(ts: float, te: float, ws: float, we: float) -> float:
    if we - ws <= 2e-6:  # an instant
        return 1e-6 if ts <= ws < te else 0.0
    return max(0.0, min(te, we) - max(ts, ws))


def _vishti_intervals(E: Ephem, ts: float, te: float) -> list[tuple[float, float]]:
    out = []
    for k in elements.timeline(E, "karana", ts - 1.0, te + 1.0):
        if data.karana_is_vishti(k["index"] + 1):
            out.append((k["start_jd"], k["end_jd"]))
    return out


def _bhadra_overlap(bh: list[tuple[float, float]], a: float, b: float) -> float:
    return sum(max(0.0, min(b, e) - max(a, s)) for s, e in bh)


def observance_day(E: Ephem, loc: Location, options: PanchangOptions, ts: float, te: float, rule: str, tie: str = "first",
                   sel: str = "max", bhadra: Optional[dict[str, Any]] = None) -> tuple[date, dict[str, Any]]:
    """Choose the civil date for a tithi interval [ts, te].

    sel='max'         day with the largest overlap between tithi and the rule window (ties by `tie`).
    sel='first_touch' first day on which the tithi touches the window at all.
    bhadra            {'fallback_rule': 'day'} or {'fallback': 'next_day'}: only Bhadra-free overlap counts (Raksha
                      Bandhan, Holika Dahan); if nothing is left, use the fallback.
    """
    d0 = astro.jd_to_dt(ts, loc.tz).date() - timedelta(days=1)
    d1 = astro.jd_to_dt(te, loc.tz).date() + timedelta(days=1)
    days = [d0 + timedelta(days=i) for i in range((d1 - d0).days + 1)]
    bh = _vishti_intervals(E, ts, te) if bhadra else []

    def collect(r: str, daylight_only: bool = False) -> list[tuple[float, date, float, float]]:
        res = []
        for d in days:
            f = astro.day_frame(d, loc, options)
            if r == "moonrise" and astro.moon_events(f, loc, options.sunrise_definition)["moonrise"] is None:
                continue
            if r == "day" and daylight_only:
                ws, we = f.sunrise, f.sunset
            else:
                ws, we = rule_window(r, f, loc, options)
            ov = _overlap(ts, te, ws, we)
            if ov > 0 and bh:
                a, b = max(ts, ws), min(te, we)
                ov = max(0.0, ov - _bhadra_overlap(bh, a, b)) if we - ws > 2e-6 else (0.0 if _bhadra_overlap(bh, ws, ws + 1e-6) > 0 else ov)
            if ov > 1e-9:
                res.append((ov, d, ws, we))
        return res

    used = rule
    cands = collect(rule)
    if not cands and bhadra and bhadra.get("fallback_rule"):
        used = f"{bhadra['fallback_rule']} (Bhadra-free daytime: Bhadra covers the {rule} window)"
        cands = collect(bhadra["fallback_rule"], daylight_only=True)
    if not cands and bhadra and bhadra.get("fallback") == "next_day":
        raw = []
        saved_bh, bh = bh, []
        raw = collect(rule)
        bh = saved_bh
        if raw:
            top_ov = max(o for o, *_ in raw)
            base = sorted(d for o, d, *_ in raw if o >= top_ov - 1e-6)[0]
            f = astro.day_frame(base + timedelta(days=1), loc, options)
            ws, we = rule_window(rule, f, loc, options)
            return base + timedelta(days=1), {"rule_used": f"{rule} (next day: Bhadra covers the {rule} window of the Purnima day)",
                                              "window_start_jd": ws, "window_end_jd": we, "overlap_minutes": 0.0,
                                              "tithi_on_two_days_at_window": False}
    if not cands:
        used = "day (tithi does not touch the rule window: kshaya)"
        for d in days:
            f = astro.day_frame(d, loc, options)
            ov = _overlap(ts, te, f.sunrise, f.next_sunrise)
            if ov > 0:
                cands.append((ov, d, f.sunrise, f.next_sunrise))
    if sel == "first_touch":
        chosen_row = min(cands, key=lambda r: r[1])
        mx = chosen_row[0]
        top = sorted(d for _, d, *_ in cands)
    else:
        mx = max(o for o, *_ in cands)
        top = sorted(d for o, d, *_ in cands if o >= mx - 1e-6)
    chosen = top[0] if (sel == "first_touch" or tie == "first") else top[-1]
    ws, we = next((w0, w1) for _, d, w0, w1 in cands if d == chosen)
    info = {"rule_used": used, "window_start_jd": ws, "window_end_jd": we, "overlap_minutes": round(mx * 1440.0, 1),
            "tithi_on_two_days_at_window": len(top) > 1}
    return chosen, info


# ------------------------------------------------------------------------------------------------
# Ekadashi
# ------------------------------------------------------------------------------------------------
def _tithi_at(E: Ephem, jd: float) -> int:
    return int(E.elongation(jd) // 12.0) + 1


def ekadashi_record(E: Ephem, loc: Location, options: PanchangOptions, month: dict[str, Any], paksha: str, ts: float, te: float) -> dict[str, Any]:
    tz = loc.tz
    d0 = astro.jd_to_dt(ts, tz).date() - timedelta(days=1)
    days_at_sr = []
    for i in range(4):
        d = d0 + timedelta(days=i)
        f = astro.day_frame(d, loc, options)
        if ts <= f.sunrise < te:
            days_at_sr.append(d)
    if days_at_sr:
        smarta = days_at_sr[0]
    else:
        smarta, _ = observance_day(E, loc, options, ts, te, "day", "first")
    f_s = astro.day_frame(smarta, loc, options)
    ek_n = 11 if paksha == "S" else 26
    viddha = _tithi_at(E, f_s.sunrise - 96.0 / 1440.0) == ek_n - 1
    vaishnava = smarta + timedelta(days=1) if (viddha or len(days_at_sr) == 2) else smarta

    def parana(fast_day: date) -> dict[str, Any]:
        pd_ = fast_day + timedelta(days=1)
        f = astro.day_frame(pd_, loc, options)
        dw_n = ek_n + 1
        dw_s = astro.find_crossing(E.elongation, ((dw_n - 1) * 12.0) % 360.0, ts, +1, 0.1)
        dw_e = astro.find_crossing(E.elongation, (dw_n * 12.0) % 360.0, dw_s + 1e-6, +1, 0.1)
        hari_vasara_end = dw_s + (dw_e - dw_s) / 4.0
        start = max(f.sunrise, hari_vasara_end)
        end = min(dw_e, f.sunrise + f.day_len / 5.0)  # preferably within Pratahkala (first fifth of the day)
        note = None
        if end <= start:
            end = min(max(dw_e, start), max(f.sunset, start))
            note = ("Hari Vasara (first quarter of Dwadashi) outlasts Pratahkala, so Parana is allowed after it ends and before "
                    "Dwadashi ends or sunset, whichever is earlier; Madhyahna is best avoided.")
        out = {"date": pd_.isoformat(), "start_jd": start, "end_jd": end,
               "dwadashi_end_jd": dw_e, "hari_vasara_end_jd": hari_vasara_end}
        if note:
            out["note"] = note
        return out

    return {"smarta_date": smarta, "vaishnava_date": vaishnava, "dashami_viddha_on_smarta_day": viddha,
            "ekadashi_on_two_sunrises": len(days_at_sr) == 2,
            "parana_smarta": parana(smarta), "parana_vaishnava": parana(vaishnava) if vaishnava != smarta else None}


# ------------------------------------------------------------------------------------------------
# main calendar builder
# ------------------------------------------------------------------------------------------------
def _row(E: Ephem, loc: Location, options: PanchangOptions, spec_name: str, cat: str, d: date, month: dict[str, Any],
         paksha: str, t: int, ts: float, te: float, info: Optional[dict[str, Any]] = None, note: Optional[str] = None,
         extra: Optional[dict[str, Any]] = None) -> dict[str, Any]:
    n = t if paksha == "S" else 15 + t
    labels = hc.month_labels(month, n)
    f = astro.day_frame(d, loc, options)
    row: dict[str, Any] = {
        "name": spec_name, "category": cat, "date": d.isoformat(), "weekday": data.VARA_EN[f.weekday],
        "lunar": {"amanta_month": labels["amanta"], "purnimanta_month": labels["purnimanta"], "paksha": "Shukla" if paksha == "S" else "Krishna",
                  "tithi": data.tithi_name(n)},
        "tithi_start_jd": ts, "tithi_end_jd": te,
    }
    if info:
        row["observance"] = {"rule": info["rule_used"], "window_start_jd": info["window_start_jd"], "window_end_jd": info["window_end_jd"],
                             "tithi_on_two_days_at_window": info["tithi_on_two_days_at_window"]}
    if note:
        row["notes"] = note
    if extra:
        row.update(extra)
    return row


def _in_range(d: date, a: date, b: date) -> bool:
    return a <= d <= b


def build_calendar(E: Ephem, loc: Location, options: PanchangOptions, start: date, end: date,
                   categories: Optional[set[str]] = None, text: Optional[str] = None) -> list[dict[str, Any]]:
    """All festivals/vratas between two civil dates (inclusive)."""
    want = (lambda c: True) if not categories else (lambda c: c in categories)
    q = text.lower().strip() if text else None
    jd_a = astro.local_midnight_jd(start - timedelta(days=3), loc.tz)
    jd_b = astro.local_midnight_jd(end + timedelta(days=4), loc.tz)
    months = month_chain(E, jd_a - 1.0, jd_b)
    rows: list[dict[str, Any]] = []

    # ---- lunar festivals (nija months only) ----
    for month in months:
        if month["adhika"]:
            continue
        for spec in FESTIVALS:
            if spec["m"] != month["number0"] or not want(spec["cat"]):
                continue
            if q and q not in spec["name"].lower() and q not in spec["id"]:
                continue
            ts, te = tithi_interval(E, month, spec["p"], spec["t"])
            d, info = observance_day(E, loc, options, ts, te, spec["rule"], spec.get("tie", "first"), spec.get("sel", "max"), spec.get("bhadra"))
            if _in_range(d, start, end):
                rows.append(_row(E, loc, options, spec["name"], spec["cat"], d, month, spec["p"], spec["t"], ts, te, info, spec.get("note"),
                                 {"id": spec["id"]}))
                if spec["id"] == "holika_dahan":
                    h = d + timedelta(days=1)
                    if want("major") and _in_range(h, start, end) and (not q or q in "holi"):
                        rows.append({"id": "holi", "name": "Holi (Rangwali / Dhulandi)", "category": "major", "date": h.isoformat(),
                                     "weekday": data.VARA_EN[astro.weekday_index(h)],
                                     "lunar": {"amanta_month": "Phalguna", "purnimanta_month": "Chaitra", "paksha": "Krishna", "tithi": "Pratipada (day after Holika Dahan)"},
                                     "notes": "Celebrated the day after Holika Dahan."})

    # ---- families (every month incl. adhika for ekadashi etc.) ----
    for month in months:
        for paksha in ("S", "K"):
            # Ekadashi
            if want("ekadashi") and (not q or q in "ekadashi"):
                ts, te = tithi_interval(E, month, paksha, 11)
                rec = ekadashi_record(E, loc, options, month, paksha, ts, te)
                if month["adhika"]:
                    nm = "Padmini" if paksha == "S" else "Parama"
                else:
                    pm = month["number0"] if paksha == "S" else (month["number0"] + 1) % 12
                    nm = EKADASHI[pm][1 if paksha == "S" else 0]
                if _in_range(rec["smarta_date"], start, end) or _in_range(rec["vaishnava_date"], start, end):
                    row = _row(E, loc, options, f"{nm} Ekadashi", "ekadashi", rec["smarta_date"], month, paksha, 11, ts, te, None, None,
                               {"smarta_date": rec["smarta_date"].isoformat(), "vaishnava_date": rec["vaishnava_date"].isoformat(),
                                "dashami_viddha_on_smarta_day": rec["dashami_viddha_on_smarta_day"],
                                "ekadashi_on_two_sunrises": rec["ekadashi_on_two_sunrises"],
                                "parana_smarta": rec["parana_smarta"], "parana_vaishnava": rec["parana_vaishnava"]})
                    rows.append(row)
            # Pradosh (Trayodashi at pradosh)
            if want("pradosh") and (not q or q in "pradosh"):
                ts, te = tithi_interval(E, month, paksha, 13)
                d, info = observance_day(E, loc, options, ts, te, "pradosh", "first")
                if _in_range(d, start, end):
                    wd = astro.weekday_index(d)
                    rows.append(_row(E, loc, options, f"{_PRADOSH_NAME[wd]} Pradosh Vrat" if wd in (1, 2, 6) else "Pradosh Vrat", "pradosh", d, month, paksha, 13, ts, te, info))
        # Krishna paksha monthly vratas
        if want("sankashti") and (not q or q in "sankashti"):
            ts, te = tithi_interval(E, month, "K", 4)
            d, info = observance_day(E, loc, options, ts, te, "moonrise", "last")
            if _in_range(d, start, end):
                nm = "Angarki Sankashti Chaturthi" if astro.weekday_index(d) == 2 else "Sankashti Chaturthi"
                rows.append(_row(E, loc, options, nm, "sankashti", d, month, "K", 4, ts, te, info, "Fast is broken after moonrise."))
        if want("masik_shivaratri") and (not q or q in "shivaratri") and not month["adhika"]:
            if month["number0"] != 10:  # Maha Shivaratri has its own entry
                ts, te = tithi_interval(E, month, "K", 14)
                d, info = observance_day(E, loc, options, ts, te, "nishita", "first")
                if _in_range(d, start, end):
                    rows.append(_row(E, loc, options, "Masik Shivaratri", "masik_shivaratri", d, month, "K", 14, ts, te, info))
        if want("amavasya") and (not q or q in "amavasya"):
            ts, te = tithi_interval(E, month, "K", 15)
            d, info = observance_day(E, loc, options, ts, te, "aparahna", "first")
            if _in_range(d, start, end):
                wd = astro.weekday_index(d)
                nm = "Somvati Amavasya" if wd == 1 else ("Shani Amavasya" if wd == 6 else "Amavasya")
                rows.append(_row(E, loc, options, nm, "amavasya", d, month, "K", 15, ts, te, info))
        # Shukla paksha monthly
        if want("purnima") and (not q or q in "purnima"):
            ts, te = tithi_interval(E, month, "S", 15)
            d, info = observance_day(E, loc, options, ts, te, "moonrise", "first")
            if _in_range(d, start, end):
                rows.append(_row(E, loc, options, "Purnima Vrat (Satyanarayan)", "purnima", d, month, "S", 15, ts, te, info))
        if want("vinayaka_chaturthi") and (not q or q in "vinayaka"):
            ts, te = tithi_interval(E, month, "S", 4)
            d, info = observance_day(E, loc, options, ts, te, "madhyahna", "first")
            if _in_range(d, start, end):
                rows.append(_row(E, loc, options, "Vinayaka Chaturthi", "vinayaka_chaturthi", d, month, "S", 4, ts, te, info))
        if want("skanda_shashthi") and (not q or q in "skanda shashthi") and not month["adhika"]:
            ts, te = tithi_interval(E, month, "S", 6)
            d, info = observance_day(E, loc, options, ts, te, "madhyahna", "first")
            if _in_range(d, start, end):
                rows.append(_row(E, loc, options, "Skanda Shashthi", "skanda_shashthi", d, month, "S", 6, ts, te, info))

    # ---- sankrantis and solar festivals ----
    if want("sankranti") or want("regional"):
        for s in hc.sankrantis(E, jd_a, jd_b):
            dt = astro.jd_to_dt(s["jd"], loc.tz)
            d = dt.date()
            f = astro.day_frame(d, loc, options)
            civil = d
            d_obs = d + timedelta(days=1) if s["jd"] >= f.sunset else d  # punya kala rule: after sunset -> next day
            if not _in_range(d_obs, start, end) and not _in_range(civil, start, end):
                continue
            sign = s["sign_index"]
            label = {0: "Mesha Sankranti (Vishu / Baisakhi / Puthandu)", 9: "Makar Sankranti (Pongal, Uttarayana begins)",
                     3: "Karka Sankranti (Dakshinayana begins)"}.get(sign, f"{astro.SIGNS[sign]} Sankranti")
            if want("sankranti") and (not q or q in label.lower() or q in "sankranti"):
                rows.append({"id": f"sankranti_{sign}", "name": label, "category": "sankranti", "date": d_obs.isoformat(),
                             "weekday": data.VARA_EN[astro.weekday_index(d_obs)], "sankranti_time_jd": s["jd"],
                             "sun_enters": astro.SIGNS[sign],
                             "notes": "Date follows the sunset rule: a sankranti after sunset is observed the next day. "
                                      "Regional calendars (Tamil, Malayalam, Bengali, Odia) use their own cut-offs: see get_hindu_calendar."})
            if sign == 9 and want("regional") and (not q or q in "lohri"):
                lo = d_obs - timedelta(days=1)
                if _in_range(lo, start, end):
                    rows.append({"id": "lohri", "name": "Lohri", "category": "regional", "date": lo.isoformat(),
                                 "weekday": data.VARA_EN[astro.weekday_index(lo)], "notes": "Evening before Makar Sankranti."})
        # Onam (Thiruvonam): Shravana nakshatra at sunrise while Sun is in Simha
        if want("regional") and (not q or q in "onam"):
            d = start - timedelta(days=2)
            while d <= end + timedelta(days=2):
                f = astro.day_frame(d, loc, options)
                if astro.sign_of(E.sun(f.sunrise)) == 4 and astro.nakshatra_of(E.moon(f.sunrise))[0] == 21:
                    if _in_range(d, start, end):
                        rows.append({"id": "onam", "name": "Onam (Thiruvonam)", "category": "regional", "date": d.isoformat(),
                                     "weekday": data.VARA_EN[f.weekday], "notes": "Shravana nakshatra at sunrise in the Malayalam month Chingam (Sun in Simha)."})
                    d += timedelta(days=20)
                else:
                    d += timedelta(days=1)

    rows.sort(key=lambda r: (r["date"], r["name"]))
    # drop exact duplicates created by overlapping month windows
    seen = set()
    uniq = []
    for r in rows:
        k = (r["name"], r["date"])
        if k not in seen:
            seen.add(k)
            uniq.append(r)
    return uniq
