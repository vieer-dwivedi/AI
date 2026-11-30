"""DBA G.31: stability report. Which facts of a chart survive a birth-time error of +-sigma minutes? Facts only.

Pure functions (no ephemeris): the caller supplies the Moon and lagna longitudes and their speeds.
Reports, for the Moon (sign / nakshatra / pada) and the lagna (sign and divisional-chart boundaries), how many clock minutes
away the nearest boundary is, whether it lies inside +-sigma, and which running dasha lords change when the birth time
moves by -sigma / +sigma. A boundary crossed means the fact itself changes (the lagna sign, the navamsa sign, the first
Maha lord), so every reading built on it changes too.
Birth-time convention: the true birth is `shift` minutes later than the nominal one; the Moon is speed x shift away
and the dasha clock of that scenario starts at the true birth (same convention as dba_bands).
"""
from fractions import Fraction

import dba_vimshottari as vim
from dba_core import to_fraction

SIGN_SPAN = Fraction(30)
PADA_SPAN = vim.NAK_SPAN / 4


def minutes_to_boundaries(lon_deg, speed_deg_per_day, span_deg):
    """(minutes since the body entered its current division, minutes until it leaves) for divisions of `span_deg`."""
    lon, speed, span = to_fraction(lon_deg) % 360, to_fraction(speed_deg_per_day), to_fraction(span_deg)
    if speed <= 0:
        raise ValueError("speed must be positive (Moon and lagna move forward)")
    pos = lon % span
    per_min = speed / 1440
    return pos / per_min, (span - pos) / per_min


def _row(name, lon, speed, span, sigma):
    back, fwd = minutes_to_boundaries(lon, speed, span)
    near = min(back, fwd)
    return {"division": name, "span_deg": float(span), "minutes_since_entered": float(back),
            "minutes_until_leaves": float(fwd), "nearest_boundary_minutes": float(near),
            "side": "entered_earlier" if back <= fwd else "leaves_later", "within_sigma": bool(near <= sigma)}


def stability_report(moon_deg, moon_speed_deg_per_day, lagna_deg=None, lagna_speed_deg_per_day=None, sigma_min=15,
                     t_days=0, year_mode=vim.DEFAULT_YEAR_MODE, depth=4, divisions=(1, 9, 10)):
    sigma = to_fraction(sigma_min)
    if sigma < 0:
        raise ValueError("sigma_min must be >= 0")
    moon = to_fraction(moon_deg) % 360
    t = to_fraction(t_days)
    nak, i0, frac = vim.moon_start(moon)

    moon_rows = [_row("sign (D1)", moon, moon_speed_deg_per_day, SIGN_SPAN, sigma),
                 _row("nakshatra", moon, moon_speed_deg_per_day, vim.NAK_SPAN, sigma),
                 _row("pada (navamsa)", moon, moon_speed_deg_per_day, PADA_SPAN, sigma)]
    lagna_rows = []
    if lagna_deg is not None:
        if lagna_speed_deg_per_day is None:
            raise ValueError("lagna_speed_deg_per_day required with lagna_deg")
        for d in divisions:
            lagna_rows.append(_row("lagna D%d" % d if d != 1 else "lagna sign (D1)", lagna_deg, lagna_speed_deg_per_day,
                                   SIGN_SPAN / d, sigma))

    def ladder(shift_min):
        d = to_fraction(shift_min) / 1440
        tt = t - d
        if tt < 0:
            return None
        return vim.ladder_at(moon + to_fraction(moon_speed_deg_per_day) * d, tt, year_mode, depth)

    nominal = ladder(0)
    scen = []
    for sh in ([] if sigma == 0 else [-sigma, sigma]):
        lad = ladder(sh)
        first = vim.LORDS[vim.moon_start(moon + to_fraction(moon_speed_deg_per_day) * to_fraction(sh) / 1440)[1]]
        if lad is None:
            scen.append({"shift_min": float(sh), "first_maha_lord": first, "ladder": None,
                         "note": "instant is before the shifted birth"})
            continue
        changed = [vim.LEVEL_NAMES[k] for k in range(depth) if lad[k].path != nominal[k].path]
        scen.append({"shift_min": float(sh), "first_maha_lord": first, "lords": [p.lord for p in lad],
                     "changed_levels": changed})
    changed_any = sorted({lv for s in scen for lv in s.get("changed_levels", [])}, key=vim.LEVEL_NAMES.index)
    first_flip = any(r["division"] == "nakshatra" and r["within_sigma"] for r in moon_rows)
    return {
        "birth_sigma_min": float(sigma),
        "moon": {"nakshatra_index": nak, "first_maha_lord": vim.LORDS[i0], "fraction_elapsed": float(frac),
                 "boundaries": moon_rows},
        "lagna": {"boundaries": lagna_rows} if lagna_rows else None,
        "first_maha_lord_may_change": bool(first_flip),
        "running_lords": {"nominal": [p.lord for p in nominal],
                          "under_birth_time_shift": scen,
                          "levels_that_change_within_sigma": changed_any,
                          "levels_stable_within_sigma": [vim.LEVEL_NAMES[k] for k in range(depth)
                                                         if vim.LEVEL_NAMES[k] not in changed_any]},
        "facts_that_change_within_sigma": ([("Moon " + r["division"]) for r in moon_rows if r["within_sigma"]]
                                           + [r["division"] for r in lagna_rows if r["within_sigma"]]),
    }
