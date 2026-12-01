"""DBA C.14: dasha sandhi windows (the changeover zone around a boundary between two periods). Pure, no ephemeris.

Facts only. Sandhi is a convention found in secondary web sources (progress.md R9); no source gives evidence of an effect and
no classical figure was verified, so the zone size is always an explicit option and the output says which one ran:
  fixed_months : `value` months on each side of the boundary (default 6). One month = nominal year / 12.
  pct          : `value` percent of the OUTGOING period before the boundary and `value` percent of the INCOMING period
                 after it (default for this rule 10; 0 < value <= 100).
  table        : months on each side per lord pair, supplied by the caller as {"Sun>Moon": 9, ...} (out>in). Only ONE
                 such figure was found (about 9 months around Sun->Moon, one author, unverified), so no table is bundled;
                 pairs without a figure get no zone and are listed in `pairs_without_figure`.
A zone is never longer than the period it lies in (clipped, flagged `clipped_by_period`); the part before birth is cut
(`clipped_at_birth`). Level 1 = Maha boundaries, level 2 = Antar boundaries inside one Maha (the Maha boundary itself belongs
to level 1). Boundaries at or before birth are not reported. Lord-pair friendliness is the natural relation only
(descriptive, not a verdict); nodes have none in the standard table.
Vimshottari only. Zone windows are exact Fractions of a day from birth, half-open like every other DBA window.
"""
from fractions import Fraction

import dba_algebra as alg
import dba_context as ctx
import dba_vimshottari as vim
from dba_core import to_fraction

RULES = ("fixed_months", "pct", "table")
DEFAULT_VALUE = {"fixed_months": 6, "pct": 10, "table": None}


def _check_pair_months(pair_months):
    out = {}
    for key, val in (pair_months or {}).items():
        parts = str(key).split(">")
        if len(parts) != 2 or parts[0] not in vim.LORDS or parts[1] not in vim.LORDS or parts[0] == parts[1]:
            raise ValueError("pair_months key %r must look like 'Sun>Moon' (outgoing>incoming, two different lords)" % (key,))
        months = to_fraction(val)
        if months <= 0:
            raise ValueError("pair_months[%r] must be > 0" % (key,))
        out[(parts[0], parts[1])] = months
    return out


def _extent(rule, value, table, out_p, in_p, month_days):
    """(days before the boundary, days after) before clipping, or None when the rule gives this pair no figure."""
    if rule == "fixed_months":
        m = to_fraction(value) * month_days
        return m, m
    if rule == "pct":
        p = to_fraction(value) / 100
        return p * out_p.duration, p * in_p.duration
    months = table.get((out_p.lord, in_p.lord))
    if months is None:
        return None
    m = months * month_days
    return m, m


def _pairs(moon_deg, level, lo, hi, yd):
    """Consecutive (outgoing, incoming) periods at the level whose zone could reach [lo, hi)."""
    cycles = int(hi / (vim.TOTAL_YEARS * vim.nominal_year_days(yd))) + 2
    mahas = vim.mahadashas(moon_deg, yd, count=9 * cycles)
    if level == 1:
        seqs = [mahas]
    else:
        seqs = [vim.children(m) for m in mahas if m.end > lo and m.start < hi]
    for seq in seqs:
        for a, b in zip(seq, seq[1:]):
            # a zone lies inside [a.start, b.end) because it is clipped to the two periods
            if a.start < hi and b.end > lo and b.start > 0:
                yield a, b
    return


def sandhi_zones(moon_deg, level=1, rule="fixed_months", value=None, pair_months=None, lords=None,
                 t_from=0, t_to=None, year_days=vim.DEFAULT_YEAR_MODE, moon_speed_deg_per_day=None,
                 birth_sigma_min=0, max_zones=300):
    """Sandhi zones of the Vimshottari timeline overlapping [t_from, t_to) (default: birth to birth + 120 years).

    Returns {"zones", "windows", "coverage", "n_zones", "truncated", "pairs_without_figure", "options", ...}.
    `lords`: keep only boundaries where the outgoing or the incoming lord is in this set.
    With `moon_speed_deg_per_day` and `birth_sigma_min` each zone says whether it is narrower than the boundary
    uncertainty caused by that birth-time error.
    """
    if level not in (1, 2):
        raise ValueError("level must be 1 (Maha boundaries) or 2 (Antar boundaries)")
    if rule not in RULES:
        raise ValueError("rule must be one of %s" % (RULES,))
    if rule == "table" and not pair_months:
        raise ValueError("rule 'table' needs pair_months, e.g. {\"Sun>Moon\": 9} (months on each side, outgoing>incoming); "
                         "no table is bundled because no verified figures exist")
    if rule != "table" and pair_months:
        raise ValueError("pair_months is only used with rule 'table'")
    val = DEFAULT_VALUE[rule] if value is None else value
    if rule != "table":
        v_ = to_fraction(val)
        if v_ <= 0:
            raise ValueError("value must be > 0")
        if rule == "pct" and v_ > 100:
            raise ValueError("for pct, value must be in (0, 100]")
    elif value is not None:
        raise ValueError("rule 'table' takes its figures from pair_months, not value")
    table = _check_pair_months(pair_months) if rule == "table" else {}
    keep = None
    if lords is not None:
        keep = set(lords)
        bad = keep - set(vim.LORDS)
        if bad or not keep:
            raise ValueError("lords must be a non-empty list of dasha lords (unknown: %s)" % sorted(bad))
    sigma = to_fraction(birth_sigma_min)
    if sigma < 0:
        raise ValueError("birth_sigma_min must be >= 0")

    yd = vim.year_days_from(year_days)
    nominal = vim.nominal_year_days(yd)
    month_days = nominal / 12
    lo = to_fraction(t_from)
    hi = to_fraction(t_to) if t_to is not None else vim.TOTAL_YEARS * nominal
    if hi <= lo:
        raise ValueError("t_to must be after t_from")

    shift_per_min = None
    if moon_speed_deg_per_day is not None:
        first = vim.LORDS[vim.moon_start(moon_deg)[1]]
        shift_per_min = to_fraction(moon_speed_deg_per_day) / 1440 / vim.NAK_SPAN * vim.YEARS[first] * nominal

    zones, missing, truncated = [], set(), False
    for a, b in _pairs(moon_deg, level, lo, hi, yd):
        if keep is not None and a.lord not in keep and b.lord not in keep:
            continue
        ext = _extent(rule, val, table, a, b, month_days)
        if ext is None:
            missing.add("%s>%s" % (a.lord, b.lord))
            continue
        before, after = ext
        by_period = before > a.duration or after > b.duration
        before, after = min(before, a.duration), min(after, b.duration)
        start, end = b.start - before, b.start + after
        at_birth = start < 0
        start = max(start, Fraction(0))
        if end <= lo or start >= hi:
            continue
        if len(zones) >= max_zones:
            truncated = True
            break
        z = {"boundary": b.start, "outgoing": a.path, "incoming": b.path, "start": start, "end": end,
             "days_before": b.start - start, "days_after": end - b.start,
             "pct_of_outgoing": float((b.start - start) / a.duration), "pct_of_incoming": float((end - b.start) / b.duration),
             "natural_relation": {"outgoing_to_incoming": ctx.natural_relation(a.lord, b.lord),
                                  "incoming_to_outgoing": ctx.natural_relation(b.lord, a.lord)},
             "clipped_by_period": bool(by_period), "clipped_at_birth": bool(at_birth)}
        if shift_per_min is not None and sigma > 0:
            z["narrower_than_boundary_uncertainty"] = bool(end - start < shift_per_min * sigma)
        zones.append(z)

    wins = alg.merge_adjacent([alg.Window(max(z["start"], lo), min(z["end"], hi), (tuple(z["outgoing"]), tuple(z["incoming"])))
                               for z in zones])
    return {
        "zones": zones, "windows": wins, "n_zones": len(zones), "truncated": truncated,
        "coverage": alg.coverage_fraction(wins, lo, hi) if wins else Fraction(0),
        "pairs_without_figure": sorted(missing),
        "boundary_shift_days_per_minute": None if shift_per_min is None else float(shift_per_min),
        "options": {"level": level, "rule": rule, "value": None if rule == "table" else float(to_fraction(val)),
                    "month_days": float(month_days), "pair_months": {"%s>%s" % k: float(v_) for k, v_ in table.items()} or None,
                    "lords": sorted(keep) if keep else None},
        "range": (lo, hi),
    }


def at_status(zones, t):
    """Zones that contain instant t (start inclusive) and the nearest zone start after t, as plain dicts."""
    t = to_fraction(t)
    inside = [z for z in zones if z["start"] <= t < z["end"]]
    later = [z for z in zones if z["start"] > t]
    nxt = min(later, key=lambda z: z["start"]) if later else None
    return {"inside": inside, "next_zone": nxt, "days_to_next_zone": None if nxt is None else nxt["start"] - t}
