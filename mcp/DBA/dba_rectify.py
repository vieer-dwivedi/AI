"""DBA Phase 7 (G.29 / G.30): dasha-based rectification scan and blind recovery test. Pure: the caller supplies charts.

A scan, not a proof: it ranks candidate birth times by how well the stated event rules fit dated events, and cannot
create a birth time from nothing. Only two things differ between candidates here: dasha timing (Moon) and the lagna sign
(whole-sign houses, hence which lords qualify). Divisional charts, transits and KP methods are not used.

Score per event = weight x ln((1 + (r-1) s) / (1 + (r-1) c)), where s = share of the event's date interval inside the
candidate's windows and c = the candidate's window coverage of the age range. A broad rule therefore earns little for a
hit. r (`strength`) is an ASSUMED, unfitted ratio: scores are for ranking, they are not probabilities.
"""
import math
import random
from fractions import Fraction

import dba_events as events
from dba_core import to_fraction

MAX_CANDIDATES = 721
TIE = 1e-9


def offsets_for(window_min, step_min):
    w, s = to_fraction(window_min), to_fraction(step_min)
    if w <= 0 or s <= 0 or s > w:
        raise ValueError("need window_min > 0 and 0 < step_min <= window_min")
    k = int(w / s)
    if 2 * k + 1 > MAX_CANDIDATES:
        raise ValueError("more than %d candidates; use a larger step_min" % MAX_CANDIDATES)
    return [s * i for i in range(-k, k + 1)]


def _share(windows, a, b):
    return sum((max(Fraction(0), min(w.end, b) - max(w.start, a)) for w in windows), Fraction(0)) / (b - a)


def scan(chart_at, evs, offsets, lo, hi, year_days="julian", level=2, mode="all", strength=2.0, rule_options=None):
    """chart_at(offset_min) -> (moon_deg, context) for a birth `offset_min` minutes after the nominal one.
    evs = [{"type", "start", "end" (days from the NOMINAL birth), "weight"?, "label"?}]."""
    if not evs:
        raise ValueError("need at least one dated event")
    if not strength > 1:
        raise ValueError("strength must be > 1")
    lo, hi = to_fraction(lo), to_fraction(hi)
    opts = rule_options or {}
    prepared = []
    for e in evs:
        a, b = to_fraction(e["start"]), to_fraction(e["end"])
        w = float(e.get("weight", 1))
        if not (b > a and 0 < w <= 10):
            raise ValueError("each event needs end > start and 0 < weight <= 10")
        if a < lo or b > hi:
            raise ValueError("event %r lies outside the age range searched" % (e.get("label") or e["type"]))
        prepared.append((e, a, b, w, events.rule_of(e["type"], **opts)))
    out = []
    for off in offsets:
        d = to_fraction(off) / 1440
        moon, cx = chart_at(off)
        total, per, cache = 0.0, [], {}
        for e, a, b, w, rule in prepared:
            if e["type"] not in cache:
                lords = tuple(events.qualifying_lords(cx, rule))
                # this candidate's clock starts at its own birth instant, d days after the nominal one
                r = events.event_windows("vimshottari", moon, lords, level, mode, max(Fraction(0), lo - d), hi - d,
                                         year_days, with_chance=False)
                cache[e["type"]] = (lords, r)
            lords, r = cache[e["type"]]
            s, c = _share(r["windows"], a - d, b - d), r["coverage"]
            pts = w * math.log((1 + (strength - 1) * float(s)) / (1 + (strength - 1) * float(c)))
            total += pts
            per.append({"label": e.get("label") or e["type"], "share_in_window": float(s), "coverage": float(c),
                        "points": pts, "lords": list(lords)})
        out.append({"offset_min": float(off), "score": total, "lagna_sign": cx.lagna, "moon_deg": float(moon),
                    "events": per})
    return out


def _signature(c):
    status = tuple("none" if e["share_in_window"] == 0 else ("full" if e["share_in_window"] == 1 else "part")
                   for e in c["events"])
    return c["lagna_sign"], status, tuple(tuple(e["lords"]) for e in c["events"])


def group(candidates):
    """Runs of neighbouring candidates with the same lagna sign, qualifying lords and hit pattern."""
    runs = []
    for c in candidates:
        if runs and _signature(runs[-1][-1]) == _signature(c):
            runs[-1].append(c)
        else:
            runs.append([c])
    out = []
    for r in runs:
        best = max(r, key=lambda c: c["score"])
        out.append({"from_min": r[0]["offset_min"], "to_min": r[-1]["offset_min"], "n_candidates": len(r),
                    "lagna_sign": r[0]["lagna_sign"], "hit_pattern": list(_signature(r[0])[1]),
                    "score_min": min(c["score"] for c in r), "score_max": best["score"],
                    "best_offset_min": best["offset_min"], "events_at_best": best["events"]})
    return sorted(out, key=lambda g: -g["score_max"])


def estimate(candidates):
    """Point estimate: mean offset of the candidates tied for the top score, and how wide that tie is."""
    top = max(c["score"] for c in candidates)
    tied = [c["offset_min"] for c in candidates if c["score"] >= top - TIE]
    near = [c["offset_min"] for c in candidates if c["score"] >= top - 1.0]
    return {"offset_min": sum(tied) / len(tied), "n_tied_at_top": len(tied), "tied_span_min": [min(tied), max(tied)],
            "share_of_candidates_within_1_log_unit": len(near) / len(candidates),
            "span_within_1_log_unit_min": [min(near), max(near)]}


def blind_recovery(cases, window_min, step_min, seed=0, **scan_kwargs):
    """cases = [{"id", "chart_at" (offsets from the TRUE time), "events" (days from the TRUE birth), "lo", "hi", "year_days"}].
    The true time is hidden by moving the nominal time by a random error inside +-window_min. The baseline is to keep
    that nominal time (no rectification); the method is useful only if it beats this."""
    if not cases:
        raise ValueError("need at least one case")
    offs = offsets_for(window_min, step_min)
    rng = random.Random(seed)
    rows = []
    for case in cases:
        err = rng.choice(offs)                       # nominal = true + err (on the candidate grid)
        shift = err / 1440
        evs = [dict(e, start=to_fraction(e["start"]) - shift, end=to_fraction(e["end"]) - shift) for e in case["events"]]
        cands = scan(lambda o, f=case["chart_at"], x=err: f(x + o), evs, offs, to_fraction(case["lo"]) - shift,
                     to_fraction(case["hi"]) - shift, case.get("year_days", "julian"), **scan_kwargs)
        est = estimate(cands)
        rows.append({"id": case["id"], "hidden_error_min": float(err),
                     "recovery_error_min": abs(float(err) + est["offset_min"]), "baseline_error_min": abs(float(err)),
                     "n_events": len(evs), "n_tied_at_top": est["n_tied_at_top"]})

    def median(x):
        x = sorted(x)
        m = len(x) // 2
        return x[m] if len(x) % 2 else (x[m - 1] + x[m]) / 2
    n = len(rows)
    return {"n_cases": n, "window_min": float(to_fraction(window_min)), "step_min": float(to_fraction(step_min)),
            "seed": seed, "cases": rows,
            "median_recovery_error_min": median([r["recovery_error_min"] for r in rows]),
            "median_baseline_error_min": median([r["baseline_error_min"] for r in rows]),
            "n_better_than_baseline": sum(r["recovery_error_min"] < r["baseline_error_min"] for r in rows),
            "n_worse_than_baseline": sum(r["recovery_error_min"] > r["baseline_error_min"] for r in rows),
            "note": ("One random hidden error per case: with few cases the comparison is mostly noise. Rules, level, mode "
                     "and strength must be fixed before looking at the result.")}
