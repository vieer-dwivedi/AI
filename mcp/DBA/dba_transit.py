"""DBA Phase D (first part): transits of the slow planets over the natal chart, as exact sign-occupancy windows.

Facts only. What is built here:
  sign_visits       when a planet is in which sidereal sign over a range, with RETROGRADE RE-ENTRIES kept as separate visits
                    (Saturn left Aquarius and returned once in 2022). Pure: takes a longitude function.
  influencing_signs the signs from which Jupiter / Saturn occupy or aspect a target sign (graha drishti by whole-sign count:
                    Jupiter 5, 7, 9; Saturn 3, 7, 10; occupation counts as 1). Sign-based (Jaimini) drishti is NOT built.
  sade_sati         Saturn in the 12th, 1st, 2nd sign from the natal Moon (phases), plus optional Ashtama (8th) and Kantaka
                    (4th, 7th, 10th) Saturn. The names and houses are the common ones; no source gives evidence of effects.
  double_transit    windows in which Jupiter AND Saturn both occupy or aspect the target house sign (and, if asked, the
                    sign its lord occupies natally). Attributed to B.V. Raman / K.N. Rao in secondary sources (progress.md R8);
                    the exact formulation, in particular the inclusion of the lord, is a CONVENTION chosen here.
Everything is whole-sign and has no orb. Windows are exact to about a second; ephemeris is Swiss Ephemeris (sidereal, chosen
ayanamsa). A window is the time a stated rule is true, not a forecast. Ashtakavarga thresholds, Kakshya and the Saturn BAV
remark of progress.md D.20 are not built.
"""
from fractions import Fraction

import dba_context as ctx
from dba_algebra import Window

INFLUENCE_COUNTS = {"Jupiter": (1, 5, 7, 9), "Saturn": (1, 3, 7, 10)}     # 1 = occupation, others = graha drishti
SADE_SATI_PHASES = (("rising (12th from Moon)", -1), ("peak (over the Moon)", 0), ("setting (2nd from Moon)", 1))
EXTRA_SATURN = {"ashtama": (("Ashtama Shani (8th from Moon)", 7),),
                "kantaka": (("Kantaka Shani (4th from Moon)", 3), ("Kantaka Shani (7th from Moon)", 6),
                            ("Kantaka Shani (10th from Moon)", 9))}
MAX_SPEED_DEG_PER_DAY = 0.3     # safe bound for Jupiter (peak about 0.25 deg/day) and Saturn (about 0.13); used only to prune the search


def _sign(lon):
    return int((lon % 360) // 30)


def _edge_distance(lon):
    r = lon % 30
    return min(r, 30 - r)


def _crossings(f, a, b, tol, vmax, out):
    """Append (time, from_sign, to_sign) for every sign change in (a, b], in time order."""
    fa, fb = f(a), f(b)
    sa, sb = _sign(fa), _sign(fb)
    if b - a <= tol:
        if sa != sb:
            out.append((b, sa, sb))
        return
    if sa == sb and min(_edge_distance(fa), _edge_distance(fb)) > vmax * (b - a):
        return              # too far from a boundary at both ends to have left and come back (speed bound)
    m = (a + b) / 2
    _crossings(f, a, m, tol, vmax, out)
    _crossings(f, m, b, tol, vmax, out)


def sign_visits(lon_fn, t0, t1, step=10.0, tol=1e-7, vmax=MAX_SPEED_DEG_PER_DAY):
    """[(sign index, start, end)] covering [t0, t1], in the unit of the longitude function's time (days).

    A visit ends at a sign change, so a retrograde step back into the previous sign starts a new visit.
    `step` is the coarse sampling interval (its size only changes speed, never the result); every interval that could hide an excursion over a sign boundary (the planet is
    closer to a boundary than vmax x interval) is bisected down to `tol`, so no re-entry is missed at these speeds.
    """
    if not t1 > t0:
        raise ValueError("need t1 > t0")
    cache = {}
    raw = lon_fn

    def lon_fn(t):                      # every longitude is computed once: interval ends are shared by neighbours
        v = cache.get(t)
        if v is None:
            v = cache[t] = raw(t)
        return v
    cuts = []
    n = max(1, int((t1 - t0) // step) + 1)
    edges = [t0 + (t1 - t0) * i / n for i in range(n + 1)]
    for a, b in zip(edges, edges[1:]):
        _crossings(lon_fn, a, b, tol, vmax, cuts)
    visits, cur, start = [], _sign(lon_fn(t0)), t0
    for t, s_from, s_to in cuts:
        if s_from != cur:
            raise AssertionError("inconsistent crossing sequence")
        if t > start:
            visits.append((cur, start, t))
        cur, start = s_to, t
    if t1 > start:                       # a boundary exactly at an end of the range leaves no empty visit
        visits.append((cur, start, t1))
    return visits


def _frac(t):
    return Fraction(round(t * 86400), 86400)          # whole seconds


def occupancy(visits, signs, tag=""):
    """Merged Windows (Fractions of a day) for the visits whose sign is in `signs`; touching visits are merged."""
    signs = set(signs)
    out = []
    for s, a, b in visits:
        if s not in signs:
            continue
        a, b = _frac(a), _frac(b)
        if out and a <= out[-1].end:
            out[-1] = Window(out[-1].start, max(out[-1].end, b), out[-1].sources)
        elif b > a:
            out.append(Window(a, b, (tag,) if tag else ()))
    return out


def influencing_signs(planet, target_sign):
    """Signs in which `planet` occupies or aspects `target_sign` (whole-sign graha drishti)."""
    if planet not in INFLUENCE_COUNTS:
        raise ValueError("planet must be Jupiter or Saturn")
    return [s for s in range(12) if ctx.count_from(s, target_sign) in INFLUENCE_COUNTS[planet]]


def sade_sati_windows(saturn_visits, moon_sign, extras=()):
    """{phase label: [Window]} for the Sade Sati phases and the requested extras ('ashtama', 'kantaka')."""
    bad = set(extras) - set(EXTRA_SATURN)
    if bad:
        raise ValueError("extras must be a subset of %s" % (sorted(EXTRA_SATURN),))
    rows = list(SADE_SATI_PHASES) + [r for e in extras for r in EXTRA_SATURN[e]]
    return {label: occupancy(saturn_visits, [(moon_sign + off) % 12], tag=label) for label, off in rows}


def double_transit_windows(jupiter_visits, saturn_visits, target_signs):
    """Windows in which Jupiter and Saturn each occupy or aspect at least one of `target_signs`.

    Returns {"jupiter": [...], "saturn": [...], "both": [...]} (all merged Windows).
    """
    from dba_algebra import intersect, union
    per = {}
    for name, visits in (("Jupiter", jupiter_visits), ("Saturn", saturn_visits)):
        signs = {s for t in target_signs for s in influencing_signs(name, t)}
        per[name.lower()] = occupancy(visits, signs, tag=name)
    return {"jupiter": per["jupiter"], "saturn": per["saturn"], "both": intersect(per["jupiter"], per["saturn"])}


# ---------- ephemeris adapter ----------
_ACTIVE = [None]


def planet_longitude_fn(planet, jd_birth, ayanamsa="LAHIRI", node="mean"):
    """lon_fn(days since birth) -> sidereal longitude of `planet` (Sun..Saturn, Rahu, Ketu) from Swiss Ephemeris."""
    import swisseph as swe
    from dba_astro import _mode
    mode, _ = _mode(ayanamsa)
    ids = {"Sun": swe.SUN, "Moon": swe.MOON, "Mars": swe.MARS, "Mercury": swe.MERCURY, "Jupiter": swe.JUPITER,
           "Venus": swe.VENUS, "Saturn": swe.SATURN}
    if planet in ids:
        body, shift = ids[planet], 0.0
    elif planet in ("Rahu", "Ketu"):
        if node not in ("mean", "true"):
            raise ValueError("node must be 'mean' or 'true'")
        body, shift = (swe.MEAN_NODE if node == "mean" else swe.TRUE_NODE), (180.0 if planet == "Ketu" else 0.0)
    else:
        raise ValueError("unknown planet %r" % planet)
    flags = swe.FLG_SWIEPH | swe.FLG_SIDEREAL
    token = object()

    def lon(t):
        # set_sid_mode costs about as much as the calculation, so it is set when this function is first used after another
        # one was; code that changes the sidereal mode in between must not interleave with a running sign_visits.
        if _ACTIVE[0] is not token:
            swe.set_sid_mode(mode)
            _ACTIVE[0] = token
        return (swe.calc_ut(jd_birth + t, body, flags)[0][0] + shift) % 360
    return lon
