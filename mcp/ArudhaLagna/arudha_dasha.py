"""Sign dashas that Jaimini's school judges through the arudhas: Narayana Dasa (Padakrama; Sanjay Rath / PVR Narasimha Rao)
and Chara Dasa (K.N. Rao's method). Pure logic on a Chart; dates are attached by the engine.

Narayana Dasa
  * seed = stronger of lagna and 7th house (sign-strength rules, then lord's advancement)
  * progression by the seed's type: movable sign by sign, fixed every 6th, dual in trines (1-5-9 blocks from the 1st, 10th, 7th, 4th);
    direction forward when the 9th from the seed is odd-footed (Ar Ta Ge Li Sc Sg), else backward;
    Saturn in the seed -> zodiacal sign by sign; Ketu in the seed -> direction reversed
  * length: count from the sign to its lord (forward for odd-footed, backward for even-footed), minus 1; 0 -> 12;
    exalted lord +1, debilitated lord -1; second cycle = 12 - first-cycle length
  * antardasa: 12 equal parts starting from the sign of the lord of the stronger of (dasa sign, 7th from it)
Chara Dasa (K.N. Rao): sign by sign from the lagna (backward if the 9th from lagna is even-footed), same length rule, one cycle.
"""

from __future__ import annotations

from typing import Any, Callable, Optional

import arudha_core as C
from arudha_core import Chart, sign_ref

ODD_FOOTED = {0, 1, 2, 6, 7, 8}


def odd_footed(sign: int) -> bool:
    return sign in ODD_FOOTED


def _lord(chart: Chart, sign: int, lordkw: dict[str, Any], duration_fn: Optional[Callable[[int], float]] = None) -> int:
    return C.resolve_lord(chart, sign, duration_fn=duration_fn, **lordkw).planet


def sign_years(chart: Chart, sign: int, lordkw: dict[str, Any]) -> dict[str, Any]:
    """Dasa length of a sign (Jaimini / Rath / K.N. Rao count to the lord)."""
    lord = _lord(chart, sign, lordkw)
    ls = chart.sign_of(lord)
    count = (ls - sign) % 12 + 1 if odd_footed(sign) else (sign - ls) % 12 + 1
    years = count - 1
    note = []
    if years <= 0:
        years = 12
        note.append("lord in its own sign: 12 years")
    if C.is_exalted_strict(lord, ls):
        years += 1
        note.append("lord exalted: +1")
    elif ls in C.DEBIL_SIGNS[lord]:
        years -= 1
        note.append("lord debilitated: -1")
    return {"years": years, "lord": C.PLANETS[lord], "lord_sign": sign_ref(ls), "count": count, "direction": "zodiacal" if odd_footed(sign) else "reverse", "notes": note}


def _years_only(chart: Chart, lordkw: dict[str, Any]) -> Callable[[int], float]:
    return lambda s: sign_years(chart, s, lordkw)["years"]


# ---------------------------------------------------------------------------------------------------------
# Narayana
# ---------------------------------------------------------------------------------------------------------
def narayana_seed(chart: Chart, lordkw: dict[str, Any]) -> dict[str, Any]:
    seven = (chart.lagna + 6) % 12
    dec = C.stronger_sign(chart, chart.lagna, seven, lord_fn=lambda s: _lord(chart, s, lordkw))
    return {"seed": dec.winner if dec.winner is not None else chart.lagna, "rule": dec.rule, "trace": dec.trace, "tie": dec.tie}


def _sequence(seed: int, step_dir: int) -> list[int]:
    if seed in C.MOVABLE:
        return [(seed + step_dir * i) % 12 for i in range(12)]
    if seed in C.FIXED:
        return [(seed + 5 * step_dir * i) % 12 for i in range(12)]
    out: list[int] = []
    for k in range(4):
        start = (seed - 3 * k * step_dir) % 12
        out += [start, (start + 4 * step_dir) % 12, (start + 8 * step_dir) % 12]
    return out


def narayana_progression(chart: Chart, seed: int) -> dict[str, Any]:
    ninth = (seed + 8) % 12
    direction = 1 if odd_footed(ninth) else -1
    exception = None
    if chart.sign_of(C.KETU) == seed:
        direction = -direction
        exception = "Ketu in the seed sign: direction reversed"
    elif chart.sign_of(C.SATURN) == seed:
        exception = "Saturn in the seed sign: zodiacal sign-by-sign order"
        return {"order": [(seed + i) % 12 for i in range(12)], "direction": "forward", "exception": exception, "ninth_from_seed": sign_ref(ninth)}
    return {"order": _sequence(seed, direction), "direction": "forward" if direction == 1 else "backward", "exception": exception, "ninth_from_seed": sign_ref(ninth)}


def narayana_antardasa_order(chart: Chart, dasa_sign: int, lordkw: dict[str, Any], method: str = "pvr") -> list[int]:
    """Order of the twelve antardasa signs. method 'pvr' (PVR book 18.3) or 'rath' (Sanjay Rath, Narayana Dasa ch. III)."""
    seventh = (dasa_sign + 6) % 12
    dur = _years_only(chart, lordkw)
    lord_fn = lambda s: _lord(chart, s, lordkw, duration_fn=dur)  # noqa: E731
    seed = C.stronger_sign(chart, dasa_sign, seventh, lord_fn=lord_fn).winner
    seed = dasa_sign if seed is None else seed
    check_sign = seed if method == "pvr" else dasa_sign
    start = chart.sign_of(lord_fn(seed))
    parity_sign = start if method == "pvr" else dasa_sign
    direction = 1 if C.is_odd_sign(parity_sign) else -1
    if chart.sign_of(C.SATURN) == check_sign:
        direction = 1
    if chart.sign_of(C.KETU) == check_sign:
        direction = -direction
    return [(start + direction * i) % 12 for i in range(12)]


def narayana(chart: Chart, lordkw: dict[str, Any], method: str = "pvr") -> dict[str, Any]:
    if method not in ("pvr", "rath"):
        raise C.ArudhaError("narayana method must be 'pvr' or 'rath'")
    sd = narayana_seed(chart, lordkw)
    prog = narayana_progression(chart, sd["seed"])
    periods = []
    t = 0.0
    first = {}
    for cycle in (1, 2):
        for s in prog["order"]:
            y1 = sign_years(chart, s, lordkw)
            first[s] = y1["years"]
            years = float(y1["years"]) if cycle == 1 else max(0.0, 12.0 - first[s])
            periods.append(_period(chart, s, t, years, narayana_antardasa_order(chart, s, lordkw, method), cycle, y1))
            t += years
    return {"system": f"Narayana Dasa ({'PVR' if method == 'pvr' else 'Sanjay Rath'} antardasa rules)", "seed": sign_ref(sd["seed"]), "seed_rule": sd["rule"], "seed_trace": sd["trace"],
            "progression": {k: v for k, v in prog.items() if k != "order"}, "order": [sign_ref(s)["abbr"] for s in prog["order"]], "periods": periods,
            "total_years": t}


# ---------------------------------------------------------------------------------------------------------
# Chara (K.N. Rao)
# ---------------------------------------------------------------------------------------------------------
_KN_FORWARD = {0, 4, 5, 6, 10, 11}


def chara_antardasa_order(dasa_sign: int) -> list[int]:
    if dasa_sign in _KN_FORWARD:
        return [(dasa_sign + 1 + h) % 12 for h in range(12)]
    return [(dasa_sign - 1 - h) % 12 for h in range(12)]


def chara_knrao(chart: Chart, lordkw: dict[str, Any]) -> dict[str, Any]:
    ninth = (chart.lagna + 8) % 12
    backward = not odd_footed(ninth)
    order = [(chart.lagna - i) % 12 if backward else (chart.lagna + i) % 12 for i in range(12)]
    periods = []
    t = 0.0
    for s in order:
        y = sign_years(chart, s, lordkw)
        periods.append(_period(chart, s, t, float(y["years"]), chara_antardasa_order(s), 1, y))
        t += y["years"]
    return {"system": "Chara Dasa (K.N. Rao)", "direction": "backward (9th from lagna is even-footed)" if backward else "forward (9th from lagna is odd-footed)",
            "order": [sign_ref(s)["abbr"] for s in order], "periods": periods, "total_years": t}


def _period(chart: Chart, sign: int, start: float, years: float, antar: list[int], cycle: int, yinfo: dict[str, Any]) -> dict[str, Any]:
    sub = years / 12.0
    return {"sign": sign_ref(sign), "cycle": cycle, "start_years": start, "years": years, "length_basis": yinfo,
            "antardasas": [{"sign": sign_ref(a), "start_years": start + i * sub, "years": sub} for i, a in enumerate(antar)]}
