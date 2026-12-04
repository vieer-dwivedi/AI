"""DBA MCP server (Dasha-Bhukti-Antara timing). Facts and stated rules only, no predictions.

Run as a script (NOT `python -m`):  python mcp/DBA/main.py --http   (port 8003)
"""
from __future__ import annotations

import functools
import inspect
import os
from datetime import datetime, timedelta
from fractions import Fraction
from typing import Any, Callable, Optional
from zoneinfo import ZoneInfo

from mcp.server.fastmcp import FastMCP

import dba_algebra as alg
import dba_astro as astro
import dba_bands as bands
import dba_chart as natal
import dba_context as ctx
import dba_convergence as conv
import dba_events as events_
import dba_meta as dmeta
import dba_nodes as nodes_
import dba_rectify as rect_
import dba_resolution as res
import dba_sandhi as sandhi_
import dba_solararc as solar
import dba_stability as stab
import dba_systems as systems_
import dba_transit as transit_
import dba_validate as val
import dba_vimshottari as vim
import dba_yogas as yogas_
import dba_ashtakavarga as ashtak_
from dba_core import to_fraction
from dba_time import to_utc

ENGINE_VERSION = dmeta.ENGINE_VERSION
mcp = FastMCP("dba")

BIRTH_HELP = "Local birth date/time YYYY-MM-DDTHH:MM[:SS]."
RULE = {"rule_id": "VIM-BPHS46.12-16", "school": "Parashari",
        "source": "BPHS ch.46 (Sanskrit numbering) v.12-16, Vimshottari; sub-periods proportional (parent x child/120)"}


def tool(fn: Callable[..., Any]) -> Callable[..., Any]:
    signature = inspect.signature(fn)

    @functools.wraps(fn)
    def wrapper(*a: Any, **k: Any) -> Any:
        try:
            bound = signature.bind(*a, **k)
            bound.apply_defaults()
            args = dict(bound.arguments)
            dmeta.check_limits(fn.__name__, args)
            digest = dmeta.inputs_hash(fn.__name__, args)      # before the call: a tool may write files
            return dmeta.finish(fn.__name__, args, fn(*a, **k), digest)
        except (ValueError, NotImplementedError, KeyError) as exc:
            raise ValueError(str(exc)) from exc
    return mcp.tool()(wrapper)


# ---------- helpers ----------
def _parse(s: str) -> datetime:
    return datetime.fromisoformat(s.strip().replace("Z", ""))


def _utc(local_s, timezone, longitude, ambiguous, nonexistent):
    return to_utc(_parse(local_s), tz_name=timezone, longitude_deg=longitude,
                  ambiguous=ambiguous, nonexistent=nonexistent)


def _days(a: datetime, b: datetime) -> Fraction:
    d = b - a
    return Fraction(d.days) + Fraction(d.seconds, 86400) + Fraction(d.microseconds, 86400 * 10**6)


class Chart:
    def __init__(self, birth, timezone, longitude, ayanamsa, year_days, ambiguous, nonexistent):
        self.tz, self.lon = timezone, longitude
        self.ambiguous, self.nonexistent = ambiguous, nonexistent
        self.timeinfo = _utc(birth, timezone, longitude, ambiguous, nonexistent)
        self.utc = self.timeinfo["utc_used"]
        self.moon = astro.moon(self.utc, ayanamsa)
        self.moon_deg = Fraction(self.moon["longitude_deg"])
        self.year_days = year_days
        self.yd = solar.resolve_year_mode(year_days, self.utc)   # Fraction, or SunArcMap for true_solar_arc*
        self.ayanamsa = self.moon["ayanamsa"]

    def t_of(self, local_s):
        return _days(self.utc, _utc(local_s, self.tz, self.lon, self.ambiguous, self.nonexistent)["utc_used"])

    def when(self, t):
        u = self.utc + timedelta(seconds=int((to_fraction(t) * 86400 + Fraction(1, 2)) // 1))
        if self.tz:
            loc = u.replace(tzinfo=ZoneInfo("UTC")).astimezone(ZoneInfo(self.tz)).replace(tzinfo=None)
        else:
            loc = u + timedelta(hours=self.timeinfo["offset_hours"])
        return {"utc": u.isoformat(timespec="seconds"), "local": loc.isoformat(timespec="seconds")}

    def period(self, p):
        s, e = self.when(p.start), self.when(p.end)
        return {"path": list(p.path), "level": vim.LEVEL_NAMES[p.level - 1],
                "start_utc": s["utc"], "end_utc": e["utc"], "start_local": s["local"], "end_local": e["local"],
                "duration_days": float(p.duration)}

    def provenance(self, **extra):
        out = dict(RULE)
        out.update({"engine_version": ENGINE_VERSION,
                    "options_used": {"ayanamsa": self.ayanamsa, "year_days": float(vim.nominal_year_days(self.yd)),
                                     "year_mode": str(self.year_days), "timezone": self.tz or "LMT",
                                     "tz_rule_used": self.timeinfo["tz_rule_used"],
                                     "utc_used": self.utc.isoformat(timespec="seconds")},
                    "warnings": self.timeinfo["warnings"]})
        out.update(extra)
        return out


def _chart(birth, timezone, longitude, ayanamsa, year_days, ambiguous, nonexistent):
    if timezone is None and longitude is None:
        raise ValueError("give timezone (IANA name) or longitude (local mean time)")
    if timezone is not None:
        longitude = None
    return Chart(birth, timezone, longitude, ayanamsa, year_days, ambiguous, nonexistent)


# ---------- tools ----------
@tool
def dba_year_convention_table() -> dict[str, Any]:
    """Year-length conventions and what each does to a Vimshottari timeline (days per dasha 'year', shift of a 120-year cycle vs 365.25). No birth data."""
    base = vim.year_days_from("julian")
    rows = [{"option": k, "days_per_year": float(vim.year_days_from(k)),
             "shift_over_120_years_days_vs_julian": float(120 * (vim.year_days_from(k) - base))}
            for k in vim.YEAR_ALIASES]
    return {"default": vim.DEFAULT_YEAR_MODE, "options": rows, "also_accepted": "fixed:<number> or a plain number",
            "birth_dependent_options": {
                "true_solar_arc": "Sun-return year, tropical longitude (PyJHora default); days per year vary with the Sun's speed, sub-periods proportional in Sun arc",
                "true_solar_arc_sidereal": "same with sidereal (Lahiri) longitude"}, **{"source": RULE["source"]}}


@tool
def dba_get_ladder(birth: str, timezone: Optional[str] = None, longitude: Optional[float] = None,
                   at: Optional[str] = None, depth: int = 6, ayanamsa: str = "LAHIRI",
                   year_days: str = "julian", ambiguous: str = "earlier", nonexistent: str = "shift_forward") -> dict[str, Any]:
    """Running Vimshottari period at each level (Maha..Deha, depth 1-6) at local date/time `at` (default: birth). Boundary belongs to the new period. Birth: local YYYY-MM-DDTHH:MM, plus IANA timezone or longitude (local mean time)."""
    c = _chart(birth, timezone, longitude, ayanamsa, year_days, ambiguous, nonexistent)
    t = c.t_of(at) if at else Fraction(0)
    lad = vim.ladder_at(c.moon_deg, t, c.yd, depth)
    return {"moon": {k: c.moon[k] for k in ("longitude_deg", "nakshatra_index", "maha_lord", "fraction_elapsed")},
            "at": c.when(t), "ladder": [c.period(p) for p in lad],
            "next_change": [c.when(x) for x in vim.next_changes(lad)], "provenance": c.provenance()}


@tool
def dba_get_boundaries(birth: str, timezone: Optional[str] = None, longitude: Optional[float] = None,
                       parent_path: Optional[list[str]] = None, ayanamsa: str = "LAHIRI", year_days: str = "julian",
                       maha_count: int = 9, ambiguous: str = "earlier", nonexistent: str = "shift_forward") -> dict[str, Any]:
    """Mahadasha list (parent_path empty) or the nine sub-periods of the period named by parent_path, e.g. ["Venus","Sun"] = Sun antardasha inside Venus Maha. Exact boundaries."""
    c = _chart(birth, timezone, longitude, ayanamsa, year_days, ambiguous, nonexistent)
    mahas = vim.mahadashas(c.moon_deg, c.yd, count=max(9, maha_count))
    if not parent_path:
        return {"periods": [c.period(p) for p in mahas[:maha_count]], "truncated": False,
                "provenance": c.provenance()}
    for p in mahas:
        if p.lord == parent_path[0]:
            cur = p
            break
    else:
        raise ValueError("unknown lord %r" % parent_path[0])
    if len(parent_path) > len(vim.LEVEL_NAMES) - 1:
        raise ValueError("parent_path too deep")
    for lord in parent_path[1:]:
        cur = next((x for x in vim.children(cur) if x.lord == lord), None)
        if cur is None:
            raise ValueError("bad path")
    return {"parent": c.period(cur), "periods": [c.period(x) for x in vim.children(cur)], "provenance": c.provenance()}


@tool
def dba_find_periods(birth: str, timezone: Optional[str] = None, longitude: Optional[float] = None,
                     lords_by_level: Optional[list[list[str]]] = None, start: Optional[str] = None,
                     end: Optional[str] = None, ayanamsa: str = "LAHIRI", year_days: str = "julian",
                     max_results: int = 500, ambiguous: str = "earlier", nonexistent: str = "shift_forward") -> dict[str, Any]:
    """Periods in [start, end) whose lord at each level is in the given set, e.g. lords_by_level=[["Venus","Moon"],["Sun"]] = Maha lord Venus/Moon AND Antar lord Sun. Returns merged windows, exact `coverage` (share of the searched range marked) and `truncated`. Default range: birth to birth + 120 years."""
    if not lords_by_level:
        raise ValueError("lords_by_level required, e.g. [[\"Venus\"],[\"Sun\",\"Moon\"]]")
    c = _chart(birth, timezone, longitude, ayanamsa, year_days, ambiguous, nonexistent)
    lo = c.t_of(start) if start else Fraction(0)
    hi = c.t_of(end) if end else 120 * vim.nominal_year_days(c.yd)
    level = len(lords_by_level)
    dmeta.check_work(level, (hi - lo) / vim.nominal_year_days(c.yd))
    sets = [set(s) for s in lords_by_level]
    r = alg.find_periods(c.moon_deg, lambda p: all(p.path[i] in sets[i] for i in range(level)), level, lo, hi,
                         c.yd, max_results)
    clipped = [alg.Window(max(p.start, lo), min(p.end, hi), (p.path,)) for p in r["periods"]]
    wins = alg.merge_adjacent(clipped)
    cov = alg.coverage_fraction(wins, lo, hi)
    return {"range": {"start": c.when(lo), "end": c.when(hi)}, "coverage": float(cov), "coverage_exact": str(cov),
            "n_periods": len(r["periods"]), "truncated": r["truncated"],
            "windows": [{"start": c.when(w.start), "end": c.when(w.end), "days": float(w.duration)} for w in wins],
            "provenance": c.provenance(note="coverage is the specificity of the rule: share of the range it marks")}


@tool
def dba_resolution_report(birth: str, timezone: Optional[str] = None, longitude: Optional[float] = None,
                          at: Optional[str] = None, birth_sigma_min: float = 0, ayanamsas: Optional[list[str]] = None,
                          year_modes: Optional[list[str]] = None, depth: int = 6, ayanamsa: str = "LAHIRI",
                          year_days: str = "julian", ambiguous: str = "earlier",
                          nonexistent: str = "shift_forward") -> dict[str, Any]:
    """How far birth-time error (minutes, +-sigma), year-length options and ayanamsa options move the dates; flags levels shorter than that as below_resolution; warns when the Moon is near a nakshatra boundary (first Maha lord could change)."""
    c = _chart(birth, timezone, longitude, ayanamsa, year_days, ambiguous, nonexistent)
    t = c.t_of(at) if at else Fraction(0)
    alts = [Fraction(astro.moon(c.utc, a)["longitude_deg"]) for a in (ayanamsas or []) if a.upper() != c.ayanamsa]
    modes = [solar.resolve_year_mode(m, c.utc) for m in (year_modes or [year_days])]
    rep = res.resolution_report(c.moon_deg, c.moon["speed_deg_per_day"], t, birth_sigma_min, modes, alts, depth)
    rep["at"] = c.when(t)
    rep["provenance"] = c.provenance()
    return rep


@tool
def dba_ayanamsa_shift_table(birth: str, timezone: Optional[str] = None, longitude: Optional[float] = None,
                             year_days: str = "julian", ambiguous: str = "earlier",
                             nonexistent: str = "shift_forward") -> dict[str, Any]:
    """Per ayanamsa option (LAHIRI, KP_NEW, KP_OLD, RAMAN, FAGAN_BRADLEY, TRUE_CITRA): Moon longitude, first Maha lord and Maha boundary shift in days versus Lahiri."""
    c = _chart(birth, timezone, longitude, "LAHIRI", year_days, ambiguous, nonexistent)
    return {"rows": astro.ayanamsa_shift_table(c.utc, c.yd), "provenance": c.provenance()}


@tool
def dba_rahu_ketu(birth: str, timezone: Optional[str] = None, longitude: Optional[float] = None,
                  node: str = "mean", ayanamsa: str = "LAHIRI", ambiguous: str = "earlier",
                  nonexistent: str = "shift_forward") -> dict[str, Any]:
    """Sidereal Rahu/Ketu longitude for mean or true node."""
    c = _chart(birth, timezone, longitude, ayanamsa, "julian", ambiguous, nonexistent)
    return {**astro.rahu_ketu(c.utc, ayanamsa, node), "provenance": c.provenance()}


# ---------- validation tools (Phase 4) ----------
_DEFAULT_REGISTRY = os.path.join(os.path.dirname(os.path.abspath(__file__)), "validation", "prereg.json")

RULESET_HELP = ("ruleset = {event_type, rules:[{level, constraints:{'1':[lords],'2':[lords]}, mode:'all'|'any', label}], "
                "combine:'union'|'intersect', ayanamsa, year_days, age_years:[lo,hi], min_precision:'day'|'month'|'year', "
                "split_seed, tune_fraction, null:'coverage'|'age_density', age_bandwidth_years, n_perm, perm_seed}")


def _help(fn):
    fn.__doc__ = (fn.__doc__ or "") + " " + RULESET_HELP
    return fn


def _ruleset(d: dict) -> val.RuleSet:
    d = dict(d)
    rules = tuple(val.RuleSpec("lord_sets", {"level": r["level"], "constraints": r["constraints"], "mode": r.get("mode", "all")},
                               r.get("label", "")) for r in d.pop("rules"))
    extra = set(d) - (set(val.RuleSet.__dataclass_fields__) - {"rules"})
    if extra:
        raise ValueError("unknown ruleset fields: %s" % sorted(extra))
    if "age_years" in d:
        d["age_years"] = tuple(d["age_years"])
    return val.RuleSet(rules=rules, **d)


def _cases(path: str):
    cases = _load_cases(path)
    if len(cases) > dmeta.MAX_CASES:
        raise ValueError("at most %d cases per call" % dmeta.MAX_CASES)
    return cases


def _load_cases(path: str):
    if path.lower().endswith(".json"):
        return val.load_cases_json(path)
    if path.lower().endswith(".csv"):
        return val.load_cases_csv(path)
    raise ValueError("cases_path must end in .json or .csv (columns: %s)" % ", ".join(val.CSV_COLUMNS))


def _registry(path):
    p = path or _DEFAULT_REGISTRY
    os.makedirs(os.path.dirname(os.path.abspath(p)), exist_ok=True)
    return p


@tool
@_help
def dba_validation_register(ruleset: dict, note: str = "", registry_path: Optional[str] = None) -> dict[str, Any]:
    """Pre-register a rule set BEFORE scoring: freezes rules, options, split and test settings by hash. Held-out cases can only be scored for a registered hash. """
    rs = _ruleset(ruleset)
    h = val.register(rs, _registry(registry_path), note)
    return {"hash": h, "canonical": rs.canonical(), "registry": _registry(registry_path), "harness_version": val.HARNESS_VERSION}


@tool
@_help
def dba_backtest(cases_path: str, ruleset: dict, which: str = "tune", registry_path: Optional[str] = None,
                 include_events: bool = False, with_probability: bool = False,
                 with_matching: bool = False) -> dict[str, Any]:
    """Score a rule set against dated events in a user-supplied cases file (.json or .csv; one event per CSV row). which='tune' or 'heldout' (heldout needs dba_validation_register first; every look is counted). Reports hit rate with CI, exact coverage, chance hit rate, lift and p-values under the coverage null, the age-density null (outside view) and a chart-shuffle control. with_probability=True also turns the rule into a forecast over time bins (strength r fitted on the tune split) and scores it on `which` with log score, Brier score, paired bootstrap and a calibration table against a no-chart baseline. with_matching=True adds a blind chart-matching test (charts vs shuffled event histories: rank of the true chart, top-k, permutation p-value)."""
    rs = _ruleset(ruleset)
    return val.evaluate(rs, _cases(cases_path), which, _registry(registry_path), include_events, with_probability, with_matching)


@tool
@_help
def dba_stack_report(cases_path: str, ruleset: dict) -> dict[str, Any]:
    """Add the rules of a rule set one at a time (union) on the tune split: chance hit rate, hit rate, lift and the lift of each increment. Shows how much of a gain from stacking techniques is just wider coverage. """
    rs = _ruleset(ruleset)
    tune, _ = val.split_cases(_cases(cases_path), rs.split_seed, rs.tune_fraction)
    return val.stack_report(rs, [val.prepare(c, rs) for c in tune])


@tool
def dba_chance_baseline(birth: str, timezone: Optional[str] = None, longitude: Optional[float] = None,
                        lords_by_level: Optional[list[list[str]]] = None, mode: str = "all",
                        age_from: float = 0, age_to: float = 80, ayanamsa: str = "LAHIRI", year_days: str = "julian",
                        ambiguous: str = "earlier", nonexistent: str = "shift_forward") -> dict[str, Any]:
    """For one chart and one lord-set rule: exact coverage of the age range and the exact chance that a random event of day / month / year precision would fall in a window by luck. Needs no event data; use it to see how specific a rule is before testing it."""
    if not lords_by_level:
        raise ValueError("lords_by_level required, e.g. [[\"Venus\"],[\"Sun\",\"Moon\"]]")
    if mode not in ("all", "any"):
        raise ValueError("mode must be all or any")
    c = _chart(birth, timezone, longitude, ayanamsa, year_days, ambiguous, nonexistent)
    lo, hi = Fraction(age_from) * val.AGE_YEAR_DAYS, Fraction(age_to) * val.AGE_YEAR_DAYS
    level = len(lords_by_level)
    dmeta.check_work(level, Fraction(str(age_to)) - Fraction(str(age_from)))
    sets = [set(x) for x in lords_by_level]
    agg = all if mode == "all" else any
    r = alg.find_periods(c.moon_deg, lambda p: agg(p.path[i] in sets[i] for i in range(level)), level, lo, hi, c.yd, 300000)
    if r["truncated"]:
        raise ValueError("too many periods; use a coarser level")
    wins = alg.intersect(alg.merge_adjacent(r["periods"]), [alg.Window(lo, hi)])
    chance = {k: float(val.chance_probability(wins, lo, hi, L)) for k, L in
              (("day", Fraction(1)), ("month", Fraction(3044, 100)), ("year", val.AGE_YEAR_DAYS))}
    return {"age_range_years": [age_from, age_to], "coverage": float(alg.coverage_fraction(wins, lo, hi)),
            "n_windows": len(wins), "chance_of_hit_by_luck": chance,
            "note": "Compare a measured hit rate with the chance value for the precision of the events used.",
            "provenance": c.provenance()}


@tool
def dba_window_bands(birth: str, timezone: Optional[str] = None, longitude: Optional[float] = None,
                     lords_by_level: Optional[list[list[str]]] = None, mode: str = "all",
                     start: Optional[str] = None, end: Optional[str] = None, birth_sigma_min: float = 0,
                     ayanamsas: Optional[list[str]] = None, year_modes: Optional[list[str]] = None,
                     ayanamsa: str = "LAHIRI", year_days: str = "julian", max_windows: int = 300,
                     ambiguous: str = "earlier", nonexistent: str = "shift_forward") -> dict[str, Any]:
    """Uncertainty bands for a lord-set rule: recompute its windows under birth-time error (+-birth_sigma_min), alternative ayanamsas and alternative year lengths. `certain` = windows marked in every scenario, `possible` = marked in at least one; exact coverage of each. A big gap between the two means the rule's dates are fragile. Default range: birth to birth + 120 years."""
    if not lords_by_level:
        raise ValueError("lords_by_level required, e.g. [[\"Venus\"],[\"Sun\",\"Moon\"]]")
    if mode not in ("all", "any"):
        raise ValueError("mode must be all or any")
    c = _chart(birth, timezone, longitude, ayanamsa, year_days, ambiguous, nonexistent)
    lo = c.t_of(start) if start else Fraction(0)
    hi = c.t_of(end) if end else 120 * vim.nominal_year_days(c.yd)
    level = len(lords_by_level)
    n_scenarios = (1 + len(ayanamsas or [])) * (3 if birth_sigma_min else 1) * max(1, len(year_modes or []))
    dmeta.check_work(level, n_scenarios * (hi - lo) / vim.nominal_year_days(c.yd))
    sets = [set(x) for x in lords_by_level]
    agg = all if mode == "all" else any
    alts = [Fraction(astro.moon(c.utc, a)["longitude_deg"]) for a in (ayanamsas or []) if a.upper() != c.ayanamsa]
    scen = bands.make_scenarios(c.moon_deg, c.moon["speed_deg_per_day"], birth_sigma_min, alts,
                                 [solar.resolve_year_mode(m, c.utc) for m in (year_modes or [year_days])])
    r = bands.window_bands(lambda p: agg(p.path[i] in sets[i] for i in range(level)), level, lo, hi, scen)

    def listing(ws):
        return {"n": len(ws), "truncated": len(ws) > max_windows,
                "windows": [{"start": c.when(w.start), "end": c.when(w.end), "days": float(w.duration)} for w in ws[:max_windows]]}
    return {"range": {"start": c.when(lo), "end": c.when(hi)}, "n_scenarios": len(scen),
            "coverage_certain": float(r["coverage_certain"]), "coverage_possible": float(r["coverage_possible"]),
            "coverage_by_scenario": [{"scenario": k, "coverage": float(v)} for k, v in r["coverage_by_scenario"]],
            "certain": listing(r["certain"]), "possible": listing(r["possible"]),
            "provenance": c.provenance(note="scenarios: birth-time shifts of -sigma/0/+sigma, nominal + alternative ayanamsa Moon, year modes")}


# ---------- Phase 5: context and stability ----------
CTX_RULE = {"rule_id": "CTX-PARASHARI-TABLES", "school": "Parashari",
            "source": ("Standard Parashari dignity / friendship / aspect tables (BPHS ch.3 as commonly tabulated); coded from "
                       "knowledge, pinned by tests, NOT yet checked against the Sanskrit text (progress.md V4)")}


def _geo(latitude, geo_longitude, longitude):
    lon = geo_longitude if geo_longitude is not None else longitude
    if latitude is None or lon is None:
        raise ValueError("latitude and geo_longitude (east positive; or longitude when no timezone is given) are required")
    return latitude, lon


@tool
def dba_intersect_windows(birth: str, timezone: Optional[str] = None, longitude: Optional[float] = None,
                          rules: Optional[list[dict]] = None, combine: str = "intersect", start: Optional[str] = None,
                          end: Optional[str] = None, ayanamsa: str = "LAHIRI", year_days: str = "julian",
                          max_windows: int = 300, ambiguous: str = "earlier",
                          nonexistent: str = "shift_forward") -> dict[str, Any]:
    """Intersect (or union) the windows of several lord-set rules. rules = [{"lords_by_level": [["Venus"],["Sun","Moon"]], "mode": "all"|"any", "label": "...", "system": "vimshottari" (default) or another native system, "sub_start": "own"|"next"}, ...]. Returns each rule's exact coverage, the combined windows and coverage, and `expected_by_chance` (product of coverages = expected overlap if the rules were placed independently). All rules come from one chart, so they are NOT independent: the ratio shows how tied they are, not an effect. Default range: birth to birth + 120 years."""
    if not rules:
        raise ValueError('rules required, e.g. [{"lords_by_level": [["Venus"]]}, {"lords_by_level": [["Venus","Sun"],["Moon"]], "mode": "all"}]')
    c = _chart(birth, timezone, longitude, ayanamsa, year_days, ambiguous, nonexistent)
    lo = c.t_of(start) if start else Fraction(0)
    hi = c.t_of(end) if end else 120 * vim.nominal_year_days(c.yd)
    per, meta = [], []
    for i, r in enumerate(rules):
        extra = set(r) - {"lords_by_level", "mode", "label", "system", "sub_start"}
        if extra:
            raise ValueError("rule %d: unknown fields %s" % (i + 1, sorted(extra)))
        system = r.get("system", "vimshottari")
        dmeta.check_work(len(r.get("lords_by_level") or []), (hi - lo) / vim.nominal_year_days(c.yd),
                        *_cycle_of(system))
        if system == "vimshottari" and r.get("sub_start", "own") == "own":
            w = alg.lord_set_windows(c.moon_deg, r.get("lords_by_level") or [], r.get("mode", "all"), lo, hi, c.yd)
        else:
            w = _system_windows(c, system, r.get("lords_by_level") or [], r.get("mode", "all"), lo, hi,
                                r.get("sub_start", "own"))
        if w["truncated"]:
            raise ValueError("rule %d has too many periods; use a coarser level" % (i + 1))
        per.append(w["windows"])
        meta.append({"label": r.get("label") or "rule %d" % (i + 1), "lords_by_level": r["lords_by_level"],
                     "mode": r.get("mode", "all"), "system": system, "sub_start": r.get("sub_start", "own"),
                     "n_windows": len(w["windows"])})
    comb = alg.combine_windows(per, combine, lo, hi)
    for m, cv in zip(meta, comb["coverage_by_rule"]):
        m["coverage"] = float(cv)
    ws = comb["windows"]
    return {"range": {"start": c.when(lo), "end": c.when(hi)}, "combine": combine, "rules": meta,
            "coverage": float(comb["coverage"]), "coverage_exact": str(comb["coverage"]),
            "expected_by_chance": float(comb["expected_by_chance"]),
            "ratio_to_expected": None if comb["ratio_to_expected"] is None else float(comb["ratio_to_expected"]),
            "n_windows": len(ws), "truncated": len(ws) > max_windows,
            "windows": [{"start": c.when(w.start), "end": c.when(w.end), "days": float(w.duration)} for w in ws[:max_windows]],
            "provenance": c.provenance(rule_id="WINDOW-ALGEBRA", source="per rule: see each rule's system",
                                       note="expected_by_chance assumes independent placement; rules of one chart are not independent")}


@tool
def dba_stability_report(birth: str, timezone: Optional[str] = None, longitude: Optional[float] = None,
                         latitude: Optional[float] = None, geo_longitude: Optional[float] = None,
                         at: Optional[str] = None, birth_sigma_min: float = 15, depth: int = 4,
                         divisions: Optional[list[int]] = None, ayanamsa: str = "LAHIRI", year_days: str = "julian",
                         ambiguous: str = "earlier", nonexistent: str = "shift_forward") -> dict[str, Any]:
    """Which facts survive a birth-time error of +-birth_sigma_min? Minutes from the Moon to its nearest sign / nakshatra / pada boundary (a crossing changes the first Maha lord), minutes from the lagna to its nearest sign and divisional boundaries (give latitude and geo_longitude, east positive; divisions default [1, 9, 10]), and which running dasha lords (Maha..depth) at `at` change when the birth time moves by -sigma / +sigma."""
    c = _chart(birth, timezone, longitude, ayanamsa, year_days, ambiguous, nonexistent)
    t = c.t_of(at) if at else Fraction(0)
    lag = lag_speed = None
    if latitude is not None or geo_longitude is not None:
        la, lo_ = _geo(latitude, geo_longitude, longitude)
        lag = natal.lagna(c.utc, la, lo_, ayanamsa)
        lag_speed = natal.lagna_speed_deg_per_day(c.utc, la, lo_, ayanamsa)
    rep = stab.stability_report(c.moon_deg, c.moon["speed_deg_per_day"], lag, lag_speed, birth_sigma_min, t, c.yd,
                                depth, tuple(divisions or (1, 9, 10)))
    rep["at"] = c.when(t)
    if lag is None:
        rep["lagna"] = None
        rep["note"] = "lagna not assessed: give latitude and geo_longitude"
    rep["provenance"] = c.provenance()
    return rep


@tool
def dba_lord_dossier(birth: str, timezone: Optional[str] = None, longitude: Optional[float] = None,
                     latitude: Optional[float] = None, geo_longitude: Optional[float] = None,
                     at: Optional[str] = None, depth: int = 3, ayanamsa: str = "LAHIRI", year_days: str = "julian",
                     node: str = "mean", compound_relations: bool = True, node_aspects: str = "none",
                     ambiguous: str = "earlier", nonexistent: str = "shift_forward") -> dict[str, Any]:
    """Natal facts about the running dasha lords at local date/time `at` (default: birth), Maha down to `depth` (1-6): sign, degree, nakshatra / pada / star lord, house from lagna and from Moon (whole-sign), houses owned and rule-based tags (trikona, kendra, dusthana, maraka, badhaka, yogakaraka), dignity, retrograde, combustion, navamsa and vargottama, dispositor chain, conjunctions, graha-drishti aspects, plus how each pair of running lords stands to the other (counts from each other, natural / temporary / compound relation, exchange, mutual aspect). Needs latitude and geo_longitude (east positive) for the lagna. Natal facts and period timing are returned in separate blocks: the tool lists what the chart shows for each lord, it does not say what a period will bring. Not included yet: Shadbala, Ashtakavarga, avasthas, other divisional charts."""
    la, lo_ = _geo(latitude, geo_longitude, longitude)
    c = _chart(birth, timezone, longitude, ayanamsa, year_days, ambiguous, nonexistent)
    t = c.t_of(at) if at else Fraction(0)
    pos = natal.positions(c.utc, ayanamsa, node)
    lag = natal.lagna(c.utc, la, lo_, ayanamsa)
    cx = ctx.Context(pos, lag, compound_relations=compound_relations, node_aspects=node_aspects)
    lad = vim.ladder_at(c.moon_deg, t, c.yd, depth)
    lords = []
    for p in lad:
        if p.lord not in lords:
            lords.append(p.lord)
    pairs = [cx.pair(a, b) for i, a in enumerate(lords) for b in lords[i + 1:]]
    return {
        "natal": {"lagna": {"longitude_deg": round(lag, 6), "sign": ctx.SIGNS[cx.lagna]},
                  "dossiers": {x: cx.facts(x) for x in lords}, "pairs_of_running_lords": pairs},
        "timing": {"at": c.when(t), "ladder": [c.period(p) for p in lad]},
        "not_included_yet": ["Shadbala / Ishta-Kashta", "Ashtakavarga BAV/SAV", "avasthas", "divisional charts other than D9",
                             "yoga activation (item 15)"],
        "provenance": c.provenance(**CTX_RULE, context_options={**cx.opts, "node": node}),
    }


SANDHI_RULE = {"school": "convention (secondary web sources; no classical figure verified)",
               "source": "progress.md R9: about six months either side / 10% of each period / per-pair figures; no source gives evidence of an effect"}


@tool
def dba_sandhi_windows(birth: str, timezone: Optional[str] = None, longitude: Optional[float] = None,
                       level: int = 1, rule: str = "fixed_months", value: Optional[float] = None,
                       pair_months: Optional[dict[str, float]] = None, lords: Optional[list[str]] = None,
                       start: Optional[str] = None, end: Optional[str] = None, at: Optional[str] = None,
                       birth_sigma_min: float = 0, ayanamsa: str = "LAHIRI", year_days: str = "julian",
                       max_windows: int = 300, ambiguous: str = "earlier",
                       nonexistent: str = "shift_forward") -> dict[str, Any]:
    """Sandhi (changeover) zones around Vimshottari period boundaries. level 1 = Maha boundaries, 2 = Antar boundaries inside a Maha. rule: fixed_months (value months each side, default 6; month = year/12), pct (value percent of the outgoing period before and of the incoming period after, default 10) or table (pair_months = {\"Sun>Moon\": 9, ...}, months each side, outgoing>incoming; no table is bundled and pairs without a figure get no zone). `lords` keeps only boundaries touching those lords. Zones are clipped to the adjacent periods and to birth. Each zone gives the lord pair, its natural friend / neutral / enemy relation (descriptive, not a verdict), and, with birth_sigma_min > 0, whether it is narrower than the boundary shift that birth-time error causes. `at` says whether that date falls inside a zone. Sandhi is a convention: no source gives evidence that it changes outcomes. Default range: birth to birth + 120 years."""
    c = _chart(birth, timezone, longitude, ayanamsa, year_days, ambiguous, nonexistent)
    lo = c.t_of(start) if start else Fraction(0)
    hi = c.t_of(end) if end else None
    r = sandhi_.sandhi_zones(c.moon_deg, level, rule, value, pair_months, lords, lo, hi, c.yd,
                             c.moon["speed_deg_per_day"], birth_sigma_min, max_windows)
    zs = []
    for z in r["zones"]:
        d = {k: z[k] for k in ("pct_of_outgoing", "pct_of_incoming", "natural_relation", "clipped_by_period",
                               "clipped_at_birth", "narrower_than_boundary_uncertainty") if k in z}
        d.update({"outgoing": list(z["outgoing"]), "incoming": list(z["incoming"]), "boundary": c.when(z["boundary"]),
                  "start": c.when(z["start"]), "end": c.when(z["end"]), "days_before": float(z["days_before"]),
                  "days_after": float(z["days_after"])})
        zs.append(d)
    out = {"range": {"start": c.when(r["range"][0]), "end": c.when(r["range"][1])}, "options": r["options"],
           "n_zones": r["n_zones"], "truncated": r["truncated"], "coverage": float(r["coverage"]),
           "coverage_exact": str(r["coverage"]), "pairs_without_figure": r["pairs_without_figure"],
           "boundary_shift_days_per_minute": r["boundary_shift_days_per_minute"], "zones": zs}
    if at:
        s = sandhi_.at_status(r["zones"], c.t_of(at))
        out["at"] = {"inside_zone": bool(s["inside"]), "zones_containing": [
            {"outgoing": list(z["outgoing"]), "incoming": list(z["incoming"]), "boundary": c.when(z["boundary"])}
            for z in s["inside"]],
            "next_zone_start": None if s["next_zone"] is None else c.when(s["next_zone"]["start"]),
            "days_to_next_zone": None if s["days_to_next_zone"] is None else float(s["days_to_next_zone"])}
    out["provenance"] = c.provenance(rule_id="SANDHI-" + rule.upper(), **SANDHI_RULE,
                                     note="Vimshottari only; zone size is an option, not a classical figure")
    if birth_sigma_min > 0:
        out["provenance"]["uncertainty"] = {"applies": True, "computed_in_this_result": True,
                                            "note": "only the per-zone birth-time flag; ayanamsa and year length not varied here"}
    return out


@tool
def dba_node_agents(birth: str, timezone: Optional[str] = None, longitude: Optional[float] = None,
                    latitude: Optional[float] = None, geo_longitude: Optional[float] = None,
                    at: Optional[str] = None, depth: int = 3, nodes: Optional[list[str]] = None,
                    ayanamsa: str = "LAHIRI", year_days: str = "julian", node: str = "mean",
                    node_lordship: str = "none", node_aspects: str = "none", compound_relations: bool = True,
                    ambiguous: str = "earlier", nonexistent: str = "shift_forward") -> dict[str, Any]:
    """How Rahu / Ketu can be read in a chart: every candidate the literature names, as facts and in a fixed order that is NOT a ranking: the dispositor (lord of the node's sign) and the star lord, each with sign / house / dignity / tags, the planets conjunct, the planets whose graha drishti reaches the node's sign (nodes cast aspects only with node_aspects=jupiter_like), the other node on the axis, and, only under node_lordship, the signs the node is said to rule and the houses and tags they carry. node_lordship: none (default), aquarius_scorpio (Rahu Aquarius, Ketu Scorpio) or virgo_pisces (Rahu Virgo, Ketu Pisces); both are conventions written from memory and not checked against a classical text, and the output says so. `nodes` (Rahu / Ketu) defaults to the nodes among the running dasha lords at `at` (Maha down to `depth`); if none is running the result says so. Needs latitude and geo_longitude (east positive). It does not say what a node's period will bring."""
    la, lo_ = _geo(latitude, geo_longitude, longitude)
    if node_lordship not in nodes_.LORDSHIPS:
        raise ValueError("node_lordship must be one of %s" % (sorted(nodes_.LORDSHIPS),))
    bad_nodes = [x for x in (nodes or []) if x not in ctx.NODES]
    if bad_nodes:
        raise ValueError("nodes must be Rahu and/or Ketu (got %s)" % bad_nodes)
    c = _chart(birth, timezone, longitude, ayanamsa, year_days, ambiguous, nonexistent)
    t = c.t_of(at) if at else Fraction(0)
    pos = natal.positions(c.utc, ayanamsa, node)
    lag = natal.lagna(c.utc, la, lo_, ayanamsa)
    cx = ctx.Context(pos, lag, compound_relations=compound_relations, node_aspects=node_aspects)
    lad = vim.ladder_at(c.moon_deg, t, c.yd, depth)
    running = []
    for p in lad:
        if p.lord in ctx.NODES and p.lord not in running:
            running.append(p.lord)
    chosen = list(dict.fromkeys(nodes)) if nodes else running
    out = {"timing": {"at": c.when(t), "ladder": [c.period(p) for p in lad], "nodes_in_running_ladder": running},
           "agents": {x: nodes_.node_agents(cx, x, node_lordship) for x in chosen}}
    if not chosen:
        out["note"] = "neither Rahu nor Ketu is a running lord at this date; pass nodes=['Rahu'] or ['Ketu'] to read one anyway"
    out["provenance"] = c.provenance(rule_id="NODE-AGENTS", school="options (priority among agents differs by school)",
                                     source="candidate list only; node_lordship options are unverified conventions",
                                     context_options={**cx.opts, "node": node, "node_lordship": node_lordship})
    return out


@tool
def dba_yoga_activation(birth: str, timezone: Optional[str] = None, longitude: Optional[float] = None,
                        latitude: Optional[float] = None, geo_longitude: Optional[float] = None,
                        at: Optional[str] = None, depth: int = 3, links: Optional[list[str]] = None,
                        gajakesari: str = "bphs",
                        only_running: bool = True, ayanamsa: str = "LAHIRI", year_days: str = "julian",
                        node: str = "mean", node_aspects: str = "none", compound_relations: bool = True,
                        ambiguous: str = "earlier", nonexistent: str = "shift_forward") -> dict[str, Any]:
    """Which of a small set of structural yogas (Gaja Kesari, Budha-Aditya, Chandra-Mangala, the five Mahapurusha yogas, Parivartana, kendra-trikona lord links, single-planet Yogakaraka, Khadga, the fourteen Dhana combinations of BPHS 41.2-15) the chart contains, and which of their participants are running dasha lords at local date/time `at` (default: birth), Maha down to `depth`. The usual principle is that a yoga's results are expected in its participants' periods (BPHS 41.16 states it for the wealth-giving lords); this tool only reports the overlap, with each participant's sign, house, dignity, combustion and retrograde as flags (no strength number). `links` for the kendra-trikona rule: conjunction, exchange, mutual_aspect (default) and optionally aspect (one-way); the kinds of connection are a convention. `gajakesari`: `bphs` (default, the full verse BPHS 36.3: Jupiter in a kendra from lagna or Moon, joined or aspected by a benefic, not debilitated / combust / in an enemy sign), `position` (kendra from lagna or Moon only; conditions reported, not enforced) or `moon_kendra` (the popular Moon-only short form). only_running=false lists every yoga of the chart. SOURCE STATUS is stated per yoga: Gaja Kesari, Mahapurusha, kendra-trikona (principle), Khadga and Dhana were read in the Devanagari of BPHS on 2026-12-01 (the Mahapurusha verse also requires the planet to be strong, which is NOT tested: no Shadbala yet); Budha-Aditya, Chandra-Mangala, Parivartana and the single-planet Yogakaraka are from memory and not checked. Schools differ and no source gives evidence that results follow; a chart with several yogas has a participant running at almost any time. Not built: Dhana yogas of other texts, Viparita Raja, Neecha Bhanga, Kemadruma, Nabhasa and the rest of the classical lists, and any yoga that involves Rahu or Ketu. Needs latitude and geo_longitude (east positive)."""
    la, lo_ = _geo(latitude, geo_longitude, longitude)
    c = _chart(birth, timezone, longitude, ayanamsa, year_days, ambiguous, nonexistent)
    t = c.t_of(at) if at else Fraction(0)
    pos = natal.positions(c.utc, ayanamsa, node)
    lag = natal.lagna(c.utc, la, lo_, ayanamsa)
    cx = ctx.Context(pos, lag, compound_relations=compound_relations, node_aspects=node_aspects)
    lad = vim.ladder_at(c.moon_deg, t, c.yd, depth)
    chosen = tuple(links) if links else yogas_.DEFAULT_LINKS
    found = yogas_.find_yogas(cx, chosen, gajakesari)
    run = [(vim.LEVEL_NAMES[p.level - 1], p.lord) for p in lad]
    act = yogas_.activation(found, run, only_running)
    out = {"lagna": {"longitude_deg": round(lag, 6), "sign": ctx.SIGNS[cx.lagna]},
           "timing": {"at": c.when(t), "ladder": [c.period(p) for p in lad]},
           "n_yogas_in_chart": act["n_in_chart"], "n_with_running_participant": act["n_with_running_participant"],
           "yogas": act["yogas"], "links_used": list(chosen), "gajakesari_reading": gajakesari,
           "gajakesari_components": yogas_.gajakesari_check(cx),
           "not_built": ["Dhana yogas of other texts and BPHS 41.16", "Viparita Raja", "Neecha Bhanga", "Kemadruma", "Nabhasa yogas", "yogas involving Rahu / Ketu"]}
    if any(lord in ctx.NODES for _, lord in run):
        out["note"] = "a running lord is Rahu or Ketu: no built yoga involves a node, so none is listed for it"
    out["provenance"] = c.provenance(rule_id="YOGA-ACTIVATION", school="BPHS where stated per yoga, otherwise common modern formulations; schools differ",
                                     source="Gaja Kesari BPHS 36.3, Mahapurusha BPHS 75.1-2, kendra-trikona BPHS 41.28, Khadga BPHS 36.25, Dhana BPHS 41.2-15 "
                                            "(Devanagari read 2026-12-01); other definitions from memory, not checked",
                                     context_options={**cx.opts, "node": node, "gajakesari": gajakesari})
    return out


# ---------- Phase D: transits of Saturn and Jupiter ----------
MAX_TRANSIT_YEARS = 150


def _transit_range(c, start, end):
    lo = c.t_of(start) if start else Fraction(0)
    hi = c.t_of(end) if end else 100 * Fraction(36525, 100)
    if hi <= lo:
        raise ValueError("end must be after start")
    if (hi - lo) / Fraction(36525, 100) > MAX_TRANSIT_YEARS:
        raise ValueError("transit range is limited to %d years" % MAX_TRANSIT_YEARS)
    return lo, hi


_VISIT_CACHE: dict = {}


def _visits(c, planet, lo, hi, node="mean"):
    """Sign visits of a slow planet (cached: the search costs a few seconds per planet and century on a slow machine)."""
    jd = astro.julian_day_ut(c.utc)
    key = (planet, round(jd, 7), c.ayanamsa, node, float(lo), float(hi))
    if key not in _VISIT_CACHE:
        if len(_VISIT_CACHE) >= 64:
            _VISIT_CACHE.pop(next(iter(_VISIT_CACHE)))
        _VISIT_CACHE[key] = transit_.sign_visits(transit_.planet_longitude_fn(planet, jd, c.ayanamsa, node), float(lo), float(hi))
    return _VISIT_CACHE[key]


def _reentries(visits):
    """Visits that return to the sign left two visits earlier (a retrograde step back over a boundary and forward again)."""
    return sum(1 for i in range(2, len(visits)) if visits[i][0] == visits[i - 2][0])


def _render_windows(c, ws, cap):
    return [{"start": c.when(w.start), "end": c.when(w.end), "days": float(w.duration)} for w in ws[:cap]]


def _dasha_overlay(c, windows, lo, hi, rule, cap):
    """Intersect `windows` with a dasha lord-set rule (Vimshottari default); exact coverage and the independence baseline."""
    extra = set(rule) - {"lords_by_level", "mode", "label", "system", "sub_start"}
    if extra:
        raise ValueError("dasha_rule: unknown fields %s" % sorted(extra))
    system = rule.get("system", "vimshottari")
    dmeta.check_work(len(rule.get("lords_by_level") or []), (hi - lo) / vim.nominal_year_days(c.yd), *_cycle_of(system))
    if system == "vimshottari" and rule.get("sub_start", "own") == "own":
        w = alg.lord_set_windows(c.moon_deg, rule.get("lords_by_level") or [], rule.get("mode", "all"), lo, hi, c.yd)
    else:
        w = _system_windows(c, system, rule.get("lords_by_level") or [], rule.get("mode", "all"), lo, hi,
                            rule.get("sub_start", "own"))
    if w["truncated"]:
        raise ValueError("dasha_rule has too many periods; use a coarser level")
    comb = alg.combine_windows([windows, w["windows"]], "intersect", lo, hi)
    return {"rule": {"label": rule.get("label") or "dasha rule", "system": system, "lords_by_level": rule.get("lords_by_level"),
                     "mode": rule.get("mode", "all")},
            "dasha_coverage": float(comb["coverage_by_rule"][1]), "transit_coverage": float(comb["coverage_by_rule"][0]),
            "coverage": float(comb["coverage"]), "expected_by_chance": float(comb["expected_by_chance"]),
            "ratio_to_expected": None if comb["ratio_to_expected"] is None else float(comb["ratio_to_expected"]),
            "n_windows": len(comb["windows"]), "windows": _render_windows(c, comb["windows"], cap)}


@tool
def dba_sade_sati_overlay(birth: str, timezone: Optional[str] = None, longitude: Optional[float] = None,
                          start: Optional[str] = None, end: Optional[str] = None, extras: Optional[list[str]] = None,
                          dasha_rule: Optional[dict] = None, latitude: Optional[float] = None,
                          geo_longitude: Optional[float] = None, variant: str = "standard",
                          ayanamsa: str = "LAHIRI", year_days: str = "julian",
                          max_windows: int = 300, ambiguous: str = "earlier",
                          nonexistent: str = "shift_forward") -> dict[str, Any]:
    """Exact windows in which Saturn is in the 12th, 1st and 2nd sign from the natal Moon (Sade Sati phases: rising, peak, setting), optionally also the 8th (`extras` = ["ashtama"]) and the 4th / 7th / 10th (["kantaka"]). Whole signs, sidereal, chosen ayanamsa; Saturn's retrograde steps back over a sign boundary split a phase into separate visits and are counted (`retrograde_reentries`). Default range: birth to birth + 100 years (max 150). Optional `dasha_rule` = {"lords_by_level": [[...], ...], "mode": "all"|"any", "system": "vimshottari" (default) or another native system} intersects the union of the Sade Sati windows with that rule and reports exact coverage next to `expected_by_chance` (product of coverages; one chart's rules are not independent, so the ratio shows overlap, not an effect). Facts only: no source gives evidence of what the phases do, and Saturn's Ashtakavarga / sign-strength modifiers are not built. Needs birth time only (the natal Moon); no latitude. If latitude and geo_longitude (east positive) are given, each phase also reports Saturn's own Bhinnashtakavarga bindus and the Sarvashtakavarga total in the phase's sign (`variant` = standard or pvr_rao, see dba_ashtakavarga); facts only, no threshold is applied."""
    c = _chart(birth, timezone, longitude, ayanamsa, year_days, ambiguous, nonexistent)
    lo, hi = _transit_range(c, start, end)
    moon_sign = int(c.moon["longitude_deg"] // 30)
    visits = _visits(c, "Saturn", lo, hi)
    phases = transit_.sade_sati_windows(visits, moon_sign, tuple(extras or ()))
    main = [w for k, ws in phases.items() if k.split(" ")[0] in ("rising", "peak", "setting") for w in ws]
    union = alg.union(main)
    out = {"range": {"start": c.when(lo), "end": c.when(hi)}, "natal_moon_sign": ctx.SIGNS[moon_sign],
           "saturn_signs_for_phases": {k: ctx.SIGNS[(moon_sign + off) % 12] for k, off in
                                       list(transit_.SADE_SATI_PHASES) + [r for e in (extras or ()) for r in transit_.EXTRA_SATURN[e]]},
           "n_saturn_visits": len(visits), "retrograde_reentries": _reentries(visits),
           "phases": {k: {"n_windows": len(ws), "windows": _render_windows(c, ws, max_windows)} for k, ws in phases.items()},
           "sade_sati_union": {"n_windows": len(union), "coverage": float(alg.coverage_fraction(union, lo, hi)),
                               "windows": _render_windows(c, union, max_windows)}}
    if latitude is not None or geo_longitude is not None:
        la, lo_ = _geo(latitude, geo_longitude, longitude)
        av = ashtak_.ashtakavarga(ctx.Context(natal.positions(c.utc, ayanamsa, "mean"), natal.lagna(c.utc, la, lo_, ayanamsa)), variant)
        out["ashtakavarga"] = {"variant": variant, "phases": {
            k: {"sign": ctx.SIGNS[(moon_sign + off) % 12], "saturn_bav_bindus": av["bav"]["Saturn"][(moon_sign + off) % 12],
                "sav_bindus": av["sav"][(moon_sign + off) % 12]}
            for k, off in list(transit_.SADE_SATI_PHASES) + [r for e in (extras or ()) for r in transit_.EXTRA_SATURN[e]]}}
    if dasha_rule:
        out["dasha_overlay"] = _dasha_overlay(c, union, lo, hi, dasha_rule, max_windows)
    out["provenance"] = c.provenance(
        rule_id="SADE-SATI", school="common modern definition: Saturn in the 12th, 1st and 2nd sign from the natal Moon (whole signs)",
        source="definition from memory of common practice, not checked against a classical text; ingress dates checked against published tables",
        context_options={"extras": list(extras or ())})
    return out


@tool
def dba_double_transit(birth: str, timezone: Optional[str] = None, longitude: Optional[float] = None,
                       latitude: Optional[float] = None, geo_longitude: Optional[float] = None,
                       houses: Optional[list[int]] = None, reference: str = "moon", include_lord: bool = False,
                       start: Optional[str] = None, end: Optional[str] = None, dasha_rule: Optional[dict] = None,
                       ayanamsa: str = "LAHIRI", year_days: str = "julian", node: str = "mean", max_windows: int = 300,
                       ambiguous: str = "earlier", nonexistent: str = "shift_forward") -> dict[str, Any]:
    """Exact windows in which Jupiter AND Saturn both occupy or aspect a natal house sign (the "double transit"), per house in `houses` (1..12, default [1, 7, 10]) counted from `reference` = "moon" (default), "lagna" (needs latitude and geo_longitude, east positive) or "both". Aspects are whole-sign graha drishti by count (Jupiter 5, 7, 9; Saturn 3, 7, 10; occupation counts); no orb, no sign-based (Jaimini) drishti. include_lord=true also counts the sign the house lord occupies natally as a target (an OR with the house sign). The rule is attributed to B.V. Raman / K.N. Rao in secondary sources and its exact form (lord inclusion, aspect set) is a convention here, not a checked text. Default range: birth to birth + 100 years (max 150). Optional `dasha_rule` {"lords_by_level": [[...], ...], "mode", "system"} intersects each house's windows with a dasha rule and reports exact coverage and the independence baseline `expected_by_chance`. Facts only: no source gives evidence of what the overlap means, and Ashtakavarga thresholds / Kakshya are not built."""
    if reference not in ("moon", "lagna", "both"):
        raise ValueError("reference must be moon, lagna or both")
    hs = [1, 7, 10] if houses is None else list(houses)
    if not hs or any(not 1 <= h <= 12 for h in hs) or len(set(hs)) != len(hs):
        raise ValueError("houses must be distinct numbers 1..12")
    c = _chart(birth, timezone, longitude, ayanamsa, year_days, ambiguous, nonexistent)
    lo, hi = _transit_range(c, start, end)
    refs = {}
    if reference in ("moon", "both"):
        refs["moon"] = int(c.moon["longitude_deg"] // 30)
    if reference in ("lagna", "both"):
        la, lo_ = _geo(latitude, geo_longitude, longitude)
        refs["lagna"] = int(natal.lagna(c.utc, la, lo_, ayanamsa) // 30)
    pos = natal.positions(c.utc, ayanamsa, node) if include_lord else None
    jv, sv = _visits(c, "Jupiter", lo, hi), _visits(c, "Saturn", lo, hi)
    out_ref = {}
    for rname, rsign in refs.items():
        blocks = {}
        for h in hs:
            tsign = (rsign + h - 1) % 12
            targets, lord = [tsign], ctx.SIGN_LORD[tsign]
            lord_sign = None
            if include_lord:
                lord_sign = int(pos[lord]["lon"] // 30)
                if lord_sign not in targets:
                    targets.append(lord_sign)
            dt = transit_.double_transit_windows(jv, sv, targets)
            b = {"house": h, "house_sign": ctx.SIGNS[tsign], "house_lord": lord,
                 "lord_natal_sign": None if lord_sign is None else ctx.SIGNS[lord_sign],
                 "target_signs": [ctx.SIGNS[t] for t in targets],
                 "jupiter_coverage": float(alg.coverage_fraction(dt["jupiter"], lo, hi)),
                 "saturn_coverage": float(alg.coverage_fraction(dt["saturn"], lo, hi)),
                 "both_coverage": float(alg.coverage_fraction(dt["both"], lo, hi)),
                 "n_windows": len(dt["both"]), "windows": _render_windows(c, dt["both"], max_windows)}
            if dasha_rule:
                b["dasha_overlay"] = _dasha_overlay(c, dt["both"], lo, hi, dasha_rule, max_windows)
            blocks[str(h)] = b
        out_ref[rname] = {"reference_sign": ctx.SIGNS[rsign], "houses": blocks}
    return {"range": {"start": c.when(lo), "end": c.when(hi)}, "include_lord": include_lord,
            "n_jupiter_visits": len(jv), "n_saturn_visits": len(sv),
            "retrograde_reentries": {"Jupiter": _reentries(jv), "Saturn": _reentries(sv)},
            "references": out_ref,
            "provenance": c.provenance(
                rule_id="DOUBLE-TRANSIT", school="Raman / Rao as described in secondary sources; whole-sign graha drishti by count",
                source="definition from memory of common practice, not checked against a classical text; sign-occupancy windows checked "
                       "against published ingress dates",
                context_options={"reference": reference, "include_lord": include_lord, "houses": hs, "node": node})}


@tool
def dba_ashtakavarga(birth: str, timezone: Optional[str] = None, longitude: Optional[float] = None,
                     latitude: Optional[float] = None, geo_longitude: Optional[float] = None,
                     variant: str = "standard", transit_at: Optional[str] = None, include_prastara: bool = False,
                     ayanamsa: str = "LAHIRI", year_days: str = "julian", node: str = "mean",
                     ambiguous: str = "earlier", nonexistent: str = "shift_forward") -> dict[str, Any]:
    """Bhinnashtakavarga (one bindu table per planet Sun..Saturn, Aries first) and Sarvashtakavarga of the natal chart, from the eight contributors Sun, Moon, Mars, Mercury, Jupiter, Venus, Saturn and Lagna counted by whole signs. The totals are fixed by the table (Sun 48, Moon 49, Mars 39, Mercury 54, Jupiter 56, Venus 52, Saturn 39; sum 337) and reported as a check. `variant`: `standard` (default) or `pvr_rao`; they differ in four entries (Moon from Moon, Mars and Jupiter; Venus from Mars) and the sources disagree: which one is the BPHS verse is NOT settled here (BPHS 66.43-68 was read only where it agrees with the Sun's table); both reproduce PyJHora exactly (its default is pvr_rao). include_prastara adds the per-contributor rows. With `transit_at` (local date/time) it also reports, for each planet, the sign it occupies then and the planet's own bindus and the Sarvashtakavarga total in that sign (the 'gochara bindus'). Facts only: no bindu threshold ("28 is good") is applied, Trikona / Ekadhipatya reductions, Pindas and Kakshya are not built, and Rahu / Ketu are not contributors. Needs latitude and geo_longitude (east positive) for the lagna."""
    la, lo_ = _geo(latitude, geo_longitude, longitude)
    c = _chart(birth, timezone, longitude, ayanamsa, year_days, ambiguous, nonexistent)
    pos = natal.positions(c.utc, ayanamsa, node)
    lag = natal.lagna(c.utc, la, lo_, ayanamsa)
    cx = ctx.Context(pos, lag)
    av = ashtak_.ashtakavarga(cx, variant)
    signs = ashtak_.contributor_signs(cx)
    out = {"variant": variant, "lagna": {"longitude_deg": round(lag, 6), "sign": ctx.SIGNS[cx.lagna]},
           "contributor_signs": av["contributor_signs"],
           "bhinnashtakavarga": {p: {"by_sign": dict(zip(ctx.SIGNS, av["bav"][p])), "total": sum(av["bav"][p])} for p in ctx.SEVEN},
           "sarvashtakavarga": {"by_sign": dict(zip(ctx.SIGNS, av["sav"])), "total": sum(av["sav"])},
           "totals_match_table": {p: sum(av["bav"][p]) == ashtak_.BAV_TOTALS[p] for p in ctx.SEVEN},
           "not_built": ["Trikona / Ekadhipatya sodhana", "Pinda values", "Kakshya", "bindu thresholds", "Rahu / Ketu as contributors"]}
    if include_prastara:
        out["prastara"] = {p: {w: dict(zip(ctx.SIGNS, row)) for w, row in ashtak_.prastara(p, signs, variant).items()} for p in ctx.SEVEN}
    if transit_at:
        t = c.t_of(transit_at)
        from datetime import timedelta
        tp = natal.positions(c.utc + timedelta(days=float(t)), ayanamsa, node)
        rows = {}
        for p in ctx.SEVEN:
            s_ = int(tp[p]["lon"] // 30)
            rows[p] = {"sign": ctx.SIGNS[s_], "own_bav_bindus": av["bav"][p][s_], "sav_bindus": av["sav"][s_]}
        out["transit"] = {"at": c.when(t), "planets": rows}
    out["provenance"] = c.provenance(
        rule_id="ASHTAKAVARGA", school="Parashari benefic-place table, two variants (see variant)",
        source="table written from the standard Parashari listing, not decoded from the BPHS verses; totals checked, both variants equal PyJHora on 3,000 random layouts",
        context_options={"variant": variant, "node": node})
    return out


@tool
def dba_transit_windows(birth: str, planet: str, timezone: Optional[str] = None, longitude: Optional[float] = None,
                        latitude: Optional[float] = None, geo_longitude: Optional[float] = None,
                        houses: Optional[list[int]] = None, reference: str = "moon", signs: Optional[list[str]] = None,
                        start: Optional[str] = None, end: Optional[str] = None, dasha_rule: Optional[dict] = None,
                        ayanamsa: str = "LAHIRI", year_days: str = "julian", node: str = "mean", max_windows: int = 300,
                        ambiguous: str = "earlier", nonexistent: str = "shift_forward") -> dict[str, Any]:
    """Exact windows in which a slow planet (`planet` = Jupiter, Saturn, Rahu or Ketu) occupies chosen signs, given either as natal houses (`houses`, 1..12, counted from `reference` = "moon" or "lagna"; lagna needs latitude and geo_longitude, east positive) or as sign names (`signs`, e.g. ["Aries"]); give one of the two. Whole signs, sidereal, chosen ayanamsa; Rahu and Ketu use the mean node unless node="true"; the planet's retrograde steps back over a sign boundary split a window and are counted (`retrograde_reentries`). Default range: birth to birth + 100 years (max 150). Optional `dasha_rule` {"lords_by_level": [[...], ...], "mode", "system"} intersects the union of the windows with a dasha rule and reports exact coverage and the independence baseline `expected_by_chance`. Facts only: it says when the planet is in those signs, not what that does. Mars and the faster planets are not supported (the search assumes a speed below 0.3 deg/day)."""
    if planet not in ("Jupiter", "Saturn", "Rahu", "Ketu"):
        raise ValueError("planet must be Jupiter, Saturn, Rahu or Ketu")
    if (houses is None) == (signs is None):
        raise ValueError("give exactly one of houses or signs")
    if reference not in ("moon", "lagna"):
        raise ValueError("reference must be moon or lagna")
    c = _chart(birth, timezone, longitude, ayanamsa, year_days, ambiguous, nonexistent)
    lo, hi = _transit_range(c, start, end)
    if signs is not None:
        if not signs or any(x not in ctx.SIGNS for x in signs) or len(set(signs)) != len(signs):
            raise ValueError("signs must be distinct sign names from %s" % (ctx.SIGNS,))
        targets = [ctx.SIGNS.index(x) for x in signs]
        label = {x: x for x in signs}
    else:
        if not houses or any(not 1 <= h <= 12 for h in houses) or len(set(houses)) != len(houses):
            raise ValueError("houses must be distinct numbers 1..12")
        if reference == "moon":
            ref = int(c.moon["longitude_deg"] // 30)
        else:
            la, lo_ = _geo(latitude, geo_longitude, longitude)
            ref = int(natal.lagna(c.utc, la, lo_, ayanamsa) // 30)
        targets = [(ref + h - 1) % 12 for h in houses]
        label = {ctx.SIGNS[t]: "house %d from %s" % (h, reference) for h, t in zip(houses, targets)}
    visits = _visits(c, planet, lo, hi, node)
    per = {ctx.SIGNS[t]: transit_.occupancy(visits, [t], tag=ctx.SIGNS[t]) for t in targets}
    union = alg.union([w for ws in per.values() for w in ws])
    out = {"planet": planet, "range": {"start": c.when(lo), "end": c.when(hi)}, "n_visits": len(visits),
           "retrograde_reentries": _reentries(visits),
           "signs": {sg: {"meaning": label[sg], "n_windows": len(ws), "windows": _render_windows(c, ws, max_windows)} for sg, ws in per.items()},
           "union": {"n_windows": len(union), "coverage": float(alg.coverage_fraction(union, lo, hi)),
                     "windows": _render_windows(c, union, max_windows)}}
    if dasha_rule:
        out["dasha_overlay"] = _dasha_overlay(c, union, lo, hi, dasha_rule, max_windows)
    out["provenance"] = c.provenance(
        rule_id="TRANSIT-WINDOWS", school="whole-sign sidereal occupation; no orb",
        source="sign-occupancy windows checked against published Saturn ingress dates and a daily scan of the ephemeris",
        context_options={"reference": reference, "node": node})
    return out


@tool
def dba_running_lord_gochara(birth: str, timezone: Optional[str] = None, longitude: Optional[float] = None,
                             latitude: Optional[float] = None, geo_longitude: Optional[float] = None,
                             at: Optional[str] = None, depth: int = 3, variant: str = "standard",
                             ayanamsa: str = "LAHIRI", year_days: str = "julian", node: str = "mean",
                             node_aspects: str = "none", ambiguous: str = "earlier",
                             nonexistent: str = "shift_forward") -> dict[str, Any]:
    """Where the running Vimshottari lords are transiting on local date/time `at` (default: birth), Maha down to `depth`, set against the natal chart: for each running lord its natal sign and house (from lagna and from the Moon), its transit sign and house (from natal lagna and natal Moon), whether it transits its own natal sign or whole-sign aspects it (graha drishti; nodes aspect nothing unless node_aspects="jupiter_like"), whether it is retrograde, and its own Bhinnashtakavarga bindus and the Sarvashtakavarga total in the transit sign (`variant` standard or pvr_rao; nodes have no bindu table). The slow transiters Saturn, Jupiter, Rahu and Ketu are listed the same way in `slow_planets`. Facts only: no source gives evidence of what these positions mean, and Kakshya and bindu thresholds are not built. Needs latitude and geo_longitude (east positive)."""
    from datetime import timedelta
    la, lo_ = _geo(latitude, geo_longitude, longitude)
    c = _chart(birth, timezone, longitude, ayanamsa, year_days, ambiguous, nonexistent)
    t = c.t_of(at) if at else Fraction(0)
    pos = natal.positions(c.utc, ayanamsa, node)
    lag = natal.lagna(c.utc, la, lo_, ayanamsa)
    cx = ctx.Context(pos, lag, node_aspects=node_aspects)
    tpos = natal.positions(c.utc + timedelta(days=float(t)), ayanamsa, node)
    tcx = ctx.Context(tpos, lag, node_aspects=node_aspects)
    av = ashtak_.ashtakavarga(cx, variant)
    lad = vim.ladder_at(c.moon_deg, t, c.yd, depth)

    def row(p):
        ts, ns = tcx.sign[p], cx.sign[p]
        r = {"natal": {"sign": ctx.SIGNS[ns], "house_from_lagna": ctx.count_from(cx.lagna, ns),
                       "house_from_moon": ctx.count_from(cx.moon_sign, ns)},
             "transit": {"sign": ctx.SIGNS[ts], "house_from_natal_lagna": ctx.count_from(cx.lagna, ts),
                         "house_from_natal_moon": ctx.count_from(cx.moon_sign, ts),
                         "retrograde": tpos[p]["speed"] < 0, "longitude_deg": round(tpos[p]["lon"], 4)},
             "in_own_natal_sign": ts == ns, "aspects_own_natal_sign": p in tcx.aspects_on_sign(ns)}
        if p in ctx.SEVEN:
            r["bindus_in_transit_sign"] = {"own_bav": av["bav"][p][ts], "sav": av["sav"][ts]}
        return r
    lords = {}
    for p in lad:
        lords.setdefault(p.lord, []).append(vim.LEVEL_NAMES[p.level - 1])
    return {"at": c.when(t), "timing": {"ladder": [c.period(p) for p in lad]},
            "running_lords": {lord: {"levels": lv, **row(lord)} for lord, lv in lords.items()},
            "slow_planets": {p: row(p) for p in ("Saturn", "Jupiter", "Rahu", "Ketu")},
            "ashtakavarga_variant": variant,
            "provenance": c.provenance(
                rule_id="RUNNING-LORD-GOCHARA", school="whole-sign transit facts; graha drishti by count",
                source="facts computed from the ephemeris and the natal chart; no interpretive rule applied",
                context_options={"depth": depth, "variant": variant, "node": node, "node_aspects": node_aspects})}


# ---------- Phase 6: other dasha systems and convergence ----------
def _cycle_of(system):
    """(cycle length in dasha years, number of sub-periods) for the work estimate."""
    d = systems_.get_system(system)
    return (vim.TOTAL_YEARS, 9) if d is None else (d["total"], len(d["lords"]))


def _system_windows(c, system, lords_by_level, mode, lo, hi, sub_start):
    if mode not in ("all", "any"):
        raise ValueError("mode must be all or any")
    if not lords_by_level or not all(lords_by_level):
        raise ValueError("lords_by_level needs at least one non-empty list of lords per level")
    unknown = {x for level in lords_by_level for x in level} - set(systems_.system_lords(system))
    if unknown:
        raise ValueError("lords not used by %s: %s" % (system, sorted(unknown)))
    sets = [set(x) for x in lords_by_level]
    agg = all if mode == "all" else any
    r = systems_.find_periods(system, c.moon_deg, lambda p: agg(p.path[i] in sets[i] for i in range(len(sets))),
                              len(sets), lo, hi, c.yd, sub_start)
    if r["truncated"]:
        raise ValueError("too many periods; use a coarser level")
    wins = alg.intersect(alg.merge_adjacent(r["periods"]), [alg.Window(lo, hi)])
    return {"windows": wins, "truncated": False, "n_periods": len(r["periods"])}


def _system_rule(system, sub_start):
    if system == "vimshottari":
        return dict(RULE, system=system)
    d = systems_.get_system(system)
    unverified = ["sub-period opening lord (option sub_start=%s)" % sub_start,
                  "year length for this system (option year_days)"]
    if d["note"]:
        unverified.append(d["note"])
    return {"rule_id": "NAK-" + system.upper(), "school": "Parashari", "source": d["source"], "system": system,
            "unverified": unverified}


def _natal_context(c, ayanamsa, latitude, longitude_east, node, node_aspects="none"):
    pos = natal.positions(c.utc, ayanamsa, node)
    lag = natal.lagna(c.utc, latitude, longitude_east, ayanamsa)
    return pos, lag, ctx.Context(pos, lag, node_aspects=node_aspects)


@tool
def dba_list_systems() -> dict[str, Any]:
    """Dasha systems this server computes natively (lord order, years, cycle length, source) and those it does not, with the reason. No birth data."""
    native = {"vimshottari": {"lords": list(vim.LORDS), "years": vim.YEARS, "total_years": 120, "source": RULE["source"]}}
    for n, d in systems_.SYSTEMS.items():
        native[n] = {"lords": list(d["lords"]), "years": d["years"], "total_years": d["total"], "source": d["source"],
                     "note": d["note"]}
    return {"native": native,
            "not_native": dict(systems_.NOT_NATIVE, rasi_and_kalachakra=(
                "Chara, Narayana, Sthira and other rasi dashas and Kalachakra are not built: rules not verified, "
                "Chara school (D3) undecided, no bridge to mcp/dasha"))}


@tool
def dba_nakshatra_dasha(birth: str, system: str, timezone: Optional[str] = None, longitude: Optional[float] = None,
                        at: Optional[str] = None, depth: int = 3, sub_start: str = "own", ayanamsa: str = "LAHIRI",
                        year_days: str = "julian", ambiguous: str = "earlier",
                        nonexistent: str = "shift_forward") -> dict[str, Any]:
    """Mahadashas (one cycle from birth) and the running periods (depth 1-6) at `at` (default: birth) for one native system; see dba_list_systems. This computes the timeline whether or not the chart meets the system's condition: check dba_applicability_audit. sub_start ('own' or 'next' = which lord opens the sub-periods) and the year length are not verified conventions for the non-Vimshottari systems."""
    systems_.get_system(system)
    c = _chart(birth, timezone, longitude, ayanamsa, year_days, ambiguous, nonexistent)
    t = c.t_of(at) if at else Fraction(0)
    lad = systems_.ladder_at(system, c.moon_deg, t, c.yd, depth, sub_start)
    mahas = systems_.mahadashas(system, c.moon_deg, c.yd)
    prov = c.provenance(**_system_rule(system, sub_start))
    prov["options_used"]["sub_start"] = sub_start
    return {"system": system, "mahadashas": [c.period(p) for p in mahas], "at": c.when(t),
            "ladder": [c.period(p) for p in lad], "provenance": prov}


@tool
def dba_applicability_audit(birth: str, timezone: Optional[str] = None, longitude: Optional[float] = None,
                            latitude: Optional[float] = None, geo_longitude: Optional[float] = None,
                            ayanamsa: str = "LAHIRI", node: str = "mean", ambiguous: str = "earlier",
                            nonexistent: str = "shift_forward") -> dict[str, Any]:
    """For each conditional nakshatra dasha, every recorded reading of its eligibility rule and whether this chart passes it. Disputed readings are shown side by side. Passing is necessary, not sufficient. Needs latitude and geo_longitude (east positive). Several rules depend on the lagna's finer divisions, so check dba_stability_report for birth-time sensitivity."""
    la, lo_ = _geo(latitude, geo_longitude, longitude)
    c = _chart(birth, timezone, longitude, ayanamsa, "julian", ambiguous, nonexistent)
    pos, lag, _ = _natal_context(c, ayanamsa, la, lo_, node)
    out = systems_.applicability_audit(pos, lag)
    out["provenance"] = c.provenance(rule_id="APPLICABILITY-BPHS", source="BPHS ch.46; progress.md V3b/V3d")
    out["provenance"]["options_used"]["node"] = node
    return out


@tool
def dba_multi_system_matrix(birth: str, timezone: Optional[str] = None, longitude: Optional[float] = None,
                            latitude: Optional[float] = None, geo_longitude: Optional[float] = None,
                            at: Optional[str] = None, systems: Optional[list[str]] = None,
                            houses: Optional[list[int]] = None, karakas: Optional[list[str]] = None, depth: int = 2,
                            links: Optional[list[str]] = None, weights: Optional[dict[str, float]] = None,
                            sub_start: str = "own", node: str = "mean", node_aspects: str = "none",
                            ayanamsa: str = "LAHIRI", year_days: str = "julian", ambiguous: str = "earlier",
                            nonexistent: str = "shift_forward") -> dict[str, Any]:
    """For each system (default: vimshottari and yogini), the running lords at `at` and whether they connect to the given houses (whole-sign from lagna: occupies / owns / aspects / with_house_lord) or are among the caller's karakas. Also gives the share of the nine grahas that would connect (how easy a match is by chance of lordship alone). The systems share the same birth Moon, so agreement is NOT independent confirmation. No transit overlay yet."""
    la, lo_ = _geo(latitude, geo_longitude, longitude)
    names = systems or ["vimshottari", "yogini"]
    if len(set(names)) != len(names):
        raise ValueError("systems must not repeat")
    for n in names:
        systems_.get_system(n)
    c = _chart(birth, timezone, longitude, ayanamsa, year_days, ambiguous, nonexistent)
    t = c.t_of(at) if at else Fraction(0)
    pos, lag, cx = _natal_context(c, ayanamsa, la, lo_, node, node_aspects)
    lads = {n: systems_.ladder_at(n, c.moon_deg, t, c.yd, depth, "own" if n == "vimshottari" else sub_start)
            for n in names}
    out = conv.agreement_matrix(cx, {n: [p.lord for p in lad] for n, lad in lads.items()}, houses or [],
                                karakas or [], tuple(links or conv.LINKS), weights)
    audit = systems_.applicability_audit(pos, lag)["systems"]
    for n in names:
        out["systems"][n]["periods"] = [c.period(p) for p in lads[n]]
        out["systems"][n]["applicability"] = audit[n]["verdict"] if n in audit else "no condition"
        out["systems"][n]["rule"] = _system_rule(n, "own" if n == "vimshottari" else sub_start)
    out["at"] = c.when(t)
    out["provenance"] = c.provenance(rule_id="CONVERGENCE-LINKS", source="stated link rules; context tables " + CTX_RULE["rule_id"],
                                     link_options={"links": list(links or conv.LINKS), "node": node,
                                                   "node_aspects": node_aspects, "sub_start": sub_start})
    return out


# ---------- Phase 7: event windows and rectification ----------
@tool
def dba_list_event_rules() -> dict[str, Any]:
    """Event rules available (houses, karakas, sources, disagreements, evidence grade) and the events NOT coded. These are secondary web conventions, not classical citations, with no established accuracy. No birth data."""
    return {"evidence_grade": events_.GRADE, "rules": {k: dict(v) for k, v in events_.EVENTS.items()},
            "not_coded": events_.NOT_CODED}


@tool
def dba_explain_rule(event: str, include_supporting: bool = False, extra_karakas: Optional[list[str]] = None,
                     links: Optional[list[str]] = None) -> dict[str, Any]:
    """The exact rule that would run for `event` with these options, with sources and where they disagree. No birth data."""
    return events_.rule_of(event, include_supporting, extra_karakas or (), tuple(links or events_.DEFAULT_LINKS))


@tool
def dba_find_event_windows(birth: str, event: str, timezone: Optional[str] = None, longitude: Optional[float] = None,
                           latitude: Optional[float] = None, geo_longitude: Optional[float] = None,
                           age_from: float = 18, age_to: float = 60, systems: Optional[list[str]] = None,
                           level: int = 2, mode: str = "all", include_supporting: bool = False,
                           extra_karakas: Optional[list[str]] = None, links: Optional[list[str]] = None,
                           sub_start: str = "own", node: str = "mean", ayanamsa: str = "LAHIRI",
                           year_days: str = "julian", max_windows: int = 200, ambiguous: str = "earlier",
                           nonexistent: str = "shift_forward") -> dict[str, Any]:
    """Periods between age_from and age_to in which the running dasha lords satisfy a stated event rule (see dba_list_event_rules). mode: 'all' (every level to `level` qualifies), 'any', or 'last' (the lowest-level lord). For each system: qualifying lords with reasons, windows, exact `coverage`, and `chance` = the coverage of EVERY lord set of the same size, so a rule that marks much of a life shows as such. These windows are NOT predictions and the rule has no established accuracy. No transit overlay yet. Needs latitude and geo_longitude."""
    la, lo_ = _geo(latitude, geo_longitude, longitude)
    if not 0 <= age_from < age_to <= 120:
        raise ValueError("need 0 <= age_from < age_to <= 120")
    names = systems or ["vimshottari"]
    if len(set(names)) != len(names):
        raise ValueError("systems must not repeat")
    for n in names:
        systems_.get_system(n)
    rule = events_.rule_of(event, include_supporting, extra_karakas or (), tuple(links or events_.DEFAULT_LINKS))
    c = _chart(birth, timezone, longitude, ayanamsa, year_days, ambiguous, nonexistent)
    pos, lag, cx = _natal_context(c, ayanamsa, la, lo_, node)
    q = events_.qualifying_lords(cx, rule)
    audit = systems_.applicability_audit(pos, lag)["systems"]
    lo, hi = Fraction(str(age_from)) * val.AGE_YEAR_DAYS, Fraction(str(age_to)) * val.AGE_YEAR_DAYS
    out = {}
    for n in names:
        r = events_.event_windows(n, c.moon_deg, tuple(q), level, mode, lo, hi, c.yd,
                                  "own" if n == "vimshottari" else sub_start)
        ws = r["windows"]
        out[n] = {"lords_used": r["lords_used"], "qualifying_but_not_in_system": r["qualifying_but_not_in_system"],
                  "coverage": float(r["coverage"]),
                  "chance": {k: (float(v) if isinstance(v, Fraction) else v) for k, v in r["chance"].items()},
                  "applicability": audit[n]["verdict"] if n in audit else "no condition",
                  "system_rule": _system_rule(n, "own" if n == "vimshottari" else sub_start),
                  "n_windows": len(ws), "truncated": len(ws) > max_windows,
                  "windows": [{"start": c.when(w.start), "end": c.when(w.end), "days": float(w.duration),
                               "lord_paths": [list(p) for p in w.sources]} for w in ws[:max_windows]]}
    prov = c.provenance(rule_id=rule["rule_id"], school=rule["school"], source="; ".join(rule["sources"]))
    prov["options_used"].update({"level": level, "mode": mode, "links": list(rule["links"]), "sub_start": sub_start,
                                 "include_supporting": include_supporting, "node": node})
    return {"rule": rule, "qualifying_lords": q, "age_range_years": [age_from, age_to], "systems": out,
            "note": "Not a prediction. Systems share the same birth Moon, so overlap between them is not independent support.",
            "provenance": prov}


def _rect_chart(c, ayanamsa, latitude, longitude_east, node):
    """chart_at(offset minutes) using the real ephemeris at each candidate instant."""
    def chart_at(off):
        utc = c.utc + timedelta(seconds=float(to_fraction(off) * 60))
        pos = natal.positions(utc, ayanamsa, node)
        lag = natal.lagna(utc, latitude, longitude_east, ayanamsa)
        return Fraction(astro.moon(utc, ayanamsa)["longitude_deg"]), ctx.Context(pos, lag)
    return chart_at


def _rect_events(c, rows):
    out = []
    for i, e in enumerate(rows or []):
        extra = set(e) - {"type", "date", "precision", "weight", "label"}
        if extra or "type" not in e or "date" not in e:
            raise ValueError("event %d: needs type and date; unknown fields %s" % (i + 1, sorted(extra)))
        a, b = val.event_interval(val.Event(e["type"], str(e["date"]), e.get("precision", "")))
        out.append({"type": e["type"], "start": c.t_of(a.isoformat()), "end": c.t_of(b.isoformat()),
                    "weight": e.get("weight", 1), "label": e.get("label") or "%s %s" % (e["type"], e["date"])})
    return out


@tool
def dba_rectify_dasha(birth: str, events: list[dict], timezone: Optional[str] = None, longitude: Optional[float] = None,
                      latitude: Optional[float] = None, geo_longitude: Optional[float] = None, window_min: float = 30,
                      step_min: float = 2, age_from: float = 0, age_to: float = 80, level: int = 2, mode: str = "all",
                      strength: float = 2.0, include_supporting: bool = False, node: str = "mean",
                      ayanamsa: str = "LAHIRI", year_days: str = "julian", max_groups: int = 20,
                      ambiguous: str = "earlier", nonexistent: str = "shift_forward") -> dict[str, Any]:
    """Scan birth times within +-window_min of `birth` against dated events [{"type": "marriage", "date": "2015-02" or "2015-02-14" or "2015", "weight": 1}] using the event rules (dba_list_event_rules). Neighbouring candidates with the same outcome are grouped and ranked. Scores are normalised for how much of the age range each candidate's windows cover; they rank candidates and are NOT probabilities. This is a scan, not a proof: run dba_blind_recovery_test on charts with reliable times before trusting it."""
    la, lo_ = _geo(latitude, geo_longitude, longitude)
    c = _chart(birth, timezone, longitude, ayanamsa, year_days, ambiguous, nonexistent)
    offs = rect_.offsets_for(str(window_min), str(step_min))
    cands = rect_.scan(_rect_chart(c, ayanamsa, la, lo_, node), _rect_events(c, events), offs,
                       Fraction(str(age_from)) * val.AGE_YEAR_DAYS, Fraction(str(age_to)) * val.AGE_YEAR_DAYS,
                       c.yd, level, mode, strength, {"include_supporting": include_supporting})
    groups = rect_.group(cands)
    nak, i0, _ = vim.moon_start(c.moon_deg)
    shift = (to_fraction(c.moon["speed_deg_per_day"]) / 1440 / vim.NAK_SPAN * vim.YEARS[vim.LORDS[i0]]
             * vim.nominal_year_days(c.yd))
    for g in groups:
        g["lagna_sign"] = ctx.SIGNS[g["lagna_sign"]]
        g["from_local"] = (_parse(birth) + timedelta(minutes=g["from_min"])).isoformat(timespec="seconds")
        g["to_local"] = (_parse(birth) + timedelta(minutes=g["to_min"])).isoformat(timespec="seconds")
    est = rect_.estimate(cands)
    warnings = []
    if est["share_of_candidates_within_1_log_unit"] > 0.5:
        warnings.append("Weak discrimination: more than half the candidates score within 1 log unit of the best.")
    if len(events) < 3:
        warnings.append("Fewer than 3 events: the ranking is very unstable.")
    prov = c.provenance(rule_id="RECTIFY-DASHA-v1", source="stated event rules (secondary web conventions); " + events_.GRADE)
    prov["options_used"].update({"level": level, "mode": mode, "strength": strength, "step_min": step_min,
                                 "include_supporting": include_supporting, "node": node})
    prov["warnings"] = list(prov["warnings"]) + warnings
    return {"n_candidates": len(cands), "estimate": est, "n_groups": len(groups),
            "truncated": len(groups) > max_groups, "groups": groups[:max_groups],
            "dasha_boundary_shift_days_per_birth_minute": float(shift),
            "provenance": prov}


@tool
def dba_blind_recovery_test(cases_path: str, places: dict[str, list[float]], window_min: float = 30, step_min: float = 2,
                            seed: int = 0, age_from: float = 0, age_to: float = 80, level: int = 2, mode: str = "all",
                            strength: float = 2.0, include_supporting: bool = False, ayanamsa: str = "LAHIRI",
                            year_days: str = "julian", node: str = "mean",
                            accepted_grades: Optional[list[str]] = None) -> dict[str, Any]:
    """Test the rectifier on charts whose birth times are reliable: each time is moved by a hidden random error within +-window_min, the scan tries to recover it from the dated events, and the error is compared with doing nothing. cases_path = .json/.csv case file (as for dba_backtest); places = {case_id: [latitude, longitude_east]}. Only grades in accepted_grades (default AA, A) are used; events of types without a rule are skipped and counted."""
    path = str(cases_path)
    cases = _cases(path)
    n_work = len(cases) * len(rect_.offsets_for(str(window_min), str(step_min)))
    if n_work > dmeta.MAX_CASE_CANDIDATES:
        raise ValueError("cases x candidates = %d, limit %d: fewer cases or a larger step_min" % (n_work, dmeta.MAX_CASE_CANDIDATES))
    grades = set(accepted_grades or ["AA", "A"])
    prepared, skipped = [], []
    lo, hi = Fraction(str(age_from)) * val.AGE_YEAR_DAYS, Fraction(str(age_to)) * val.AGE_YEAR_DAYS
    for k in cases:
        if k.accuracy not in grades or k.id not in places:
            skipped.append({"id": k.id, "reason": "grade not accepted" if k.accuracy not in grades else "no place given"})
            continue
        c = _chart(k.birth, k.timezone or None, k.longitude, ayanamsa, year_days, "earlier", "shift_forward")
        rows = [{"type": e.type, "date": e.date, "precision": e.precision} for e in k.events if e.type in events_.EVENTS]
        evs = [e for e in _rect_events(c, rows) if lo <= e["start"] and e["end"] <= hi]
        if not evs:
            skipped.append({"id": k.id, "reason": "no usable events"})
            continue
        prepared.append({"id": k.id, "chart_at": _rect_chart(c, ayanamsa, places[k.id][0], places[k.id][1], node),
                         "events": evs, "lo": lo, "hi": hi, "year_days": c.yd,
                         "n_events_skipped": len(k.events) - len(evs)})
    if not prepared:
        raise ValueError("no usable cases; skipped: %s" % skipped)
    out = rect_.blind_recovery(prepared, str(window_min), str(step_min), seed, level=level, mode=mode,
                               strength=strength, rule_options={"include_supporting": include_supporting})
    out["skipped_cases"] = skipped
    out["n_events_skipped_in_used_cases"] = sum(p["n_events_skipped"] for p in prepared)
    out["options_used"] = {"level": level, "mode": mode, "strength": strength, "ayanamsa": ayanamsa,
                           "year_days": year_days, "include_supporting": include_supporting, "node": node,
                           "accepted_grades": sorted(grades)}
    return out
