"""DBA Phase 7 (F.26 / F.27): event rule library and event windows. Facts and stated rules only, no predictions.

EVIDENCE GRADE of every rule here: secondary web articles (searched 2026-11-30), NOT checked against any classical text,
and no controlled evidence of accuracy (progress.md R12). The rule is a convention to be MEASURED, not a finding.
A rule is turned, per chart, into the set of dasha lords that 'qualify' (connect to an event house or are a karaka).
Chance reference: the same window search run for EVERY lord set of the same size, exactly (no simulation).
"""
from fractions import Fraction
from itertools import combinations

import dba_algebra as alg
import dba_convergence as conv
import dba_systems as systems
from dba_core import to_fraction

GRADE = "secondary web convention; not checked against a classical text; accuracy not established"
DEFAULT_LINKS = ("occupies", "owns", "karaka")

EVENTS = {
    "marriage": {
        "core_houses": (7,), "supporting_houses": (2, 11), "karakas": ("Venus",),
        "sources": ["https://astromedha.in/insights/vedic/when-will-i-get-married",
                    "https://www.outlookindia.com/astrology/astro-picks/astrological-reasons-behind-delayed-marriages"],
        "disagreements": ["Jupiter is also used, by some only for women: pass extra_karakas=['Jupiter']",
                          "Rahu, the lagna lord, navamsa-based lords and the 4th house appear in some sources: not coded"]},
    "childbirth": {
        "core_houses": (5,), "supporting_houses": (9,), "karakas": ("Jupiter",),
        "sources": ["https://astromedha.in/insights/vedic/yoga-for-children-in-kundli",
                    "https://astrosight.ai/predictions/timing-of-childbirth-vedic-astrology"],
        "disagreements": ["2nd and 11th lords, Putrakaraka, D7 and the 5th from the Moon appear in some sources: not coded"]},
    "career_advancement": {
        "core_houses": (10,), "supporting_houses": (2, 6, 11), "karakas": ("Saturn", "Sun", "Jupiter"),
        "sources": ["https://astrosight.ai/blog/tenth-house-profession-prediction-vedic-astrology",
                    "https://www.astromitra.com/astrology/when-will-i-get-a-job.php"],
        "disagreements": ["three karakas make this rule broad: read the chance block", "D10 is not coded"]},
    "foreign_settlement": {
        "core_houses": (12,), "supporting_houses": (9,), "karakas": ("Rahu",),
        "sources": ["https://astrosight.ai/blog/predicting-foreign-settlement-vedic-astrology",
                    "https://jagannathhora.com/foreign-settlement-astrology-complete-guide/"],
        "disagreements": ["sources variously add the 3rd, 4th, 7th, 8th houses and Saturn as karaka"]},
    "property_purchase": {
        "core_houses": (4,), "supporting_houses": (2, 11), "karakas": ("Mars", "Venus"),
        "sources": ["https://astromedha.in/insights/vedic/best-time-to-buy-a-house",
                    "https://astromedha.in/insights/vedic/property-kab-kharidni-chahiye",
                    "https://panchang.astrosage.com/muhurat/property-purchase-muhurat?date=2103"],
        "disagreements": ["Saturn and Jupiter are added by some; one source also uses the 9th house"]},
}
NOT_CODED = {
    "longevity_or_death": "not built: needs the owner's go-ahead (decision D5)",
    "health, accidents, litigation, parents, education, wealth, vehicle, relocation, job loss, spiritual":
        "no adequately sourced rule collected yet; use a lord-set rule (dba_intersect_windows) for your own convention",
}


def rule_of(event, include_supporting=False, extra_karakas=(), links=DEFAULT_LINKS):
    if event not in EVENTS:
        raise ValueError("no rule for %r; available: %s" % (event, ", ".join(EVENTS)))
    bad = set(extra_karakas) - set(conv.GRAHAS)
    if bad:
        raise ValueError("unknown karakas: %s" % sorted(bad))
    if not links or set(links) - set(conv.LINKS):
        raise ValueError("links must be a non-empty subset of %s" % (conv.LINKS,))
    e = EVENTS[event]
    return {"event": event, "rule_id": "EVT-%s-v1" % event.upper(), "school": "Parashari (popular convention)",
            "evidence_grade": GRADE,
            "houses": e["core_houses"] + (e["supporting_houses"] if include_supporting else ()),
            "karakas": tuple(dict.fromkeys(e["karakas"] + tuple(extra_karakas))), "links": tuple(links),
            "sources": e["sources"], "disagreements": e["disagreements"]}


def qualifying_lords(cx, rule):
    """{lord: [reasons]} for the grahas that satisfy the rule in this chart."""
    out = {}
    for g in conv.GRAHAS:
        c = conv.connections(cx, g, rule["houses"], rule["karakas"], rule["links"])
        if c:
            out[g] = c
    return out


def _matches(path, chosen, mode):
    if mode == "last":
        return path[-1] in chosen
    return (all if mode == "all" else any)(x in chosen for x in path)


def event_windows(system, moon_deg, lords, level, mode, lo, hi, year_days, sub_start="own", with_chance=True):
    """Merged windows where the running lords (levels 1..level) satisfy `mode` for the lord set, plus the exact
    coverage of every same-sized set of this system's lords."""
    if mode not in ("all", "any", "last"):
        raise ValueError("mode must be all, any or last")
    lo, hi = to_fraction(lo), to_fraction(hi)
    found = systems.find_periods(system, moon_deg, lambda p: True, level, lo, hi, year_days, sub_start)
    if found["truncated"]:
        raise ValueError("too many periods; use a coarser level")
    periods = [(p.path, max(p.start, lo), min(p.end, hi)) for p in found["periods"]]
    universe = systems.system_lords(system)
    usable = [x for x in universe if x in lords]
    wins = alg.merge_adjacent([alg.Window(s, e, (path,)) for path, s, e in periods if _matches(path, set(usable), mode)])
    cov = sum((w.duration for w in wins), Fraction(0)) / (hi - lo)
    out = {"windows": wins, "coverage": cov, "lords_used": usable,
           "qualifying_but_not_in_system": sorted(set(lords) - set(universe))}
    if with_chance:
        all_cov = []
        for combo in combinations(universe, len(usable)):
            chosen = set(combo)
            all_cov.append(sum((e - s for path, s, e in periods if _matches(path, chosen, mode)), Fraction(0)) / (hi - lo))
        out["chance"] = {"set_size": len(usable), "n_sets": len(all_cov),
                         "mean_coverage": sum(all_cov, Fraction(0)) / len(all_cov),
                         "min_coverage": min(all_cov), "max_coverage": max(all_cov),
                         "share_of_sets_with_coverage_at_or_below_rule": Fraction(sum(c <= cov for c in all_cov), len(all_cov))}
    return out
