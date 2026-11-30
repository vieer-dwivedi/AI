"""DBA Phase 6 (E.23 / E.25): what the running lords of several dasha systems connect to. Pure functions.

A lord 'connects' to a house (whole-sign from lagna) if it occupies it, owns it, aspects it (graha drishti) or shares a
sign with its lord. Karakas are supplied by the caller. The systems all start from the same Moon, so agreement between
them is NOT independent confirmation; `share_of_grahas_connected` shows how easy a match is by itself.
"""
from fractions import Fraction

import dba_context as ctx

LINKS = ("occupies", "owns", "aspects", "with_house_lord", "karaka")
GRAHAS = ctx.SEVEN + ctx.NODES


def connections(cx, lord, houses, karakas=(), links=LINKS):
    out = []
    for h in houses:
        sign = (cx.lagna + h - 1) % 12
        hl = ctx.SIGN_LORD[sign]
        found = {"occupies": cx.sign[lord] == sign, "owns": hl == lord, "aspects": lord in cx.aspects_on_sign(sign),
                 "with_house_lord": lord != hl and cx.sign[lord] == cx.sign[hl]}
        out += [{"house": h, "link": k} for k, ok in found.items() if ok and k in links]
    if lord in karakas and "karaka" in links:
        out.append({"house": None, "link": "karaka"})
    return out


def agreement_matrix(cx, ladders, houses, karakas=(), links=LINKS, weights=None):
    """ladders = {system: [lord at level 1, level 2, ...]}. A system 'connects' if any of its running lords does."""
    if not ladders:
        raise ValueError("need at least one system")
    if any(not 1 <= h <= 12 for h in houses) or not (houses or karakas):
        raise ValueError("give houses (1..12) and/or karakas")
    if set(karakas) - set(GRAHAS):
        raise ValueError("unknown karakas: %s" % sorted(set(karakas) - set(GRAHAS)))
    if set(links) - set(LINKS) or not links:
        raise ValueError("links must be a non-empty subset of %s" % (LINKS,))
    if weights is not None:
        if set(weights) != set(ladders) or any(w < 0 for w in weights.values()) or not sum(weights.values()) > 0:
            raise ValueError("weights need one non-negative number per system, not all zero")
    qualifying = [g for g in GRAHAS if connections(cx, g, houses, karakas, links)]
    rows = {}
    for name, lords in ladders.items():
        per = [{"level": i + 1, "lord": x, "connections": connections(cx, x, houses, karakas, links)}
               for i, x in enumerate(lords)]
        rows[name] = {"levels": per, "n_levels_connected": sum(bool(p["connections"]) for p in per),
                      "connects": any(p["connections"] for p in per)}
    yes = [n for n in rows if rows[n]["connects"]]
    out = {"systems": rows, "n_connecting": len(yes), "n_systems": len(rows),
           "qualifying_grahas": qualifying, "share_of_grahas_connected": float(Fraction(len(qualifying), 9)),
           "independence": ("All systems here are computed from the same birth Moon and read against the same natal chart: "
                            "agreement is not independent confirmation.")}
    if weights is not None:
        out["weighted_share"] = sum(weights[n] for n in yes) / sum(weights.values())
        out["weights_note"] = "weights are the caller's convention; they are not validated"
    return out
