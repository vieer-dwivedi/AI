"""DBA C.13: Rahu / Ketu handling. Pure (uses dba_context.Context), no ephemeris.

Facts only. The nodes own no sign in the standard Parashari table, so a node's period is read through other things. This
module lists every CANDIDATE the literature names, in a fixed order, and does not rank or pick one (schools differ on the
priority; no source checked here settles it):
  dispositor   : the lord of the sign the node occupies (with its sign, house, dignity, tags)
  star_lord    : the lord of the node's nakshatra
  conjunct     : planets in the same sign
  aspected_by  : planets whose graha drishti reaches the node's sign (nodes cast aspects only under node_aspects=jupiter_like)
  co_lordship  : signs a node is said to rule, ONLY under the option below, with the houses they are and the usual tags
  axis         : the other node (always the opposite sign for mean and true nodes)
node_lordship option (default `none`; each is a convention from secondary literature, written from memory and NOT checked
against a classical text, so the output says so):
  none             : no signs
  aquarius_scorpio : Rahu = Aquarius, Ketu = Scorpio
  virgo_pisces     : Rahu = Virgo, Ketu = Pisces
Nothing here says what a node's period will bring.
"""
import dba_context as ctx

LORDSHIPS = {
    "none": {"Rahu": (), "Ketu": ()},
    "aquarius_scorpio": {"Rahu": (10,), "Ketu": (7,)},
    "virgo_pisces": {"Rahu": (5,), "Ketu": (11,)},
}
LORDSHIP_STATUS = ("convention from secondary literature, written from memory; not checked against a classical text; "
                   "schools disagree")


def _brief(cx, planet):
    f = cx.facts(planet)
    return {"planet": planet, "sign": f["sign"], "house_from_lagna": f["house_from_lagna"],
            "house_from_moon": f["house_from_moon"], "houses_owned_from_lagna": f["houses_owned_from_lagna"],
            "functional_tags": f["functional_tags"], "dignity": f["dignity"].get("state"),
            "retrograde": f["retrograde"], "combust": (f["combust"] or {}).get("is_combust")}


def node_agents(cx, node, node_lordship="none"):
    """Every candidate through which `node` (Rahu or Ketu) can be read, as facts. Nothing is ranked."""
    if node not in ctx.NODES:
        raise ValueError("node must be Rahu or Ketu")
    if node_lordship not in LORDSHIPS:
        raise ValueError("node_lordship must be one of %s" % (sorted(LORDSHIPS),))
    f = cx.facts(node)
    s = cx.sign[node]
    disp, star = f["sign_lord"], f["star_lord"]
    other = "Ketu" if node == "Rahu" else "Rahu"
    signs = LORDSHIPS[node_lordship][node]
    co = None
    if signs:
        houses = [ctx.count_from(cx.lagna, x) for x in signs]
        _, tags = cx.functional_tags(node, houses)
        co = {"signs": [ctx.SIGNS[x] for x in signs], "houses_from_lagna": houses, "functional_tags": tags,
              "status": LORDSHIP_STATUS}
    return {
        "node": node,
        "position": {"sign": f["sign"], "degree_in_sign": f["degree_in_sign"], "nakshatra": f["nakshatra"],
                     "pada": f["pada"], "house_from_lagna": f["house_from_lagna"], "house_from_moon": f["house_from_moon"]},
        "dispositor": _brief(cx, disp),
        "star_lord": _brief(cx, star) if star != disp else {"same_as": "dispositor", "planet": star},
        "conjunct": f["conjunct_in_sign"],
        "aspected_by": f["aspected_by"],
        "co_lordship": co,
        "axis": {"other_node": other, "sign": ctx.SIGNS[cx.sign[other]],
                 "house_from_lagna": ctx.count_from(cx.lagna, cx.sign[other])},
        "candidate_order_is_not_a_ranking": True,
        "options_used": {"node_lordship": node_lordship, "node_aspects": cx.opts["node_aspects"],
                         "compound_relations": cx.opts["compound_relations"]},
        "unverified": [LORDSHIP_STATUS] if signs else [],
    }
