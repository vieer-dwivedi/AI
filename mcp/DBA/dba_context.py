"""DBA Phase 5, C.11 / C.12 (first version): natal facts about the dasha lords. Pure functions, no ephemeris.

Facts only: every value is a stated rule applied to positions the caller supplies, never a verdict about a period.
Tables are the standard Parashari ones. Checked against the Devanagari of BPHS ch.3 on 2026-12-02 and pinned by
test/test_tables_bphs.py: exaltation signs and degrees (3.49-50), debilitation (7th sign), moolatrikona ranges (3.51-54),
and the natural friend / enemy table, which agrees with the rule of 3.55 for all seven planets. NOT checked against a
verse: the combustion orbs (they agree with Surya Siddhanta 9.6-9 as quoted by Rath / Larsen, secondary; the Moon's 12 is
not in that passage), the aspect counts, the compound-relation table and the temporary-friend houses (2, 3, 4, 10, 11, 12).
School-dependent choices are options
and are returned with the result:
  compound_relations : dignity in a friend's/enemy's sign uses the five-fold (compound) relation (default) or the natural one
  combust_orbs       : 'common' table (Moon 12, Mars 17, Mercury 14 / 12 retro, Jupiter 11, Venus 10 / 8 retro, Saturn 15)
  node_aspects       : 'none' (default; nodes cast no aspect) or 'jupiter_like' (5, 7, 9)
  Rahu/Ketu          : no sign lordship, exaltation or natural friendship is assigned (no consensus), values are null
Positions are sidereal longitudes in degrees; houses are whole-sign.
"""
from math import floor

SIGNS = ("Aries", "Taurus", "Gemini", "Cancer", "Leo", "Virgo", "Libra", "Scorpio", "Sagittarius", "Capricorn",
         "Aquarius", "Pisces")
SIGN_LORD = ("Mars", "Venus", "Mercury", "Moon", "Sun", "Mercury", "Venus", "Mars", "Jupiter", "Saturn", "Saturn", "Jupiter")
SEVEN = ("Sun", "Moon", "Mars", "Mercury", "Jupiter", "Venus", "Saturn")
NODES = ("Rahu", "Ketu")
NAKSHATRAS = ("Ashwini", "Bharani", "Krittika", "Rohini", "Mrigashira", "Ardra", "Punarvasu", "Pushya", "Ashlesha", "Magha",
              "Purva Phalguni", "Uttara Phalguni", "Hasta", "Chitra", "Swati", "Vishakha", "Anuradha", "Jyeshtha", "Mula",
              "Purva Ashadha", "Uttara Ashadha", "Shravana", "Dhanishta", "Shatabhisha", "Purva Bhadrapada",
              "Uttara Bhadrapada", "Revati")
NAK_LORDS = ("Ketu", "Venus", "Sun", "Moon", "Mars", "Rahu", "Jupiter", "Saturn", "Mercury")   # repeats three times

EXALT_SIGN = {"Sun": 0, "Moon": 1, "Mars": 9, "Mercury": 5, "Jupiter": 3, "Venus": 11, "Saturn": 6}
EXALT_DEG = {"Sun": 10, "Moon": 3, "Mars": 28, "Mercury": 15, "Jupiter": 5, "Venus": 27, "Saturn": 20}
# (sign index, from degree, to degree) inside the sign; to-degree exclusive of the next sign
MOOLATRIKONA = {"Sun": (4, 0, 20), "Moon": (1, 3, 30), "Mars": (0, 0, 12), "Mercury": (5, 16, 20),
                "Jupiter": (8, 0, 10), "Venus": (6, 0, 15), "Saturn": (10, 0, 20)}
NAT_FRIENDS = {"Sun": ("Moon", "Mars", "Jupiter"), "Moon": ("Sun", "Mercury"), "Mars": ("Sun", "Moon", "Jupiter"),
               "Mercury": ("Sun", "Venus"), "Jupiter": ("Sun", "Moon", "Mars"), "Venus": ("Mercury", "Saturn"),
               "Saturn": ("Mercury", "Venus")}
NAT_ENEMIES = {"Sun": ("Venus", "Saturn"), "Moon": (), "Mars": ("Mercury",), "Mercury": ("Moon",),
               "Jupiter": ("Mercury", "Venus"), "Venus": ("Sun", "Moon"), "Saturn": ("Sun", "Moon", "Mars")}
COMBUST_ORB = {"Moon": 12, "Mars": 17, "Mercury": 14, "Jupiter": 11, "Venus": 10, "Saturn": 15}
COMBUST_ORB_RETRO = {"Mercury": 12, "Venus": 8}
# graha drishti by sign count from the planet's own sign (7th for all; extras per planet)
ASPECT_COUNTS = {"Mars": (4, 7, 8), "Jupiter": (5, 7, 9), "Saturn": (3, 7, 10)}
KENDRA, TRIKONA, DUSTHANA, MARAKA, TRISHADAYA = (1, 4, 7, 10), (1, 5, 9), (6, 8, 12), (2, 7), (3, 6, 11)
TEMP_FRIEND_HOUSES = (2, 3, 4, 10, 11, 12)
OPTION_DEFAULTS = {"compound_relations": True, "combust_orbs": "common", "node_aspects": "none"}


def sign_of(lon):
    return int((lon % 360) // 30)


def navamsa_sign(lon):
    """Navamsa sign index (continuous count of 3 deg 20 min parts from Aries, mod 12)."""
    return floor((lon % 360) * 3 / 10) % 12


def nakshatra_of(lon):
    m = lon % 360
    i = floor(m * 3 / 40)
    pada = floor(((m * 3 / 40) - i) * 4) + 1
    return i, min(pada, 4)


def count_from(a_sign, b_sign):
    """Whole-sign count of b's sign from a's sign (1 = same sign, 7 = opposite)."""
    return (b_sign - a_sign) % 12 + 1


def natural_relation(a, b):
    """a's natural view of b: 'friend' / 'enemy' / 'neutral', or None if either is a node (no standard table)."""
    if a not in NAT_FRIENDS or b not in NAT_FRIENDS or a == b:
        return None
    return "friend" if b in NAT_FRIENDS[a] else ("enemy" if b in NAT_ENEMIES[a] else "neutral")


def temporary_relation(a_sign, b_sign):
    return "friend" if count_from(a_sign, b_sign) in TEMP_FRIEND_HOUSES else "enemy"


_COMPOUND = {("friend", "friend"): "great friend", ("friend", "enemy"): "neutral", ("neutral", "friend"): "friend",
             ("neutral", "enemy"): "enemy", ("enemy", "friend"): "neutral", ("enemy", "enemy"): "great enemy"}


def compound_relation(a, b, a_sign, b_sign):
    nat = natural_relation(a, b)
    if nat is None:
        return None
    return _COMPOUND[(nat, temporary_relation(a_sign, b_sign))]


def combust_orb(planet, retro, table="common"):
    if table != "common":
        raise ValueError("combust_orbs must be 'common'")
    if planet not in COMBUST_ORB:
        return None
    return COMBUST_ORB_RETRO.get(planet, COMBUST_ORB[planet]) if retro else COMBUST_ORB[planet]


def separation(a_lon, b_lon):
    d = abs(a_lon - b_lon) % 360
    return min(d, 360 - d)


class Context:
    """Positions of the nine grahas plus the lagna, with the options used."""

    def __init__(self, positions, lagna_lon, **opts):
        bad = set(opts) - set(OPTION_DEFAULTS)
        if bad:
            raise ValueError("unknown options: %s" % sorted(bad))
        self.opts = {**OPTION_DEFAULTS, **opts}
        if self.opts["node_aspects"] not in ("none", "jupiter_like"):
            raise ValueError("node_aspects must be 'none' or 'jupiter_like'")
        missing = [p for p in SEVEN + NODES if p not in positions]
        if missing:
            raise ValueError("positions missing: %s" % missing)
        self.pos = positions
        self.lagna_lon = lagna_lon
        self.lagna = sign_of(lagna_lon)
        self.sign = {p: sign_of(positions[p]["lon"]) for p in positions}
        self.moon_sign = self.sign["Moon"]

    # --- ownership / houses
    def owned(self, planet):
        """[(sign name, house from lagna)] for the signs this planet rules (nodes: none)."""
        return [(SIGNS[s], count_from(self.lagna, s)) for s in range(12) if SIGN_LORD[s] == planet]

    def badhaka_house(self):
        return 11 if self.lagna in (0, 3, 6, 9) else (9 if self.lagna in (1, 4, 7, 10) else 7)

    def house_lord(self, house):
        return SIGN_LORD[(self.lagna + house - 1) % 12]

    def functional_tags(self, planet, houses=None):
        """(houses owned, tags). `houses` overrides ownership (used for a node under a node-lordship option)."""
        if houses is None:
            houses = [h for _, h in self.owned(planet)]
        tags = []
        if any(h in TRIKONA for h in houses):
            tags.append("owns trikona (1/5/9)")
        if any(h in (4, 7, 10) for h in houses):
            tags.append("owns kendra (4/7/10)")
        if 1 in houses:
            tags.append("lagna lord")
        if any(h in DUSTHANA for h in houses):
            tags.append("owns dusthana (6/8/12)")
        if any(h in MARAKA for h in houses):
            tags.append("owns maraka house (2/7)")
        if any(h in TRISHADAYA for h in houses):
            tags.append("owns 3/6/11")
        if self.badhaka_house() in houses:
            tags.append("badhaka lord (house %d for this lagna)" % self.badhaka_house())
        if any(h in (5, 9) for h in houses) and any(h in (4, 7, 10) for h in houses):
            tags.append("yogakaraka (owns a kendra and a trikona)")
        return houses, tags

    # --- aspects (graha drishti, whole-sign)
    def aspects_on_sign(self, target_sign):
        out = []
        for p in SEVEN + NODES:
            if p in NODES:
                counts = (5, 7, 9) if self.opts["node_aspects"] == "jupiter_like" else ()
            else:
                counts = ASPECT_COUNTS.get(p, (7,))
            if count_from(self.sign[p], target_sign) in counts and self.sign[p] != target_sign:
                out.append(p)
        return out

    def dispositor_chain(self, planet):
        chain, cur = [planet], planet
        while True:
            lord = SIGN_LORD[self.sign[cur]]
            if lord == cur:
                return {"chain": chain, "end": "own sign: %s" % cur}
            if lord in chain:
                return {"chain": chain + [lord], "end": "cycle"}
            chain.append(lord)
            cur = lord

    # --- dignity
    def dignity(self, planet):
        if planet in NODES:
            return {"state": None, "note": "no standard dignity table for the nodes (no consensus)"}
        s, lon = self.sign[planet], self.pos[planet]["lon"] % 360
        deg = lon - 30 * s
        if EXALT_SIGN[planet] == s:
            return {"state": "exalted", "exact_exaltation_deg": EXALT_DEG[planet],
                    "orb_from_exact_deg": round(abs(deg - EXALT_DEG[planet]), 4)}
        if (EXALT_SIGN[planet] + 6) % 12 == s:
            return {"state": "debilitated", "exact_debilitation_deg": EXALT_DEG[planet],
                    "orb_from_exact_deg": round(abs(deg - EXALT_DEG[planet]), 4)}
        mt = MOOLATRIKONA[planet]
        if s == mt[0] and mt[1] <= deg < mt[2]:
            return {"state": "moolatrikona", "range_deg": [mt[1], mt[2]]}
        if SIGN_LORD[s] == planet:
            return {"state": "own sign"}
        lord = SIGN_LORD[s]
        rel = (compound_relation(planet, lord, s, self.sign[lord]) if self.opts["compound_relations"]
               else natural_relation(planet, lord))
        return {"state": "in %s's sign (%s)" % (lord, rel), "sign_lord": lord, "relation_to_sign_lord": rel,
                "relation_kind": "compound" if self.opts["compound_relations"] else "natural"}

    # --- everything about one planet
    def facts(self, planet):
        p = self.pos[planet]
        lon, speed = p["lon"] % 360, p.get("speed")
        s = self.sign[planet]
        nak, pada = nakshatra_of(lon)
        houses, tags = self.functional_tags(planet)
        nav = navamsa_sign(lon)
        retro = None if planet in NODES or planet in ("Sun", "Moon") else (speed < 0 if speed is not None else None)
        out = {
            "planet": planet, "longitude_deg": round(lon, 6), "sign": SIGNS[s], "degree_in_sign": round(lon - 30 * s, 6),
            "nakshatra": NAKSHATRAS[nak], "pada": pada, "star_lord": NAK_LORDS[nak % 9], "sign_lord": SIGN_LORD[s],
            "house_from_lagna": count_from(self.lagna, s), "house_from_moon": count_from(self.moon_sign, s),
            "houses_owned_from_lagna": houses, "functional_tags": tags, "dignity": self.dignity(planet),
            "retrograde": retro if planet not in NODES else "node (mean/true motion; not a station state)",
            "navamsa_sign": SIGNS[nav], "vargottama": nav == s,
            "dispositor_chain": self.dispositor_chain(planet),
            "conjunct_in_sign": [q for q in SEVEN + NODES if q != planet and self.sign[q] == s],
            "aspected_by": self.aspects_on_sign(s),
        }
        if planet in COMBUST_ORB:
            orb = combust_orb(planet, bool(retro), self.opts["combust_orbs"])
            sep = separation(lon, self.pos["Sun"]["lon"])
            out["combust"] = {"is_combust": sep < orb, "separation_from_sun_deg": round(sep, 4), "orb_deg": orb,
                              "orb_table": self.opts["combust_orbs"]}
        else:
            out["combust"] = None
        return out

    # --- two lords together (C.12)
    def pair(self, a, b):
        sa, sb = self.sign[a], self.sign[b]
        ab, ba = count_from(sa, sb), count_from(sb, sa)
        pairs = {(1, 7): "1/7", (7, 1): "1/7", (2, 12): "2/12", (12, 2): "2/12", (3, 11): "3/11", (11, 3): "3/11",
                 (4, 10): "4/10", (10, 4): "4/10", (5, 9): "5/9", (9, 5): "5/9", (6, 8): "6/8", (8, 6): "6/8"}
        la, lb = SIGN_LORD[sa], SIGN_LORD[sb]
        na, nb = nakshatra_of(self.pos[a]["lon"])[0], nakshatra_of(self.pos[b]["lon"])[0]
        return {
            "pair": [a, b], "sign_of_%s" % a: SIGNS[sa], "sign_of_%s" % b: SIGNS[sb],
            "%s_counted_from_%s" % (b, a): ab, "%s_counted_from_%s" % (a, b): ba,
            "house_relation": "same sign" if sa == sb else pairs.get((ab, ba)),
            "natural": {"%s_to_%s" % (a, b): natural_relation(a, b), "%s_to_%s" % (b, a): natural_relation(b, a)},
            "temporary": temporary_relation(sa, sb) if sa != sb else None,
            "compound": {"%s_to_%s" % (a, b): compound_relation(a, b, sa, sb),
                         "%s_to_%s" % (b, a): compound_relation(b, a, sb, sa)},
            "exchange_of_signs": bool(sa != sb and la == b and lb == a),
            "mutual_aspect": bool(a in self.aspects_on_sign(sb) and b in self.aspects_on_sign(sa)),
            "same_star_lord": NAK_LORDS[na % 9] == NAK_LORDS[nb % 9],
            "same_sign_lord": la == lb,
        }
