"""Popular 'correspondence' tables (planets, frequencies) with their disagreements made explicit.

These are modern, mostly 20th/21st-century attributions. None appears in the Ṣaṭ-cakra-nirūpaṇa. The point of this module is
to show how little consensus exists: several published tables are compared side by side and agreement is computed, not assumed.
Source labels describe web pages consulted in December 2026; they are illustrations of published variants, not authorities.
"""
from __future__ import annotations

ORDER = ["muladhara", "svadhisthana", "manipura", "anahata", "vishuddha", "ajna", "sahasrara"]

# Each system maps chakra id -> list of planets (as the source lists them). None = source says no planet.
PLANET_SYSTEMS: list[dict] = [
    dict(id="jyotish_healing", label="Vedic-astrology 'healing astrology' course page",
         map=dict(muladhara=["Saturn"], svadhisthana=["Jupiter"], manipura=["Mars"], anahata=["Venus"], vishuddha=["Mercury"], ajna=["Sun", "Moon"], sahasrara=None),
         note="Treats Sahasrāra as beyond planets and zodiac; Ājñā's two petals take Sun and Moon."),
    dict(id="classical_seven_a", label="Seven-classical-planets article (web)",
         map=dict(muladhara=["Saturn"], svadhisthana=["Jupiter"], manipura=["Mars"], anahata=["Sun"], vishuddha=["Venus"], ajna=None, sahasrara=["Moon"]),
         note="Ājñā not captured in the excerpt consulted; shown as None."),
    dict(id="western_modern_ruler", label="Western-astrology blog (modern outer planets included)",
         map=dict(muladhara=["Saturn"], svadhisthana=["Moon"], manipura=["Sun"], anahata=["Venus"], vishuddha=["Mercury"], ajna=["Jupiter"], sahasrara=["Neptune"]),
         note="Uses Neptune for the crown."),
    dict(id="planets_chakras_pairs", label="Planets-and-chakras correspondence article (web)",
         map=dict(muladhara=["Saturn", "Mars"], svadhisthana=["Moon", "Venus"], manipura=["Sun", "Mars"], anahata=["Venus", "Sun"], vishuddha=["Mercury"], ajna=["Jupiter", "Neptune"], sahasrara=["Saturn", "Uranus"]),
         note="Lists two planets for most chakras."),
    dict(id="thelemic_qabalistic", label="Thelemic/Qabalistic forum attribution",
         map=dict(muladhara=["Saturn"], svadhisthana=["Sun"], manipura=["Mars"], anahata=["Jupiter"], vishuddha=["Venus"], ajna=["Moon"], sahasrara=["Mercury"]),
         note="Based on Tree-of-Life path attributions (Golden Dawn lineage), not Indian sources; the forum itself notes variants."),
    dict(id="kriya_ananda", label="Kriya-yoga school gemstone/planet page",
         map=dict(muladhara=None, svadhisthana=["Jupiter"], manipura=["Mars"], anahata=["Venus"], vishuddha=["Mercury"], ajna=["Moon", "Sun"], sahasrara=None),
         note="Splits Ājñā into medulla (Moon) and spiritual eye (Sun); no planet for Sahasrāra. Muladhara cell not captured in the excerpt."),
]

# Frequency tables: all are modern, commercial or New-Age; they contradict each other and none is traditional.
FREQUENCY_TABLES: list[dict] = [
    dict(id="solfeggio_popular", label="'Solfeggio frequencies' tables (popular New-Age lists)",
         hz=dict(muladhara=396, svadhisthana=417, manipura=528, anahata=639, vishuddha=741, ajna=852, sahasrara=963),
         note="Widely reproduced; derivation from medieval solfège is a modern claim and is not supported by the music-history record."),
    dict(id="cousto_cosmic_octave", label="Planetary tuning-fork set after Hans Cousto's 'Cosmic Octave' (retailer listing)",
         hz=dict(manipura=126.22, anahata=136.10, vishuddha=141.27, ajna=221.23, sahasrara=172.06),
         note="Derives pitches from astronomical periods (Sun, Earth year, Mercury, Venus, Platonic year) by octave transposition; only five of seven values captured."),
]

AGREEMENT_NOTE = (
    "Planet and frequency attributions are modern conventions that disagree with each other; the Sanskrit sources assign chakras elements, bīja syllables, "
    "deities and letters, not planets or Hz values. Muladhara-Saturn is the only pairing that is near-universal across the tables above; "
    "treat everything else as one author's scheme."
)


def planet_agreement() -> dict:
    """For each chakra, count how many systems name each planet; report the most frequent and the share of systems naming it."""
    out = {}
    for cid in ORDER:
        counts: dict[str, int] = {}
        n_named = 0
        for sys_ in PLANET_SYSTEMS:
            pl = sys_["map"].get(cid)
            if not pl:
                continue
            n_named += 1
            for p in pl:
                counts[p] = counts.get(p, 0) + 1
        top = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
        out[cid] = dict(systems_naming_a_planet=n_named, counts=dict(top),
                        most_common=top[0][0] if top else None, share=round(top[0][1] / n_named, 2) if top else 0.0)
    return out
