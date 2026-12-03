"""Query engine for the Chakra MCP server. Pure Python, no I/O, deterministic - everything here is unit-testable.

Public functions return plain dicts/lists (JSON-serialisable). Errors are raised as ChakraError (a ValueError) so the
server can turn them into clean tool errors.
"""
from __future__ import annotations

import difflib
import math
import re
import unicodedata
from typing import Any, Iterable, Optional

import chakra_audit as AU
import chakra_correspondences as C
import chakra_data as D
import chakra_evidence as EV
import chakra_history as H
import chakra_practices as P
import chakra_refs as R
import chakra_topics as TP
import chakra_traditions as T

ENGINE_VERSION = "1.0.0"
DISCLAIMER = (
    "Educational content about a yogic/tantric framework and its modern Western reinterpretation. Chakras are not established physical structures, "
    "and nothing here is medical or mental-health advice."
)


class ChakraError(ValueError):
    """User-facing input error."""


# ------------------------------------------------------------------ text helpers
def fold(s: str) -> str:
    """Lower-case and strip diacritics: 'Mūlādhāra' -> 'muladhara'."""
    s = unicodedata.normalize("NFKD", s)
    s = "".join(ch for ch in s if not unicodedata.combining(ch))
    return s.lower()


def norm_key(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", fold(s)).strip()


def tokens(s: str) -> list[str]:
    return [t for t in norm_key(s).split() if t]


_STOP = {"the", "a", "an", "of", "and", "or", "in", "on", "to", "is", "are", "for", "with", "by", "at", "as", "it", "its", "that", "this", "be", "from"}


def _stem(t: str) -> str:
    """Tiny stemmer: cakra/chakra spelling, plural -s/-es, so 'Tibetan chakras' matches 'cakras'."""
    t = t.replace("cakra", "chakra") if t.startswith("cakra") else t
    if len(t) > 4 and t.endswith("ies"):
        return t[:-3] + "y"
    if len(t) > 4 and t.endswith("s") and not t.endswith("ss"):
        return t[:-1]
    return t


def content_tokens(s: str) -> list[str]:
    return [_stem(t) for t in tokens(s) if t not in _STOP]


# ------------------------------------------------------------------ chakra resolution
_ALIAS = {norm_key(k): v for k, v in D.ALIAS_INDEX.items()}


def resolve(name: str) -> dict:
    """Resolve a chakra by name, alias (root, third eye, ...), order number or Sanskrit spelling."""
    if name is None or not str(name).strip():
        raise ChakraError("chakra name is required (e.g. 'anahata', 'heart', 'third eye' or 4)")
    key = norm_key(str(name))
    if key in _ALIAS:
        return D.CHAKRA_BY_ID[_ALIAS[key]]
    key = re.sub(r"\bchakras?\b|\bcakras?\b", "", key).strip()
    if not key:
        raise ChakraError("name a specific chakra (e.g. 'anahata', 'heart', 'third eye' or a number 1-7), not just the word 'chakra'")
    if key in _ALIAS:
        return D.CHAKRA_BY_ID[_ALIAS[key]]
    if key.replace(" ", "") in _ALIAS:
        return D.CHAKRA_BY_ID[_ALIAS[key.replace(" ", "")]]
    close = difflib.get_close_matches(key, list(_ALIAS), n=3, cutoff=0.8) if len(key) >= 4 else []
    if close:
        return D.CHAKRA_BY_ID[_ALIAS[close[0]]]
    names = ", ".join(c["id"] for c in D.CHAKRAS)
    raise ChakraError(f"unknown chakra {name!r}; use one of: {names} (or an alias such as 'root', 'heart', 'third eye', or the number 1-7)")


def _public_chakra(c: dict, layer: str = "both") -> dict:
    out: dict[str, Any] = dict(id=c["id"], order=c["order"], name=c["name"], devanagari=c["devanagari"], meaning=c["meaning"])
    if layer in ("both", "traditional"):
        out["traditional"] = c["traditional"]
    if layer in ("both", "modern"):
        out["modern"] = c["modern"]
    out["variants"] = c["variants"]
    out["sources"] = [R.format_ref(k) for k in c["sources"]]
    return out


def list_chakras() -> dict:
    rows = []
    for c in D.CHAKRAS:
        rows.append(dict(
            order=c["order"], id=c["id"], name=c["name"], devanagari=c["devanagari"], translation=c["meaning"],
            location=c["traditional"]["location"].split(";")[0].split("(")[0].strip(),
            petals=c["traditional"]["petals"], bija=c["traditional"]["bija"], element=c["traditional"]["element"],
            scn_colour=D.SCN_COLOURS[c["id"]]["lotus"], modern_colour=c["modern"]["colour"],
            themes=c["modern"]["themes"][:3]))
    return dict(
        chakras=rows,
        note=("The Ṣaṭ-cakra-nirūpaṇa (16th c.) describes six centres plus the thousand-petalled lotus; the familiar rainbow, gland and psychology layer is modern (see chakra_history). "
              "Traditions count four to ten chakras."),
        disclaimer=DISCLAIMER)


def get_chakra(name: str, layer: str = "both", sections: Optional[list[str]] = None) -> dict:
    if layer not in ("both", "traditional", "modern"):
        raise ChakraError("layer must be 'both', 'traditional' or 'modern'")
    c = resolve(name)
    out = _public_chakra(c, layer)
    out["scn_colours"] = D.SCN_COLOURS[c["id"]]
    out["practices_pointer"] = "Use chakra_practices for classical and modern practices, chakra_reflect for reflection questions."
    if sections:
        keep = {"id", "order", "name", "devanagari", "meaning", "variants", "sources", "scn_colours"}
        sel = {}
        for s in sections:
            ks = norm_key(s).replace(" ", "_")
            for layer_name in ("traditional", "modern"):
                if layer_name in out and ks in out[layer_name]:
                    sel.setdefault(layer_name, {})[ks] = out[layer_name][ks]
            if ks in out and ks not in keep:
                sel[ks] = out[ks]
        out = {k: v for k, v in out.items() if k in keep} | sel
        if not sel:
            raise ChakraError(f"no section matched {sections}; valid traditional keys: {sorted(c['traditional'])}; modern keys: {sorted(c['modern'])}")
    out["disclaimer"] = DISCLAIMER
    return out


# ------------------------------------------------------------------ attribute matrix / compare / lookup
TRAD_KEYS = sorted(D.CHAKRAS[0]["traditional"].keys())
MOD_KEYS = sorted(D.CHAKRAS[0]["modern"].keys())


def matrix(attribute: str) -> dict:
    key = norm_key(attribute).replace(" ", "_")
    where = "traditional" if key in D.CHAKRAS[0]["traditional"] else "modern" if key in D.CHAKRAS[0]["modern"] else None
    if key == "name":
        return dict(attribute=key, layer="both", rows=[dict(order=c["order"], chakra=c["id"], value=c["name"]) for c in D.CHAKRAS])
    if key == "scn_colours":
        return dict(attribute=key, layer="traditional", rows=[dict(order=c["order"], chakra=c["id"], value=D.SCN_COLOURS[c["id"]]) for c in D.CHAKRAS])
    if where is None:
        raise ChakraError(f"unknown attribute {attribute!r}; traditional: {TRAD_KEYS}; modern: {MOD_KEYS}; also 'name', 'scn_colours'")
    rows = [dict(order=c["order"], chakra=c["id"], value=c[where][key]) for c in D.CHAKRAS]
    return dict(attribute=key, layer=where, rows=rows,
                note="'traditional' = Sanskrit source (chiefly the Ṣaṭ-cakra-nirūpaṇa); 'modern' = Western/New-Age layer." if where else "")


def compare(a: str, b: str, layer: str = "both") -> dict:
    ca, cb = resolve(a), resolve(b)
    if ca["id"] == cb["id"]:
        raise ChakraError("choose two different chakras to compare")
    layers = ["traditional", "modern"] if layer == "both" else [layer]
    if layer not in ("both", "traditional", "modern"):
        raise ChakraError("layer must be 'both', 'traditional' or 'modern'")
    diff: dict[str, Any] = {}
    for ly in layers:
        diff[ly] = {k: {ca["id"]: ca[ly][k], cb["id"]: cb[ly][k]} for k in ca[ly]}
    return dict(a=ca["id"], b=cb["id"], differences=diff,
                relationship=("adjacent in the ascending order of the suṣumnā" if abs(ca["order"] - cb["order"]) == 1 else
                              f"{abs(ca['order'] - cb['order'])} steps apart on the ascent from Mūlādhāra to Sahasrāra"),
                disclaimer=DISCLAIMER)


_FIND_FIELDS = {
    "element": ("traditional", "element"), "bija": ("traditional", "bija"), "deity": ("traditional", "deity"), "shakti": ("traditional", "shakti"),
    "vahana": ("traditional", "vahana"), "yantra": ("traditional", "yantra"), "location": ("traditional", "location"),
    "tanmatra": ("traditional", "tanmatra"), "jnanendriya": ("traditional", "jnanendriya"), "loka": ("traditional", "loka"),
    "colour": ("modern", "colour"), "gland": ("modern", "gland"), "plexus": ("modern", "plexus"),
}


def find_by(field: str, value: Any) -> dict:
    f = norm_key(field).replace(" ", "_")
    if f in ("petals", "petal"):
        try:
            n = int(re.sub(r"\D", "", str(value)))
        except ValueError:
            raise ChakraError("petals value must be a number, e.g. 16")
        hits = [c for c in D.CHAKRAS if c["traditional"]["petals"] == n]
        return dict(field="petals", value=n, matches=[dict(id=c["id"], name=c["name"]) for c in hits])
    if f in ("letter", "petal_letter", "letters"):
        v = fold(str(value)).strip()
        hits = [c for c in D.CHAKRAS if any(fold(x) == v for x in c["traditional"]["petal_letters"])]
        return dict(field="petal_letter", value=value, matches=[dict(id=c["id"], name=c["name"], petals=c["traditional"]["petals"]) for c in hits],
                    note="Sahasrāra carries all fifty letters repeated 20 times, so every letter also appears there." if hits else "")
    if f not in _FIND_FIELDS:
        raise ChakraError(f"unknown field {field!r}; choose from {sorted(_FIND_FIELDS)} plus 'petals' and 'letter'")
    layer, key = _FIND_FIELDS[f]
    v = norm_key(str(value))
    hits = []
    for c in D.CHAKRAS:
        raw = c[layer][key]
        text = norm_key(" ".join(raw) if isinstance(raw, list) else str(raw))
        if v and v in text:
            hits.append(dict(id=c["id"], name=c["name"], value=raw))
    return dict(field=f, layer=layer, value=value, matches=hits)


def petals_and_letters(name: str) -> dict:
    c = resolve(name)
    t = c["traditional"]
    out = dict(id=c["id"], name=c["name"], petals=t["petals"], letters_iast=t["petal_letters"], letters_devanagari=t["petal_letters_deva"],
               petal_colour=t["petal_colour"], bija=t["bija"], source="Ṣaṭ-cakra-nirūpaṇa (Avalon 1919 translation and commentary)")
    if c["id"] == "sahasrara":
        out["structure"] = "50 letters (Mātṛkā, 'A' to 'Kṣa') repeated twenty times: 50 x 20 = 1000 petals."
        out["letters_note"] = "letters_iast lists the fifty letters once."
    else:
        out["letters_with_bindu"] = "The SCN places the bindu (anusvāra) above each letter on the six lower lotuses, e.g. ṃ: 'vaṃ', 'śaṃ'."
    return out


def petal_audit() -> dict:
    """Self-consistency check of the classical letter scheme: the six lotuses carry 50 petals = the 50 Mātṛkā letters, once each."""
    six = D.CHAKRAS[:6]
    total = sum(c["traditional"]["petals"] for c in six)
    letters = [x for c in six for x in c["traditional"]["petal_letters"]]
    return dict(petal_total_six_lotuses=total, distinct_letters=len(set(letters)), equals_matrika_50=sorted(letters) == sorted(D.MATRIKA_50),
                sahasrara_petals=D.CHAKRAS[6]["traditional"]["petals"], sahasrara_formula="50 x 20 = 1000")


# ------------------------------------------------------------------ search
def _build_corpus() -> list[dict]:
    docs: list[dict] = []

    def add(dtype: str, did: str, title: str, text: str, extra: Optional[dict] = None) -> None:
        docs.append(dict(type=dtype, id=did, title=title, text=text, title_t=content_tokens(title), toks=content_tokens(text + " " + title), extra=extra or {}))

    def flat(x: Any) -> str:
        if isinstance(x, dict):
            return " ".join(f"{k} {flat(v)}" for k, v in x.items())
        if isinstance(x, (list, tuple)):
            return " ".join(flat(i) for i in x)
        return str(x)

    for c in D.CHAKRAS:
        add("chakra", c["id"], f"{c['name']} ({c['id']})", flat([c["name"], c["meaning"], c["aliases"], c["traditional"], c["modern"], c["variants"]]))
    add("nadis", "nadis", "Nāḍīs", flat(T.NADIS))
    add("prana_vayus", "prana_vayus", "Prāṇa-vāyus", flat(T.PRANA_VAYUS))
    for g in T.GRANTHIS:
        add("granthi", g["name"], g["name"], flat(g))
    add("kundalini", "kundalini", "Kuṇḍalinī", flat(T.KUNDALINI))
    add("koshas", "koshas", "Kośas (five sheaths)", flat(T.KOSHAS) + " " + T.KOSHA_NOTE)
    add("bandhas", "bandhas", "Bandhas (locks)", flat(T.BANDHAS))
    add("mudras", "mudras", "Mudrās of the Haṭha-yoga-pradīpikā", flat(T.MUDRAS_HYP) + " " + T.MUDRAS_HYP_NOTE)
    add("pranayama", "hyp_kumbhakas", "Eight kumbhakas (prāṇāyāma) of the HYP", flat(T.HYP_KUMBHAKAS) + " " + T.HYP_KUMBHAKAS_NOTE)
    for s in T.SECONDARY_CENTRES:
        add("secondary_centre", s["name"], s["name"], flat(s))
    for t in T.OTHER_TRADITIONS:
        add("tradition", t["id"], t["name"], flat(t))
    for i, e in enumerate(H.TIMELINE):
        add("timeline", f"t{i}", f"{e['period']}: " + e["event"][:60], flat(e))
    for term, d in H.GLOSSARY.items():
        add("glossary", term, term, f"{term} {d}")
    for i, m in enumerate(H.MYTHS):
        add("myth", f"m{i}", m["claim"], flat(m))
    for e in EV.EVIDENCE:
        add("evidence", e["id"], e["claim"], flat(e))
    for cid, p in P.PRACTICES.items():
        add("practice", cid, f"Practices for {cid}", flat(p))
    for k, r in R.REFERENCES.items():
        add("reference", k, r["title"], flat(r))
    for tid, tp in TP.TOPICS.items():
        add("topic", tid, tp["title"], flat(tp))
    for i, a in enumerate(AU.AUDIT):
        add("audit", f"a{i}", f"SCN {a['verse']} ({a['chakra']}): " + a["claim"][:50], flat(a))
    add("correspondence", "planets", "Planet correspondences (astrology)", flat(C.PLANET_SYSTEMS) + " " + C.AGREEMENT_NOTE)
    add("correspondence", "crystals", "Crystal, gemstone, note and essential-oil correspondences", flat(C.CRYSTAL_SYSTEMS) + " " + flat(C.NOTE_SYSTEMS) + " " + flat(C.OIL_SYSTEMS) + " " + C.CRYSTAL_NOTE)
    add("correspondence", "frequencies", "Frequency (Hz) and Solfeggio correspondences", flat(C.FREQUENCY_TABLES) + " " + C.AGREEMENT_NOTE)
    return docs


_CORPUS: Optional[list[dict]] = None
_IDF: dict[str, float] = {}


def corpus() -> list[dict]:
    global _CORPUS, _IDF
    if _CORPUS is None:
        _CORPUS = _build_corpus()
        df: dict[str, int] = {}
        for d in _CORPUS:
            for t in set(d["toks"]):
                df[t] = df.get(t, 0) + 1
        n = len(_CORPUS)
        _IDF = {t: math.log(1 + n / c) for t, c in df.items()}
    return _CORPUS


def _snippet(text: str, qtoks: list[str], width: int = 220) -> str:
    folded = fold(text)
    pos = -1
    for q in qtoks:
        pos = folded.find(q)
        if pos >= 0:
            break
    if pos < 0:
        return text[:width].strip() + ("..." if len(text) > width else "")
    start = max(0, pos - width // 3)
    return ("..." if start else "") + text[start:start + width].strip() + ("..." if start + width < len(text) else "")


def search(query: str, limit: int = 8, types: Optional[list[str]] = None) -> dict:
    q = content_tokens(query)
    if not q:
        raise ChakraError("query must contain at least one searchable word")
    if not 1 <= limit <= 25:
        raise ChakraError("limit must be between 1 and 25")
    docs = corpus()
    want = set(types) if types else None
    scored = []
    for d in docs:
        if want and d["type"] not in want:
            continue
        toks = d["toks"]
        if not toks:
            continue
        score = 0.0
        matched = 0
        for t in q:
            tf = toks.count(t)
            if tf == 0:
                # allow prefix/substring match for longer tokens (e.g. 'chant' ~ 'chanting')
                if len(t) >= 4:
                    tf = sum(1 for x in toks if x.startswith(t) or (len(x) >= 4 and t.startswith(x)))
                    tf *= 0.5
            if tf:
                matched += 1
                score += (1 + math.log(1 + tf)) * _IDF.get(t, 1.0)
                if t in d["title_t"]:
                    score += 3 * _IDF.get(t, 1.0)
        if matched == 0:
            continue
        score *= (matched / len(q)) ** 1.5      # reward docs matching most of the query
        scored.append((score, d))
    scored.sort(key=lambda x: (-x[0], x[1]["type"], x[1]["id"]))
    hits = [dict(type=d["type"], id=d["id"], title=d["title"], score=round(s, 3), snippet=_snippet(d["text"], q)) for s, d in scored[:limit]]
    return dict(query=query, count=len(hits), total_matches=len(scored), results=hits,
                tip="Use the specific tool for the hit type (chakra_get, chakra_subtle_anatomy, chakra_traditions, chakra_history, chakra_evidence, chakra_myths, chakra_glossary, chakra_practices, chakra_references).")


# ------------------------------------------------------------------ subtle anatomy / traditions / history
def subtle_anatomy(topic: str) -> dict:
    t = norm_key(topic).replace(" ", "_")
    table = {
        "nadis": T.NADIS, "nadi": T.NADIS,
        "vayus": T.PRANA_VAYUS, "vayu": T.PRANA_VAYUS, "prana": T.PRANA_VAYUS, "prana_vayus": T.PRANA_VAYUS,
        "granthis": dict(granthis=T.GRANTHIS), "granthi": dict(granthis=T.GRANTHIS),
        "kundalini": T.KUNDALINI,
        "koshas": dict(koshas=T.KOSHAS, note=T.KOSHA_NOTE, source="Taittirīya Upaniṣad"), "kosha": dict(koshas=T.KOSHAS, note=T.KOSHA_NOTE),
        "bandhas": dict(bandhas=T.BANDHAS), "bandha": dict(bandhas=T.BANDHAS),
        "mudras": dict(mudras_in_hyp=T.MUDRAS_HYP, note=T.MUDRAS_HYP_NOTE), "mudra": dict(mudras_in_hyp=T.MUDRAS_HYP, note=T.MUDRAS_HYP_NOTE),
        "kumbhakas": dict(kumbhakas_in_hyp=T.HYP_KUMBHAKAS, note=T.HYP_KUMBHAKAS_NOTE), "pranayama": dict(kumbhakas_in_hyp=T.HYP_KUMBHAKAS, note=T.HYP_KUMBHAKAS_NOTE),
        "secondary_centres": dict(centres=T.SECONDARY_CENTRES), "secondary": dict(centres=T.SECONDARY_CENTRES), "minor_chakras": dict(centres=T.SECONDARY_CENTRES),
    }
    if t not in table:
        raise ChakraError("topic must be one of: nadis, vayus, granthis, kundalini, koshas, bandhas, mudras, kumbhakas, secondary_centres")
    out = dict(topic=t, content=table[t], disclaimer=DISCLAIMER)
    srcs = table[t].get("sources") if isinstance(table[t], dict) else None
    if srcs:
        out["sources"] = [R.format_ref(k) for k in srcs]
    return out


def traditions(which: Optional[str] = None) -> dict:
    if not which:
        return dict(traditions=[dict(id=t["id"], name=t["name"], summary=t["summary"], confidence=t["confidence"]) for t in T.OTHER_TRADITIONS],
                    note="These are structural parallels; do not assume one tradition's chakra map applies to another.")
    k = norm_key(which).replace(" ", "_")
    for t in T.OTHER_TRADITIONS:
        if k == t["id"] or k in norm_key(t["name"]).replace(" ", "_") or any(k == a for a in [t["id"].split("_")[0]]):
            return dict(tradition=t, sources=[R.format_ref(s) for s in t["sources"]])
    ids = [t["id"] for t in T.OTHER_TRADITIONS]
    raise ChakraError(f"unknown tradition {which!r}; options: {ids}")


def history(strand: Optional[str] = None, query: Optional[str] = None) -> dict:
    ev = H.TIMELINE
    if strand:
        s = strand.strip().upper()[:1]
        names = {"A": "A", "B": "B", "C": "C", "I": "A", "W": "B", "R": "C"}
        if s not in names:
            raise ChakraError("strand must be 'A' (India), 'B' (transmission to the West) or 'C' (research)")
        ev = [e for e in ev if e["strand"] == names[s]]
    if query:
        qt = content_tokens(query)
        ev = [e for e in ev if all(t in content_tokens(e["event"] + " " + e["period"]) or any(x.startswith(t) for x in content_tokens(e["event"])) for t in qt)]
    return dict(strands={"A": "Indian textual history", "B": "transmission to the West", "C": "research and critical scholarship"},
                events=[dict(e, sources=[R.format_ref(s) for s in e["sources"]]) for e in ev], count=len(ev))


def evidence(topic: Optional[str] = None, grade: Optional[str] = None) -> dict:
    items = EV.EVIDENCE
    if grade:
        g = grade.strip().upper()
        if g not in EV.GRADE_LEGEND:
            raise ChakraError(f"grade must be one of {list(EV.GRADE_LEGEND)}")
        items = [e for e in items if e["grade"] == g]
    if topic:
        qt = content_tokens(topic)
        items = [e for e in items if any(t in " ".join(content_tokens(e["claim"] + " " + e["summary"] + " " + " ".join(e["topics"]))) for t in qt)]
    out = [dict(e, sources=[R.format_ref(s) for s in e["sources"]]) for e in items]
    return dict(legend=EV.GRADE_LEGEND, items=out, count=len(out), bottom_line=EV.BOTTOM_LINE)


def myths(query: Optional[str] = None) -> dict:
    items = H.MYTHS
    if query:
        qt = content_tokens(query)
        items = [m for m in items if any(t in " ".join(content_tokens(m["claim"] + " " + m["fact"])) for t in qt)]
    return dict(count=len(items), items=[dict(m, sources=[R.format_ref(s) for s in m["sources"]]) for m in items])


def glossary(term: Optional[str] = None) -> dict:
    if not term:
        return dict(count=len(H.GLOSSARY), terms=sorted(H.GLOSSARY))
    k = fold(term).strip()
    folded = {fold(t): t for t in H.GLOSSARY}
    if k in folded:
        t = folded[k]
        return dict(term=t, definition=H.GLOSSARY[t])
    close = difflib.get_close_matches(k, list(folded), n=4, cutoff=0.6)
    subs = [folded[f] for f in folded if k in f][:4]
    cand = list(dict.fromkeys([folded[c] for c in close] + subs))
    if not cand:
        raise ChakraError(f"term {term!r} not in glossary; call with no term to list all {len(H.GLOSSARY)} terms or use search")
    return dict(term=term, definition=None, did_you_mean=[dict(term=c, definition=H.GLOSSARY[c]) for c in cand])


# ------------------------------------------------------------------ practices, sessions, chants
_PRONUNCIATION = {
    "muladhara": ("laṃ", "lum", "'a' as in 'cup', then close the lips and hum 'm'"),
    "svadhisthana": ("vaṃ", "vum", "'a' as in 'cup', hum on the final 'm'"),
    "manipura": ("raṃ", "rum", "rolled or soft 'r', 'a' as in 'cup', hum on 'm'"),
    "anahata": ("yaṃ", "yum", "'y' as in 'yes', 'a' as in 'cup', hum on 'm'"),
    "vishuddha": ("haṃ", "hum", "'h' breathy, 'a' as in 'cup', hum on 'm'"),
    "ajna": ("oṃ", "ohm", "a-u-m: open 'a', rounding to 'u/o', closing to the 'm' hum"),
    "sahasrara": ("oṃ / silence", "ohm, then silence", "same as Ājñā, then rest in silence"),
}


def chant_plan(chakra: str, rounds: int = 7, inhale_s: int = 4, chant_s: int = 12, pause_s: int = 2) -> dict:
    c = resolve(chakra)
    if not 1 <= rounds <= 108:
        raise ChakraError("rounds must be 1-108")
    if not (2 <= inhale_s <= 10 and 4 <= chant_s <= 30 and 0 <= pause_s <= 10):
        raise ChakraError("inhale_s must be 2-10, chant_s 4-30, pause_s 0-10")
    syll, approx, guide = _PRONUNCIATION[c["id"]]
    per = inhale_s + chant_s + pause_s
    total = per * rounds
    bpm = round(60 / per, 2)
    return dict(
        chakra=c["id"], bija=syll, bija_devanagari=c["traditional"]["bija_deva"], sounds_like=approx, pronunciation_guide=guide,
        rounds=rounds, seconds_per_round=per, total_seconds=total, total_minutes=round(total / 60, 1), breaths_per_minute=bpm,
        pattern=f"inhale {inhale_s}s -> chant {chant_s}s -> pause {pause_s}s",
        note=("Slow cycles near 6 breaths/min have been studied for autonomic effects (Bernardi 2001; Zaccaro 2018). "
              "Keep the pitch comfortable; stop if dizzy or if your voice strains. 'Mantra counts' of 108 are traditional rosary (mālā) counts, not a dose."),
        safety=P.SAFETY["sound_and_voice"] + P.SAFETY["general"][:1])


_ADVANCED = ("kapalabhati", "kapālabhāti", "bhastrika", "bhastrikā", "bandha", "khecari", "khecarī", "sirsasana", "śīrṣāsana", "headstand", "shambhavi", "śāmbhavī", "kumbhaka")


def practices(chakra: str, kind: Optional[str] = None, level: str = "beginner") -> dict:
    c = resolve(chakra)
    p = P.PRACTICES[c["id"]]
    if level not in ("beginner", "intermediate"):
        raise ChakraError("level must be 'beginner' or 'intermediate'")
    kinds = ["sound", "asana", "pranayama", "mudra", "meditation", "reflection", "lifestyle"]
    if kind:
        kk = norm_key(kind).replace(" ", "_")
        if kk not in kinds:
            raise ChakraError(f"kind must be one of {kinds}")
        kinds = [kk]
    out: dict[str, Any] = {}
    for k in kinds:
        v = p[k]
        if level == "beginner" and isinstance(v, list) and k in ("pranayama", "asana"):
            v = [x for x in v if not any(a in fold(x) for a in map(fold, _ADVANCED))]
        out[k] = v
    out["asana_provenance"] = p["asana_provenance"]
    return dict(chakra=c["id"], level=level, practices=out,
                evidence_note=P.CONTEXT_NOTE,
                safety=P.SAFETY["general"] + (P.SAFETY["breath"] if "pranayama" in kinds else []), disclaimer=DISCLAIMER)


def reflect(chakra: str) -> dict:
    c = resolve(chakra)
    return dict(chakra=c["id"], name=c["name"], themes=c["modern"]["themes"], questions=P.PRACTICES[c["id"]]["reflection"],
                how_to_use="Take one question at a time; write for 3-5 minutes without editing. These are prompts for self-reflection, not an assessment.",
                limits="There is no validated test for 'chakra balance'. If you are struggling with mood, anxiety, trauma or thoughts of self-harm, speak with a qualified professional (India: Tele-MANAS 14416 / 1-800-891-4416).")


def build_session(goal: str, minutes: int = 20, level: str = "beginner") -> dict:
    g = norm_key(goal).replace(" ", "_")
    if g not in P.GOAL_TO_CHAKRAS:
        raise ChakraError(f"unknown goal {goal!r}; options: {sorted(P.GOAL_TO_CHAKRAS)}")
    if not 5 <= minutes <= 90:
        raise ChakraError("minutes must be between 5 and 90")
    ids = P.GOAL_TO_CHAKRAS[g]
    per_chakra_min = 1.0
    arrival, closing = (1, 1) if minutes < 15 else (2, 2)
    body = minutes - arrival - closing
    n = len(ids)
    if body < n * per_chakra_min:
        # not enough time to cover every chakra in this goal: use as many as fit
        ids = ids[: max(1, int(body // per_chakra_min))]
        n = len(ids)
    seg_minutes = [body // n] * n
    for i in range(body - sum(seg_minutes)):
        seg_minutes[i] += 1
    segments = [dict(step="arrive", minutes=arrival, instruction="Sit or lie comfortably, eyes soft or closed. Notice natural breath and contact points; let the exhale lengthen slightly.")]
    for cid, m in zip(ids, seg_minutes):
        pr = practices(cid, level=level)["practices"]
        parts: list[dict] = []
        remaining = float(m)
        sound_min = min(2.0, max(0.5, remaining * 0.2))
        parts.append(dict(part="sound", minutes=round(sound_min, 1), do=pr["sound"]["how"], syllable=pr["sound"]["syllable"]))
        remaining -= sound_min
        if m >= 6 and pr["asana"]:
            mv = min(3.0, remaining * 0.35)
            parts.append(dict(part="movement", minutes=round(mv, 1), do="Choose one gentle posture: " + "; ".join(pr["asana"][:2]) + ". Move slowly, stop if painful."))
            remaining -= mv
        if m >= 4 and pr["pranayama"]:
            br = min(2.0, remaining * 0.3)
            parts.append(dict(part="breath", minutes=round(br, 1), do=pr["pranayama"][0]))
            remaining -= br
        used = round(sum(x["minutes"] for x in parts), 1)
        parts.append(dict(part="meditation", minutes=round(max(m - used, 0.5), 1), do=pr["meditation"]))
        segments.append(dict(step=f"{cid}", minutes=m, parts=parts, reflection_prompt=pr["reflection"][0]))
    segments.append(dict(step="close", minutes=closing, instruction="Rest in natural breath. Notice any change in body, mood or attention without judging it. Open the eyes slowly and move before standing."))
    assert sum(s["minutes"] for s in segments) == minutes
    return dict(goal=g, minutes=minutes, level=level, chakras=ids, segments=segments,
                safety=P.SAFETY["general"] + P.SAFETY["sound_and_voice"],
                framing="A structured meditation/breath/movement session using chakra imagery. The imagery is optional; the evidence base concerns slow breathing, mantra, attention and gentle movement, not chakras per se.",
                disclaimer=DISCLAIMER)



# ------------------------------------------------------------------ SVG diagram
_SCN_FILL = {"muladhara": "#B22222", "svadhisthana": "#E34234", "manipura": "#3B4C6B", "anahata": "#C62828", "vishuddha": "#7B5C8E", "ajna": "#F2F2F2", "sahasrara": "#FFFDF5"}
_TEXT_ON = {"manipura": "#FFFFFF", "vishuddha": "#FFFFFF", "muladhara": "#FFFFFF", "anahata": "#FFFFFF", "svadhisthana": "#FFFFFF", "ajna": "#222222", "sahasrara": "#222222"}


def _xml(s: str) -> str:
    return (s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;"))


def _yantra_svg(cid: str, cx: float, cy: float, r: float) -> str:
    st = 'fill="none" stroke="#444" stroke-width="1.6"'
    if cid == "muladhara":      # yellow square
        return f'<rect x="{cx-r:.1f}" y="{cy-r:.1f}" width="{2*r:.1f}" height="{2*r:.1f}" fill="#F4D03F" stroke="#444" stroke-width="1.6"/>'
    if cid == "svadhisthana":   # white crescent
        return (f'<circle cx="{cx}" cy="{cy}" r="{r:.1f}" fill="#FFFFFF" stroke="#444" stroke-width="1.6"/>'
                f'<circle cx="{cx+r*0.35:.1f}" cy="{cy}" r="{r*0.85:.1f}" fill="{_SCN_FILL[cid]}"/>')
    if cid == "manipura":       # red downward triangle
        pts = f"{cx-r:.1f},{cy-r*0.8:.1f} {cx+r:.1f},{cy-r*0.8:.1f} {cx:.1f},{cy+r:.1f}"
        return f'<polygon points="{pts}" fill="#E74C3C" stroke="#444" stroke-width="1.6"/>'
    if cid == "anahata":        # smoky hexagram
        up = f"{cx:.1f},{cy-r:.1f} {cx+r*0.87:.1f},{cy+r*0.5:.1f} {cx-r*0.87:.1f},{cy+r*0.5:.1f}"
        dn = f"{cx:.1f},{cy+r:.1f} {cx+r*0.87:.1f},{cy-r*0.5:.1f} {cx-r*0.87:.1f},{cy-r*0.5:.1f}"
        return f'<polygon points="{up}" fill="#9AA0A6" fill-opacity="0.8" stroke="#444" stroke-width="1.6"/><polygon points="{dn}" fill="#9AA0A6" fill-opacity="0.8" stroke="#444" stroke-width="1.6"/>'
    if cid == "vishuddha":      # white circle in downward triangle
        return (f'<polygon points="{cx-r:.1f},{cy-r*0.8:.1f} {cx+r:.1f},{cy-r*0.8:.1f} {cx:.1f},{cy+r:.1f}" {st}/>'
                f'<circle cx="{cx}" cy="{cy-r*0.1:.1f}" r="{r*0.55:.1f}" fill="#FFFFFF" stroke="#444" stroke-width="1.6"/>')
    if cid == "ajna":           # downward triangle with a dot (liṅga)
        return (f'<polygon points="{cx-r:.1f},{cy-r*0.8:.1f} {cx+r:.1f},{cy-r*0.8:.1f} {cx:.1f},{cy+r:.1f}" fill="#FFFFFF" stroke="#444" stroke-width="1.6"/>'
                f'<circle cx="{cx}" cy="{cy-r*0.15:.1f}" r="{r*0.14:.1f}" fill="#444"/>')
    return (f'<circle cx="{cx}" cy="{cy}" r="{r:.1f}" fill="#FFFFFF" stroke="#444" stroke-width="1.6"/>'  # sahasrara: full moon with triangle
            f'<polygon points="{cx:.1f},{cy-r*0.7:.1f} {cx+r*0.6:.1f},{cy+r*0.45:.1f} {cx-r*0.6:.1f},{cy+r*0.45:.1f}" {st}/>')


def diagram(chakra: str, style: str = "traditional", size: int = 480) -> dict:
    """Schematic SVG of a chakra's lotus: petal count and letters from the SCN, simplified yantra, colours from the chosen layer."""
    if style not in ("traditional", "modern"):
        raise ChakraError("style must be 'traditional' or 'modern'")
    if not 240 <= size <= 1200:
        raise ChakraError("size must be between 240 and 1200")
    c = resolve(chakra)
    t = c["traditional"]
    n_true = t["petals"]
    n_draw = n_true if n_true <= 50 else 50           # the thousand petals are drawn as a single ring of 50 (the 50 letters)
    letters = t["petal_letters_deva"] if n_true <= 50 else [x for x in t["petal_letters_deva"]] or []
    if c["id"] == "sahasrara":
        letters = ["अ", "आ", "इ", "ई", "उ", "ऊ", "ऋ", "ॠ", "ऌ", "ॡ", "ए", "ऐ", "ओ", "औ", "अं", "अः", "क", "ख", "ग", "घ", "ङ", "च", "छ", "ज", "झ", "ञ", "ट", "ठ",
                   "ड", "ढ", "ण", "त", "थ", "द", "ध", "न", "प", "फ", "ब", "भ", "म", "य", "र", "ल", "व", "श", "ष", "स", "ह", "क्ष"]
    fill = _SCN_FILL[c["id"]] if style == "traditional" else c["modern"]["hex"]
    tcol = _TEXT_ON[c["id"]] if style == "traditional" else "#FFFFFF"
    cx = cy = size / 2
    R_out = size * 0.46
    R_pet = R_out * 0.46            # petal centre radius
    pet_len = R_out * 0.50
    pet_w = max(6.0, min(R_out * 0.42, (2 * 3.14159 * R_pet / n_draw) * 0.55))
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {size} {size}" width="{size}" height="{size}" role="img" aria-label="{_xml(c["name"])} lotus ({n_true} petals), schematic">',
             f'<title>{_xml(c["name"])} ({_xml(c["devanagari"])}) - {n_true} petals - {style} colours - schematic</title>',
             f'<rect width="{size}" height="{size}" fill="#FAFAF7"/>']
    import math
    for i in range(n_draw):
        ang = 360.0 * i / n_draw
        parts.append(f'<g transform="rotate({ang:.3f} {cx} {cy})"><ellipse class="petal" cx="{cx}" cy="{cy - R_pet - pet_len * 0.5:.2f}" rx="{pet_w / 2:.2f}" ry="{pet_len / 2:.2f}" fill="{fill}" fill-opacity="0.92" stroke="#333" stroke-width="1"/></g>')
    if n_draw <= 50 and letters:
        fs = max(7.0, min(18.0, pet_w * 0.75))
        for i in range(n_draw):
            ang = math.radians(360.0 * i / n_draw)
            rr = R_pet + pet_len * 0.55
            x, y = cx + rr * math.sin(ang), cy - rr * math.cos(ang)
            parts.append(f'<text class="letter" x="{x:.1f}" y="{y:.1f}" font-size="{fs:.1f}" text-anchor="middle" dominant-baseline="central" fill="{tcol}" font-family="Noto Sans Devanagari, Mangal, serif">{_xml(letters[i % len(letters)])}</text>')
    parts.append(f'<circle cx="{cx}" cy="{cy}" r="{R_pet:.1f}" fill="#FFFFFF" stroke="#333" stroke-width="1.2"/>')
    parts.append(_yantra_svg(c["id"], cx, cy, R_pet * 0.62))
    parts.append(f'<text class="bija" x="{cx}" y="{cy + R_pet * 0.05:.1f}" font-size="{R_pet * 0.42:.1f}" text-anchor="middle" dominant-baseline="central" fill="#111" font-family="Noto Sans Devanagari, Mangal, serif">{_xml(t["bija_deva"])}</text>')
    caption = f'{c["name"]} - {n_true} petals' + (" (50 drawn: one ring of the 50 letters)" if n_true > 50 else "")
    parts.append(f'<text x="{cx}" y="{size - 8}" font-size="13" text-anchor="middle" fill="#333" font-family="sans-serif">{_xml(caption)} - schematic, not to scale</text>')
    parts.append("</svg>")
    return dict(chakra=c["id"], style=style, petals_true=n_true, petals_drawn=n_draw, svg="".join(parts),
                notes=["Schematic: petal count and letters follow the Ṣaṭ-cakra-nirūpaṇa; the yantra is simplified.",
                       "traditional style uses the SCN lotus colours; modern style uses the rainbow palette (a 20th-century convention).",
                       "The thousand petals of Sahasrāra are shown as one ring of fifty (the fifty letters, repeated twenty times in the text)." if n_true > 50 else "All petals shown."])


# ------------------------------------------------------------------ correspondences
def correspondences(topic: str) -> dict:
    t = norm_key(topic)
    if t in ("planets", "planet", "astrology", "graha", "jyotish"):
        return dict(topic="planets", systems=C.PLANET_SYSTEMS, agreement=C.planet_agreement(), note=C.AGREEMENT_NOTE,
                    provenance="modern; absent from the Ṣaṭ-cakra-nirūpaṇa", evidence_grade="X (no empirical support; attributions are conventions)", disclaimer=DISCLAIMER)
    if t in ("frequencies", "frequency", "hz", "solfeggio", "sound", "tuning"):
        return dict(topic="frequencies", tables=C.FREQUENCY_TABLES, note=C.AGREEMENT_NOTE,
                    traditional_sound_link="The classical sound-link is the Sanskrit bīja syllable (laṃ, vaṃ, raṃ, yaṃ, haṃ, oṃ), not a pitch.",
                    provenance="modern, commercial/New-Age", evidence_grade="X (chakra-specific Hz effects are untested/unsupported)", disclaimer=DISCLAIMER)
    if t in ("crystals", "crystal", "stones", "gemstones"):
        return dict(topic="crystals", systems=C.CRYSTAL_SYSTEMS, agreement=C.agreement(C.CRYSTAL_SYSTEMS), note=C.CRYSTAL_NOTE,
                    provenance="modern; absent from the Ṣaṭ-cakra-nirūpaṇa", evidence_grade="X (no evidence that stones affect chakras or health)", disclaimer=DISCLAIMER)
    if t in ("notes", "note", "music", "swara"):
        return dict(topic="notes", systems=C.NOTE_SYSTEMS, note=C.NOTES_NOTE, provenance="modern", evidence_grade="X (no support for chakra-specific pitches)", disclaimer=DISCLAIMER)
    if t in ("oils", "oil", "aromatherapy", "essential_oils", "essential oils"):
        return dict(topic="oils", systems=C.OIL_SYSTEMS, note=C.OILS_NOTE, provenance="modern, single source", evidence_grade="X (no chakra-specific effect shown)", disclaimer=DISCLAIMER)
    raise ChakraError("topic must be one of: planets, frequencies, crystals, notes, oils")


# ------------------------------------------------------------------ topics / primary-text audit
def topics(topic: Optional[str] = None) -> dict:
    if not topic:
        return dict(topics=[dict(id=k, title=v["title"], summary=v["summary"], confidence=v["confidence"]) for k, v in TP.TOPICS.items()])
    k = norm_key(topic).replace(" ", "_")
    if k not in TP.TOPICS:
        close = difflib.get_close_matches(k, list(TP.TOPICS), n=3, cutoff=0.5)
        raise ChakraError(f"unknown topic {topic!r}; options: {list(TP.TOPICS)}" + (f"; did you mean {close}?" if close else ""))
    t = TP.TOPICS[k]
    return dict(id=k, **{x: y for x, y in t.items() if x != "sources"}, sources=[R.format_ref(x) for x in t["sources"]], disclaimer=DISCLAIMER)


def primary_audit(chakra: Optional[str] = None, status: Optional[str] = None) -> dict:
    items = AU.AUDIT
    if chakra:
        cid = resolve(chakra)["id"]
        items = [a for a in items if a["chakra"] in (cid, "all")]
    if status:
        st = status.strip().lower()
        if st not in {"confirmed", "corrected", "commentary", "later"}:
            raise ChakraError("status must be confirmed, corrected, commentary or later")
        items = [a for a in items if a["status"] == st]
    return dict(summary=AU.summary(), items=items, count=len(items))


# ------------------------------------------------------------------ references / safety
def references(key: Optional[str] = None, query: Optional[str] = None, kind: Optional[str] = None) -> dict:
    if key:
        if key not in R.REFERENCES:
            close = difflib.get_close_matches(key, list(R.REFERENCES), n=3)
            raise ChakraError(f"unknown reference key {key!r}; close: {close}")
        r = R.get_ref(key)
        r["citation"] = R.format_ref(key)
        return r
    items = list(R.REFERENCES.items())
    if kind:
        items = [(k, r) for k, r in items if r["kind"] == kind]
    if query:
        qt = content_tokens(query)
        items = [(k, r) for k, r in items if all(t in " ".join(content_tokens(r["title"] + " " + r["authors"] + " " + r.get("note", "") + " " + r["venue"])) for t in qt)]
    return dict(count=len(items), kinds=sorted({r["kind"] for r in R.REFERENCES.values()}),
                references=[dict(key=k, kind=r["kind"], citation=R.format_ref(k), note=r.get("note", ""), verified_doi=bool(r.get("doi"))) for k, r in items])


def safety(topic: Optional[str] = None) -> dict:
    if topic:
        k = norm_key(topic).replace(" ", "_")
        if k not in P.SAFETY:
            raise ChakraError(f"topic must be one of {sorted(P.SAFETY)}")
        return dict(topic=k, guidance=P.SAFETY[k])
    return dict(guidance=P.SAFETY, note=P.CONTEXT_NOTE)


def about() -> dict:
    return dict(
        name="chakra", version=ENGINE_VERSION,
        coverage=dict(chakras=len(D.CHAKRAS), traditions=len(T.OTHER_TRADITIONS), timeline_events=len(H.TIMELINE), glossary_terms=len(H.GLOSSARY),
                      myths=len(H.MYTHS), topics=len(TP.TOPICS), primary_text_checks=len(AU.AUDIT), planet_systems_compared=len(C.PLANET_SYSTEMS), evidence_items=len(EV.EVIDENCE), references=len(R.REFERENCES),
                      references_with_verified_doi=sum(1 for r in R.REFERENCES.values() if r.get("doi"))),
        method=("Classical statements come from the Ṣaṭ-cakra-nirūpaṇa (Avalon 1919 translation with Kālīcaraṇa's commentary), Haṭha texts and academic scholarship; "
                "modern-layer claims are labelled. DOIs in the bibliography are machine-checked against Crossref by test/verify_refs.py."),
        principles=["traditional vs modern layers are never merged", "every empirical claim carries an evidence grade", "variants and disagreements are shown, not hidden",
                    "no diagnosis, no medical advice, no 'chakra reading' of the user"],
        disclaimer=DISCLAIMER)
