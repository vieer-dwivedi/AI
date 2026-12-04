"""Computation tools: mantra analysis, japa and purascharana planning, tara-bala, Nitya lookup, varna lookup, purpose search."""
from __future__ import annotations

import math
import re

import tantra_sanskrit as sk
from tantra_core import fold, get_kb, loose
from tdata.nakshatras import NAKSHATRAS, TARAS

# ----------------------------------------------------------------- helpers
OM_WORDS = {"oṃ", "om", "auṃ", "aum"}
NAMAH_WORDS = {"namaḥ", "namo", "nama"}
TERMINALS_MASC = {"hūṃ", "phaṭ", "huṃ"}
TERMINALS_FEM = {"svāhā", "vauṣaṭ", "thaṃ", "ṭhaḥ"}
TERMINALS_NEUT = {"namaḥ"}


def _norm_word(w: str) -> str:
    return w.lower().strip()


def classify_count(n: int) -> str:
    if n == 1:
        return "ekakshara / pinda (1 syllable)"
    if n == 2:
        return "kartari (2 syllables)"
    if 3 <= n <= 9:
        return "bija-class (3-9 syllables)"
    if 10 <= n <= 20:
        return "mantra-class (10-20 syllables)"
    if n > 20:
        return "mala-mantra (21 or more syllables)"
    return "empty"


def traditional_name(n: int) -> str | None:
    names = {5: "Pañcākṣara (5 syllables)", 6: "Ṣaḍakṣara (6)", 7: "Saptākṣara (7)", 8: "Aṣṭākṣara (8)", 9: "Navākṣara (9)", 10: "Daśākṣara (10)", 12: "Dvādaśākṣara (12)", 15: "Pañcadaśākṣara (15)", 16: "Ṣoḍaśākṣara (16)",
             18: "Aṣṭādaśākṣara (18)", 22: "Dvāviṃśatyakṣara (22)", 24: "Caturviṃśatyakṣara (24)", 36: "Ṣaṭtriṃśadakṣara (36)", 108: "Aṣṭottaraśatākṣara (108)"}
    return names.get(n)


def _bija_index() -> dict[str, list[str]]:
    kb = get_kb()
    idx: dict[str, list[str]] = {}
    for e in kb.by_cat.get("bija", []):
        syl = e.get("syllable")
        if not syl:
            continue
        for part in syl.split():
            idx.setdefault(fold(part), []).append(e["id"])
    return idx


def known_mantra_matches(iast: str, limit: int = 5) -> list[dict]:
    kb = get_kb()
    key = re.sub(r"[^a-z ]", "", fold(iast)).strip()
    key = re.sub(r"\s+", " ", key)
    out = []
    for e in kb.by_cat.get("mantra", []):
        t = e.get("iast") or ""
        k2 = re.sub(r"\s+", " ", re.sub(r"[^a-z ]", "", fold(t))).strip()
        if not k2:
            continue
        if k2 == key:
            out.append({"id": e["id"], "title": e["title"], "match": "exact"})
        elif len(key) > 8 and (key in k2 or k2 in key):
            out.append({"id": e["id"], "title": e["title"], "match": "partial"})
    out.sort(key=lambda d: d["match"] != "exact")
    return out[:limit]


# ----------------------------------------------------------------- analyze
def analyze_mantra(text: str, scheme: str = "auto") -> dict:
    iast, detected = sk.to_iast(text, scheme)
    # normalise Om
    words_raw = sk.words_of(iast)
    words = sk.analyze_syllables(iast)
    total_all = sum(w["count"] for w in words)
    om_syl = sum(w["count"] for w in words if _norm_word(w["word"]) in OM_WORDS)
    namah_syl = sum(w["count"] for w in words if _norm_word(w["word"]) in NAMAH_WORDS)
    n_no_om = total_all - om_syl
    n_core = n_no_om - namah_syl
    weights = "".join(w["weights"] for w in words)
    matras = sum(w["matras"] for w in words)

    last = _norm_word(words_raw[-1]) if words_raw else ""
    if last in TERMINALS_MASC:
        gender = "masculine (pumsa) — ends in hūṃ/phaṭ (Woodroffe's rule)"
    elif last in TERMINALS_FEM:
        gender = "feminine (stri / vidya) — ends in svāhā/vauṣaṭ (Woodroffe's rule)"
    elif last in TERMINALS_NEUT:
        gender = "neuter (napumsaka) — ends in namaḥ (Woodroffe's rule)"
    else:
        gender = "unclassified by terminal formula (no hūṃ/phaṭ/svāhā/namaḥ ending)"

    bidx = _bija_index()
    found: dict[str, dict] = {}
    for w in words:
        wl = fold(w["word"])
        cands = [(w["word"], wl)] + [(s, fold(s)) for s in w["syllables"]]
        for orig, key in cands:
            if key in bidx:
                d = found.setdefault(key, {"syllable": orig, "count": 0, "entries": bidx[key]})
                d["count"] += 1
    # a word and its single syllable would double count; dedupe by word-level
    for w in words:
        if len(w["syllables"]) == 1:
            k = fold(w["word"])
            if k in found:
                found[k]["count"] = max(1, found[k]["count"] - 1)

    phon = sk.phoneme_sequence(iast)
    info = sk.letter_info()
    by_class: dict[str, int] = {}
    by_sthana: dict[str, int] = {}
    for ph in phon:
        if ph in info:
            by_class[info[ph]["class"]] = by_class.get(info[ph]["class"], 0) + 1
            by_sthana[info[ph]["sthana"]] = by_sthana.get(info[ph]["sthana"], 0) + 1

    return {
        "input": text, "detected_scheme": detected, "iast": iast, "devanagari": sk.iast_to_deva(iast), "hk": sk.iast_to_hk(iast), "itrans": sk.iast_to_itrans(iast),
        "words": [{"word": w["word"], "syllables": w["syllables"], "weights": w["weights"], "count": w["count"], "matras": w["matras"]} for w in words],
        "syllable_counts": {"all_syllables": total_all, "without_pranava": n_no_om, "without_pranava_and_namah": n_core},
        "class_by_length": classify_count(n_no_om),
        "traditional_names_by_length": {"counting_all_syllables": traditional_name(total_all), "counting_without_pranava": traditional_name(n_no_om)},
        "gender_by_ending": gender,
        "has_pranava": om_syl > 0,
        "bijas_found": [{"syllable": v["syllable"], "occurrences": v["count"], "entry_ids": v["entries"]} for v in found.values()],
        "meter_weights": weights, "total_matras": matras,
        "phoneme_classes": by_class, "places_of_articulation": by_sthana,
        "known_mantra_matches": known_mantra_matches(iast),
        "purascharana_japa_target": {"all_syllables": total_all * 100000, "without_pranava": n_no_om * 100000, "without_pranava_and_namah": n_core * 100000},
        "notes": ["Syllable = orthographic akshara (consonant cluster + vowel + optional ṃ/ḥ).", "Counting conventions for purascharana differ by school; three counts are given.",
                  "Informal Roman input is converted with a small lexicon; use IAST/Devanagari for precision (s/ś/ṣ and t/ṭ cannot be told apart in plain Roman).",
                  "Gender and length classes are traditional conventions, not linguistic categories."],
    }


# ----------------------------------------------------------------- japa
def _resolve_count(mantra_text: str | None, syllables: int | None, counting: str) -> tuple[int, dict | None]:
    if syllables:
        return int(syllables), None
    if not mantra_text:
        raise ValueError("provide mantra_text or syllables")
    a = analyze_mantra(mantra_text)
    key = {"all": "all_syllables", "no_om": "without_pranava", "no_om_namah": "without_pranava_and_namah"}.get(counting)
    if not key:
        raise ValueError("counting must be one of: all, no_om, no_om_namah")
    return a["syllable_counts"][key], a


def japa_calculator(target_repetitions: int, beads: int = 108, effective_per_mala: int | None = None, malas_per_day: float | None = None,
                    minutes_per_day: float | None = None, seconds_per_repetition: float | None = None, mantra_text: str | None = None) -> dict:
    if target_repetitions <= 0:
        raise ValueError("target_repetitions must be positive")
    eff = effective_per_mala or beads
    spr = seconds_per_repetition
    if spr is None and mantra_text:
        a = analyze_mantra(mantra_text)
        spr = max(1.5, a["syllable_counts"]["without_pranava"] * 0.45 + 0.8)
    spr = spr or 4.0
    minutes_per_mala = spr * eff / 60.0
    total_malas = math.ceil(target_repetitions / eff)
    out: dict = {"target_repetitions": target_repetitions, "beads_on_mala": beads, "counted_per_mala": eff,
                 "malas_needed": total_malas, "malas_needed_if_100_counted": math.ceil(target_repetitions / 100), "malas_needed_if_108_counted": math.ceil(target_repetitions / 108),
                 "seconds_per_repetition": round(spr, 2), "minutes_per_mala": round(minutes_per_mala, 1),
                 "total_hours": round(total_malas * minutes_per_mala / 60, 1)}
    if malas_per_day:
        days = math.ceil(total_malas / malas_per_day)
        out.update({"malas_per_day": malas_per_day, "days_needed": days, "minutes_per_day": round(malas_per_day * minutes_per_mala, 1)})
    elif minutes_per_day:
        mpd = minutes_per_day / minutes_per_mala
        out.update({"minutes_per_day": minutes_per_day, "malas_per_day": round(mpd, 2), "days_needed": math.ceil(total_malas / max(mpd, 1e-9))})
    out["notes"] = ["Classical rule: 100 counted per 108-bead mala (8 beads for lapses); many practitioners count 108.", "Time per repetition is an estimate unless you supply seconds_per_repetition."]
    return out


def purascharana_plan(mantra_text: str | None = None, syllables: int | None = None, counting: str = "no_om", malas_per_day: float | None = None, days: int | None = None,
                      effective_per_mala: int = 108) -> dict:
    n, analysis = _resolve_count(mantra_text, syllables, counting)
    if n <= 0:
        raise ValueError("syllable count must be positive")
    japa = n * 100000
    homa = math.ceil(japa / 10)
    tarpana = math.ceil(homa / 10)
    marjana = math.ceil(tarpana / 10)
    bhojana = math.ceil(marjana / 10)
    plan = {"syllables_counted": n, "counting_convention": counting,
            "limbs": {"japa": japa, "homa_oblations": homa, "tarpana": tarpana, "marjana": marjana, "brahmana_bhojana_persons_or_units": bhojana},
            "rule": "1 lakh (100,000) japa per syllable; homa = 1/10 of japa; tarpana = 1/10 of homa; marjana = 1/10 of tarpana; bhojana = 1/10 of marjana (Mantra Mahodadhi/Tantra manuals).",
            "mala_rounds_for_japa": math.ceil(japa / effective_per_mala)}
    if days:
        plan["daily_japa_needed"] = math.ceil(japa / days)
        plan["daily_malas_needed"] = round(plan["daily_japa_needed"] / effective_per_mala, 1)
    if malas_per_day:
        plan["days_needed"] = math.ceil(plan["mala_rounds_for_japa"] / malas_per_day)
    plan["substitution_note"] = "If homa and the other limbs cannot be performed, texts and teachers prescribe extra japa; the multiplier varies by school (commonly cited between 10% and 40% extra per omitted limb)."
    plan["caution"] = "Purascharana is traditionally undertaken after initiation and under a guru's guidance, with vows regarding diet, conduct and timing. This calculator only does arithmetic."
    if analysis:
        plan["mantra_iast"] = analysis["iast"]
    return plan


# ----------------------------------------------------------------- tara bala
def _short_vowel(v: str) -> str:
    return {"ā": "a", "ī": "i", "ū": "u", "ṝ": "ṛ", "ḹ": "ḷ"}.get(v, v)


def nakshatra_for_syllable(syl: str) -> list[dict]:
    """Return candidate nakshatras (index, name, exact flag) for an initial syllable (IAST)."""
    toks = sk.tokenize_iast(syl)
    cons = [v for k, v in toks if k == "C"]
    vow = [v for k, v in toks if k == "V"]
    c = cons[0] if cons else ""
    v = _short_vowel(vow[0]) if vow else ""
    exact, partial = [], []
    for i, (n_iast, n_plain, lord, sylls) in enumerate(NAKSHATRAS):
        for s in sylls:
            st = sk.tokenize_iast(s)
            sc = [x for k, x in st if k == "C"]
            sv = [_short_vowel(x) for k, x in st if k == "V"]
            sc0, sv0 = (sc[0] if sc else ""), (sv[0] if sv else "")
            if sc0 == c and sv0 == v:
                exact.append({"index": i, "name": n_iast, "matched_syllable": s, "match": "exact"})
            elif sc0 == c and c:
                partial.append({"index": i, "name": n_iast, "matched_syllable": s, "match": "consonant-only"})
    return exact or partial


def _find_nakshatra_by_name(q: str) -> int | None:
    k = loose(q)
    for i, (n_iast, n_plain, lord, _) in enumerate(NAKSHATRAS):
        if loose(n_iast) == k or loose(n_plain) == k:
            return i
    return None


def tara_bala(person: str, mantra_text: str) -> dict:
    """person: a nakshatra name (e.g. 'Rohini') or a name whose first syllable decides the nakshatra."""
    pi = _find_nakshatra_by_name(person)
    p_source = "nakshatra name"
    p_cands = []
    if pi is None:
        iast, _ = sk.to_iast(person, "auto")
        ws = sk.analyze_syllables(iast)
        if not ws:
            raise ValueError("could not read the name")
        first = ws[0]["syllables"][0]
        p_cands = nakshatra_for_syllable(first)
        if not p_cands:
            raise ValueError(f"no nakshatra found for the name syllable '{first}'")
        pi = p_cands[0]["index"]
        p_source = f"first syllable of name ('{first}')"
    a = analyze_mantra(mantra_text)
    words = [w for w in a["words"] if _norm_word(w["word"]) not in OM_WORDS]
    if not words:
        raise ValueError("mantra has no syllables besides Om")
    first_syl = words[0]["syllables"][0]
    m_cands = nakshatra_for_syllable(first_syl)
    if not m_cands:
        raise ValueError(f"no nakshatra found for the mantra's first syllable '{first_syl}'")
    mi = m_cands[0]["index"]
    count = ((mi - pi) % 27) + 1
    tara_no = ((count - 1) % 9) + 1
    t = TARAS[tara_no - 1]
    return {"person_nakshatra": NAKSHATRAS[pi][0], "person_source": p_source, "person_candidates": p_cands,
            "mantra_first_syllable": first_syl, "mantra_nakshatra": NAKSHATRAS[mi][0], "mantra_candidates": m_cands,
            "count_inclusive": count, "tara_number": tara_no, "tara_name": t[1], "quality": t[2], "traditionally_favourable": t[3],
            "caution": "Tara-bala is one traditional heuristic used in some lineages for choosing mantras; it has no scientific basis and is not a medical or psychological assessment. Many gurus choose mantras without it.",
            "ambiguity_note": "If several nakshatras match the syllable (consonant-only matches), the first is used; check the candidates." if len(m_cands) > 1 or len(p_cands) > 1 else None}


# ----------------------------------------------------------------- nitya
NITYAS = ["Kameshvari", "Bhagamalini", "Nityaklinna", "Bherunda", "Vahnivasini", "Mahavajreshvari", "Shivaduti", "Tvarita", "Kulasundari", "Nitya", "Nilapataka", "Vijaya", "Sarvamangala", "Jvalamalini", "Chitra"]


def nitya_for_tithi(tithi: int, paksha: str = "shukla") -> dict:
    if not 1 <= tithi <= 15:
        raise ValueError("tithi must be 1..15")
    p = paksha.strip().lower()
    if p.startswith("s"):
        return {"tithi": tithi, "paksha": "shukla", "nitya": NITYAS[tithi - 1], "confidence": "variant (standard Shukla sequence from the Nityashodashikarnava tradition)"}
    if p.startswith("k"):
        if tithi == 15:
            return {"tithi": 15, "paksha": "krishna (Amavasya)", "nitya": "Lalita / Maha Tripurasundari (the 16th Nitya, the invisible 'amakala')", "confidence": "traditional"}
        return {"tithi": tithi, "paksha": "krishna", "nitya": NITYAS[15 - tithi], "confidence": "uncertain (reversed order assumed; sources differ)"}
    raise ValueError("paksha must be 'shukla' or 'krishna'")


# ----------------------------------------------------------------- varna
_CHAKRA_LETTERS = {
    "Muladhara (4 petals)": ["v", "ś", "ṣ", "s"], "Svadhisthana (6 petals)": ["b", "bh", "m", "y", "r", "l"], "Manipura (10 petals)": ["ḍ", "ḍh", "ṇ", "t", "th", "d", "dh", "n", "p", "ph"],
    "Anahata (12 petals)": ["k", "kh", "g", "gh", "ṅ", "c", "ch", "j", "jh", "ñ", "ṭ", "ṭh"], "Vishuddha (16 petals)": ["a", "ā", "i", "ī", "u", "ū", "ṛ", "ṝ", "ḷ", "ḹ", "e", "ai", "o", "au", "ṃ", "ḥ"], "Ajna (2 petals)": ["h", "kṣ"],
}
_TATTVA_VARGA = {
    "k": "Prithvi (earth)", "kh": "Jala (water)", "g": "Agni (fire)", "gh": "Vayu (air)", "ṅ": "Akasha (ether)",
    "c": "Gandha tanmatra (smell)", "ch": "Rasa tanmatra (taste)", "j": "Rupa tanmatra (form)", "jh": "Sparsha tanmatra (touch)", "ñ": "Shabda tanmatra (sound)",
    "ṭ": "Ghrana (nose)", "ṭh": "Rasana (tongue)", "ḍ": "Chakshus (eye)", "ḍh": "Tvak (skin)", "ṇ": "Shrotra (ear)",
    "t": "Payu (excretion)", "th": "Upastha (generation)", "d": "Pada (feet)", "dh": "Pani (hands)", "n": "Vak (speech)",
    "p": "Manas (mind)", "ph": "Ahamkara (ego)", "b": "Buddhi (intellect)", "bh": "Prakriti (nature)", "m": "Purusha (spirit)",
}


def varna_info(letter: str) -> dict:
    iast, _ = sk.to_iast(letter.strip(), "auto")
    iast = iast.lower().strip()
    iast = {"ksh": "kṣ", "ksha": "kṣ", "kṣa": "kṣ"}.get(iast, iast)
    # strip trailing inherent a from consonant+a (e.g. 'ka' -> 'k')
    info = sk.letter_info()
    if iast not in info and iast.endswith("a") and iast[:-1] in info and iast not in ("a",):
        iast = iast[:-1]
    if iast not in info:
        raise ValueError(f"'{letter}' is not a recognised Sanskrit letter")
    d = dict(info[iast])
    d["letter_iast"] = iast
    chakras = [c for c, ls in _CHAKRA_LETTERS.items() if iast in ls]
    d["chakra_petal"] = chakras[0] if chakras else None
    if iast in _TATTVA_VARGA:
        d["tattva_correspondence"] = _TATTVA_VARGA[iast] + " (Kashmiri/Tantric kadi-manta scheme; internal order varies by text)"
    d["hk"] = sk.iast_to_hk(iast)
    return d


def matrika_chart() -> list[dict]:
    info = sk.letter_info()
    rows = []
    for k, v in info.items():
        r = {"letter": k, "devanagari": v["devanagari"], "class": v["class"], "sthana": v["sthana"]}
        ch = [c for c, ls in _CHAKRA_LETTERS.items() if k in ls]
        r["chakra"] = ch[0] if ch else None
        rows.append(r)
    return rows


# ----------------------------------------------------------------- purposes
PURPOSES = {
    "obstacles": ("Removal of obstacles / new beginnings", ["ganapati-mantra", "deity-gayatris"], ["gam-bija", "glaum-bija"], ["ganapati"]),
    "learning": ("Learning, speech, arts, memory", ["sarasvati-bija-mantra", "dakshinamurti-mantra", "manjushri-mantra", "gayatri-mantra"], ["aim-bija", "dhih-bija"], ["sarasvati-goddess", "dakshinamurti", "manjushri"]),
    "health": ("Health, healing, long life", ["mahamrityunjaya-mantra", "dhanvantari-mantra", "medicine-buddha-mantra"], ["jum-sah-bija", "hraum-bija"], ["mahamrityunjaya-shiva", "medicine-buddha"]),
    "protection": ("Protection and courage", ["narasimha-mantra", "hanuman-mantra", "navarna-mantra"], ["kshraum-bija", "dum-bija", "haum-bija"], ["narasimha", "hanuman", "durga", "pratyangira", "sudarshana"]),
    "prosperity": ("Prosperity and auspiciousness", ["lakshmi-mantra"], ["shrim-bija"], ["lakshmi-goddess", "kamala-mahavidya"]),
    "devotion": ("Devotion, liberation, spiritual growth", ["namah-shivaya", "narayana-ashtakshara", "dvadashakshara-vasudeva", "gayatri-mantra", "soham-hamsa", "rama-taraka"], ["pranava-om"], ["shiva-panchavaktra", "nataraja"]),
    "peace": ("Peace and calm", ["shanti-mantras", "gayatri-mantra"], ["pranava-om"], []),
    "compassion": ("Compassion and refuge (Buddhist)", ["om-mani-padme-hum", "om-tare-mantra", "heart-sutra-mantra", "medicine-buddha-mantra"], ["hrih-bija", "tam-bija"], ["avalokiteshvara", "tara-buddhist"]),
    "purification": ("Purification of karma (Buddhist)", ["hundred-syllable-mantra", "om-ah-hum"], [], ["vajrasattva"]),
    "transformation": ("Transformation, fearlessness (initiation-based)", ["dakshinakali-mantra", "tara-mantra"], ["krim-bija", "strim-bija"], ["kali-mahavidya", "tara-mahavidya", "bhairava"]),
    "srividya": ("Srividya (initiation-based)", ["bala-tripura-mantra", "panchadashi-mantra", "shodashi-mantra"], ["sauh-bija", "aim-bija", "klim-bija", "hrim-bija"], ["shodashi-mahavidya", "sri-yantra"]),
    "planets": ("Planetary pacification (Jyotisha)", ["navagraha-mantras"], [], ["surya"]),
    "guru": ("Honouring the teacher", ["guru-mantra-stotra", "vajra-guru-mantra"], [], ["guru-role"]),
}
_SYN = {"obstacle": "obstacles", "vighna": "obstacles", "beginnings": "obstacles", "knowledge": "learning", "study": "learning", "education": "learning", "exam": "learning", "speech": "learning", "wisdom": "learning", "arts": "learning",
        "healing": "health", "disease": "health", "longevity": "health", "illness": "health", "wealth": "prosperity", "money": "prosperity", "abundance": "prosperity", "fortune": "prosperity", "luck": "prosperity",
        "fear": "protection", "safety": "protection", "courage": "protection", "protect": "protection", "liberation": "devotion", "moksha": "devotion", "bhakti": "devotion", "meditation": "devotion", "spiritual": "devotion",
        "calm": "peace", "anxiety": "peace", "stress": "peace", "karma": "purification", "cleansing": "purification", "grahas": "planets", "planet": "planets", "saturn": "planets", "navagraha": "planets",
        "teacher": "guru", "love": "compassion", "mercy": "compassion", "refuge": "compassion", "transform": "transformation", "death": "transformation", "kundalini": "transformation", "lalita": "srividya", "tripura": "srividya"}
_BLOCKED = ("vashikarana", "vashikaran", "marana", "uccatana", "uchatan", "vidveshana", "control someone", "make him", "make her", "attract him", "attract her", "harm", "enemy", "curse", "black magic", "destroy", "revenge", "bewitch", "love spell", "binding spell")


def find_mantras_for_purpose(purpose: str) -> dict:
    p = purpose.strip().lower()
    if any(b in p for b in _BLOCKED):
        return {"blocked": True, "message": ("This server documents peaceful, protective and spiritual uses of mantra and does not provide mantras or procedures for controlling, harming or coercing others. "
                                             "See sat-karma-shatkarma and mantra-misuse-ethics for the historical and ethical context. If you are in conflict or distress, a counsellor, mediator or legal advisor is the right resource."),
                "alternatives": ["peace", "protection", "health"]}
    keys = []
    for tok in re.findall(r"[a-z]+", p):
        if tok in PURPOSES:
            keys.append(tok)
        elif tok in _SYN:
            keys.append(_SYN[tok])
    keys = list(dict.fromkeys(keys))
    if not keys:
        kb = get_kb()
        res = kb.search(p, cat="mantra", limit=5)
        return {"blocked": False, "matched_purposes": [], "fallback_search": [{"id": e["id"], "title": e["title"]} for _, e in res], "available_purposes": sorted(PURPOSES)}
    out = []
    kb = get_kb()
    for k in keys:
        label, mantras, bijas, deities = PURPOSES[k]
        out.append({"purpose": k, "label": label, "mantras": [{"id": m, "title": kb.by_id[m]["title"]} for m in mantras if m in kb.by_id],
                    "bijas": [{"id": b, "title": kb.by_id[b]["title"]} for b in bijas if b in kb.by_id], "deities_or_topics": [{"id": d, "title": kb.by_id[d]["title"]} for d in deities if d in kb.by_id]})
    return {"blocked": False, "matched_purposes": out, "disclaimer": "Traditional associations only; outcomes are not guaranteed. Tantric mantras are traditionally received from a guru. This is not medical, legal or financial advice."}
