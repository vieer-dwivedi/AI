"""Rule engines for the Swapna Shastra MCP: timing, fruitfulness, dream-type and dosha heuristics, Tajika themes.

Everything here is deterministic. Each rule names the classical source it implements. Heuristics (text-based
guesses) are labelled as such in their output.
"""

from __future__ import annotations

import datetime as _dt
import re
from typing import Optional

from sw_core import content_tokens, normalize

DEFAULT_SUNSET = "18:00"
DEFAULT_SUNRISE = "06:00"
DAWN_MINUTES = 96  # modelling convention, see topic night_division_method

# delays as stated by each text; days are approximations used only to give a date window ('within')
WATCH_RESULTS = {
    1: {"label": "first watch", "agni": "within a year", "bvp": "within a year", "charaka": "small degree of fulfilment unless the dreamer stays awake after it, in which case it is fulfilled immediately", "days": {"agni": 365, "bvp": 365}},
    2: {"label": "second watch", "agni": "within six months", "bvp": "within eight months", "charaka": None, "days": {"agni": 182, "bvp": 243}},
    3: {"label": "third watch", "agni": "within three months", "bvp": "within three months", "charaka": None, "days": {"agni": 91, "bvp": 91}},
    4: {"label": "fourth watch", "agni": "within a fortnight", "bvp": "within a fortnight", "charaka": None, "days": {"agni": 15, "bvp": 15}},
}
DAWN_RESULT = {"label": "dawn / sunrise", "agni": "within ten days", "bvp": "within ten days; immediate if the dreamer wakes after it", "padma": "the best dream is seen at sunrise; a morning dream means something good will happen", "days": {"agni": 10, "bvp": 10}}


class EngineError(ValueError):
    pass


# --------------------------------------------------------------------------------------------------
# time helpers
# --------------------------------------------------------------------------------------------------
def parse_clock(value: str) -> int:
    """'HH:MM', 'H:MM am/pm', 'HHMM' -> minutes after midnight."""
    s = (value or "").strip().lower().replace(".", ":")
    m = re.fullmatch(r"(\d{1,2})(?::?(\d{2}))?\s*(am|pm)?", s)
    if not m:
        raise EngineError(f"cannot read the time {value!r}; use HH:MM (24 h) or '6:30 am'")
    h, mi, ap = int(m.group(1)), int(m.group(2) or 0), m.group(3)
    if ap:
        if not 1 <= h <= 12:
            raise EngineError(f"bad hour in {value!r}")
        h = h % 12 + (12 if ap == "pm" else 0)
    if not (0 <= h <= 23 and 0 <= mi <= 59):
        raise EngineError(f"time out of range: {value!r}")
    return h * 60 + mi


def fmt_clock(minutes: int) -> str:
    minutes %= 1440
    return f"{minutes // 60:02d}:{minutes % 60:02d}"


def _parse_date(value: Optional[str]) -> Optional[_dt.date]:
    if not value:
        return None
    try:
        return _dt.date.fromisoformat(value.strip()[:10])
    except ValueError as exc:
        raise EngineError(f"bad date {value!r}; use YYYY-MM-DD") from exc


def dream_timing(local_time: str, sunrise: str = DEFAULT_SUNRISE, sunset: str = DEFAULT_SUNSET,
                 dream_date: Optional[str] = None, woke_up_after: Optional[bool] = None,
                 slept_again: Optional[bool] = None) -> dict:
    """Which watch of the night a dream fell in and what each text says about when it bears fruit."""
    t, sr, ss = parse_clock(local_time), parse_clock(sunrise), parse_clock(sunset)
    night = (sr - ss) % 1440
    if night < 240 or night > 1200:
        raise EngineError(f"sunset {sunset} to sunrise {sunrise} is not a plausible night ({night} minutes)")
    since = (t - ss) % 1440
    out: dict = {
        "input": {"local_time": fmt_clock(t), "sunset": fmt_clock(ss), "sunrise": fmt_clock(sr), "night_minutes": night},
        "convention": "Night = sunset to next sunrise, divided into four equal watches; dawn = the last 96 minutes before sunrise (a modelling choice).",
    }
    if since >= night:
        out["period"] = "daytime"
        out["result"] = {"classical": "A dream in a daytime nap is classed as fruitless (Charaka, Indriyasthana 5.44)."}
        out["source_keys"] = ["charaka"]
        return out
    watch_len = night / 4
    watch = min(4, int(since // watch_len) + 1)
    is_dawn = since >= night - DAWN_MINUTES
    brahma_start, brahma_end = fmt_clock(sr - 96), fmt_clock(sr - 48)
    out["watch"] = watch
    out["watch_window"] = {"from": fmt_clock(ss + int(watch_len * (watch - 1))), "to": fmt_clock(ss + int(watch_len * watch))}
    out["is_dawn_dream"] = is_dawn
    out["in_brahma_muhurta"] = (sr - 96) % 1440 <= t % 1440 < (sr - 48) % 1440 if (sr - 96) >= 0 else False
    out["brahma_muhurta_window"] = f"{brahma_start}-{brahma_end}"
    base = DAWN_RESULT if is_dawn else WATCH_RESULTS[watch]
    out["result"] = {k: v for k, v in base.items() if k not in ("days",) and v}
    out["notes"] = []
    if is_dawn and watch != 4:
        out["notes"].append("A dawn dream also falls in the last watch; the texts give the dawn rule the shorter delay.")
    if watch == 2:
        out["notes"].append("The Agni Purana says six months and the Brahmavaivarta eight months for this watch; the texts disagree.")
    out["notes"].append("These are traditional claims about delay, not predictions. See the topic 'prahar_timing'.")
    sleep_rules = []
    if slept_again is True:
        sleep_rules.append("Slept again: after a GOOD dream this reportedly spoils it (Agni 229 v.19; Charaka 5.45; Brahmavaivarta 9); after a BAD dream it is advised (Agni 15; Brahmavaivarta; Sushruta).")
    if woke_up_after is True and (is_dawn or watch == 4):
        sleep_rules.append("Woke up straight after an early-morning dream: the Brahmavaivarta says the result is immediate.")
    if woke_up_after is True and watch == 1:
        sleep_rules.append("Charaka 5.45: a first-watch dream has little fulfilment unless the dreamer stays awake after it, in which case it is fulfilled immediately and with great consequences.")
    if sleep_rules:
        out["sleep_rules"] = sleep_rules
    d = _parse_date(dream_date)
    if d is not None:
        # a dream after midnight belongs to the previous evening's night; the window starts from the actual date
        days = base["days"]
        win = {}
        for key, n in days.items():
            win[key] = (d + _dt.timedelta(days=n)).isoformat()
        out["window_ends_on_or_before"] = win
        out["window_note"] = "Dates are the upper bound of the 'within X' phrases using 30-day months; they are offered for reflection, not for prediction."
    out["source_keys"] = ["agni", "bvp", "charaka", "padma"]
    return out


# --------------------------------------------------------------------------------------------------
# fruitfulness (which dreams count)
# --------------------------------------------------------------------------------------------------
SEVEN_TYPES = ("drishta", "shruta", "anubhuta", "prarthita", "kalpita", "bhavika", "doshaja")
FRUITLESS_TYPES = SEVEN_TYPES[:5]


def assess_fruitfulness(dream_type: Optional[str] = None, daytime_nap: bool = False, too_short: bool = False,
                        too_long: bool = False, anxious_or_ill: bool = False, forgotten_or_reconstructed: bool = False,
                        premeditated_daytime_thought: bool = False, matches_own_temperament: bool = False,
                        followed_by_auspicious_dream: bool = False, dream_was_inauspicious: Optional[bool] = None,
                        slept_again_after_good_dream: bool = False, told_someone_same_night: bool = False,
                        hungry_or_heavy_meal: bool = False, mind_full_of_day_events: bool = False) -> dict:
    """Apply the classical filters for 'ineffectual' dreams. Returns the rules that fired, each with its source."""
    rules: list[dict] = []

    def fire(rule: str, src: str, text: str, strength: str = "classical") -> None:
        rules.append({"rule": rule, "source": src, "text": text, "kind": strength})

    if dream_type:
        dt = dream_type.strip().lower()
        if dt not in SEVEN_TYPES:
            raise EngineError(f"dream_type must be one of {', '.join(SEVEN_TYPES)}")
        if dt in FRUITLESS_TYPES:
            fire("first five types are fruitless", "charaka", f"Charaka (Indriyasthana 5.44): the first five of the seven kinds (seen, heard, experienced, desired, imagined) are fruitless; this dream is '{dt}'.")
    if daytime_nap:
        fire("day-sleep", "charaka", "Charaka 5.44: dreams born of day-sleep are fruitless.")
    if too_short or too_long:
        fire("too short or too long", "charaka", "Charaka 5.44: dreams that are too short or too long are fruitless.")
    if anxious_or_ill:
        fire("anxious or sick dreamer", "bvp", "Brahmavaivarta (7-8): a dream seen by a person mentally anxious or physically sick, or frightened, becomes futile.")
    if premeditated_daytime_thought or mind_full_of_day_events:
        fire("outcome of premeditated thought", "sushruta", "Sushruta 29: a dream that is the outcome of premeditated thought, like a daytime dream, is ineffectual. (In modern terms: day residue, the continuity hypothesis.)")
    if forgotten_or_reconstructed:
        fire("forgotten dream", "sushruta", "Sushruta 29: a dream that has been forgotten is ineffectual. A dream you only half-remember or have reconstructed carries no classical weight.")
    if matches_own_temperament:
        fire("matches the dreamer's own temperament", "sushruta", "Sushruta 29: a dream that agrees with the dreamer's bodily temperament (for a vataja person, scaling the heavens; for a pittaja person, fire, lightning, a meteor-fall; for a kaphaja person, reservoirs of water) is ineffectual. Padma Purana 120 gives the same pairs.")
    if followed_by_auspicious_dream and dream_was_inauspicious is not False:
        fire("followed by an auspicious dream", "charaka", "Charaka 5.46, Sushruta 29, Agni 229: if an inauspicious dream is followed by an auspicious one the same night, the later dream decides and the result is good.")
    if slept_again_after_good_dream:
        fire("slept again after a good dream", "agni", "Agni 229 v.19, Charaka 5.45 and Brahmavaivarta 9: sleeping again after a good dream spoils it. (After a BAD dream, sleeping again is advised.)")
    if told_someone_same_night:
        fire("told someone the same night", "bvp", "Brahmavaivarta 9: a dream is futile if the dreamer discloses it to someone during the same night.")
    notes: list[str] = []
    if hungry_or_heavy_meal:
        notes.append("Hunger, thirst or a heavy meal: not a stated classical rule, but a body-state dream; Charaka's types 'experienced' (anubhuta) and 'desired' (prarthita) cover the same ground and are fruitless, and modern research expects body state to shape content.")
    hard = [r for r in rules if r["rule"] != "slept again after a good dream" and r["rule"] != "told someone the same night"]
    if rules:
        verdict = "classically ineffectual (aphala)"
        explanation = "At least one classical filter applies. The classical advice is to discount the dream's omen value."
        if followed_by_auspicious_dream and len(rules) == 1:
            verdict = "overridden by the later auspicious dream"
            explanation = "The earlier dream is overridden; the result follows the later, auspicious dream."
        elif not hard:
            verdict = "spoiled (futile) by what the dreamer did after it"
            explanation = "The dream itself passes the filters, but what was done after it makes it futile in the Puranic rules."
    else:
        verdict = "no classical filter applies"
        explanation = "No filter for fruitless dreams fired. That does not mean the dream is meaningful: the classical texts say it can only count if it is also of the bhavika or doshaja type, and the question 'does it predict anything' is answered in the negative by modern research."
    return {"verdict": verdict, "explanation": explanation, "rules_fired": rules, "notes": notes,
            "source_keys": sorted({r["source"] for r in rules} | {"charaka", "sushruta", "bvp"}),
            "caution": "Classical rules for discounting dreams; not a prediction of anything."}


# --------------------------------------------------------------------------------------------------
# dosha heuristics
# --------------------------------------------------------------------------------------------------
DOSHA_WORDS = {
    "vata": {
        "classical": {"mountain": 2, "mountains": 2, "heaven": 2, "heavens": 2, "sky": 1, "heights": 2, "height": 2, "inaccessible": 2, "peak": 2, "cliff": 1, "wind": 2},
        "popular": {"flying": 2, "fly": 1, "falling": 2, "running": 1, "chased": 1, "fear": 1, "anxious": 1, "afraid": 1, "cold": 1, "dry": 1, "desert": 1, "travel": 1, "trip": 1, "lost": 1, "chaos": 1, "rushing": 1, "floating": 1},
    },
    "pitta": {
        "classical": {"fire": 3, "lightning": 3, "meteor": 3, "gold": 2, "flame": 3, "flames": 3, "blaze": 2},
        "popular": {"anger": 2, "angry": 2, "fight": 2, "fighting": 2, "battle": 2, "war": 2, "red": 1, "yellow": 1, "sun": 1, "heat": 2, "hot": 1, "argument": 1, "competition": 1, "violence": 2, "weapon": 1, "burning": 2, "sweat": 1},
    },
    "kapha": {
        "classical": {"water": 3, "river": 3, "lake": 3, "pond": 2, "reservoir": 3, "sea": 3, "ocean": 3, "rain": 1},
        "popular": {"snow": 2, "ice": 1, "cloud": 1, "clouds": 1, "swimming": 2, "drowning": 1, "sweets": 1, "food": 1, "eating": 1, "slow": 1, "heavy": 1, "love": 1, "romantic": 1, "attachment": 1, "home": 1, "sleep": 1, "swan": 1, "white": 1, "milk": 1, "lotus": 1},
    },
}


def dosha_analysis(text: str, own_dosha: Optional[str] = None) -> dict:
    words = content_tokens(text)
    wset = set(words)
    scores = {d: {"classical": 0, "popular": 0, "hits": {"classical": [], "popular": []}} for d in DOSHA_WORDS}
    for d, kinds in DOSHA_WORDS.items():
        for kind, table in kinds.items():
            for w, wt in table.items():
                if w in wset:
                    scores[d][kind] += wt
                    scores[d]["hits"][kind].append(w)
    total = {d: scores[d]["classical"] * 2 + scores[d]["popular"] for d in scores}
    top = max(total.values()) if total else 0
    lean = [d for d, v in total.items() if v == top and top > 0]
    out = {
        "scores": {d: {"classical_points": scores[d]["classical"], "popular_points": scores[d]["popular"], "words": scores[d]["hits"]} for d in scores},
        "leaning": lean[0] if len(lean) == 1 else ("mixed" if lean else "none"),
        "basis": "Classical points use the dream examples in Sushruta 29 and Padma Purana 120; popular points use common modern Ayurvedic lists and count half as much. Keyword heuristic on the text you gave.",
        "source_keys": ["sushruta", "padma"],
    }
    if own_dosha:
        od = own_dosha.strip().lower()
        if od not in DOSHA_WORDS:
            raise EngineError("own_dosha must be vata, pitta or kapha")
        out["own_dosha"] = od
        if total.get(od, 0) >= max(3, top) and top > 0:
            out["matches_own_temperament"] = True
            out["matches_note"] = f"The dream's imagery leans {od}, like the dreamer's own constitution; Sushruta 29 treats such a dream as ineffectual (it is just the body talking)."
        else:
            out["matches_own_temperament"] = False
    out["caution"] = "Not a diagnosis of dosha imbalance."
    return out


# --------------------------------------------------------------------------------------------------
# dream-type heuristic (Charaka's seven)
# --------------------------------------------------------------------------------------------------
TYPE_CUES = {
    "drishta": ("yesterday", "today", "saw", "seen", "same", "real life", "colleague", "office", "school", "friend", "neighbour", "neighbor", "news", "movie", "film", "video", "show", "reel", "scrolled", "watched"),
    "shruta": ("heard", "hear", "voice", "sound", "noise", "alarm", "music", "song", "said", "told", "call", "bell", "whisper", "shouted", "announcement"),
    "anubhuta": ("cold", "hot", "thirst", "thirsty", "hungry", "toilet", "bladder", "touch", "smell", "taste", "pain", "pressure", "blanket"),
    "prarthita": ("wish", "wanted", "want", "longing", "hope", "desire", "crush", "dream of", "hoping", "wanting", "miss", "missing", "yearn"),
    "kalpita": ("imagine", "imagined", "fantasy", "fantasize", "story", "fiction", "fairy", "magic", "superhero", "castle", "dragon", "alien", "bizarre", "weird", "strange", "surreal"),
    "doshaja": ("fever", "ill", "sick", "indigestion", "acidity", "cough", "cold", "pain", "headache", "vomit", "nausea", "heartburn", "bloated", "congestion", "illness", "unwell"),
}


def classify_dream_type(text: str, day_residue: Optional[bool] = None, sound_while_asleep: Optional[bool] = None,
                        body_sensation: Optional[bool] = None, strong_wish: Optional[bool] = None,
                        felt_unwell: Optional[bool] = None, symbolic_omen_like: Optional[bool] = None,
                        omen_score: float = 0.0) -> dict:
    """Heuristic scoring of Charaka's seven dream types from the text and a few yes/no hints."""
    words = set(content_tokens(text)) | set(re.findall(r"[a-z]+(?: [a-z]+)?", normalize(text)))
    scores = {t: 0.0 for t in SEVEN_TYPES}
    reasons: dict[str, list[str]] = {t: [] for t in SEVEN_TYPES}
    for t, cues in TYPE_CUES.items():
        for c in cues:
            if c in words or (" " in c and c in normalize(text)):
                scores[t] += 1.0
                reasons[t].append(f"cue word '{c}'")
    hints = (("drishta", day_residue, 3, "you said it echoes things seen or done recently"), ("shruta", sound_while_asleep, 3, "a sound was present while sleeping"),
             ("anubhuta", body_sensation, 3, "a bodily sensation (cold, thirst, bladder) was present"), ("prarthita", strong_wish, 3, "a strong wish is involved"),
             ("doshaja", felt_unwell, 4, "you were unwell, or had indigestion or a fever"), ("bhavika", symbolic_omen_like, 3, "it resembles a classical omen image"))
    for t, flag, w, why in hints:
        if flag is True:
            scores[t] += w
            reasons[t].append(why)
        elif flag is False and t != "bhavika":
            scores[t] -= 1
    omen = float(omen_score or 0.0)
    if omen:
        scores["bhavika"] += omen
        reasons["bhavika"].append("it contains images that the classical omen lists name (this is not evidence that it predicts anything)")
    others = sum(max(v, 0) for t, v in scores.items() if t != "bhavika")
    omen_only = others == 0 and scores["bhavika"] > 0 and symbolic_omen_like is not True
    total = sum(max(v, 0) for v in scores.values())
    if omen_only:
        return {"most_likely_type": "undetermined", "ranking": [{"type": "bhavika", "score": round(scores["bhavika"], 1), "share": 1.0, "why": reasons["bhavika"]}],
                "classical_note": ("Nothing in the text or your hints points to a day-residue, sound, body, wish, fancy or illness origin, and the images resemble classical omen images. "
                                   "Charaka's 'bhavika' (prophetic) type can only be recognised by what happens afterwards, so this cannot be decided here; modern research finds no evidence of prophecy."),
                "method": "Heuristic keyword scoring plus your yes/no hints; a text cannot settle the type, only the dreamer can.", "source_keys": ["charaka"]}
    if total == 0:
        ranking = [{"type": "kalpita", "score": 0.0, "share": 0.0, "why": ["nothing in the text points to any type; 'kalpita' (fancy) is the neutral default"]}]
        best = "kalpita"
    else:
        ranking = [{"type": t, "score": round(v, 1), "share": round(max(v, 0) / total, 2), "why": reasons[t]} for t, v in sorted(scores.items(), key=lambda kv: -kv[1]) if v > 0]
        best = ranking[0]["type"]
    classical_note = (f"'{best}' is one of Charaka's first five types, which he calls fruitless." if best in FRUITLESS_TYPES
                      else ("'bhavika' is the only prophetic type in Charaka's list; whether a dream belongs to it can only be known after the fact."
                            if best == "bhavika" else "'doshaja' dreams are a body-state sign: for Charaka they matter for prognosis in illness; for the healthy they are a reason to look after the body."))
    return {"most_likely_type": best, "ranking": ranking, "classical_note": classical_note,
            "method": "Heuristic keyword scoring plus your yes/no hints; a text cannot settle the type, only the dreamer can.",
            "source_keys": ["charaka"]}


# --------------------------------------------------------------------------------------------------
# Tajika
# --------------------------------------------------------------------------------------------------
TAJIKA = {
    "sun": "Bad things such as the disc of the sun, red garments (or a red-clad man) or fire.",
    "moon": "White horses, jewels, garments, flowers, diamonds and the forms of women.",
    "mars": "Gold, red garments and garlands, cattle and corals.",
    "mercury": "Horses, journeys to heaven and accounts of piety.",
    "jupiter": "Lovemaking, pious tales, visions of gods and the company of good kinsmen.",
    "venus": "Crossing the waters, love of the gods and delights.",
    "saturn": "Forest and mountain journeys and the company of low men.",
    "rahu": "'The same' (the translation does not spell out the antecedent; probably Saturn-type content, which is an inference).",
    "ketu": "'The same' (as for Rahu).",
}


def tajika_theme(planet: str, planet_is_dignified: Optional[bool] = None) -> dict:
    p = (planet or "").strip().lower()
    if p not in TAJIKA:
        raise EngineError(f"planet must be one of {', '.join(TAJIKA)}")
    out = {"planet": p, "dream_theme": TAJIKA[p],
           "rule": "The planet in the ninth-part (navamsha) of the ascendant, or the first house, sets the theme (Varshatantra 18.48-50, as translated by Gansten in the Hayanaratna).",
           "source_keys": ["hayanaratna"]}
    if planet_is_dignified is True:
        out["mood"] = "A planet joined to its ruler, or not fallen, in an inimical sign, vanquished, in another's domicile or set: the dream gives happiness (Candesvara in the Hayanaratna)."
    elif planet_is_dignified is False:
        out["mood"] = "A planet that is fallen, in an inimical sign, vanquished, in another's domicile or heliacally set: the dream causes unhappiness (Candesvara)."
    out["caution"] = "This is a Tajika classification of dream themes from a chart; it does not predict events."
    return out
