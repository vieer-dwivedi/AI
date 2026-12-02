"""Sanskrit text engine for the Tantra & Mantra Shastra MCP server.

Pure Python, no dependencies. Provides:
  * transliteration between Devanagari, IAST, Harvard-Kyoto (HK), ITRANS and an "informal" Roman style
    (what people type: "Om Hreem Shreem Kleem Namah", "Om Namah Shivaya")
  * scheme auto-detection
  * akshara (syllable) splitting with laghu / guru weight and matra counts
  * the Sanskrit varnamala table with place of articulation (sthana) and varga

Canonical internal form is IAST (NFC). The informal scheme is best-effort: it cannot tell s/sh/ṣ or t/ṭ apart, so a
small lexicon of common mantra words is applied first. Use IAST, Devanagari or HK when exactness matters.
"""

from __future__ import annotations

import re
import unicodedata

# ---------------------------------------------------------------- tables
VOWELS = ["a", "ā", "i", "ī", "u", "ū", "ṛ", "ṝ", "ḷ", "ḹ", "e", "ai", "o", "au"]
LONG_VOWELS = {"ā", "ī", "ū", "ṝ", "ḹ", "e", "ai", "o", "au"}  # e, o, ai, au are long by nature
CONSONANTS = [
    "kh", "gh", "ch", "jh", "ṭh", "ḍh", "th", "dh", "ph", "bh",
    "k", "g", "ṅ", "c", "j", "ñ", "ṭ", "ḍ", "ṇ", "t", "d", "n", "p", "b", "m",
    "y", "r", "l", "v", "ś", "ṣ", "s", "h", "ḷ",
]
# consonants not including the Vedic ḷ for tokenising IAST vowels vs consonant (ḷ vowel 'ḷ' is vowel; keep vowel priority)
CONS_SET = set(CONSONANTS) - {"ḷ"}

DEVA_VOWEL = {"a": "अ", "ā": "आ", "i": "इ", "ī": "ई", "u": "उ", "ū": "ऊ", "ṛ": "ऋ", "ṝ": "ॠ", "ḷ": "ऌ", "ḹ": "ॡ",
              "e": "ए", "ai": "ऐ", "o": "ओ", "au": "औ"}
DEVA_MATRA = {"a": "", "ā": "ा", "i": "ि", "ī": "ी", "u": "ु", "ū": "ू", "ṛ": "ृ", "ṝ": "ॄ", "ḷ": "ॢ", "ḹ": "ॣ",
              "e": "े", "ai": "ै", "o": "ो", "au": "ौ"}
DEVA_CONS = {
    "k": "क", "kh": "ख", "g": "ग", "gh": "घ", "ṅ": "ङ", "c": "च", "ch": "छ", "j": "ज", "jh": "झ", "ñ": "ञ",
    "ṭ": "ट", "ṭh": "ठ", "ḍ": "ड", "ḍh": "ढ", "ṇ": "ण", "t": "त", "th": "थ", "d": "द", "dh": "ध", "n": "न",
    "p": "प", "ph": "फ", "b": "ब", "bh": "भ", "m": "म", "y": "य", "r": "र", "l": "ल", "v": "व",
    "ś": "श", "ṣ": "ष", "s": "स", "h": "ह", "ḷ": "ळ",
}
VIRAMA = "्"
DEVA_SIGNS = {"ṃ": "ं", "ḥ": "ः", "m̐": "ँ"}
DEVA_DIGITS = "०१२३४५६७८९"

REV_DEVA_VOWEL = {v: k for k, v in DEVA_VOWEL.items()}
REV_DEVA_MATRA = {v: k for k, v in DEVA_MATRA.items() if v}
REV_DEVA_CONS = {v: k for k, v in DEVA_CONS.items()}

HK_VOWEL = {"a": "a", "ā": "A", "i": "i", "ī": "I", "u": "u", "ū": "U", "ṛ": "R", "ṝ": "RR", "ḷ": "lR", "ḹ": "lRR",
            "e": "e", "ai": "ai", "o": "o", "au": "au"}
HK_CONS = {
    "k": "k", "kh": "kh", "g": "g", "gh": "gh", "ṅ": "G", "c": "c", "ch": "ch", "j": "j", "jh": "jh", "ñ": "J",
    "ṭ": "T", "ṭh": "Th", "ḍ": "D", "ḍh": "Dh", "ṇ": "N", "t": "t", "th": "th", "d": "d", "dh": "dh", "n": "n",
    "p": "p", "ph": "ph", "b": "b", "bh": "bh", "m": "m", "y": "y", "r": "r", "l": "l", "v": "v",
    "ś": "z", "ṣ": "S", "s": "s", "h": "h",
}
HK_SIGNS = {"ṃ": "M", "ḥ": "H", "m̐": "M~"}

IT_VOWEL = {"a": "a", "ā": "aa", "i": "i", "ī": "ii", "u": "u", "ū": "uu", "ṛ": "RRi", "ṝ": "RRI", "ḷ": "LLi", "ḹ": "LLI",
            "e": "e", "ai": "ai", "o": "o", "au": "au"}
IT_CONS = {
    "k": "k", "kh": "kh", "g": "g", "gh": "gh", "ṅ": "~N", "c": "ch", "ch": "Ch", "j": "j", "jh": "jh", "ñ": "~n",
    "ṭ": "T", "ṭh": "Th", "ḍ": "D", "ḍh": "Dh", "ṇ": "N", "t": "t", "th": "th", "d": "d", "dh": "dh", "n": "n",
    "p": "p", "ph": "ph", "b": "b", "bh": "bh", "m": "m", "y": "y", "r": "r", "l": "l", "v": "v",
    "ś": "sh", "ṣ": "Sh", "s": "s", "h": "h",
}
IT_SIGNS = {"ṃ": "M", "ḥ": "H", "m̐": ".N"}

# varnamala: letter -> (devanagari, class, sthana)
VARNAMALA = [
    # svaras
    ("a", "अ", "svara", "kaṇṭhya (guttural)"), ("ā", "आ", "svara", "kaṇṭhya (guttural)"),
    ("i", "इ", "svara", "tālavya (palatal)"), ("ī", "ई", "svara", "tālavya (palatal)"),
    ("u", "उ", "svara", "oṣṭhya (labial)"), ("ū", "ऊ", "svara", "oṣṭhya (labial)"),
    ("ṛ", "ऋ", "svara", "mūrdhanya (retroflex)"), ("ṝ", "ॠ", "svara", "mūrdhanya (retroflex)"),
    ("ḷ", "ऌ", "svara", "dantya (dental)"), ("ḹ", "ॡ", "svara", "dantya (dental)"),
    ("e", "ए", "svara", "kaṇṭha-tālavya (guttural-palatal)"), ("ai", "ऐ", "svara", "kaṇṭha-tālavya (guttural-palatal)"),
    ("o", "ओ", "svara", "kaṇṭhoṣṭhya (guttural-labial)"), ("au", "औ", "svara", "kaṇṭhoṣṭhya (guttural-labial)"),
    ("ṃ", "ं", "ayogavāha", "anusvāra (nasal resonance; nāsikā)"), ("ḥ", "ः", "ayogavāha", "visarga (aspiration; kaṇṭha)"),
    # ka-varga
    ("k", "क", "ka-varga", "kaṇṭhya (guttural)"), ("kh", "ख", "ka-varga", "kaṇṭhya (guttural)"),
    ("g", "ग", "ka-varga", "kaṇṭhya (guttural)"), ("gh", "घ", "ka-varga", "kaṇṭhya (guttural)"),
    ("ṅ", "ङ", "ka-varga", "kaṇṭhya (guttural)"),
    ("c", "च", "ca-varga", "tālavya (palatal)"), ("ch", "छ", "ca-varga", "tālavya (palatal)"),
    ("j", "ज", "ca-varga", "tālavya (palatal)"), ("jh", "झ", "ca-varga", "tālavya (palatal)"),
    ("ñ", "ञ", "ca-varga", "tālavya (palatal)"),
    ("ṭ", "ट", "ṭa-varga", "mūrdhanya (retroflex)"), ("ṭh", "ठ", "ṭa-varga", "mūrdhanya (retroflex)"),
    ("ḍ", "ड", "ṭa-varga", "mūrdhanya (retroflex)"), ("ḍh", "ढ", "ṭa-varga", "mūrdhanya (retroflex)"),
    ("ṇ", "ण", "ṭa-varga", "mūrdhanya (retroflex)"),
    ("t", "त", "ta-varga", "dantya (dental)"), ("th", "थ", "ta-varga", "dantya (dental)"),
    ("d", "द", "ta-varga", "dantya (dental)"), ("dh", "ध", "ta-varga", "dantya (dental)"),
    ("n", "न", "ta-varga", "dantya (dental)"),
    ("p", "प", "pa-varga", "oṣṭhya (labial)"), ("ph", "फ", "pa-varga", "oṣṭhya (labial)"),
    ("b", "ब", "pa-varga", "oṣṭhya (labial)"), ("bh", "भ", "pa-varga", "oṣṭhya (labial)"),
    ("m", "म", "pa-varga", "oṣṭhya (labial)"),
    ("y", "य", "antaḥstha", "tālavya (palatal)"), ("r", "र", "antaḥstha", "mūrdhanya (retroflex)"),
    ("l", "ल", "antaḥstha", "dantya (dental)"), ("v", "व", "antaḥstha", "dantoṣṭhya (dento-labial)"),
    ("ś", "श", "ūṣman", "tālavya (palatal)"), ("ṣ", "ष", "ūṣman", "mūrdhanya (retroflex)"),
    ("s", "स", "ūṣman", "dantya (dental)"), ("h", "ह", "ūṣman", "kaṇṭhya (glottal)"),
    ("kṣ", "क्ष", "saṃyukta (compound)", "kaṇṭhya + mūrdhanya (the 'fiftieth' letter in the 50-letter matrika)"),
]

# ------------------------------------------------------------ helpers


def nfc(s: str) -> str:
    s = unicodedata.normalize("NFC", s)
    s = s.replace("ṁ", "ṃ")
    s = s.replace("m\u0310", "m̐").replace("m\u0901", "m̐")
    return s


_IAST_MARKS = set("āīūṛṝḷḹṃṁḥṅñṭḍṇśṣ")


def has_deva(s: str) -> bool:
    return any("\u0900" <= ch <= "\u097f" for ch in s)


def detect_scheme(s: str) -> str:
    """Return 'devanagari' | 'iast' | 'hk' | 'itrans' | 'informal'."""
    if has_deva(s):
        return "devanagari"
    n = nfc(s)
    if any(ch in _IAST_MARKS for ch in n.lower()) or "m̐" in n:
        return "iast"
    if re.search(r"[~]|\.[nN]|RRi|RRI|LLi|LLI|[a-z]Sh|chh", s):
        return "itrans"
    if re.search(r"[a-z][AIUMHRTDNSGJL]", s) or "z" in s:
        return "hk"
    return "informal"


# ------------------------------------------------------------ IAST tokenizer
def tokenize_iast(s: str) -> list[tuple[str, str]]:
    """Split IAST into tokens: ('V', vowel) ('C', cons) ('M','ṃ') ('H','ḥ') ('B','m̐') ('S', space) ('O', other)."""
    s = nfc(s)
    out: list[tuple[str, str]] = []
    i, n = 0, len(s)
    low = s
    while i < n:
        ch = low[i]
        two = low[i:i + 2]
        if low[i:i + 2] == "m̐" or (ch == "m" and i + 1 < n and low[i + 1] in "\u0310\u0901"):
            out.append(("B", "m̐"))
            i += 2
            continue
        lo = ch.lower()
        two_l = two.lower()
        if two_l in ("ai", "au"):
            out.append(("V", two_l))
            i += 2
            continue
        if two_l in ("kh", "gh", "ch", "jh", "ṭh", "ḍh", "th", "dh", "ph", "bh"):
            out.append(("C", two_l))
            i += 2
            continue
        if lo in ("a", "ā", "i", "ī", "u", "ū", "ṛ", "ṝ", "ḷ", "ḹ", "e", "o"):
            out.append(("V", lo))
        elif lo in CONS_SET:
            out.append(("C", lo))
        elif lo == "ṃ":
            out.append(("M", "ṃ"))
        elif lo == "ḥ":
            out.append(("H", "ḥ"))
        elif ch.isspace():
            out.append(("S", ch))
        else:
            out.append(("O", ch))
        i += 1
    return out


# ------------------------------------------------------------ IAST -> others
def _om_words(word: str) -> bool:
    return word.lower() in ("oṃ", "om", "auṃ", "aum", "oṁ")


def iast_to_deva(s: str) -> str:
    out: list[str] = []
    pending = False
    for kind, val in tokenize_iast(s):
        if kind == "C":
            if pending:
                out.append(VIRAMA)
            out.append(DEVA_CONS[val])
            pending = True
        elif kind == "V":
            if pending:
                out.append(DEVA_MATRA[val])
                pending = False
            else:
                out.append(DEVA_VOWEL[val])
        elif kind in ("M", "H", "B"):
            pending = False
            out.append(DEVA_SIGNS[val])
        else:
            if pending:
                out.append(VIRAMA)
                pending = False
            if val in ("'", "’", "ʼ"):
                out.append("ऽ")
            elif val == "|":
                out.append("।")
            elif val.isdigit():
                out.append(DEVA_DIGITS[int(val)])
            else:
                out.append(val)
    if pending:
        out.append(VIRAMA)
    text = "".join(out)
    # Om as a standalone word -> ॐ
    text = re.sub(r"(?<![\u0900-\u097f])ओं(?![\u0900-\u097f])", "ॐ", text)
    text = re.sub(r"(?<![\u0900-\u097f])ओम्(?![\u0900-\u097f])", "ॐ", text)
    text = text.replace("॥॥", "॥").replace("।।", "॥")
    return text


def iast_to_scheme(s: str, table_v: dict, table_c: dict, table_s: dict, vowel_after_consonant_a_implicit=False) -> str:
    out: list[str] = []
    for kind, val in tokenize_iast(s):
        if kind == "V":
            out.append(table_v[val])
        elif kind == "C":
            out.append(table_c[val])
        elif kind in ("M", "H", "B"):
            out.append(table_s[val])
        else:
            out.append(val)
    return "".join(out)


def iast_to_hk(s: str) -> str:
    return iast_to_scheme(s, HK_VOWEL, HK_CONS, HK_SIGNS)


def iast_to_itrans(s: str) -> str:
    return iast_to_scheme(s, IT_VOWEL, IT_CONS, IT_SIGNS)


# ------------------------------------------------------------ Devanagari -> IAST
def deva_to_iast(s: str) -> str:
    s = unicodedata.normalize("NFC", s)
    out: list[str] = []
    i, n = 0, len(s)
    while i < n:
        ch = s[i]
        if ch in REV_DEVA_CONS:
            out.append(REV_DEVA_CONS[ch])
            nxt = s[i + 1] if i + 1 < n else ""
            if nxt == "\u093c":  # nukta, ignore
                i += 1
                nxt = s[i + 1] if i + 1 < n else ""
            if nxt in REV_DEVA_MATRA:
                out.append(REV_DEVA_MATRA[nxt])
                i += 1
            elif nxt == VIRAMA:
                i += 1
            else:
                out.append("a")
        elif ch in REV_DEVA_VOWEL:
            out.append(REV_DEVA_VOWEL[ch])
        elif ch == "ं":
            out.append("ṃ")
        elif ch == "ः":
            out.append("ḥ")
        elif ch == "ँ":
            out.append("m̐")
        elif ch == "ॐ":
            out.append("oṃ")
        elif ch == "ऽ":
            out.append("'")
        elif ch == "॥":
            out.append("||")
        elif ch == "।":
            out.append("|")
        elif ch in DEVA_DIGITS:
            out.append(str(DEVA_DIGITS.index(ch)))
        elif ch in ("\u093c", VIRAMA):
            pass
        else:
            out.append(ch)
        i += 1
    return "".join(out)


# ------------------------------------------------------------ HK / ITRANS -> IAST
_HK_TOKENS = ["lRR", "lR", "RR", "ai", "au", "kh", "gh", "ch", "jh", "Th", "Dh", "th", "dh", "ph", "bh", "M~"]
_HK_REV = {v: k for k, v in {**HK_VOWEL, **HK_CONS, **HK_SIGNS}.items()}
_HK_REV.update({"M~": "m̐"})


def hk_to_iast(s: str) -> str:
    out: list[str] = []
    i, n = 0, len(s)
    while i < n:
        for L in (3, 2):
            seg = s[i:i + L]
            if seg in _HK_TOKENS and seg in _HK_REV:
                out.append(_HK_REV[seg])
                i += L
                break
        else:
            ch = s[i]
            out.append(_HK_REV.get(ch, ch))
            i += 1
    return "".join(out)


_IT_REV = {v: k for k, v in {**IT_VOWEL, **IT_CONS, **IT_SIGNS}.items()}
_IT_REV.update({"A": "ā", "I": "ī", "U": "ū", "chh": "ch", "x": "kṣ", "GY": "jñ", "RRu": "ṛ", ".n": "ṃ", "Z": "ś"})
_IT_TOKENS = sorted((k for k in _IT_REV if len(k) > 1), key=lambda k: -len(k))


def itrans_to_iast(s: str) -> str:
    out: list[str] = []
    i, n = 0, len(s)
    while i < n:
        for tok in _IT_TOKENS:
            if s.startswith(tok, i):
                out.append(_IT_REV[tok])
                i += len(tok)
                break
        else:
            ch = s[i]
            out.append(_IT_REV.get(ch, ch))
            i += 1
    return "".join(out)


# ------------------------------------------------------------ informal Roman -> IAST
INFORMAL_LEXICON = {
    "om": "oṃ", "aum": "auṃ", "namah": "namaḥ", "namaha": "namaḥ", "namo": "namo", "swaha": "svāhā", "svaha": "svāhā",
    "svahaa": "svāhā", "vashat": "vaṣaṭ", "vaushat": "vauṣaṭ", "phat": "phaṭ", "hum": "hūṃ", "hoom": "hūṃ", "hung": "hūṃ",
    "hreem": "hrīṃ", "hrim": "hrīṃ", "hrling": "hrīṃ", "shreem": "śrīṃ", "shrim": "śrīṃ", "shri": "śrī", "shree": "śrī",
    "kleem": "klīṃ", "klim": "klīṃ", "kreem": "krīṃ", "krim": "krīṃ", "aim": "aiṃ", "aing": "aiṃ", "eim": "aiṃ",
    "dum": "dūṃ", "gam": "gaṃ", "glaum": "glauṃ", "hraum": "hrauṃ", "hrim,": "hrīṃ", "streem": "strīṃ", "strim": "strīṃ",
    "ram": "raṃ", "lam": "laṃ", "vam": "vaṃ", "yam": "yaṃ", "ham": "haṃ", "sam": "saṃ", "sau": "sauḥ", "sauh": "sauḥ",
    "shiva": "śiva", "shivaya": "śivāya", "shivaaya": "śivāya", "vishnu": "viṣṇu", "krishna": "kṛṣṇa", "ganesha": "gaṇeśa",
    "ganapataye": "gaṇapataye", "ganapati": "gaṇapati", "durga": "durgā", "durgayai": "durgāyai", "kali": "kālī", "kalika": "kālikā",
    "kalikayai": "kālikāyai", "tara": "tārā", "lakshmi": "lakṣmī", "lakshmyai": "lakṣmyai", "sarasvati": "sarasvatī",
    "saraswati": "sarasvatī", "hanuman": "hanumān", "hanumate": "hanumate", "rama": "rāma", "ramaya": "rāmāya",
    "narasimha": "narasiṃha", "narasimhaya": "narasiṃhāya", "bhairava": "bhairava", "bhairavaya": "bhairavāya", "mahamrityunjaya": "mahāmṛtyuñjaya",
    "tryambakam": "tryambakaṃ", "yajamahe": "yajāmahe", "sugandhim": "sugandhiṃ", "pushtivardhanam": "puṣṭivardhanaṃ",
    "bhur": "bhūr", "bhuvah": "bhuvaḥ", "suvah": "suvaḥ", "svah": "svaḥ", "savitur": "savitur", "varenyam": "vareṇyaṃ",
    "bhargo": "bhargo", "devasya": "devasya", "dhimahi": "dhīmahi", "dhiyo": "dhiyo", "yo": "yo", "nah": "naḥ", "prachodayat": "pracodayāt",
    "tat": "tat", "gayatri": "gāyatrī", "mantra": "mantra", "tantra": "tantra", "yantra": "yantra", "sri": "śrī",
    "mani": "maṇi", "padme": "padme", "padma": "padma", "vajra": "vajra", "guru": "guru", "siddhi": "siddhi", "so": "so", "hamsa": "haṃsa",
    "soham": "so'haṃ", "tripura": "tripura", "sundari": "sundarī", "lalita": "lalitā", "bagalamukhi": "bagalāmukhī",
    "chamunda": "cāmuṇḍā", "chamundayai": "cāmuṇḍāyai", "vicche": "vicce", "viche": "vicce", "ayim": "aiṃ", "kamakhya": "kāmākhyā",
    "chinnamasta": "chinnamastā", "bhuvaneshwari": "bhuvaneśvarī", "bhuvaneshvari": "bhuvaneśvarī", "matangi": "mātaṅgī",
    "dhumavati": "dhūmāvatī", "kamala": "kamalā", "bhairavi": "bhairavī", "shanti": "śānti", "shantih": "śāntiḥ", "shaanti": "śānti",
    "dattatreya": "dattātreya", "subrahmanya": "subrahmaṇya", "skanda": "skanda", "kartikeya": "kārttikeya", "surya": "sūrya",
    "suryaya": "sūryāya", "chandraya": "candrāya", "bhaumaya": "bhaumāya", "budhaya": "budhāya", "gurave": "gurave", "shukraya": "śukrāya",
    "shanaishcharaya": "śanaiścarāya", "rahave": "rāhave", "ketave": "ketave", "sah": "saḥ", "hram": "hrāṃ", "hraum": "hrauṃ",
}


def informal_to_iast(s: str) -> str:
    def word(w: str) -> str:
        core = re.sub(r"[^A-Za-z]", "", w)
        low = core.lower()
        if low in INFORMAL_LEXICON:
            return w.replace(core, INFORMAL_LEXICON[low]) if core else w
        t = w.lower()
        t = re.sub(r"chh", "Ç", t)
        t = re.sub(r"ch", "c", t)
        t = t.replace("Ç", "ch")
        t = t.replace("sh", "ś")
        t = t.replace("aa", "ā").replace("ee", "ī").replace("ii", "ī").replace("oo", "ū").replace("uu", "ū")
        t = t.replace("w", "v").replace("jn", "jñ").replace("kshh", "kṣ").replace("ksh", "kṣ")
        t = re.sub(r"([aiu])h\b", lambda m: m.group(1) + "ḥ", t)
        t = re.sub(r"([aāiīuūeo]|ai|au)m\b", lambda m: m.group(1) + "ṃ", t)
        t = re.sub(r"([aāiīuūeo])ng\b", lambda m: m.group(1) + "ṃ", t)
        t = t.replace("ṭ", "ṭ")
        return t

    return re.sub(r"[A-Za-z']+", lambda m: word(m.group(0)), s)


# ------------------------------------------------------------ public conversions
SCHEMES = ("devanagari", "iast", "hk", "itrans", "informal", "auto")


def to_iast(text: str, scheme: str = "auto") -> tuple[str, str]:
    """Return (iast, detected_scheme)."""
    if scheme == "auto":
        scheme = detect_scheme(text)
    scheme = scheme.lower()
    if scheme in ("deva", "devanagari"):
        return nfc(deva_to_iast(text)), "devanagari"
    if scheme == "iast":
        return nfc(text), "iast"
    if scheme == "hk":
        return nfc(hk_to_iast(text)), "hk"
    if scheme == "itrans":
        return nfc(itrans_to_iast(text)), "itrans"
    if scheme == "informal":
        return nfc(informal_to_iast(text)), "informal"
    raise ValueError(f"unknown scheme {scheme!r}; use one of {SCHEMES}")


def from_iast(iast: str, target: str) -> str:
    target = target.lower()
    if target in ("deva", "devanagari"):
        return iast_to_deva(iast)
    if target == "iast":
        return iast
    if target == "hk":
        return iast_to_hk(iast)
    if target == "itrans":
        return iast_to_itrans(iast)
    raise ValueError("target must be devanagari, iast, hk or itrans")


def transliterate(text: str, source: str = "auto", target: str = "iast") -> dict:
    iast, detected = to_iast(text, source)
    return {"source_scheme": detected, "target_scheme": target, "result": from_iast(iast, target), "iast": iast}


# ------------------------------------------------------------ syllables
def _short(v: str) -> str:
    return {"ā": "a", "ī": "i", "ū": "u", "ṝ": "ṛ", "ḹ": "ḷ"}.get(v, v)


def syllabify_word(word: str) -> list[dict]:
    """Split one IAST word into aksharas. Each: text, onset, vowel, marks, coda, weight ('L'/'G'), matras."""
    syls: list[dict] = []
    onset: list[str] = []
    for kind, val in tokenize_iast(word):
        if kind == "C":
            onset.append(val)
        elif kind == "V":
            syls.append({"onset": onset, "vowel": val, "marks": "", "coda": []})
            onset = []
        elif kind in ("M", "H", "B"):
            if syls:
                syls[-1]["marks"] += val
        # 'O' tokens ignored
    if onset and syls:
        syls[-1]["coda"] = onset
    for idx, sy in enumerate(syls):
        nxt = syls[idx + 1] if idx + 1 < len(syls) else None
        heavy = sy["vowel"] in LONG_VOWELS or bool(sy["marks"]) or bool(sy["coda"]) or (nxt is not None and len(nxt["onset"]) >= 2)
        sy["weight"] = "G" if heavy else "L"
        sy["matras"] = 2 if heavy else 1
        sy["text"] = "".join(sy["onset"]) + sy["vowel"] + sy["marks"] + "".join(sy["coda"])
    return syls


def words_of(iast: str) -> list[str]:
    return [w for w in re.split(r"[\s,;.|!?()\[\]\"“”‘’:–—-]+", iast) if w and any(c.isalpha() for c in w)]


def analyze_syllables(iast: str) -> list[dict]:
    """All words -> list of {word, syllables:[...]}"""
    res = []
    for w in words_of(iast):
        sy = syllabify_word(w)
        res.append({"word": w, "syllables": [s["text"] for s in sy], "weights": "".join(s["weight"] for s in sy),
                    "count": len(sy), "matras": sum(s["matras"] for s in sy), "_raw": sy})
    return res


# ------------------------------------------------------------ phonetic breakdown
def letter_info() -> dict:
    return {l[0]: {"devanagari": l[1], "class": l[2], "sthana": l[3]} for l in VARNAMALA}


def phoneme_sequence(iast: str) -> list[str]:
    """Matrika letters (vowels + consonants + ṃ ḥ) appearing in the text, in order. Inherent a is reported."""
    seq: list[str] = []
    toks = tokenize_iast(iast)
    for i, (k, v) in enumerate(toks):
        if k == "C":
            seq.append(v)
        elif k == "V":
            seq.append(v)
        elif k in ("M", "H"):
            seq.append(v)
    # merge k + ṣ into kṣ
    merged: list[str] = []
    for ph in seq:
        if ph == "ṣ" and merged and merged[-1] == "k":
            merged[-1] = "kṣ"
        else:
            merged.append(ph)
    return merged
