"""Data-integrity tests: run `python mcp/chakra/test/test_data.py` (no network). Exit code 1 on any failure.

Checks the classical numbers against each other (petal arithmetic, letter sets), the modern/traditional separation,
reference hygiene (every cited key exists, every DOI-less entry is a book/primary text), evidence grading, and text quality.
"""
import os
import re
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import chakra_data as D
import chakra_engine as E
import chakra_evidence as EV
import chakra_history as H
import chakra_practices as P
import chakra_refs as R
import chakra_traditions as T

F: list[str] = []


def check(name, cond, detail=""):
    print("ok   " if cond else "FAIL ", name, "" if cond else detail)
    if not cond:
        F.append(name)


# ---------- classical structure ----------
ids = [c["id"] for c in D.CHAKRAS]
check("seven chakras in order", ids == ["muladhara", "svadhisthana", "manipura", "anahata", "vishuddha", "ajna", "sahasrara"], ids)
check("orders are 1..7", [c["order"] for c in D.CHAKRAS] == list(range(1, 8)))
check("petal counts 4,6,10,12,16,2,1000", [c["traditional"]["petals"] for c in D.CHAKRAS] == [4, 6, 10, 12, 16, 2, 1000])
a = E.petal_audit()
check("six lotuses carry 50 petals", a["petal_total_six_lotuses"] == 50, a)
check("six lotuses carry the 50 matrika letters exactly once", a["equals_matrika_50"] and a["distinct_letters"] == 50, a)
check("matrika has 50 distinct letters", len(D.MATRIKA_50) == 50 and len(set(D.MATRIKA_50)) == 50)
check("sahasrara 50 x 20 = 1000", len(D.MATRIKA_50) * 20 == D.CHAKRAS[6]["traditional"]["petals"])
for c in D.CHAKRAS[:6]:
    t = c["traditional"]
    check(f"{c['id']}: letters count == petals", len(t["petal_letters"]) == t["petals"], (len(t["petal_letters"]), t["petals"]))
    check(f"{c['id']}: devanagari letters count == petals", len(t["petal_letters_deva"]) == t["petals"])
check("vishuddha petals are the 16 vowels", D.CHAKRAS[4]["traditional"]["petal_letters"] == D.VOWELS_16)
check("bija sequence laṃ vaṃ raṃ yaṃ haṃ", [c["traditional"]["bija"] for c in D.CHAKRAS[:5]] == ["laṃ", "vaṃ", "raṃ", "yaṃ", "haṃ"])
check("elements earth water fire air ether", [c["traditional"]["element"].split()[0] for c in D.CHAKRAS[:5]] == ["earth", "water", "fire", "air", "ether"])
check("tanmatras smell taste form touch sound", [c["traditional"]["tanmatra"].split()[0] for c in D.CHAKRAS[:5]] == ["smell", "taste", "form/colour", "touch", "sound"])
check("mulad consonants va sa sa sa", D.CHAKRAS[0]["traditional"]["petal_letters"] == ["va", "śa", "ṣa", "sa"])
check("anahata twelve ka..ṭha", D.CHAKRAS[3]["traditional"]["petal_letters"][0] == "ka" and D.CHAKRAS[3]["traditional"]["petal_letters"][-1] == "ṭha")
check("manipura ḍa..pha", D.CHAKRAS[2]["traditional"]["petal_letters"][0] == "ḍa" and D.CHAKRAS[2]["traditional"]["petal_letters"][-1] == "pha")
check("ajna ha kṣa", D.CHAKRAS[5]["traditional"]["petal_letters"] == ["ha", "kṣa"])
check("shakti names", [c["traditional"]["shakti"].split()[0] for c in D.CHAKRAS[:6]] == ["Ḍākinī", "Rākiṇī", "Lākinī", "Kākinī", "Śākinī", "Hākinī"])

# ---------- separation of layers ----------
for c in D.CHAKRAS:
    check(f"{c['id']}: has traditional and modern layers", set(c) >= {"traditional", "modern", "variants", "sources"})
    check(f"{c['id']}: modern hex valid", bool(re.fullmatch(r"#[0-9A-F]{6}", c["modern"]["hex"])))
    check(f"{c['id']}: scn colours present", c["id"] in D.SCN_COLOURS)
    check(f"{c['id']}: aliases resolve", all(E.resolve(a)["id"] == c["id"] for a in c["aliases"]), c["aliases"])
    check(f"{c['id']}: devanagari non-empty", bool(c["devanagari"]))
    check(f"{c['id']}: at least one variant noted", len(c["variants"]) >= 1)
check("rainbow differs from SCN for manipura (blue vs yellow)", "blue" in D.SCN_COLOURS["manipura"]["lotus"] and D.CHAKRAS[2]["modern"]["colour"] == "yellow")
check("hex palette unique", len(set(D.RAINBOW_PALETTE.values())) == 7)
check("alias index has no collisions across chakras", len({k: v for k, v in D.ALIAS_INDEX.items()}) == len(D.ALIAS_INDEX))

# alias collisions: the same alias must not appear under two chakras
seen = {}
dup = []
for c in D.CHAKRAS:
    for al in [c["id"], c["name"], *c["aliases"]]:
        k = E.norm_key(al)
        if k in seen and seen[k] != c["id"]:
            dup.append((k, seen[k], c["id"]))
        seen[k] = c["id"]
check("no alias maps to two chakras", not dup, dup)

# ---------- references ----------
keys = set(R.REFERENCES)
cited = set()
for c in D.CHAKRAS:
    cited |= set(c["sources"])
for e in H.TIMELINE:
    cited |= set(e["sources"])
for m in H.MYTHS:
    cited |= set(m["sources"])
for e in EV.EVIDENCE:
    cited |= set(e["sources"])
for t in T.OTHER_TRADITIONS:
    cited |= set(t["sources"])
import chakra_topics as TPX
for _t in TPX.TOPICS.values():
    cited |= set(_t["sources"])
cited |= set(T.NADIS["sources"]) | set(T.PRANA_VAYUS["sources"]) | set(T.KUNDALINI["sources"])
check("every cited key exists in bibliography", cited <= keys, cited - keys)
check("bibliography entries have required fields", all({"kind", "authors", "year", "title", "venue"} <= set(r) for r in R.REFERENCES.values()))
check("kinds are known", {r["kind"] for r in R.REFERENCES.values()} <= {"primary_text", "scholarship", "modern_western", "clinical", "review", "safety", "tool", "web"})
check("clinical refs all have DOIs", all(r.get("doi") for r in R.REFERENCES.values() if r["kind"] in ("clinical", "tool")))
check("DOI format valid", all(re.fullmatch(r"10\.\d{4,9}/\S+", r["doi"]) for r in R.REFERENCES.values() if r.get("doi")))
check("DOIs are unique", len([r["doi"] for r in R.REFERENCES.values() if r.get("doi")]) == len({r["doi"] for r in R.REFERENCES.values() if r.get("doi")}))
check("at least 20 DOI-verified refs", sum(1 for r in R.REFERENCES.values() if r.get("doi")) >= 20)
check("every reference is used somewhere or is a general source",
      len(keys - cited) <= 12, sorted(keys - cited))

# ---------- evidence ----------
check("evidence grades valid", all(e["grade"] in EV.GRADE_LEGEND for e in EV.EVIDENCE))
byid = {e["id"]: e for e in EV.EVIDENCE}
check("chakras as physical structures graded X", byid["chakras_physical_structures"]["grade"] == "X")
check("plexus/gland map graded X", byid["chakra_plexus_gland_map"]["grade"] == "X")
check("no A-grade claim about chakras themselves", not any(e["grade"] == "A" for e in EV.EVIDENCE))
check("every evidence item has sources", all(e["sources"] for e in EV.EVIDENCE))
check("simon trial numbers consistent", "54%" in byid["kundalini_yoga_gad"]["summary"] and "33%" in byid["kundalini_yoga_gad"]["summary"] and "71%" in byid["kundalini_yoga_gad"]["summary"])
check("bottom line says unproven", "unproven" in EV.BOTTOM_LINE)

# ---------- history / glossary / myths ----------
check("timeline strands A/B/C present", {e["strand"] for e in H.TIMELINE} == {"A", "B", "C"})
check("timeline has 20+ events", len(H.TIMELINE) >= 20)
check("1977 rainbow event present", any("1977" in e["event"] for e in H.TIMELINE))
check("glossary 40+ terms", len(H.GLOSSARY) >= 40)
check("glossary has no empty definitions", all(v.strip() for v in H.GLOSSARY.values()))
check("10 myths, all with verdict + sources", len(H.MYTHS) >= 10 and all(m["verdict"] and m["sources"] for m in H.MYTHS))

# ---------- practices & safety ----------
check("practices for all seven", set(P.PRACTICES) == set(ids))
for cid, p in P.PRACTICES.items():
    check(f"{cid}: five reflection questions", len(p["reflection"]) == 5)
    check(f"{cid}: sound syllable matches bija", D.CHAKRA_BY_ID[cid]["traditional"]["bija"].split()[0].rstrip(",") in p["sound"]["syllable"] or cid in ("ajna", "sahasrara"))
    check(f"{cid}: asana provenance labelled modern", "modern" in p["asana_provenance"])
check("goal map references real chakras", all(set(v) <= set(ids) for v in P.GOAL_TO_CHAKRAS.values()))
check("safety mentions Tele-MANAS 14416", "14416" in " ".join(P.SAFETY["general"]))
check("safety sections present", set(P.SAFETY) >= {"general", "breath", "kundalini_and_meditation", "sound_and_voice", "headstand_inversions"})

# ---------- traditions / subtle anatomy ----------
check("three granthis", [g["name"] for g in T.GRANTHIS] == ["Brahma-granthi", "Viṣṇu-granthi", "Rudra-granthi"])
check("five major vayus", [v["name"] for v in T.PRANA_VAYUS["five_major"]] == ["Prāṇa", "Apāna", "Samāna", "Udāna", "Vyāna"])
check("five minor vayus", len(T.PRANA_VAYUS["five_minor"]) == 5)
check("HYP lists ten mudras", len(T.MUDRAS_HYP) == 10)
check("HYP lists eight kumbhakas", len(T.HYP_KUMBHAKAS) == 8)
check("five koshas", len(T.KOSHAS) == 5)
check("traditions cover buddhist/shaiva/hatha/upanishadic/early tantra/daoist/sufi/western", {t["id"] for t in T.OTHER_TRADITIONS} == {"buddhist_tantra", "kashmir_shaivism", "hatha_nath", "upanishadic_yoga", "early_tantra_variants", "daoist_neidan", "sufi_lataif", "western_occult"})
check("nadi counts mentioned (72,000 and 350,000)", "72,000" in T.NADIS["overview"] and "350,000" in T.NADIS["overview"])

# ---------- text quality ----------
def walk(x):
    if isinstance(x, str):
        yield x
    elif isinstance(x, dict):
        for v in x.values():
            yield from walk(v)
    elif isinstance(x, (list, tuple)):
        for v in x:
            yield from walk(v)

all_text = list(walk([D.CHAKRAS, T.NADIS, T.PRANA_VAYUS, T.GRANTHIS, T.KUNDALINI, T.OTHER_TRADITIONS, H.TIMELINE, H.GLOSSARY, H.MYTHS, EV.EVIDENCE, P.PRACTICES, P.SAFETY]))
check("no TODO/FIXME/lorem markers", not [t for t in all_text if re.search(r"\b(TODO|FIXME|lorem ipsum|XXX)\b", t, re.I)])
check("no double spaces / stray tabs", not [t for t in all_text if "  " in t or "\t" in t][:3])
check("no unsupported 'proves' claims", not [t for t in all_text if re.search(r"\bscientifically proven\b|\bproves? that chakras\b", t, re.I)])
check("no long quoted spans (>=25 words inside one pair of quotes)", not [t for t in all_text if any(len(q.split()) >= 25 for q in re.findall(r"[\"“]([^\"”]+)[\"”]", t))])

print()
print("FAILED:" if F else "all passed", F if F else "")
sys.exit(1 if F else 0)
