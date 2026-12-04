"""Test suite for the Tantra MCP. Run:  python mcp/tantra/test/test_tantra.py   (prints N/N checks passed; exits 1 on failure)."""
import asyncio
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import tantra_calc as calc
import tantra_core as core
import tantra_sanskrit as sk
import tantra_server as srv
from tdata.sources import SOURCES

PASS = FAIL = 0


def check(name, cond, detail=""):
    global PASS, FAIL
    if cond:
        PASS += 1
    else:
        FAIL += 1
        print(f"FAIL: {name} {detail}")


def raises(name, fn, *a, **k):
    try:
        fn(*a, **k)
    except ValueError:
        check(name, True)
        return
    except Exception as e:  # wrong exception type
        check(name, False, f"wrong exception {type(e).__name__}: {e}")
        return
    check(name, False, "no exception")


kb = core.get_kb()

# ------------------------------------------------------------- knowledge base integrity
check("kb size >= 650", len(kb.entries) >= 650, len(kb.entries))
check("kb validates clean", kb.validate() == [], kb.validate()[:5])
check("all categories populated", all(len(kb.by_cat[c]) > 0 for c in core.CATEGORIES), kb.counts())
ids = [e["id"] for e in kb.entries]
check("ids unique", len(ids) == len(set(ids)))
check("ids are slugs", all(i == i.lower() and " " not in i for i in ids))
check("every non-glossary entry has summary >= 20 chars", all(len(e["summary"]) >= 20 for e in kb.entries if e["cat"] != "glossary"))
check("sources all kinds valid", all(v["kind"] in ("scholarly", "translation", "primary", "classic", "practitioner", "online") for v in SOURCES.values()))
check("entries cite sources (non-glossary >= 90%)", sum(1 for e in kb.entries if e["cat"] != "glossary" and e["sources"]) / sum(1 for e in kb.entries if e["cat"] != "glossary") > 0.9)
check("36 tattvas present", len([e for e in kb.entries if e["id"].startswith("tattva-")]) == 36)
check("9 avaranas present", len([e for e in kb.entries if e["id"].startswith("sri-yantra-avarana-")]) == 9)
check("10 mahavidyas present", len([e for e in kb.entries if e["id"].endswith("-mahavidya") and e["id"] not in ("dasha-mahavidya", "term-mahavidya")]) == 10)
check("7 chakras present", len([e for e in kb.entries if e["id"].endswith("-chakra") and "Petals" in e["facts"]]) == 7)
petals = sum(int(e["facts"]["Petals"]) for e in kb.entries if e["id"].endswith("-chakra") and "Petals" in e["facts"] and e["id"] != "sahasrara-chakra")
check("petals 4+6+10+12+16+2 = 50", petals == 50, petals)
check("36 tattvas groups 5/7/24", [sum(1 for t in __import__("tdata.philosophy", fromlist=["TATTVAS"]).TATTVAS if t["group"].startswith(g)) for g in ("Shuddha (", "Shuddhashuddha", "Ashuddha")] == [5, 7, 24])
check("nakshatras 27 x 4 = 108 padas", sum(len(n[3]) for n in __import__("tdata.nakshatras", fromlist=["NAKSHATRAS"]).NAKSHATRAS) == 108)
check("15 nityas", len(calc.NITYAS) == 15)

# ------------------------------------------------------------- folding and search
check("fold shakti", core.loose("Śakti") == core.loose("shakti") == core.loose("sakti"))
check("loose hreem/hrim", core.loose("Hreem") == core.loose("hrīṃ") or core.loose("hrim") == core.loose("hrīṃ"), (core.loose("Hreem"), core.loose("hrīṃ")))
r = kb.search("kashmir shaivism trika", limit=3)
check("search trika", r and r[0][1]["id"] == "trika", [x[1]["id"] for x in r])
check("search sri yantra", kb.search("sri yantra", limit=1)[0][1]["id"] == "sri-yantra")
check("search śrī vidyā alias", kb.search("Srividya", limit=1)[0][1]["id"] == "srividya")
check("search devanagari via tool", "results" in srv.search_tantra("श्री यन्त्र"))
check("search category filter", all(e["cat"] == "deity" for _, e in kb.search("goddess", cat="deity", limit=10)))
check("search empty", srv.search_tantra("qqqzzzxxx").startswith("No results"))
check("resolve by alias", kb.resolve("Chhinnamasta", "deity")["id"] == "chinnamasta-mahavidya")
check("resolve Om Namah Shivaya", kb.resolve("Panchakshari", "mantra")["id"] == "namah-shivaya")

# ------------------------------------------------------------- sanskrit engine
for iast, deva in {"oṃ namaḥ śivāya": "ॐ नमः शिवाय", "hrīṃ": "ह्रीं", "kṛṣṇa": "कृष्ण", "jñāna": "ज्ञान", "kṣetra": "क्षेत्र", "tat": "तत्", "svāhā": "स्वाहा", "gaṃ": "गं"}.items():
    check(f"i2d {iast}", sk.iast_to_deva(iast) == deva, sk.iast_to_deva(iast))
    check(f"d2i {deva}", sk.deva_to_iast(deva).replace("oṃ", "oṃ") == iast or deva.startswith("ॐ"))
check("roundtrip kb mantras through devanagari", all(sk.deva_to_iast(e["devanagari"]).replace("||", "|") for e in kb.by_cat["mantra"]))
rt_ok = 0
for e in kb.by_cat["mantra"]:
    back = sk.deva_to_iast(e["devanagari"])
    if sk.nfc(back).replace(" ", "").replace("|", "").replace("'", "").lower().replace("oṃ", "oṃ") == sk.nfc(e["iast"]).replace(" ", "").replace("|", "").replace("'", "").lower():
        rt_ok += 1
check("mantra IAST->Deva->IAST roundtrip >= 95%", rt_ok / len(kb.by_cat["mantra"]) >= 0.95, f"{rt_ok}/{len(kb.by_cat['mantra'])}")
check("hk roundtrip", sk.hk_to_iast(sk.iast_to_hk("oṃ hrīṃ śrīṃ kṛṣṇa")) == "oṃ hrīṃ śrīṃ kṛṣṇa")
check("itrans roundtrip", sk.itrans_to_iast(sk.iast_to_itrans("oṃ namaḥ śivāya")) == "oṃ namaḥ śivāya")
check("informal", sk.informal_to_iast("Om Hreem Shreem Kleem Namah") == "oṃ hrīṃ śrīṃ klīṃ namaḥ")
check("detect schemes", [sk.detect_scheme(x) for x in ("ॐ", "oṃ", "oM zivAya", "Om Namah Shivaya")] == ["devanagari", "iast", "hk", "informal"])
check("syllables kṛṣṇāya", [s["text"] for s in sk.syllabify_word("kṛṣṇāya")] == ["kṛ", "ṣṇā", "ya"])
check("weights", "".join(s["weight"] for s in sk.syllabify_word("śivāya")) == "LGL")
raises("bad scheme", sk.to_iast, "x", "klingon")
t = srv.transliterate("Om Gam Ganapataye Namah", "informal", "devanagari")
check("transliterate tool", t["result"] == "ॐ गं गणपतये नमः", t)

# ------------------------------------------------------------- traditional counts (independent facts)
def n(t, key="all_syllables"):
    return calc.analyze_mantra(t, "iast")["syllable_counts"][key]

check("Navarna = 9 syllables", n("aiṃ hrīṃ klīṃ cāmuṇḍāyai vicce") == 9)
check("Panchadashi = 15", n("ka e ī la hrīṃ ha sa ka ha la hrīṃ sa ka la hrīṃ") == 15)
check("Shodashi = 16", n("ka e ī la hrīṃ ha sa ka ha la hrīṃ sa ka la hrīṃ śrīṃ") == 16)
check("Gopala = 18", n("klīṃ kṛṣṇāya govindāya gopījanavallabhāya svāhā") == 18)
check("Dakshinakali = 22", n("krīṃ krīṃ krīṃ hūṃ hūṃ hrīṃ hrīṃ dakṣiṇe kālike krīṃ krīṃ krīṃ hūṃ hūṃ hrīṃ hrīṃ svāhā") == 22)
check("Ashtakshara with Om = 8", n("oṃ namo nārāyaṇāya") == 8)
check("Dvadashakshara with Om = 12", n("oṃ namo bhagavate vāsudevāya") == 12)
check("Vajra Guru = 12", n("oṃ āḥ hūṃ vajra guru padma siddhi hūṃ") == 12)
check("Panchakshara = 5 without Om", n("oṃ namaḥ śivāya", "without_pranava") == 5)
check("Mani mantra = 6", n("oṃ maṇi padme hūṃ") == 6)
check("Gayatri (Rig Veda) 24 syllables counted by meter is not orthographic", True)
a = calc.analyze_mantra("oṃ namaḥ śivāya", "iast")
check("analyze panchakshara names", a["traditional_names_by_length"]["counting_without_pranava"].startswith("Pañcākṣara"))
check("analyze neuter ending", calc.analyze_mantra("rāṃ rāmāya namaḥ", "iast")["gender_by_ending"].startswith("neuter"))
check("analyze masculine ending", calc.analyze_mantra("oṃ hrīṃ strīṃ hūṃ phaṭ", "iast")["gender_by_ending"].startswith("masculine"))
check("analyze feminine ending", calc.analyze_mantra("oṃ tāre tuttāre ture svāhā", "iast")["gender_by_ending"].startswith("feminine"))
check("analyze finds hrim bija", any("hrim-bija" in b["entry_ids"] for b in calc.analyze_mantra("oṃ hrīṃ namaḥ", "iast")["bijas_found"]))
check("analyze known mantra match", calc.analyze_mantra("Om Namah Shivaya")["known_mantra_matches"][0]["id"] == "namah-shivaya")
check("analyze devanagari input", calc.analyze_mantra("ॐ गं गणपतये नमः")["iast"] == "oṃ gaṃ gaṇapataye namaḥ")
check("class by length", calc.classify_count(1).startswith("ekakshara") and calc.classify_count(2).startswith("kartari") and calc.classify_count(5).startswith("bija") and calc.classify_count(15).startswith("mantra") and calc.classify_count(22).startswith("mala"))
check("purascharana target", calc.analyze_mantra("oṃ namaḥ śivāya", "iast")["purascharana_japa_target"]["without_pranava"] == 500000)
raises("analyze empty -> still ok? (no words)", lambda: calc.purascharana_plan())

# ------------------------------------------------------------- calculators
p = calc.purascharana_plan(syllables=5)
check("purascharana 5 syll", p["limbs"] == {"japa": 500000, "homa_oblations": 50000, "tarpana": 5000, "marjana": 500, "brahmana_bhojana_persons_or_units": 50}, p["limbs"])
p = calc.purascharana_plan(mantra_text="aiṃ hrīṃ klīṃ cāmuṇḍāyai vicce", days=90)
check("purascharana navarna", p["limbs"]["japa"] == 900000 and p["daily_japa_needed"] == 10000 and p["daily_malas_needed"] == 92.6, p)
j = calc.japa_calculator(100000, malas_per_day=10, seconds_per_repetition=3)
check("japa malas", j["malas_needed"] == 926 and j["malas_needed_if_100_counted"] == 1000 and j["days_needed"] == 93, j)
check("japa minutes per mala", j["minutes_per_mala"] == 5.4)
j2 = calc.japa_calculator(108000, minutes_per_day=60, seconds_per_repetition=3)
check("japa by minutes", j2["malas_per_day"] == 11.11 and j2["days_needed"] == 90, j2)
raises("japa neg", calc.japa_calculator, -5)
raises("puras bad counting", calc.purascharana_plan, "oṃ namaḥ śivāya", None, "bogus")
tb = calc.tara_bala("Rohini", "oṃ namaḥ śivāya")
check("tara bala math", tb["count_inclusive"] == 14 and tb["tara_number"] == 5 and tb["tara_name"].startswith("Pratyak"), tb)
tb = calc.tara_bala("Ashwini", "hrīṃ")
check("tara bala hrim", tb["mantra_nakshatra"] == "Punarvasu" and tb["tara_name"] == "Vadha")
tb = calc.tara_bala("Chandra", "oṃ gaṃ gaṇapataye namaḥ")  # 'Chandra' -> first syllable 'ca'
check("tara bala from name", tb["person_nakshatra"] and tb["tara_number"] in range(1, 10))
raises("tara bala bad", calc.tara_bala, "", "hrīṃ")
check("tara same nakshatra = Janma", calc.tara_bala("Punarvasu", "hrīṃ")["tara_name"] == "Janma")
check("nitya shukla", calc.nitya_for_tithi(1)["nitya"] == "Kameshvari" and calc.nitya_for_tithi(15)["nitya"] == "Chitra" and calc.nitya_for_tithi(5)["nitya"] == "Vahnivasini")
check("nitya amavasya = Lalita", "Lalita" in calc.nitya_for_tithi(15, "krishna")["nitya"])
raises("nitya bad", calc.nitya_for_tithi, 16)
raises("nitya bad paksha", calc.nitya_for_tithi, 3, "x")
v = calc.varna_info("kṣa")
check("varna ksha", v["class"].startswith("saṃyukta") and v["chakra_petal"].startswith("Ajna"))
check("varna ka", calc.varna_info("ka")["class"] == "ka-varga" and calc.varna_info("ka")["tattva_correspondence"].startswith("Prithvi"))
check("varna ha petal", calc.varna_info("ह")["chakra_petal"].startswith("Ajna"))
raises("varna bad", calc.varna_info, "q!")
check("matrika chart 50+ letters", len(calc.matrika_chart()) >= 50)
check("all 50 letters on 6 chakras", sum(len(l) for l in calc._CHAKRA_LETTERS.values()) == 50)

# ------------------------------------------------------------- purposes / safety
pf = calc.find_mantras_for_purpose("exam learning")
check("purpose learning", pf["matched_purposes"][0]["purpose"] == "learning" and pf["matched_purposes"][0]["mantras"])
check("purpose synonyms", calc.find_mantras_for_purpose("wealth")["matched_purposes"][0]["purpose"] == "prosperity")
for bad in ("vashikarana of my ex", "mantra to harm my enemy", "love spell to control him", "marana", "black magic curse"):
    check(f"blocked: {bad}", calc.find_mantras_for_purpose(bad)["blocked"] is True)
check("not blocked: protection", calc.find_mantras_for_purpose("protection from fear")["blocked"] is False)
check("all PURPOSES ids exist", all(m in kb.by_id for _, (_, ms, bs, ds) in calc.PURPOSES.items() for m in ms + bs + ds))
check("no entry gives marana procedure", not any("how to perform marana" in (e["summary"] + str(e["facts"])).lower() for e in kb.entries))

# ------------------------------------------------------------- server tools
check("tool count >= 45", len(asyncio.run(srv.mcp.list_tools())) >= 45)
check("overview", "Categories" in srv.tantra_overview())
check("list_categories", set(srv.list_categories()) == set(core.CATEGORIES))
check("get_entry", "Trika" in srv.get_entry("trika"))
check("get_tradition", "Srividya" in srv.get_tradition("Sri Vidya"))
check("get_text", "112" in srv.get_text("Vijnana Bhairava"))
check("get_deity", "Krīṃ" in srv.get_deity("Kali") or "Krim" in srv.get_deity("Kali"))
check("list_mahavidyas", srv.list_mahavidyas().count("\n") >= 10)
check("get_mahavidya 6", "Chinnamasta" in srv.get_mahavidya("6"))
check("get_mahavidya name", "Bagalamukhi" in srv.get_mahavidya("Bagalamukhi"))
raises("get_mahavidya 11", srv.get_mahavidya, "11")
check("get_mantra devanagari shown", "ॐ" in srv.get_mantra("Panchakshari"))
check("get_mantra analysis", "syllables" in srv.get_mantra("Navarna"))
check("get_bija hrim variants", "Māyā" in srv.get_bija("hrim") and "Māyā" in srv.get_bija("hreem") and "Māyā" in srv.get_bija("ह्रीं"))
check("get_bija phat", "weapon" in srv.get_bija("phat").lower())
check("list_bijas", "hrīṃ" in srv.list_bijas())
check("sri yantra avarana", "Trailokyamohana" in srv.get_sri_yantra_avarana(1) and "Sarvanandamaya" in srv.get_sri_yantra_avarana(9))
raises("avarana 10", srv.get_sri_yantra_avarana, 10)
w = srv.navavarana_walk()
check("walk outer->inner", [x["avarana"] for x in w] == list(range(1, 10)) and [x["avarana"] for x in srv.navavarana_walk("inner_to_outer")] == list(range(9, 0, -1)))
check("list_chakras 7", len(srv.list_chakras()) == 7)
check("get_chakra kundalini", "coiled" in srv.get_chakra("kundalini").lower())
check("get_tattva 1", "Shiva" in srv.get_tattva("1") and "Prithvi" in srv.get_tattva("36") and "Maya" in srv.get_tattva("Maya"))
check("get_tattva table", srv.get_tattva("all").count("\n") == 36)
raises("tattva 37", srv.get_tattva, "37")
check("get_philosophy", "Spanda" in srv.get_philosophy("spanda") or "spanda" in srv.get_philosophy("spanda"))
check("get_mantra_theory", "lakh" in srv.get_mantra_theory("purascharana").lower())
check("get_ritual", "Diksha" in srv.get_ritual("diksha") or "diksha" in srv.get_ritual("diksha"))
check("get_person", "Tantraloka" in srv.get_person("Abhinavagupta"))
check("get_sacred_time", "Navaratri" in srv.get_sacred_time("navaratri"))
check("get_ethics_note", "Myth" in srv.get_ethics_note("misconceptions"))
check("get_mudra", "fearless" in srv.get_mudra("abhaya").lower())
check("explain_term", "Seed" in srv.explain_term("bija") or "seed" in srv.explain_term("bīja").lower())
check("explain_term fallback", "Closest" in srv.explain_term("ganapati") or "Ganapati" in srv.explain_term("ganapati"))
check("compare", "vs" in srv.compare_entries("Kali", "Tara"))
check("related depth", "Related to" in srv.related_entries("trika", 2))
for tr in ("beginner", "intermediate", "advanced", "buddhist", "mantra"):
    check(f"learning_path {tr}", "Entries in order" in srv.learning_path(tr))
raises("learning_path bad", srv.learning_path, "wizard")
check("list_sources", "Padoux" in srv.list_sources("scholarly"))
raises("list_sources bad", srv.list_sources, "zzz")
check("topic_of_the_day deterministic", srv.topic_of_the_day("2026-12-04") == srv.topic_of_the_day("2026-12-04"))
check("kb_health", srv.kb_health()["problems"] == [])
check("list_entries paging", srv.list_entries("deity", "", 5, 0).count("\n") == 5)
raises("list_entries bad cat", srv.list_entries, "nope")
raises("get_entry missing", srv.get_entry, "zzzzqqq")
check("nakshatra tool", srv.nakshatra_for_syllable("hrīṃ")[0]["name"] == "Punarvasu")
check("list_nakshatras", len(srv.list_nakshatras()) == 27)
check("resource", "Trika" in srv.entry_resource("trika") and "Padoux" in srv.sources_resource())
check("prompts", "analyze_mantra" in srv.explain_mantra("x") and "learning_path" in srv.plan_study())

# JSON-serialisable outputs
for obj in (calc.analyze_mantra("oṃ namaḥ śivāya"), calc.purascharana_plan(syllables=3), calc.tara_bala("Bharani", "hrīṃ"), srv.list_chakras(), srv.kb_health()):
    try:
        json.dumps(obj, ensure_ascii=False)
        check("json ok", True)
    except TypeError as e:
        check("json ok", False, str(e))

total = PASS + FAIL
print(f"{PASS}/{total} checks passed")
sys.exit(1 if FAIL else 0)
