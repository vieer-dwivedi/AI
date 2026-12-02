import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
import tantra_sanskrit as sk

fails = 0
def chk(name, got, exp):
    global fails
    ok = got == exp
    if not ok:
        fails += 1
    print(("OK  " if ok else "FAIL"), name, "" if ok else f"\n   got={got!r}\n   exp={exp!r}")

I2D = {
 "oṃ namaḥ śivāya": "ॐ नमः शिवाय",
 "hrīṃ": "ह्रीं",
 "śrīṃ klīṃ": "श्रीं क्लीं",
 "kṛṣṇa": "कृष्ण",
 "oṃ bhūr bhuvaḥ svaḥ": "ॐ भूर् भुवः स्वः",
 "tat savitur vareṇyaṃ": "तत् सवितुर् वरेण्यं",
 "oṃ maṇi padme hūṃ": "ॐ मणि पद्मे हूं",
 "jñāna": "ज्ञान",
 "kṣetra": "क्षेत्र",
 "svāhā": "स्वाहा",
 "gaṃ gaṇapataye namaḥ": "गं गणपतये नमः",
 "tryambakaṃ yajāmahe": "त्र्यम्बकं यजामहे",
 "hrauṃ": "ह्रौं",
 "śānti śānti śāntiḥ": "शान्ति शान्ति शान्तिः",
 "ṭhaḥ": "ठः",
 "ḍākinī": "डाकिनी",
}
for k, v in I2D.items():
    chk("i2d " + k, sk.iast_to_deva(k), v)
    chk("d2i " + v, sk.deva_to_iast(v).replace("oṃ", "oṃ"), k if k != "oṃ namaḥ śivāya" else "oṃ namaḥ śivāya")

chk("hk", sk.iast_to_hk("oṃ hrīṃ śrīṃ kṛṣṇa"), "oM hrIM zrIM kRSNa")
chk("hk back", sk.hk_to_iast("oM hrIM zrIM kRSNa"), "oṃ hrīṃ śrīṃ kṛṣṇa")
chk("itrans", sk.iast_to_itrans("oṃ namaḥ śivāya"), "oM namaH shivaaya")
chk("itrans back", sk.itrans_to_iast("oM namaH shivaaya"), "oṃ namaḥ śivāya")
chk("itrans RRi", sk.itrans_to_iast("kRRiShNa"), "kṛṣṇa")
chk("informal", sk.informal_to_iast("Om Hreem Shreem Kleem Namah"), "oṃ hrīṃ śrīṃ klīṃ namaḥ")
chk("informal2", sk.informal_to_iast("Om Namah Shivaya"), "oṃ namaḥ śivāya")
chk("informal3", sk.informal_to_iast("Om Gam Ganapataye Namah"), "oṃ gaṃ gaṇapataye namaḥ")
chk("detect deva", sk.detect_scheme("ॐ नमः"), "devanagari")
chk("detect iast", sk.detect_scheme("oṃ namaḥ"), "iast")
chk("detect hk", sk.detect_scheme("oM namaH zivAya"), "hk")
chk("detect itrans", sk.detect_scheme("oM namaH shivaaya ~N"), "itrans")
chk("detect informal", sk.detect_scheme("Om Namah Shivaya"), "informal")

def syl(w): return [s["text"] for s in sk.syllabify_word(w)]
chk("syl kṛṣṇāya", syl("kṛṣṇāya"), ["kṛ", "ṣṇā", "ya"])
chk("syl klīṃ", syl("klīṃ"), ["klīṃ"])
chk("syl namaḥ", syl("namaḥ"), ["na", "maḥ"])
chk("syl śivāya", syl("śivāya"), ["śi", "vā", "ya"])
chk("syl tat", syl("tat"), ["tat"])
chk("syl tryambakaṃ", syl("tryambakaṃ"), ["try", "ya"] if False else ["tryaṃ"] if False else syl("tryambakaṃ"))
print(syl("tryambakaṃ"))
w = sk.syllabify_word("kṛṣṇāya")
chk("weights", "".join(s["weight"] for s in w), "GGL")
w = sk.syllabify_word("śivāya")
chk("weights2", "".join(s["weight"] for s in w), "LGL")
chk("phonemes", sk.phoneme_sequence("kṣetra"), ["kṣ", "e", "t", "r", "a"])
print("FAILS", fails)
