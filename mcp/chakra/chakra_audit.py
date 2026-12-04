"""Primary-text audit: what was checked against the full text of Avalon's 1919 translation of the Ṣaṭ-cakra-nirūpaṇa (SCN).

Method: the whole translation (Arthur Avalon, The Serpent Power, public-domain scan on archive.org) was downloaded and the verse
translations for SCN 1-41 were read (verses 10, 11 and 28 are lost in the OCR and were confirmed from the surrounding commentary or
from the verses that follow). Status values:
  confirmed  - the statement in chakra_data.py matches the translated verse
  corrected  - an earlier statement in this knowledge base was wrong or imprecise and has been changed
  commentary - supported by Kālīcaraṇa's commentary or a later text, not by the verse itself
  later      - NOT in the SCN; a later or modern addition (kept only where flagged)
The audit is of the English translation and its commentary, not of the Sanskrit manuscripts. Verse numbers follow Avalon.
"""
from __future__ import annotations

SOURCE = "Avalon (Woodroffe) 1919, The Serpent Power, translation of SCN with Kālīcaraṇa's commentary (full text read 2026-12-02)"
LIMITS = ("OCR of a public-domain scan; verses 10, 11 and 28 are partly lost in the OCR; English translation only (Sanskrit not independently checked); "
          "dating of the text (1526 vs 1577) not settled by the translation itself.")

AUDIT: list[dict] = [
    dict(chakra="muladhara", verse="4", claim="Four crimson petals, letters Va to Sa golden, lotus hangs head-downward at the mouth of the suṣumnā below the genitals and above the anus.", status="confirmed"),
    dict(chakra="muladhara", verse="5", claim="Yellow square earth region surrounded by eight shining spears; the earth-bīja within.", status="confirmed"),
    dict(chakra="muladhara", verse="6", claim="Earth-bīja rides the king of elephants and carries on its lap the four-armed, four-faced child Creator (Brahmā).", status="confirmed"),
    dict(chakra="muladhara", verse="7", claim="Dākinī dwells here: four-armed, red-eyed.", status="confirmed"),
    dict(chakra="muladhara", verse="8-9", claim="Lightning-like triangle Kāmarūpa/Traipura with the vāyu Kandarpa; Svayambhū-liṅga inside.", status="confirmed"),
    dict(chakra="muladhara", verse="10", claim="Sleeping Kuṇḍalinī coils three and a half times around the liṅga, covering the mouth of Brahma-dvāra.", status="confirmed"),
    dict(chakra="muladhara", verse="13", claim="Fruit: lord of speech, king among men, learned, free from disease, glad.", status="corrected", note="An earlier summary said only 'eloquence, health, bliss'; now follows the verse."),
    dict(chakra="svadhisthana", verse="14", claim="Six vermilion petals at the root of the genitals, letters Ba to La with bindu, lightning-coloured.", status="confirmed"),
    dict(chakra="svadhisthana", verse="15", claim="White half-moon water region of Varuṇa; the bīja Vaṃ on a makara.", status="confirmed"),
    dict(chakra="svadhisthana", verse="16-17", claim="Hari (blue-bodied, yellow-robed, four-armed) and Rākiṇī (blue-lotus coloured, armed).", status="confirmed", note="The earlier line 'on Garuḍa' was removed: Garuḍa is not in the verse."),
    dict(chakra="svadhisthana", verse="18", claim="Fruit: freedom from enemies such as ahaṃkāra, lordship among yogis, fluent speech.", status="corrected", note="The list of six passions is not in the verse; it was a later gloss and has been dropped from 'fruit'."),
    dict(chakra="manipura", verse="19", claim="Ten petals at the root of the navel, rain-cloud coloured, letters Ḍa to Pha blue-lotus coloured; triangular fire region with three svastikas and the fire-bīja.", status="confirmed", note="Verse numbering corrected: Maṇipūra begins at SCN 19, not 20."),
    dict(chakra="manipura", verse="20", claim="Fire-bīja seated on a ram; in its lap Rudra, vermilion in hue and white with ashes, ancient, three-eyed.", status="corrected", note="An earlier edit said 'bull-mounted'; the verse says the fire-bīja sits on a ram and Rudra sits in its lap."),
    dict(chakra="manipura", verse="21", claim="Lākinī: dark-complexioned, yellow-robed, four-armed; fruit: power to destroy and create.", status="confirmed"),
    dict(chakra="anahata", verse="22", claim="Twelve letters Ka to Ṭha vermilion; lotus colour of the bandhūka flower; wishing-tree; smoke-coloured six-cornered air region.", status="confirmed", note="Verse numbering corrected: Anāhata is SCN 22-27 (earlier 24)."),
    dict(chakra="anahata", verse="23", claim="Air-bīja, grey like smoke, four-armed, on a black antelope; within it the stainless Lord like the Sun (Īśa in the commentary).", status="confirmed"),
    dict(chakra="anahata", verse="24-25", claim="Kākinī yellow like new lightning, three-eyed; Bāṇa-liṅga inside a Śakti-triangle.", status="confirmed"),
    dict(chakra="anahata", verse="26-27", claim="Fruit: lord of speech, Īśvara-like power, control of the senses, entering another's body.", status="confirmed"),
    dict(chakra="vishuddha", verse="28-29", claim="Sixteen smoky-purple petals with red vowels; circular ether region white like the full moon; Ambara on a snow-white elephant; five-faced, ten-armed Sadāśiva united with Girijā.", status="confirmed", note="Vowels-red and smoky-purple appear in the commentary's quotation; the Sadāśiva and elephant details are in the verse."),
    dict(chakra="vishuddha", verse="30", claim="Śākinī in yellow with bow, arrow, noose and goad; moon region without the hare-mark; gateway of great liberation.", status="confirmed"),
    dict(chakra="vishuddha", verse="31", claim="Fruit: great sage, eloquent, sees the three times, free of disease and sorrow, long-lived.", status="confirmed"),
    dict(chakra="ajna", verse="32", claim="Moon-white lotus with two petals Ha and Kṣa; Hākinī with six faces and six arms.", status="confirmed"),
    dict(chakra="ajna", verse="33", claim="Subtle mind (manas) dwells here; Itara-Śiva in liṅga form within the yoni-triangle; the first bīja of the Vedas (praṇava).", status="confirmed"),
    dict(chakra="ajna", verse="32-39", claim="The deity 'Śambhu' and the explicit words 'between the eyebrows'.", status="corrected", note="Not in the verses: the deity named in the verse is Itara-Śiva; the brow location comes from the commentarial tradition and Gorakṣaśataka 16. Data changed accordingly."),
    dict(chakra="ajna", verse="34", claim="Fruit: entering another's body, mastery of śāstras, unity with Brahman, powers, long life, creating and destroying the three worlds.", status="corrected", note="An earlier summary ('liberation from past karma') was not in the verse."),
    dict(chakra="ajna", verse="35-39", claim="Praṇava in the triangle with crescent, bindu and nāda above; a flame-like light; Viṣṇu's abode where the yogi places the breath at death; Mahānāda above Ājñā.", status="confirmed"),
    dict(chakra="sahasrara", verse="40", claim="Thousand-petalled lotus below Visarga, whiter than the full moon, head turned downward, filaments tinged like the young sun, petals carry the letters beginning with A.", status="confirmed"),
    dict(chakra="sahasrara", verse="41", claim="Full moon without the hare-mark; within it the lightning-like triangle and the Great Void.", status="confirmed"),
    dict(chakra="sahasrara", verse="40", claim="50 letters repeated twenty times (50 x 20 = 1000).", status="commentary", note="The multiplication is stated in the commentary tradition; the verse names the letters from A."),
    dict(chakra="all", verse="-", claim="Gorakṣaśataka c. 13th c. and its 'element map' (earth heart, water throat, fire palate, air brows, space brahmarandhra).", status="corrected",
         note="Gorakṣaśataka is dated c. 11th-12th c. and already lists the six-lotus petal counts (15-16) and the three granthis; the element map belongs to the Gorakṣa-paddhati."),
    dict(chakra="all", verse="-", claim="Netra Tantra six cakras: pelvic floor, navel, heart, palate, eyebrow, crown.", status="corrected",
         note="Scholarly summaries (OCHS; Kṣemarāja's names) place the sixth at the forehead (nāda) and the first at the 'birth' site at the sexual organ; the Himalayan Institute's 'crown' was not borne out. Text dated early 9th c."),
    dict(chakra="all", verse="-", claim="Siddha-Siddhānta-Paddhati describes nine cakras.", status="confirmed", note="Mallik's edition summary: the six plus tālu, nirvāṇa, ākāśa; SSP 2.31 formula 'nine cakras, sixteen ādhāras, three lakṣyas, five vyomas'."),
    dict(chakra="all", verse="-", claim="Vijñānabhairava refers to twelve centres.", status="confirmed", note="Jaideva Singh's glossary lists twelve successively higher centres (kramadvādaśaka)."),
    dict(chakra="all", verse="-", claim="Abhinavagupta describes five cakras (base, kanda, heart, palate, crown).", status="commentary", note="Reported only by the Himalayan Institute; not located in the Tantrāloka. Treat as secondary."),
    dict(chakra="all", verse="-", claim="Gorakṣa-paddhati element map (earth heart, water throat, fire palate, air brows, space brahmarandhra).", status="commentary", note="Confirmed in a single secondary summary (Himalayan Institute citing the text); the verses were not read."),
    dict(chakra="all", verse="-", claim="Śrī Cakra: nine interlocking triangles forming 43 triangles within lotus rings, nine circuits.", status="confirmed", note="Checked against Briggs (1938): central bindu, inverted triangle, rings of 8, 10, 10 and 14 triangles (1+8+10+10+14 = 43), 8- and 16-petalled lotuses, yellow field, four-gated fence."),
    dict(chakra="all", verse="-", claim="Rainbow colours, glands, plexuses, planets, Hz values, 'blocked chakra' language.", status="later", note="None of these appears in the SCN translation; they are 20th-century or later additions (see chakra_history, chakra_correspondences)."),
]


def summary() -> dict:
    counts: dict[str, int] = {}
    for a in AUDIT:
        counts[a["status"]] = counts.get(a["status"], 0) + 1
    return dict(source=SOURCE, limits=LIMITS, counts=counts, total=len(AUDIT))
