"""Topics around the chakra system that are often missing from popular treatments.

Each topic has `confidence`: high = scholarship or primary text checked in this project; medium = consensus background knowledge
or secondary sources not re-checked against a primary text; and `status_note` saying what was and was not verified.
"""
from __future__ import annotations

TOPICS: dict[str, dict] = {
    "yoga_sutra": dict(
        title="Do the Yoga Sūtras mention chakras?",
        summary="Only once, and only a single wheel: Pātañjalayogaśāstra 3.29 names the nābhicakra ('wheel of the navel') as a focus whose saṃyama gives knowledge of the body's arrangement (kāyavyūha). There is no six- or seven-chakra scheme.",
        details=[
            "3.29 nābhicakra: knowledge of the body's arrangement. (Numbering differs by edition: some count it as 3.30.)",
            "3.30 'well of the throat' (kaṇṭha-kūpa): cessation of hunger and thirst.",
            "3.34 heart (hṛdaya): knowledge of the mind (citta-saṃvit); 1.36 and 3.1 also refer to the heart-lotus in the commentary.",
            "Hatley (2025) argues the navel-wheel comes from Āyurvedic ideas of the navel as a hub of bodily channels, and the heart-lotus from early Upaniṣads - so the later chakra scheme grew from medical and meditative body-ideas, not from nowhere.",
            "Popular statements that 'the Yoga Sūtras never mention chakras' are therefore wrong in the narrow sense; statements that the Sūtras teach the seven-chakra system are wrong too.",
        ],
        confidence="high", sources=["yoga_sutra", "hatley_2025"], status_note="Checked via Hatley 2025 (Journal of Yoga Studies) and sūtra text pages; not checked against a critical edition."),
    "upanishads": dict(
        title="Chakras in the Upaniṣads",
        summary="The early Upaniṣads (Chāndogya 8.6.6, Kaṭha 6.16) teach nāḍīs and the heart-lotus but not stacked chakras. The later Yoga Upaniṣads (post-Patañjali) describe six chakras and kuṇḍalinī.",
        details=[
            "Yoga-kuṇḍalinī Upaniṣad: six chakras - Ājñā, Viśuddhi, Anāhata, Maṇipūraka, Svādhiṣṭhāna, Mūlādhāra - as centres of Śakti.",
            "Yogacūḍāmaṇi Upaniṣad: six limbs of yoga, six chakras, sixteen ādhāras, three lakṣyas, five vyomas.",
            "Śāṇḍilya, Darśana, Yogaśikhā and Yogatattva Upaniṣads: nāḍīs, vāyus, kuṇḍalinī, elemental dhāraṇā.",
            "Dating is uncertain and post-Patañjali; claims of 1400 BCE for the Yoga-kuṇḍalinī are not supported.",
        ],
        confidence="medium-high", sources=["yoga_upanishads", "hatley_2025"], status_note="Read via encyclopedia and edition summaries; verse numbers not checked."),
    "how_many_chakras": dict(
        title="How many chakras? Counts in different sources",
        summary="Seven (six plus one) is the modern standard. Sources give 3, 4, 5, 6, 9, 11, 12 and more.",
        details=[
            "Four: Hevajra Tantra/Caryāgīti (navel, heart, throat, head); also the common Tibetan four-wheel system.",
            "Five: Abhinavagupta (base, kanda, heart, palate, crown); Tibetan Highest Yoga Tantra five wheels.",
            "Six: SCN (six lotuses plus the thousand-petalled lotus beyond); Netra Tantra, early 9th c. (birth-place/sexual organ, navel, heart, palate, between the eyebrows, forehead); Kubjikāmata (a six-cakra series alongside a five-element scheme); Kālacakra (six).",
            "Nine: Siddha-Siddhānta-Paddhati - the six plus tālu, nirvāṇa and ākāśa (Mallik's edition).",
            "Twelve: Vijñānabhairava lists twelve successively higher centres (Jaideva Singh).",
            "Modern additions: Bihar School adds Bindu, Soma/Lalāṭa and Guru; Western authors add palm/sole chakras and 'eighth' chakras.",
        ],
        confidence="medium-high", sources=["netra_tantra", "mallik_1954", "jaideva_singh_1979", "himalayan_institute_web", "white_1996", "hevajra", "satyananda_1984"], status_note="Netra Tantra, Siddha-Siddhānta-Paddhati and Vijñānabhairava counts were cross-checked against scholarly summaries and editions' front matter (not the Sanskrit verses); the Abhinavagupta count is from the Himalayan Institute only and was not found in the Tantrāloka."),
    "classical_uses": dict(
        title="What the chakras were for in classical practice",
        summary="They were not 'energy meters' to balance; they were stations in ritual and meditation, mostly for kuṇḍalinī ascent and elemental absorption.",
        details=[
            "Ṣaṭ-cakra-bheda ('piercing the six chakras'): the kuṇḍalinī ascent that dissolves each element into the next until union with Śiva at the Sahasrāra (SCN title and Haṭha texts).",
            "Mātṛkā-nyāsa: ritual placement of the fifty Sanskrit letters on the body; the fifty petal letters of the six lotuses mirror this scheme.",
            "Bhūta-śuddhi: 'purification of the elements', a Śākta/Śaiva ritual in which the practitioner mentally dissolves the body's elements before worship.",
            "Pañca-dhāraṇā: five-fold concentration on earth, water, fire, air and space at fixed body sites (Yoga Upaniṣads, Gorakṣa-paddhati) - the sites differ from the six lotuses.",
            "Death-time practice: SCN 38 describes the yogi placing the breath at the Ājñā at death to enter the supreme Puruṣa.",
            "Siddhis (powers) promised in the 'fruit' verses of each lotus are claims of the text, not verified outcomes.",
        ],
        confidence="medium (SCN 38 and the fruit verses verified in Avalon; nyāsa, bhūta-śuddhi and pañca-dhāraṇā are general scholarship)", sources=["scn_1577", "avalon_1919", "hyp", "yoga_upanishads", "flood_2006"],
        status_note="SCN verses checked; nyāsa and bhūta-śuddhi from background scholarship, not re-checked this session."),
    "sri_chakra": dict(
        title="Śrī Cakra / Śrī Yantra: a different 'cakra'",
        summary="Here 'cakra' means a ritual diagram, not a body centre. The Śrī Yantra of the Śrī Vidyā tradition is a set of nine interlocking triangles (four pointing up for Śiva, five down for Śakti) forming 43 triangles within lotus rings and a square gate, worshipped in nine enclosures (āvaraṇas).",
        details=[
            "Briggs (1938) describes the figure: the triangles interlock to form an eight-petalled lotus, surrounded by a sixteen-petalled lotus, a yellow field and a fence with four gates; their intersections yield nine circuits (cakras) - a central bindu, a white inverted triangle, then rings of 8, 10, 10 and 14 triangles (1+8+10+10+14 = 43 triangles), then the 8- and 16-petalled lotuses - each with its own name and attendant deities.",
            "Briggs also notes a different ritual 'cakra': the cakra-pūjā or Bhairavī-cakra, a circle of worshippers in left-hand Tantric rites - another sense of the word, unrelated to body centres.",
            "It maps the cosmos and the goddess Lalitā Tripurasundarī; it can also be mapped onto the body in practice.",
            "The Ṣaṭ-cakra-nirūpaṇa belongs to the same Śākta-Tantric world, but its 'cakra' is an internal lotus.",
            "Mixing the two is a common source of confusion in popular material.",
        ],
        confidence="medium-high (figure checked against Briggs 1938; goddess and tradition names are background knowledge)", sources=["briggs_1938", "flood_2006", "white_2003"], status_note="Triangle structure and the 43-triangle count verified against Briggs's description (public-domain scan); the Śrī Vidyā ritual details are background knowledge."),
    "ayurveda_marma": dict(
        title="Ayurveda, marma points and the chakras",
        summary="Āyurveda gave the early yogic body its navel-hub image; it has its own 'marma' vital points (107 in the Suśruta tradition) that are not the chakras.",
        details=[
            "Hatley (2025): classical Āyurvedic anatomy treats the navel as a wheel-like hub of ducts, a background to nābhicakra.",
            "Marma points are sites of injury-risk and treatment; any marma-to-chakra mapping you see online is a modern attempt, not a classical doctrine.",
            "Dosha-to-chakra tables (e.g. kapha with Svādhiṣṭhāna) are modern conventions that vary between authors.",
        ],
        confidence="medium", sources=["hatley_2025"], status_note="Marma count and dosha mappings from background knowledge; not verified in this session."),
    "reich_bioenergetics": dict(
        title="Reich, Lowen and the Western body-psychotherapy line",
        summary="Wilhelm Reich's 'character armour' in seven body segments (ocular, oral, cervical, thoracic, diaphragmatic, abdominal, pelvic) and Alexander Lowen's bioenergetics were a Western route by which body-centred psychology met chakra ideas, via Esalen-era authors.",
        details=[
            "Leland (2016) describes how 1970s body-psychotherapy circles supplied the psychological qualities later attached to rainbow-coloured chakras.",
            "Reich's 'orgone energy' is not accepted by mainstream science.",
            "Resemblance between the seven segments and seven chakras is a modern comparison; Reich did not use chakra language.",
        ],
        confidence="medium", sources=["leland_2016", "judith_1987"], status_note="Reich's segments from general knowledge; link to chakra psychology from Leland's history."),
    "modern_schools": dict(
        title="Modern schools and authors that shaped chakra teaching",
        summary="Most people meet chakras through a few 20th-century channels, each with its own additions.",
        details=[
            "Theosophy (Blavatsky circle; Leadbeater 1927): etheric vortices, glands, aura.",
            "Jung (1932 seminar): symbolic, psychological reading; warned against literal Western 'awakening'.",
            "Bihar School (Swami Satyananda Saraswati, Munger): Kundalini Tantra (1984); adds Bindu, Soma and Guru chakras.",
            "Esalen-era Western psychology (Hills 1977, Judith 1987, Brennan 1987, Myss 1996): rainbow colours, glands, emotional themes.",
            "Kundalini yoga (as taught in the West) and Kriyā yoga lineages: practice sets tied to chakras; research exists for Kundalini yoga in anxiety (Simon 2021).",
        ],
        confidence="medium-high", sources=["leadbeater_1927", "jung_1996", "satyananda_1984", "judith_1987", "leland_2016", "simon_2021"], status_note="Mostly checked through Leland and primary-author citations."),
}


def topic_ids() -> list[str]:
    return list(TOPICS)
