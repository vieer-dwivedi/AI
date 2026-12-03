"""Graded evidence map: what research does and does not support about chakra-related claims.

Grades (applied to the CLAIM, not to the tradition):
  A  strong      - multiple well-conducted RCTs / consistent meta-analyses
  B  moderate    - some RCTs or systematic reviews, with limitations (small n, heterogeneity, blinding problems)
  C  preliminary - pilot studies, small physiological experiments, model papers
  D  anecdotal   - case reports, clinical experience, unreplicated instrument reports
  X  unsupported - no valid evidence, or evidence against
  H  historical  - a question of textual/cultural history, settled by scholarship rather than experiment

A grade for a practice (e.g. slow breathing) says nothing about whether chakras exist.
"""
from __future__ import annotations

EVIDENCE: list[dict] = [
    dict(id="chakras_physical_structures", claim="Chakras are physical or measurable structures in the body.", grade="X",
         summary="No validated anatomical or physiological identification. Instrument recordings reported by Motoyama (1981) and Hunt (1996) are unreplicated; Moga (2022) is a narrative review of those and a few clinical papers; mainstream physiology does not recognise chakras. The classical texts themselves describe a subtle (non-physical) body.",
         sources=["motoyama_1981", "hunt_1996", "moga_2022", "gray_anatomy"], topics=["existence", "anatomy", "measurement"]),
    dict(id="chakra_plexus_gland_map", claim="Chakras correspond to nerve plexuses and endocrine glands.", grade="X",
         summary="The plexus and gland assignments are 20th-century Western proposals (Leadbeater; gland links added in the 1920s-50s) and they differ between authors. Plexuses and glands are real; the correspondence to chakras is a metaphor without empirical support.",
         sources=["leadbeater_1927", "leland_2017_quest", "gray_anatomy"], topics=["anatomy", "endocrine"]),
    dict(id="energy_field_sensing", claim="Humans (practitioners) can sense a human energy field/aura.", grade="X",
         summary="In a JAMA test, 21 therapeutic-touch practitioners could not detect which of their hands was near the experimenter's better than chance (about 44% vs 50% expected). Aura reports have been linked to synaesthesia-like perception in self-described mystics (Milán 2012).",
         sources=["rosa_1998", "milan_2012"], topics=["aura", "biofield", "perception"]),
    dict(id="biofield_therapy_effects", claim="Biofield therapies (Reiki, therapeutic touch, healing touch) improve symptoms.", grade="C",
         summary="A best-evidence synthesis of 66 clinical studies (medium quality overall) reported strong evidence for reduced pain intensity in pain populations, moderate evidence for hospital and cancer pain, hospital anxiety and agitation in dementia, and inconclusive findings for other outcomes. Even where symptoms improve, this does not show that a subtle energy field is the mechanism (relaxation, touch, expectation and attention are alternative explanations).",
         sources=["jain_mills_2010", "rubik_2015"], topics=["biofield", "clinical", "energy healing"]),
    dict(id="chakra_balancing_clinical", claim="'Chakra balancing' as a treatment improves health outcomes.", grade="D",
         summary="No rigorous controlled trials of chakra-balancing as such were identified in the sources used here; evidence concerns related practices (yoga, breathing, meditation, biofield touch). Treat effects as unproven for the chakra-specific component.",
         sources=["moga_2022", "jain_mills_2010"], topics=["clinical", "healing"]),
    dict(id="slow_breathing_physiology", claim="Slow/yogic breathing changes autonomic and psychological state.", grade="B",
         summary="Systematic reviews report links between slow breathing (about 6 breaths/min or less) and increased heart-rate variability, lower anxiety and improved mood, with heterogeneous methods; pranayama reviews are similarly positive but low-to-moderate quality. A 2025 meta-analysis of six RCTs in people with mental disorders (Mütze) found short-term symptom reductions versus passive controls (SMD about -0.27 intention-to-treat, -0.35 per-protocol) but cannot show long-term benefit. A respiratory vagal stimulation model has been proposed to explain contemplative effects.",
         sources=["zaccaro_2018", "russo_2017", "jayawardena_2020", "mutze_2025", "gerritsen_band_2018"], topics=["pranayama", "breath", "hrv", "vagus"]),
    dict(id="mantra_chanting_physiology", claim="Mantra/OM chanting has measurable physiological effects.", grade="C",
         summary="Bernardi (2001, BMJ) found that yoga mantras and rosary prayer at roughly six breaths a minute increased cardiovascular rhythm coherence and baroreflex sensitivity in small samples; Kalyani (2011) reported limbic-region deactivation during OM chanting in a 12-person fMRI pilot. Both are small and not chakra-specific.",
         sources=["bernardi_2001", "kalyani_2011"], topics=["mantra", "sound", "om", "chanting"]),
    dict(id="humming_nitric_oxide", claim="Humming (as in bhrāmarī) alters nasal gas exchange.", grade="C",
         summary="Humming markedly increases nasal nitric oxide compared with quiet exhalation in healthy volunteers (Weitzberg & Lundberg 2002). Physiology is established for this narrow effect; clinical benefits of bhrāmarī are not shown by that study.",
         sources=["weitzberg_2002"], topics=["bhramari", "humming", "sound"]),
    dict(id="yoga_for_anxiety", claim="Yoga reduces anxiety.", grade="C",
         summary="Cramer 2018 (8 RCTs, 319 participants): small short-term effects on anxiety versus no treatment (SMD about -0.43) and effects mainly in people with elevated anxiety without a formal diagnosis; evidence for DSM-diagnosed anxiety disorders was inconclusive, risk of bias was often unclear, and the few trials reporting safety found no excess injuries. A later meta-analysis (Vollbehr 2018, mostly low-quality trials) found no benefit of hatha yoga over treatment as usual or active controls in mood and anxiety disorders, though yoga beat psychoeducation for depression.",
         sources=["cramer_2018", "vollbehr_2018"], topics=["yoga", "anxiety", "clinical"]),
    dict(id="kundalini_yoga_gad", claim="Kundalini yoga helps adults with generalized anxiety disorder.", grade="B",
         summary="An RCT (n=226) found 54% responders with Kundalini yoga vs 33% with stress education at 12 weeks (71% with CBT). Kundalini yoga was not shown non-inferior to CBT, and benefit over stress education was not statistically significant at 6 months. CBT remains first-line.",
         sources=["simon_2021", "shannahoff_2004"], topics=["kundalini", "yoga", "anxiety", "clinical"]),
    dict(id="interoception_mechanism", claim="Directing attention to body regions (as in chakra meditation) changes interoceptive awareness.", grade="C",
         summary="Contemplative practice is hypothesised to refine interoception and body awareness (Farb 2015); the MAIA questionnaire (Mehling 2012) measures related constructs. Chakra-specific attention has not been isolated in trials.",
         sources=["farb_2015", "mehling_2012"], topics=["interoception", "body awareness", "meditation"]),
    dict(id="meditation_adverse_effects", claim="Meditation and yoga can cause adverse effects.", grade="B",
         summary="Reviews and mixed-methods studies document adverse experiences (e.g. anxiety, depersonalisation, insomnia, somatic energy-like sensations) in a minority of practitioners (Lindahl 2017; Farias 2020), and case reports describe yoga-related physical injuries (Cramer 2013).",
         sources=["lindahl_2017", "farias_2020", "cramer_2013_ae", "greyson_1993"], topics=["safety", "kundalini", "adverse effects"]),
    dict(id="chakra_colour_function", claim="Each chakra has a specific colour/frequency that affects its function.", grade="X",
         summary="Rainbow colours were assigned to chakras in the 1930s-70s; the classical texts give different colours; no experimental evidence supports colour- or Hz-specific chakra effects.",
         sources=["leland_2017_quest", "scn_1577"], topics=["colour", "frequency", "sound"]),
    dict(id="ida_pingala_hemispheres", claim="Iḍā and piṅgalā correspond to the brain's hemispheres.", grade="X",
         summary="A popular modern reading, not in the Sanskrit texts and not an established anatomical identification. The alternating dominance of one nostril (the nasal cycle) is real physiology, and svara yoga assigns it symbolic meaning.",
         sources=["hyp", "mallinson_singleton_2017"], topics=["nadi", "anatomy"]),
    dict(id="chakra_history_modern_layers", claim="The seven-colour, gland-linked chakra system is ancient.", grade="H",
         summary="Scholarship (White, Sanderson, Leland) shows the stacked-chakra concept emerges in tantric sources c. 8th-10th c., the six-lotus form in the 16th c., and the seven-colour system in the 20th c.",
         sources=["white_1996", "sanderson_2009", "leland_2016"], topics=["history"]),
    dict(id="chakra_psychology_utility", claim="Chakra themes are a useful reflective framework.", grade="D",
         summary="As a reflective or narrative scheme (like many typologies) it can organise self-inquiry; no validated psychometric instrument exists for 'chakra balance', and the themes are Western-modern (Judith 1987). Value is subjective and not diagnostic.",
         sources=["judith_1987", "leland_2016"], topics=["psychology", "self-reflection"]),
]

GRADE_LEGEND = {
    "A": "strong (multiple well-conducted RCTs / consistent meta-analyses)",
    "B": "moderate (some RCTs or systematic reviews with limitations)",
    "C": "preliminary (pilots, small physiological experiments, model papers)",
    "D": "anecdotal / unreplicated reports / subjective utility",
    "X": "unsupported (no valid evidence, or evidence against)",
    "H": "historical question (settled by textual scholarship, not experiment)",
}

BOTTOM_LINE = (
    "Chakras are best understood as a symbolic, practice-oriented map from Indian tantric yoga, not as demonstrated anatomy. "
    "Some practices that traditions pair with chakras (slow breathing, mantra, mindful body attention, yoga) have real if modest evidence for stress and anxiety outcomes; "
    "that evidence does not validate chakras themselves, and chakra-balancing as a treatment is unproven. Practices carry non-trivial risks if forced."
)
