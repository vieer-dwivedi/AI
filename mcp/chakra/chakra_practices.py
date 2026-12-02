"""Practices associated with the chakras, with safety information and reflection prompts.

Honesty labels used on every practice:
  * `provenance`: 'classical' (in a Sanskrit text), 'modern' (a 20th/21st-century teaching convention), or 'mixed'.
  * `evidence`: what research exists on the *practice* (not on a chakra): see chakra_evidence.py grades.
Nothing here is medical advice. Forceful or retention-based breathwork carries real risks (see SAFETY).
"""
from __future__ import annotations

PRACTICES: dict[str, dict] = {
    "muladhara": dict(
        sound=dict(syllable="laṃ", how="Inhale, then chant 'lam' on one long exhalation at a comfortable low pitch, ending in a soft hum; 5-9 rounds.", provenance="classical (bīja) / modern (method)"),
        asana=["Tāḍāsana (mountain)", "Mālāsana (garland squat, if knees allow)", "Vīrabhadrāsana I", "Bālāsana (child's pose)"],
        asana_provenance="modern (asana-to-chakra pairings are 20th-c. teaching conventions; none is in the SCN)",
        pranayama=["Dīrgha (three-part) breathing with attention at the pelvic floor", "Mūla-bandha as a gentle lift (HYP ch. 3) - only after learning from a teacher"],
        mudra="Pṛthvī mudrā (thumb to ring finger) - modern hand-gesture convention; Mūla-bandha is the classical 'lock'.",
        meditation="Classical dhāraṇā (SCN): visualise a four-petalled crimson lotus, a yellow square, the bīja 'laṃ' at the centre; hold attention at the perineal region and repeat the syllable silently.",
        reflection=[
            "Where in my life do I feel most (and least) secure right now?",
            "Which basic routines (sleep, food, money, shelter) are stable, and which are shaky?",
            "What do I do when change threatens my sense of safety?",
            "When did I last feel at home in my body?",
            "Who or what do I trust, and why?",
        ],
        lifestyle=["Regular sleep and meal times", "Barefoot walking on natural ground", "Simple strength work (legs, glutes)"],
    ),
    "svadhisthana": dict(
        sound=dict(syllable="vaṃ", how="Chant 'vam' in a flowing low-mid pitch, letting the 'm' hum fill the lower abdomen; 5-9 rounds.", provenance="classical (bīja) / modern (method)"),
        asana=["Baddha-koṇāsana (bound angle)", "Kapotāsana-prep / pigeon (hips)", "Cat-cow with pelvic circles", "Upaviṣṭa-koṇāsana (wide-legged forward fold)"],
        asana_provenance="modern",
        pranayama=["Slow diaphragmatic breathing with the exhale longer than the inhale", "Śītalī (cooling breath) - modern association with the water element"],
        mudra="Varuṇa mudrā (little finger to thumb) - modern hand-gesture convention.",
        meditation="Classical dhāraṇā (SCN): a six-petalled vermilion lotus, a white crescent moon, the bīja 'vaṃ'; imagine fluid, rhythmic movement (waves).",
        reflection=[
            "What gives me pleasure without guilt, and what gives me pleasure that I later regret?",
            "How do I handle strong emotions: flow, freeze or flood?",
            "Where do I need softer or firmer boundaries in close relationships?",
            "When was I last playfully creative?",
            "What does healthy desire look like for me?",
        ],
        lifestyle=["Dance or free movement", "Time near water", "Creative play with no goal"],
    ),
    "manipura": dict(
        sound=dict(syllable="raṃ", how="Chant 'ram' with a clear, brighter tone, feeling the vibration at the upper abdomen; 5-9 rounds.", provenance="classical (bīja) / modern (method)"),
        asana=["Naukāsana (boat)", "Phalakāsana (plank)", "Ardha-matsyendrāsana (seated twist)", "Dhanurāsana (bow) - only if comfortable"],
        asana_provenance="modern",
        pranayama=["Kapālabhāti (a śat-karma, HYP 2.35) - only if healthy and taught; skip in pregnancy, uncontrolled hypertension, epilepsy, hernia, recent abdominal surgery", "Uḍḍīyāna-bandha on an empty stomach (classical; learn from a teacher)"],
        mudra="Sūrya/Agni mudrā (ring finger folded to thumb base) - modern convention.",
        meditation="Classical dhāraṇā (SCN): ten-petalled blue lotus, a red triangle with three svastikas, the bīja 'raṃ'; imagine steady warmth (a hearth fire).",
        reflection=[
            "Where do I act from will and where from habit or fear?",
            "What do I keep postponing, and what would make it possible to start?",
            "How do I treat my own mistakes?",
            "What am I willing to commit to for the next 30 days?",
            "When do I confuse control with strength?",
        ],
        lifestyle=["A small daily commitment kept", "Regular exercise", "Regular meals; limit overeating or fasting extremes"],
    ),
    "anahata": dict(
        sound=dict(syllable="yaṃ", how="Chant 'yam' softly with a warm, medium pitch; feel the sternum vibrate; 5-9 rounds.", provenance="classical (bīja) / modern (method)"),
        asana=["Bhujaṅgāsana (cobra, gentle)", "Uṣṭrāsana (camel) - only with a healthy back", "Anjaneyāsana (low lunge, arms up)", "Matsyāsana (fish) - gentle variation"],
        asana_provenance="modern",
        pranayama=["Slow coherent breathing (about 5-6 breaths per minute), a pace studied for autonomic effects (Zaccaro 2018; Bernardi 2001)", "Heart-centred attention with relaxed breath"],
        mudra="Padma / Hṛdaya mudrā (hands in a lotus shape at the chest) - modern convention.",
        meditation="Classical dhāraṇā (SCN): a twelve-petalled lotus, a smoke-coloured hexagram, the bīja 'yaṃ', the eight-petalled heart lotus with the wish-fulfilling tree; listen for the 'anāhata' (unstruck) quiet sound.",
        reflection=[
            "Whom do I love, and do they know it?",
            "What grief am I carrying that I have not allowed myself to feel?",
            "Is there someone I could forgive for my own sake, without excusing harm?",
            "Do I give more than I can sustain, or hold back more than I want to?",
            "What does compassion for myself look like today?",
        ],
        lifestyle=["Time with people you trust", "Acts of kindness", "Writing a letter you do not send"],
    ),
    "vishuddha": dict(
        sound=dict(syllable="haṃ", how="Chant 'ham' in an open, medium pitch; feel the vibration at the throat; 5-9 rounds. Stop if the voice strains.", provenance="classical (bīja) / modern (method)"),
        asana=["Matsyāsana (gentle fish)", "Siṃhāsana (lion's breath)", "Neck-friendly cat-cow", "Setu-bandha (bridge) with a relaxed neck"],
        asana_provenance="modern",
        pranayama=["Ujjāyī (HYP 2.44 lists it among the eight kumbhakas) - gentle throat narrowing, no strain", "Bhrāmarī (humming bee breath): humming raises nasal nitric oxide (Weitzberg 2002)", "Jālandhara-bandha only with instruction"],
        mudra="Granthita / Akasha mudrā - modern convention; Khecarī mudrā is a classical advanced practice not to be attempted unguided.",
        meditation="Classical dhāraṇā (SCN): a sixteen-petalled smoky-purple lotus carrying the vowels, a white circle, the bīja 'haṃ'; sound as the condition of speech.",
        reflection=[
            "What have I been wanting to say and have not?",
            "Do I speak what I believe, or what keeps the peace?",
            "How well do I listen?",
            "When does my voice become harsh or flat?",
            "What would a truthful, kind sentence look like in my hardest conversation?",
        ],
        lifestyle=["Singing or humming", "Journaling", "Rest the voice when hoarse"],
    ),
    "ajna": dict(
        sound=dict(syllable="oṃ", how="Chant a long 'o-m' (a-u-m) with the 'm' hum prolonged; 5-9 rounds. The brow centre pairs with the praṇava in the SCN.", provenance="classical (praṇava) / modern (method)"),
        asana=["Bālāsana with forehead resting on the mat", "Sukhāsana or Padmāsana (seated)", "Utthita-Hasta-Padāṅguṣṭhāsana variations for balance (steady gaze)"],
        asana_provenance="modern",
        pranayama=["Nāḍī-śodhana (alternate-nostril breathing; HYP 2.7-10 as purification) - gentle, no retention to start", "Bhrāmarī"],
        mudra="Śāmbhavī mudrā (gaze at the brow centre) - classical but can strain the eyes; practise softly and briefly. Jñāna mudrā is a modern default for seated meditation.",
        meditation="Classical dhāraṇā (SCN): a white two-petalled lotus with 'haṃ' and 'kṣaṃ', Itara-liṅga and praṇava in a triangle; or traṭaka (candle gazing, a śat-karma).",
        reflection=[
            "What do I notice when I am quiet and attentive?",
            "Where do I trust my first impression, and where do I second-guess it?",
            "What pattern keeps repeating that I could see more clearly?",
            "Do I imagine possibilities, or only what could go wrong?",
            "What question would I like to sit with for a week?",
        ],
        lifestyle=["Journaling dreams or hunches (treat as hypotheses)", "Time away from screens", "Sketching or visualisation exercises"],
    ),
    "sahasrara": dict(
        sound=dict(syllable="oṃ / silence", how="After chanting, sit in silence for 1-3 minutes with soft awareness at the top of the head.", provenance="classical (praṇava) / modern (method)"),
        asana=["Śavāsana", "Sukhāsana / Padmāsana (seated)", "Śīrṣāsana (headstand) is traditional but higher-risk; skip unless you have been trained"],
        asana_provenance="modern",
        pranayama=["Natural, unforced breath (Kevala-kumbhaka is an advanced concept; not for self-teaching)", "Slow breath awareness"],
        mudra="Bhairava / Lotus mudrā (hands together above the head) - modern convention.",
        meditation="Classical dhāraṇā (SCN): the thousand-petalled lotus above the head, whiter than the moon, with nectar descending; or open awareness / non-dual contemplation.",
        reflection=[
            "What gives my life meaning?",
            "When did I last feel part of something larger?",
            "What am I holding on to that I could loosen?",
            "How do I make space for stillness?",
            "What practices keep me grounded as I seek meaning?",
        ],
        lifestyle=["Time in nature or silence", "Reading contemplative texts", "Service to others"],
    ),
}

# Session building blocks (used by chakra_engine.build_session)
GOAL_TO_CHAKRAS: dict[str, list[str]] = {
    "grounding": ["muladhara"],
    "calm": ["anahata", "ajna"],
    "energy": ["manipura"],
    "creativity": ["svadhisthana", "vishuddha"],
    "confidence": ["manipura", "vishuddha"],
    "compassion": ["anahata"],
    "expression": ["vishuddha"],
    "focus": ["ajna", "manipura"],
    "insight": ["ajna", "sahasrara"],
    "sleep": ["muladhara", "sahasrara"],
    "full_journey": ["muladhara", "svadhisthana", "manipura", "anahata", "vishuddha", "ajna", "sahasrara"],
}

SAFETY = {
    "general": [
        "This is educational content about a spiritual/yogic framework, not medical or mental-health advice. Chakras are not established physical structures.",
        "Do not use chakra practice in place of medical or psychological care. See a clinician for persistent pain, breathlessness, dizziness, chest symptoms, mood changes or thoughts of self-harm (in India: Tele-MANAS 14416 or 1-800-891-4416).",
        "Practise on a quiet, safe surface; stop if you feel dizzy, panicky, numb, or dissociated, and return to normal breathing and an ordinary activity.",
    ],
    "breath": [
        "Forceful breathing (bhastrikā, kapālabhāti, rapid 'breath of fire') and long retentions (kumbhaka) are not for beginners and are best learned from a qualified teacher.",
        "Avoid or get medical advice first for: pregnancy, uncontrolled high blood pressure, heart or lung disease, epilepsy, glaucoma or eye-pressure problems, recent surgery, panic disorder.",
        "Yoga adverse events (e.g. musculoskeletal injury, vascular events with neck extension/inversions) are documented in case reports (Cramer 2013).",
    ],
    "kundalini_and_meditation": [
        "Intense practice can trigger anxiety, depersonalisation, insomnia, energy surges or distressing visions in some people (Lindahl 2017; Farias 2020; Greyson 1993). This is not proof of 'awakening'.",
        "If distress persists for more than a few days, stop intense practice, ground yourself (sleep, food, walking, human contact) and seek help from a clinician familiar with contemplative practice; DSM-5 recognises 'religious or spiritual problem' as a legitimate clinical focus (APA 2013).",
        "Traditional sources stress preparation, ethical grounding (yama/niyama) and a teacher before kuṇḍalinī work.",
    ],
    "sound_and_voice": [
        "Chant at a comfortable pitch and volume; stop if you strain the voice. Humming/chanting is generally gentle but avoid if you have a voice disorder without advice.",
    ],
    "headstand_inversions": [
        "Inversions (śīrṣāsana, sarvāṅgāsana, halāsana) load the neck; avoid unless taught, and skip with neck problems, high blood pressure, glaucoma, or during menstruation or pregnancy per your teacher/clinician.",
    ],
}

CONTEXT_NOTE = (
    "Why do practices 'feel' like energy moving? Plausible, evidence-based frames: slow breathing and chanting change heart-rate variability and baroreflex activity "
    "(Bernardi 2001; Zaccaro 2018; Russo 2017), directed attention to a body region trains interoception (Farb 2015), humming increases nasal nitric oxide (Weitzberg 2002), "
    "and expectation/ritual shape experience. None of this requires - or demonstrates - the physical reality of chakras."
)
