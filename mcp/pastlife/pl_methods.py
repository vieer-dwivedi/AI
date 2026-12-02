"""Methods of past-life regression and related practices: inductions, bridges, exploration, closing, schools and session structure.

Everything is written as description of how practitioners work, with the evidence caveat that no regression technique has been
shown to retrieve verifiable memories of earlier lives. Scripts are original wording and use an 'imagery' framing, which
is the ethical-practice recommendation (see pl_safety).
"""

from pl_kb import E

TECHNIQUES = [
    # ---- foundations ----
    E("tech_what_is_plr", "technique", "What past-life regression is, procedurally",
      "A guided imagery or hypnosis procedure in which a person is invited to experience scenes presented as earlier-life memories, often with a therapeutic aim.",
      ["Typical sequence: intake and consent, relaxation/induction, deepening, a bridge to a scene, exploration of the scene (who, where, when), the death scene, the between-lives state, integration, return and grounding, discussion.",
       "Two broad uses: (1) therapeutic (symptoms, relationships, meaning) and (2) exploratory/spiritual. Researchers also study regression as an experimental method (Spanos, Wambach).",
       "What it is not: a verified method of recovering memories. Controlled research shows content tracks suggestion and expectation; see get_evidence."],
      ["definition", "overview", "procedure", "plr"], [], "method"),
    E("tech_hypnosis_basics", "technique", "Hypnosis as used in regression",
      "A procedure in which suggestions for altered experience are given after an induction; response varies strongly between people (hypnotisability).",
      ["Two main theories: state theories (a distinct trance-like state, dissociation) and sociocognitive theories (role enactment, expectation, imagination, compliance with the situation's demands). Spanos and Kirsch argued the second; mainstream researchers agree that hypnosis does not improve memory accuracy but can raise confidence in memories.",
       "Hypnotisability is roughly normally distributed: ~10-15% highly responsive, ~10-15% low, most moderate. High hypnotisability predicts vivid past-life experiences but not that they are credited (Spanos 1991).",
       "'Trance logic': hypnotised people tolerate logical contradictions (e.g., seeing a real person and a hallucinated double); researchers disagree on whether it distinguishes hypnosis from imagination (McConkey, Bryant, Bibb & Kihlstrom, J Abnormal Psychology 100, 1991).",
       "Adverse effects of clinical hypnosis are usually mild and brief (headache, drowsiness, dizziness, anxiety); serious effects have been reported mainly after stage hypnosis and in poorly managed memory work (Gruzelier 2006)."],
      ["hypnosis", "trance", "hypnotisability", "suggestibility", "sociocognitive"], ["Gruzelier J, Contemporary Hypnosis 17(4), 2006", "Lynn SJ, Kirsch I, Terhune DB, Green J, Applied Cognitive Psychology 34(6), 2020"], "mixed"),
    E("tech_intake_consent", "technique", "Intake, expectations and informed consent",
      "Before regression the practitioner gathers history, screens for contraindications and explains what the experience is and is not.",
      ["Typical intake: reasons for coming, mental-health history, medication, trauma history, dissociation or psychosis history, history of seizures, pregnancy, alcohol/drug use, support network.",
       "Consent should state plainly: the experience may be vivid and emotional; there is no scientific evidence that it is a memory of a former life; images can feel real and still be imagined; the person can stop at any time; sessions may be recorded; confidentiality limits.",
       "Expectation management: ask what the person believes and hopes. Strong beliefs (positive or negative) shape content (Spanos 1991); an ethical practitioner does not suggest a particular era, sex or role."],
      ["intake", "consent", "screening", "expectations"], ["see pl_safety"], "guidance"),
    # ---- inductions ----
    E("tech_induction_progressive_relaxation", "technique", "Induction: progressive muscle relaxation",
      "Systematic tensing and relaxing of muscle groups to reach a calm, absorbed state (Jacobson-style).",
      ["Typical order: feet, calves, thighs, abdomen, hands and arms, shoulders, neck, face. 5-10 minutes. Suitable for first sessions and for anxious clients because the person keeps a sense of control."],
      ["relaxation", "pmr", "jacobson"], [], "method"),
    E("tech_induction_eye_fixation", "technique", "Induction: eye fixation and eye closure",
      "The person fixes gaze on a point until eyes tire, then closes them following suggestions of heaviness.", [], ["eye fixation", "braid"], [], "method"),
    E("tech_induction_rapid", "technique", "Induction: rapid and instant inductions",
      "Fast induction methods (handshake interrupt, Elman-style) used by some regression therapists for people who respond readily.",
      ["Fast inductions rely on surprise and expectancy and are not suited to anxious or dissociation-prone clients; they give little time for consent in the moment, so many ethical codes advise against them with first-time clients."],
      ["rapid induction", "elman", "instant"], [], "method"),
    E("tech_induction_breath_imagery", "technique", "Induction: breath awareness and imagery (non-hypnotic guided meditation)",
      "Attention to breathing followed by guided imagery; used by those who do not use formal hypnosis (and in group sessions).",
      ["Group regression (Wambach, Weiss workshops) typically uses this form with a recorded or live script."],
      ["breath", "guided meditation", "group"], [], "method"),
    E("tech_deepening", "technique", "Deepening techniques",
      "Methods to increase absorption after induction: counting down, staircase or elevator descent, fractionation, descent into a garden or cloud.",
      ["Staircase: 10-20 steps, each deepening relaxation. Fractionation: briefly return to alertness then re-enter, repeated 2-3 times. Imagery deepeners double as the doorway into the regression scene (a corridor, bridge or mist)."],
      ["deepening", "staircase", "elevator", "fractionation", "countdown"], [], "method"),
    E("tech_self_hypnosis", "technique", "Self-regression and self-hypnosis",
      "Recorded scripts or self-guided imagery used without a practitioner.",
      ["Pros: private, no hypnotist expectation. Cons: no support if distressing material arises. The first sessions should not be done alone by anyone with a trauma or dissociation history; see screen_client."],
      ["self hypnosis", "self regression", "recording"], [], "method"),
    # ---- bridges ----
    E("tech_bridge_affect", "technique", "Affect bridge",
      "Intensify a current feeling and follow it back to the earliest scene linked with the feeling; in PLR the scene may be presented as a past-life event.",
      ["Origin: hypnoanalytic 'affect bridge' (John G. Watkins, 1971) for finding the earliest source of a feeling; Morris Netherton adopted it as a core PLR method.",
       "Prompt: 'Notice the feeling in your body. Let it grow a little. Let a scene come that connects with that feeling.'",
       "Risk: because any scene is accepted, it can produce pseudomemories; non-leading wording and the explicit option of 'I am not sure' are essential."],
      ["affect bridge", "feeling", "watkins", "netherton"], ["Watkins JG, 'The affect bridge: a hypnoanalytic technique', Int J Clin Exp Hypn 19, 1971"], "method"),
    E("tech_bridge_somatic", "technique", "Somatic (body) bridge",
      "Focus on a physical sensation or pain, intensify and ask where the sensation leads.",
      ["Common for unexplained pains. Conventional medical assessment must precede it; practitioners are warned not to treat symptoms as proven past-life injuries."],
      ["somatic bridge", "body", "pain", "sensation"], [], "method"),
    E("tech_bridge_visual", "technique", "Visual or imagery bridge (doorway, mist, tunnel, bridge)",
      "Use a symbolic passage the person walks through; whatever lies beyond is described.",
      ["Common prompts: 'There is a doorway; open it and notice what is on the other side.' Neutral wording avoids naming an era or person."],
      ["doorway", "tunnel", "corridor", "mist", "visual bridge"], [], "method"),
    E("tech_bridge_verbal", "technique", "Verbal or phrase bridge",
      "Repeat a phrase the client uses about their problem ('I can't breathe'), letting it open a scene (Netherton's 'rejection phrases').", [],
      ["phrase", "verbal bridge", "words"], [], "method"),
    E("tech_bridge_dream_object", "technique", "Dream, object and place bridges",
      "Starting from a recurring dream, a photo, object, name or place that evokes strong response.",
      ["Joan Grant's 'psychometry' used objects. Place bridges are common for people drawn to a country or period; sceptics note exposure effects (films, books, travel) as an alternative source."],
      ["dream bridge", "object", "psychometry", "place"], [], "method"),
    E("tech_bridge_age", "technique", "Age regression bridge (present-life then earlier)",
      "Regress through childhood, birth and the womb before inviting a scene beyond; the 'staircase back through life' is a standard progression.",
      ["Birth and womb scenes are included by Netherton and Newton; there is no evidence that adults can retrieve prenatal memories, since the relevant brain structures are not mature (infantile amnesia)."],
      ["age regression", "birth", "womb", "infantile amnesia"], [], "method"),
    # ---- exploration ----
    E("tech_orientation", "technique", "Orienting questions in a scene",
      "Short non-leading questions that ground the person in the scene: feet, clothing, surroundings, time of day, who is nearby.",
      ["Wambach's group sessions used this list: sex, skin colour, footwear, clothing, utensils, food, housing, money, then life events at a particular time. The list became a template for historically checkable details.",
       "Best practice: ask open questions, avoid supplying names/dates/places, accept 'I do not know', and note which details are specific and checkable."],
      ["orientation", "feet", "footwear", "scene", "wambach questions"], [], "method"),
    E("tech_death_scene", "technique", "Death scene and the moment after",
      "Therapeutic regressions lead the person through the end of the described life and through what is said to happen next.",
      ["Rationale from practitioners: unresolved trauma, last thoughts and 'decisions' at death hold emotional charge (Netherton, Woolger). Woolger's Deep Memory Process has a specific sequence for death, post-death and bardo-like release.",
       "Risk: intense distress; the practitioner should use a dissociated 'observer' stance (watching from outside, from above or on a screen) for painful scenes."],
      ["death scene", "dying", "after death", "release"], [], "method"),
    E("tech_observer_stance", "technique", "Observer (dissociated) stance and pacing",
      "Instruct the person to watch a scene as if on a screen or from a distance, and to be able to pause, freeze or stop.",
      ["Taken from standard trauma-imagery safety practice. Also used to reduce abreaction (intense emotional discharge) and to help the person keep awareness that it is a guided imagery process."],
      ["observer", "dissociated", "screen", "pause", "pacing", "safety"], [], "method"),
    E("tech_rescripting_release", "technique", "Rescripting, forgiveness and release",
      "After a distressing scene, the person is invited to revisit it with a changed perspective, say what was unsaid, forgive or release.",
      ["The cognitive component resembles imagery rescripting in conventional therapy (a recognised technique for nightmares and trauma memories) and psychodrama. Reported benefits probably come through these common mechanisms (see therapeutic_mechanisms)."],
      ["rescripting", "forgiveness", "release", "psychodrama", "closure"], [], "method"),
    E("tech_higher_self", "technique", "Higher Self / superconscious interview",
      "The person is invited to access a wiser inner perspective and ask it about the meaning of the life just seen.",
      ["Used by Weiss, Cannon and Newton traditions. Sceptics read answers as the person's own meaning-making; practitioners read them as guidance. Either way, answers should not be treated as factual information about other people or the future."],
      ["higher self", "superconscious", "guides", "meaning"], [], "method"),
    E("tech_spirit_release", "technique", "Spirit attachment / release work",
      "Some practitioners (Fiore's Unquiet Dead, Woolger's shamanic work) treat distressing experiences as attached entities to be released.",
      ["Highly contested: no empirical support; can distress clients by implying they are possessed; many professional codes advise against introducing it unprompted. Clients who spontaneously report spirit experiences should be assessed for psychosis and trauma by a clinician."],
      ["spirit attachment", "possession", "entity", "unquiet dead", "release"], [], "method"),
    E("tech_future_progression", "technique", "Future-life progression",
      "Imagery of a future life; popularised by Weiss and Chet Snow.",
      ["Snow and Wambach's group results gave inconsistent images. Treated as imagery about hopes and fears, not a forecast."],
      ["future life", "progression", "snow", "weiss"], [], "method"),
    E("tech_lbl", "technique", "Life Between Lives (LBL) regression",
      "Long sessions (3-5 hours) taking the person from a death scene into an interlife imagery map and into planning their current life.",
      ["Newton's map: death transition, gateway, orientation, healing, guides, soul group, life review, 'council', life selection and 'ring of destiny', departure. Newton Institute-certified practitioners follow the same structure.",
       "Features: very consistent narrative form across clients. Sceptical reading: shared cultural imagery of afterlife plus the practitioner's questions; proponent reading: independent convergence. Not verifiable."],
      ["lbl", "life between lives", "interlife", "spirit world", "newton", "soul group"], ["Newton M, Journey of Souls (1994)"], "method"),
    E("tech_qhht", "technique", "Quantum Healing Hypnosis Technique (QHHT)",
      "Cannon's method uses very deep trance (somnambulism), a past-life scene, then a conversation with the person's 'subconscious' about health and life questions.",
      ["Sessions run 4-6 hours; the 'subconscious' may offer health explanations. Medical claims must not replace treatment; practitioner standards vary widely."],
      ["qhht", "cannon", "subconscious", "somnambulism"], [], "method"),
    E("tech_dmp", "technique", "Deep Memory Process (Woolger)",
      "A structured method combining body-based bridge, scene entry, death rehearsal, bardo-like transition and integration.",
      ["Phases: (1) body/sensation and emotional 'bridge'; (2) scene entry and storytelling in present tense; (3) the death scene and release of 'unfinished business'; (4) between-lives review and 'karmic' meaning; (5) cathartic discharge through voice, movement or psychodrama; (6) integration with the present-life issue. Draws on Jung's active imagination."],
      ["dmp", "deep memory process", "woolger", "psychodrama"], ["Woolger R, Other Lives, Other Selves (1987); Healing Your Past Lives (2004)"], "method"),
    E("tech_netherton_method", "technique", "Netherton Method",
      "Verbal bridge from a presenting problem into the earliest scene (including the womb and birth) and then to past-life scenes, with minimal formal induction.",
      ["Based on idea that a person may carry an 'emotional-phrase' from a traumatic scene; sessions work the phrase back to the earliest instance. Practised at the Past Life Therapy Center."],
      ["netherton", "verbal", "birth", "womb"], ["Netherton M & Shiffrin N (1978)"], "method"),
    E("tech_wambach_group", "technique", "Wambach group regression",
      "Group hypnosis to a named period (e.g., 'a time near 1500 CE'), followed by written questionnaires.",
      ["Questionnaire items covered: skin colour, sex, social class, clothing, footwear, utensils, food, housing, money, cause of death, entry to the womb. Group format spreads data collection but lets the group's shared expectations shape reports; there was no blind rating."],
      ["wambach", "group", "questionnaire"], ["Wambach H (1978)"], "method"),
    E("tech_non_hypnotic", "technique", "Non-hypnotic routes to past-life-type imagery",
      "Dream work, guided imagery, active imagination, holotropic breathwork, shamanic journeying, meditation, Yoga Nidra and psychodrama may all produce imagery interpreted as past-life material.",
      ["Stanislav Grof's holotropic breathwork reports 'karmic' experiences (c. 1970s-80s) among perinatal and transpersonal experiences. Jungian active imagination (Woolger) treats them as 'personified images'.",
       "These routes show the imagery is not hypnosis-specific; sceptics take this as evidence it is a general imagination capacity."],
      ["grof", "holotropic", "active imagination", "shamanic", "yoga nidra", "dream"], [], "method"),
    E("tech_closing_grounding", "technique", "Closing, grounding and aftercare",
      "A deliberate return: counting up, re-orientation to the room, grounding in the body, hydration, discussion, and a follow-up plan.",
      ["Grounding steps: feel the feet, name five things in the room, state today's date and place, drink water, short walk. For intense sessions, schedule a check-in within 24-48 hours and give information about when to contact a mental-health professional.",
       "Integration questions that avoid declaring facts: 'What did you notice? What does it connect with in your life now? What do you want to do with it?'"],
      ["grounding", "aftercare", "return", "closing", "integration", "follow up"], [], "guidance"),
    E("tech_documentation", "technique", "Documentation and verification-friendly practice",
      "Record the session (with consent) and list specific checkable details before anyone looks anything up.",
      ["Steps: write down names, places, dates, objects and events exactly as spoken; mark which are specific and which are vague; do research afterwards and note which details were wrong as well as right; record the person's prior exposure to the period (books, films, travel, relatives).",
       "Why: Bridey Murphy shows that matches may reflect forgotten sources; a pre-registered list of details avoids hindsight bias."],
      ["documentation", "verification", "recording", "checklist", "pre-registered"], [], "guidance"),
]

SCHOOLS = [
    E("school_netherton", "school", "Netherton Method", "Verbal-bridge therapy from presenting symptom to earlier scenes.", [],
      ["netherton"], ["Netherton & Shiffrin 1978"], "claim"),
    E("school_woolger", "school", "Deep Memory Process (Jungian-psychodramatic)", "Body-based, cathartic and integrative approach using death rehearsal and Tibetan bardo ideas.", [],
      ["woolger", "dmp"], ["Woolger 1987"], "claim"),
    E("school_weiss", "school", "Weiss (psychiatric) approach", "Medical-psychiatric framing with hypnosis, emphasis on healing and love, and popular teaching of spiritual messages.", [],
      ["weiss"], ["Weiss 1988"], "claim"),
    E("school_wambach", "school", "Wambach (research-style) approach", "Group regressions with questionnaires; aimed at gathering data on past-life reports.", [],
      ["wambach"], ["Wambach 1978"], "claim"),
    E("school_tendam", "school", "International / EARTh (TenDam) approach", "Broad professional framework combining many methods, with an emphasis on training standards and a typology of experiences.", [],
      ["tendam", "earth"], ["TenDam 1987"], "claim"),
    E("school_newton_lbl", "school", "Newton Institute LBL", "Between-lives regression with a standard interlife map.", [],
      ["newton", "lbl"], ["Newton 1994, 2000, 2004"], "claim"),
    E("school_cannon_qhht", "school", "QHHT", "Deep-trance regression with 'subconscious' interview and health questions.", [],
      ["cannon", "qhht"], ["Cannon"], "claim"),
    E("school_brazil_tvp", "school", "Brazilian Terapia de Vivencias Passadas (TVP)", "Past-life therapy in Brazil, often in Spiritist-friendly settings and supervised by psychologists and physicians.", ["Brazilian academic research on claimed past-life memories is active; see Moraes et al. 2021."],
      ["brazil", "tvp", "spiritism"], ["Moraes et al., EXPLORE 2021"], "claim"),
    E("school_transpersonal", "school", "Transpersonal / Grof approach", "Holotropic breathwork and transpersonal psychology treat past-life-like images as experiences within an expanded map of consciousness.", [],
      ["grof", "transpersonal", "holotropic"], ["Grof S, The Adventure of Self-Discovery (1988)"], "claim"),
    E("school_sociocognitive", "school", "Sociocognitive account (research stance)", "Not a therapy: the psychological model that explains past-life reports as role enactment guided by expectation, imagination and source-memory errors.", [],
      ["spanos", "sociocognitive", "kirsch", "lynn"], ["Spanos et al. 1991"], "critique"),
    E("school_jungian", "school", "Jungian / archetypal view", "Treats past-life imagery as personifications of unconscious complexes and archetypes; its value is psychological and symbolic.", [],
      ["jung", "archetype", "collective unconscious"], ["Jung CG, Collected Works"], "mixed"),
]

# -------------------------------------------------------------------------------------------------
# session phases for the planner (ordered)
# -------------------------------------------------------------------------------------------------
SESSION_PHASES = [
    {"key": "intake", "title": "Intake, screening and consent", "minutes": 20, "purpose": "Assess suitability; agree goals and limits; give informed consent.",
     "steps": ["Complete screening (screen_client); defer or refer on any red flag.", "Explain the process and that there is no evidence it recovers memories of former lives.",
               "Agree a stop signal and a grounding routine.", "Ask about expectations without suggesting content.", "Obtain consent for recording."]},
    {"key": "induction", "title": "Relaxation / induction", "minutes": 10, "purpose": "Calm, focused attention.", "steps": ["Progressive relaxation or breath-focus induction.", "Check comfort at the end: 'Let me know if you are comfortable to continue.'"]},
    {"key": "deepening", "title": "Deepening", "minutes": 5, "purpose": "Increase absorption.", "steps": ["Staircase or fractionation.", "Install a 'safe place' image before any exploration."]},
    {"key": "bridge", "title": "Bridge to a scene", "minutes": 8, "purpose": "Invite a scene without naming it.", "steps": ["Choose bridge (affect, somatic, visual, verbal, age) matched to the goal.", "Offer 'whatever comes, including nothing' as an acceptable outcome.", "Do not name a century, country, sex or role."]},
    {"key": "exploration", "title": "Scene exploration", "minutes": 20, "purpose": "Orient and gather experience, with open questions only.", "steps": ["Orient: feet, clothing, surroundings, time of day.", "Move through key moments (before, during, after) with open prompts.", "Record specific checkable details verbatim.", "Use observer stance if distress rises."]},
    {"key": "death_resolution", "title": "Death scene and resolution", "minutes": 10, "purpose": "Reduce charge and extract meaning.", "steps": ["Use observer stance for the end of the scene.", "Invite rescripting, saying the unsaid or release.", "If the person is overwhelmed, stop and ground rather than continuing."]},
    {"key": "interlife", "title": "Between-lives / meaning phase (optional)", "minutes": 10, "purpose": "Meaning-making for those who want it.", "steps": ["Frame as imagery about meaning, not information about the dead or the future.", "Invite an insight about the present-life issue."]},
    {"key": "integration", "title": "Integration", "minutes": 10, "purpose": "Link the experience to life now.", "steps": ["Ask what the experience may mean for the issue they came with.", "Make one small concrete plan.", "Note that other explanations (imagination, memory fragments) are possible."]},
    {"key": "return_grounding", "title": "Return and grounding", "minutes": 7, "purpose": "Return to full alertness and stability.", "steps": ["Count up; reorient to the room, date and place.", "Grounding routine; water and a short pause."]},
    {"key": "aftercare", "title": "Aftercare and follow-up", "minutes": 5, "purpose": "Safety net.", "steps": ["Provide written aftercare and who to call.", "Follow up within 24-48 hours.", "Refer to a licensed clinician for persistent distress, intrusive images, sleep loss or dissociation."]},
]

QUESTION_BANK = {
    "orientation": ["What do you notice around you?", "What can you feel under your feet, or on them?", "What are you wearing, if anything?", "What is the light like, and what time of day does it seem to be?",
                    "Are there other people nearby? What are they doing?", "How old do you feel? How do you know?", "What is the weather like?", "Is anything unclear or missing? That is fine."],
    "life_events": ["What is happening now?", "What happens next?", "Move to the next important moment. What do you notice?", "What are you doing most days?", "Who matters to you here, if anyone?"],
    "emotion": ["What are you feeling right now, and where do you feel it?", "What do you most want, in this moment?", "What are you thinking?"],
    "death": ["Move to the end of this scene. As an observer, what do you notice?", "What is the last thing you are aware of?", "What happens to your awareness afterwards?"],
    "meaning": ["What do you notice about how this connects with your life now?", "What would you like to say or do differently, if you could?", "Is there anything you would like to let go of?"],
    "reality_check": ["How would you describe the experience: memory, imagination, symbol, or a mix?", "What details feel specific and what feel made up or familiar from elsewhere?", "Where might you have come across anything like this before?"],
    "closing": ["Take a moment to notice your body and the room.", "Tell me what you feel in your feet and hands.", "What do you want to remember from this?"],
}

LEADING_PATTERNS = [
    # (regex, label, advice)
    (r"^\s*(were|was|are|is|did|do|does|have|had|can|could|would|will)\b", "yes/no opener", "Ask what/where/how rather than yes/no so the person supplies content."),
    (r"\b(you must|you will|you are going to|you have to)\b", "directive", "Offer invitations ('you may notice') instead of directives."),
    (r"\b(your (?:past|previous) life as an?|your life as an?|when you were an?|as a)\s+\w+", "assigns a role", "Do not supply a role; ask 'what are you doing?'."),
    (r"\b(century|ancient|medieval|roman|egypt|egyptian|greek|atlantis|viking|tudor|victorian|civil war|world war)\b", "names an era or place", "Do not name an era; ask 'what year or time does it seem to be?' or let them say it."),
    (r"\b(trauma|abuse|murder|killed|raped|tortured|burned|drowned|executed|war)\b", "names a traumatic event", "Never suggest a trauma; ask about feelings and let content arise."),
    (r"\b(wasn't it|isn't it|don't you|didn't you|right\?)", "tag question", "Tag questions pressure agreement."),
    (r"\b(your (?:husband|wife|mother|father|child|lover|killer|enemy))\b", "assigns a relationship", "Ask 'who is nearby, if anyone?' and let them name the relationship."),
    (r"\b(obviously|clearly|surely|of course)\b", "presupposition", "Remove words that signal the right answer."),
    (r"\b(real|actually happened|true memory|really happened)\b", "assigns reality status", "Do not tell the person the experience is (or is not) literal memory."),
]

INDUCTION_SCRIPTS = {
    "grounded_imagery_opening": (
        "Make yourself comfortable. This is an imagery exercise: you may notice scenes, feelings or nothing at all, and every one of those is fine. "
        "You are in control and can open your eyes or stop at any moment. For now, bring your attention to your breathing, "
        "noticing the breath coming in and going out. With each out-breath, let your shoulders soften... your hands... your face. "
        "You can let your attention rest on a safe, pleasant place of your own imagining, somewhere you feel calm, and notice what you see, hear and feel there."
    ),
    "deepening_staircase": (
        "In a moment I will count down from ten to one. With each number you may notice yourself becoming a little more relaxed and absorbed, "
        "as if walking down a gentle staircase, each step a little further into calm. Ten... nine... eight... seven... six... five... four... three... two... one. "
        "Rest here for a moment, aware that you can return to the room whenever you choose."
    ),
    "bridge_open_invitation": (
        "Notice the feeling you came here to understand. Notice where you feel it. Let it be as strong as is comfortable. "
        "Now allow whatever image, scene or memory-like picture arises in connection with it. It may be from this life, from imagination, from somewhere else, or there may be nothing. "
        "Whatever comes, simply describe what you notice."
    ),
    "observer_stance": (
        "If at any time a scene becomes uncomfortable, you can let it move further away, as though you are watching it on a screen, or from a long way off. "
        "You can pause the scene, turn the volume down, or step back into the safe place. You choose what you look at and how close."
    ),
    "return_and_ground": (
        "Now it is time to return. In a moment I will count from one to five. With each number you will notice more of the room, "
        "the weight of your body, the sounds around you. One... two... three... four... five. Eyes open when you are ready. "
        "Feel your feet on the floor. Tell me today's date and where you are. Take a few sips of water."
    ),
}


def entries():
    return list(TECHNIQUES) + list(SCHOOLS)
