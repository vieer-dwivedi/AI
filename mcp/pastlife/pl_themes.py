"""Symptoms and themes commonly linked to past lives, with the practitioner claim, conventional explanations and evidence-based care.

Each theme gives three layers so that a user can see all of them side by side:
  claim        - what past-life practitioners say
  conventional - what mainstream psychology/medicine says
  care         - evidence-based options (this is information, not medical advice; see a licensed clinician)
"""

from pl_kb import E

THEMES = [
    dict(id="phobia_water", name="Fear of water / drowning", claim="Drowned in an earlier life (Stevenson found phobias matching the mode of death in many child cases; 31 of 53 drowning cases showed fear of water).",
         conventional="Specific phobia from learning, parental modelling, a frightening event, or a genetic predisposition to anxiety. Children's phobia reports in the UVA data are noted as a feature requiring explanation by both camps.",
         care="Graded exposure (CBT) is first-line for specific phobias; swimming lessons with a patient coach; consider an evaluation if panic is severe."),
    dict(id="phobia_heights", name="Fear of heights / falling", claim="Died in a fall in an earlier life.", conventional="Acrophobia is common; evolutionary and learned components; vestibular issues can contribute.", care="Exposure therapy, virtual reality exposure; medical check if dizziness."),
    dict(id="phobia_enclosed", name="Claustrophobia / fear of suffocation", claim="Buried, trapped or suffocated.", conventional="Often arises from early experiences (being locked in), anxiety sensitivity or panic disorder.", care="CBT with interoceptive exposure; treatment of panic disorder."),
    dict(id="phobia_fire", name="Fear of fire", claim="Burned (a common regression scene, sometimes witch-trial imagery).", conventional="Learned fear after an incident, cultural narratives (witch burnings), media exposure.", care="Exposure therapy; fire-safety education."),
    dict(id="phobia_animals", name="Fear of snakes, spiders, dogs", claim="Killed or harmed by the animal.", conventional="Evolutionary preparedness for snakes and spiders (prepared learning) plus conditioning.", care="One-session exposure therapy has strong support."),
    dict(id="social_anxiety", name="Social anxiety, fear of speaking up or being seen", claim="Persecuted or punished for speaking out in another life.", conventional="Common anxiety disorder with genetic, temperamental and learning contributions.", care="CBT, social-skills practice, SSRIs when indicated."),
    dict(id="pain_throat_neck", name="Chronic throat or neck tension, unexplained pain", claim="Strangled, hanged, beheaded, or silenced.", conventional="Muscle tension, reflux, thyroid issues, anxiety, posture, cervical spine problems.", care="Medical assessment first; physiotherapy, relaxation, CBT for pain."),
    dict(id="pain_head", name="Headache and migraine", claim="Head injury in a former life; birthmarks at the head site in some child cases.", conventional="Migraine and tension headache have neurological and lifestyle causes.", care="Medical assessment; migraine treatments; sleep and trigger management."),
    dict(id="breathing", name="Asthma and breathlessness", claim="Drowned, suffocated or gassed.", conventional="Asthma is an inflammatory airway disease; anxiety can worsen breathlessness.", care="Standard asthma treatment; never replace inhalers with regression."),
    dict(id="relationship_patterns", name="Repeating relationship patterns, 'karmic' partners", claim="You were bound to this person in a past life (soulmate, enemy, family member).", conventional="Attachment style, family-of-origin patterns, projection and confirmation bias; strong first impressions can feel like recognition.", care="Couples or individual therapy; attachment-based and schema therapies."),
    dict(id="intimacy_abandonment", name="Fear of intimacy and abandonment", claim="Losses or betrayals in earlier lives.", conventional="Early attachment experiences, trauma and temperament.", care="Psychotherapy (attachment-based, schema, emotion-focused)."),
    dict(id="deja_vu_familiarity", name="Deja vu, 'I've been here before' and instant familiarity", claim="Memory of an earlier visit or life.", conventional="Deja vu is common (reported by a majority), linked to familiarity without source recall; cryptomnesia and similarity to earlier scenes.", care="No treatment needed unless frequent with other neurological symptoms; see a neurologist if associated with seizures."),
    dict(id="affinity_culture", name="Strong affinity to a culture or period", claim="Lived there before.", conventional="Exposure through media, family, travel, identity needs; popular fascination (Egypt, Rome, Native American, Celtic, Japan).", care="Enjoy it; if it dominates life or distress, talk to a therapist."),
    dict(id="child_talk", name="A young child talks of 'when I was big'", claim="Possible past-life memory (Stevenson-type case).", conventional="Imaginative play, confusion of time words, stories from family or media; pretend play at 2-4 is normal.", care="Listen, record exactly, avoid leading questions; see a paediatrician if there are fears, nightmares or distress."),
    dict(id="child_prodigy", name="Child prodigy", claim="Skills carried from earlier life.", conventional="Genetics, early exposure, practice, opportunity; rare precocity is documented without reincarnation.", care="Support the talent and ordinary childhood."),
    dict(id="gender_identity", name="Gender identity and cross-gender behaviour", claim="Some child cases (Stevenson, Tucker and Keil) report cross-sex past-life claims with cross-gender behaviour; Pehlivanova et al. 2018 studied gender nonconformity in such children.",
         conventional="Gender identity is understood in current medical consensus as a trait with biological and developmental contributions, not as a result of past lives. Presenting gender dysphoria as a past-life artefact is considered harmful by many clinicians.",
         care="Support from a gender-affirming, evidence-informed clinician; family support. Regression should not be used to diagnose or change gender identity."),
    dict(id="depression_guilt", name="Depression, guilt and unexplained sadness", claim="Unresolved losses or deeds in earlier lives.", conventional="Depression has biological and psychosocial causes; guilt is often related to present events.", care="CBT, behavioural activation, antidepressants as advised; crisis help if suicidal."),
    dict(id="grief", name="Grief and bereavement", claim="Regression can reunite you with loved ones or show they are well.", conventional="Imagery can comfort, but may delay or complicate grief if taken as literal contact; prolonged grief disorder has specific treatments.", care="Grief counselling; prolonged grief therapy; support groups."),
    dict(id="fear_of_death", name="Fear of death", claim="Death scenes in regression often reduce fear and 'prove' continuity.", conventional="Fear of death is reduced by many forms of meaning-making, meditation and palliative support; relief from an imagined afterlife is a recognised psychological effect.", care="Existential therapy, mindfulness, palliative-care counselling."),
    dict(id="dreams_nightmares", name="Recurring dreams and nightmares", claim="Dreams of other lives or death scenes.", conventional="Recurring dreams reflect memories, stress and media; nightmare disorder is treatable.", care="Imagery rehearsal therapy, sleep hygiene."),
    dict(id="weight_eating", name="Weight, eating, addictions", claim="Famine, deprivation or earlier-life addictions.", conventional="Eating disorders and addictions are complex biopsychosocial conditions.", care="Specialist treatment; regression must not replace it and some past-life framings may reinforce shame."),
    dict(id="sense_of_mission", name="Sense of mission or 'old soul' feeling", claim="Soul-level purpose or experience.", conventional="Meaning-seeking, identity formation, personality traits such as openness and absorption.", care="Values clarification and meaning-focused therapy."),
    dict(id="fertility", name="Infertility, miscarriage, pregnancy fears", claim="Lost children or a past-life vow.", conventional="Medical causes; stress and grief are common.", care="Reproductive medicine; supportive counselling; avoid regression that implies blame."),
    dict(id="famous_lives", name="Claims to have been famous people", claim="Cleopatra, Napoleon, Jesus, etc.", conventional="Wish-fulfilment, popular history; dozens of 'Cleopatras' cannot all be right. Wambach reported none among her subjects (see sci_wambach_data), a pattern consistent with controlled wording.", care="Treat as imagery about self-esteem; discuss what the role says about their needs."),
    dict(id="soulmates_twins", name="Soulmates, soul groups and twin flames", claim="Souls travel in groups across lives (Newton, Weiss).", conventional="Idealised, unfalsifiable narratives; they can make some relationships feel fated and keep people in harmful ones.", care="Relationship counselling; evaluate behaviour, not destiny."),
    dict(id="victim_blame_karma", name="Karma as blame for illness or abuse", claim="Present suffering is payback for earlier deeds.", conventional="No evidence; clinicians warn that this framing can cause shame and block recovery.", care="Evidence-based care, support, and where relevant legal protection."),
]

PAST_LIFE_THEMES = E("theme_common_content", "theme", "Common content of regression 'lives' and what it tells us",
                     "Regression stories repeat motifs: violent deaths, persecution and war, ordinary peasant lives (when unguided), and in uncontrolled samples overrepresentation of Egypt, Atlantis, Native American, medieval Europe and WWII.",
                     ["Wambach's group data suggested mostly ordinary lives with near-even sex ratio; popular uncontrolled samples (self-selected, expectation-led) show more glamour and drama. Differences are explained by framing and sample (Spanos 1991).",
                      "Violent-death bias appears in both regression and children's cases; critics link it to saliency, proponents to memory intensity.",
                      "Pre-1900 settings are common; sceptics note the lives often draw on familiar films, books and school history (Bridey Murphy, Jane Evans).",
                      "Practical use: a scene's emotional content is likelier to be informative about the person's present concerns than about history."],
                     ("themes", "content", "common", "egypt", "atlantis", "violent death", "cleopatra"), ("Wambach 1978; Spanos et al. 1991; Psi Encyclopedia",), "mixed")


def entries():
    out = []
    for t in THEMES:
        out.append(E(f"theme_{t['id']}", "theme", t["name"],
                     f"Practitioner claim vs conventional explanation vs evidence-based care for: {t['name'].lower()}.",
                     [f"Practitioner claim: {t['claim']}", f"Conventional view: {t['conventional']}", f"Evidence-based care: {t['care']}",
                      "This is general information, not medical or psychological advice; see a licensed clinician."],
                     ("theme", "symptom", "claim", "conventional") + tuple(w for w in t["name"].lower().replace("/", " ").replace(",", " ").split() if len(w) > 3),
                     ("Mainstream clinical guidelines (general); Stevenson/Tucker for child-case features",), "mixed", {"claim": t["claim"], "conventional": t["conventional"], "care": t["care"]}))
    out.append(PAST_LIFE_THEMES)
    return out
