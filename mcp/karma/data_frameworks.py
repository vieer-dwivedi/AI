"""Structured frameworks: numbered/ordered schemes (the twelve links, 14 Jain stages, 31 planes ...).
Each item: {n, name, native, summary} and optional 'members'. category: karma_classification | cosmology | path | psychology | practice | text."""

FRAMEWORKS = {
    "twelve_nidanas": {
        "title": "Dependent origination: the twelve links (nidanas)", "category": "psychology", "traditions": ["buddhism_early", "theravada", "mahayana"],
        "description": "The chain of conditions that produces suffering and rebirth; the whole chain stops when ignorance stops. Read forward for arising, backward for cessation.",
        "items": [
            {"n": 1, "name": "Ignorance", "native": "avijja / avidya", "summary": "Not seeing the four noble truths, impermanence, suffering and not-self."},
            {"n": 2, "name": "Volitional formations", "native": "sankhara / samskara", "summary": "Intentional activity (kamma) of body, speech and mind, the karma-making link."},
            {"n": 3, "name": "Consciousness", "native": "vinnana / vijnana", "summary": "Rebirth-linking and subsequent consciousness conditioned by the formations."},
            {"n": 4, "name": "Name-and-form", "native": "nama-rupa", "summary": "The mental and bodily complex of a new being."},
            {"n": 5, "name": "Six sense bases", "native": "salayatana / shadayatana", "summary": "Five senses and mind."},
            {"n": 6, "name": "Contact", "native": "phassa / sparsha", "summary": "Meeting of sense base, object and consciousness."},
            {"n": 7, "name": "Feeling", "native": "vedana", "summary": "Pleasant, unpleasant or neutral tone."},
            {"n": 8, "name": "Craving", "native": "tanha / trishna", "summary": "Thirst for sense pleasure, for becoming, for non-becoming."},
            {"n": 9, "name": "Clinging", "native": "upadana", "summary": "Grasping at sense pleasure, views, rites and a doctrine of self."},
            {"n": 10, "name": "Becoming", "native": "bhava", "summary": "The kamma-process that leads to a new existence."},
            {"n": 11, "name": "Birth", "native": "jati", "summary": "Arising of a new being in a realm."},
            {"n": 12, "name": "Ageing and death", "native": "jara-marana", "summary": "Decay, death, sorrow and the rest of the mass of suffering."}],
        "note": "Traditional Theravada spreads links 1-2 over the past life, 3-10 over the present and 11-12 over the future; modern teachers also read the chain as a moment-to-moment process.",
        "sources": ["sn_12", "visuddhimagga", "buddhadasa_do"], "related": ["dependent_origination"]},

    "noble_eightfold_path": {
        "title": "The Noble Eightfold Path (the way that ends kamma-driven rebirth)", "category": "path", "traditions": ["buddhism_early", "theravada", "mahayana"],
        "description": "The practical path to the cessation of suffering and of rebirth-producing kamma (AN 6.63). Grouped as wisdom, ethics and concentration.",
        "items": [
            {"n": 1, "name": "Right view", "native": "samma ditthi", "summary": "Including understanding kamma and its results."},
            {"n": 2, "name": "Right intention", "native": "samma sankappa", "summary": "Renunciation, goodwill, harmlessness."},
            {"n": 3, "name": "Right speech", "native": "samma vaca", "summary": "Truthful, harmonious, gentle, purposeful."},
            {"n": 4, "name": "Right action", "native": "samma kammanta", "summary": "Not killing, stealing, sexual misconduct."},
            {"n": 5, "name": "Right livelihood", "native": "samma ajiva", "summary": "Earning without harm."},
            {"n": 6, "name": "Right effort", "native": "samma vayama", "summary": "Prevent and abandon unwholesome states; arouse and maintain wholesome ones."},
            {"n": 7, "name": "Right mindfulness", "native": "samma sati", "summary": "Four foundations: body, feelings, mind, phenomena."},
            {"n": 8, "name": "Right concentration", "native": "samma samadhi", "summary": "The four jhanas."}],
        "sources": ["an_6_63", "gethin1998"], "related": ["buddhist_karma_intention", "buddhist_nirvana_end_of_kamma"]},

    "ten_courses_of_action": {
        "title": "The ten unwholesome courses of action (and their wholesome opposites)", "category": "karma_classification", "traditions": ["buddhism_early", "theravada", "mahayana"],
        "description": "Pali akusala-kammapatha. Three of body, four of speech, three of mind; each wholesome course is the abstention.",
        "items": [
            {"n": 1, "name": "Killing living beings", "native": "panatipata", "summary": "Body."},
            {"n": 2, "name": "Taking what is not given", "native": "adinnadana", "summary": "Body."},
            {"n": 3, "name": "Sexual misconduct", "native": "kamesu micchacara", "summary": "Body."},
            {"n": 4, "name": "False speech", "native": "musavada", "summary": "Speech."},
            {"n": 5, "name": "Divisive speech", "native": "pisunavaca", "summary": "Speech."},
            {"n": 6, "name": "Harsh speech", "native": "pharusavaca", "summary": "Speech."},
            {"n": 7, "name": "Idle chatter", "native": "samphappalapa", "summary": "Speech."},
            {"n": 8, "name": "Covetousness", "native": "abhijjha", "summary": "Mind."},
            {"n": 9, "name": "Ill will", "native": "byapada", "summary": "Mind."},
            {"n": 10, "name": "Wrong view", "native": "miccha ditthi", "summary": "Mind; including denying that actions have results."}],
        "sources": ["visuddhimagga", "abhidhammattha", "harvey2000"], "related": ["ten_courses_of_action"]},

    "kamma_classification_theravada": {
        "title": "Theravada classification of kamma", "category": "karma_classification", "traditions": ["theravada"],
        "description": "Four groupings of kamma used in the Abhidhamma/Visuddhimagga system.",
        "items": [
            {"n": 1, "name": "By function", "native": "kicca", "summary": "Productive (janaka), supportive (upatthambhaka), obstructive (upapilaka), destructive (upaghataka).",
             "members": ["janaka", "upatthambhaka", "upapilaka", "upaghataka"]},
            {"n": 2, "name": "By order of ripening", "native": "paka-thana / pakadana-pariyaya", "summary": "Weighty (garuka), death-proximate (asanna), habitual (acinna), reserve (katatta).",
             "members": ["garuka", "asanna", "acinna", "katatta"]},
            {"n": 3, "name": "By time of ripening", "native": "paka-kala", "summary": "In this life, in the next life, in later lives, defunct (ahosi).",
             "members": ["ditthadhammavedaniya", "upapajjavedaniya", "aparapariyayavedaniya", "ahosi"]},
            {"n": 4, "name": "By plane of ripening", "native": "paka-thana", "summary": "Sense-sphere, fine-material, immaterial.", "members": ["kamavacara", "rupavacara", "arupavacara"]}],
        "note": "The five weighty (heinous) kammas are matricide, patricide, killing an arahant, wounding a Buddha, causing a schism in the Sangha.",
        "sources": ["visuddhimagga", "abhidhammattha"], "related": ["kamma_classification_theravada"]},

    "three_karmas_hindu": {
        "title": "Sanchita, prarabdha and agami karma (Vedanta)", "category": "karma_classification", "traditions": ["advaita", "vishishtadvaita", "dharmashastra_puranic"],
        "description": "Vedanta's three-fold classification of karma by stage.",
        "items": [
            {"n": 1, "name": "Sanchita", "native": "sancita", "summary": "The accumulated store from all past lives; burned by knowledge (Gita 4.37)."},
            {"n": 2, "name": "Prarabdha", "native": "prarabdha", "summary": "The portion already bearing fruit in this body; exhausted by experience (Brahma Sutra 4.1.15)."},
            {"n": 3, "name": "Agami / Kriyamana", "native": "agami, kriyamana", "summary": "New karma made in this life; does not bind one who has the knowledge of non-doership."}],
        "sources": ["brahmasutra", "gita", "shankara_bs", "panchadashi"], "related": ["karma_three_kinds_hindu"]},

    "yoga_kleshas": {
        "title": "The five kleshas (Yoga Sutra 2.3-9)", "category": "psychology", "traditions": ["samkhya_yoga"],
        "description": "The afflictions that root binding karma.",
        "items": [
            {"n": 1, "name": "Ignorance", "native": "avidya", "summary": "Mistaking the impermanent, impure, painful, non-self for permanent, pure, pleasant, self; the field for the others."},
            {"n": 2, "name": "Ego-sense", "native": "asmita", "summary": "Identifying the seer with the instrument of seeing."},
            {"n": 3, "name": "Attachment", "native": "raga", "summary": "Clinging to pleasure."},
            {"n": 4, "name": "Aversion", "native": "dvesha", "summary": "Rejection of pain."},
            {"n": 5, "name": "Clinging to life", "native": "abhinivesha", "summary": "The instinctive fear of death, even in the wise."}],
        "sources": ["yogasutra", "yoga_sutra_bhasya"], "related": ["yoga_kleshas"]},

    "yoga_karma_four_kinds": {
        "title": "Four kinds of karma (Yoga Sutra 4.7)", "category": "karma_classification", "traditions": ["samkhya_yoga"],
        "description": "Patanjali's classification by colour; the yogi's action is of the fourth kind.",
        "items": [
            {"n": 1, "name": "White", "native": "shukla", "summary": "Meritorious, gives pleasant fruit."},
            {"n": 2, "name": "Black", "native": "krishna", "summary": "Demeritorious, gives painful fruit."},
            {"n": 3, "name": "Mixed", "native": "shukla-krishna", "summary": "Most ordinary action."},
            {"n": 4, "name": "Neither white nor black", "native": "ashukla-akrishna", "summary": "The yogi's action, done without desire for fruit."}],
        "sources": ["yogasutra"], "related": ["yoga_karmashaya_three_fruits"]},

    "gita_five_factors": {
        "title": "The five factors of action (Gita 18.14)", "category": "karma_classification", "traditions": ["advaita", "dharmashastra_puranic"],
        "description": "Every action has five joint causes; claiming sole authorship is a mistake.",
        "items": [
            {"n": 1, "name": "The seat / basis", "native": "adhishthana", "summary": "Body and circumstances."},
            {"n": 2, "name": "The agent", "native": "karta", "summary": "The doer."},
            {"n": 3, "name": "Instruments", "native": "karana", "summary": "Senses, mind, tools."},
            {"n": 4, "name": "Efforts", "native": "cheshta", "summary": "The variety of activities."},
            {"n": 5, "name": "Fate / the divine", "native": "daiva", "summary": "The unseen factor."}],
        "sources": ["gita"], "related": ["gita_five_factors_of_action"]},

    "jain_tattvas": {
        "title": "Jain tattvas (categories of reality)", "category": "karma_classification", "traditions": ["jainism"],
        "description": "The seven principles of the Tattvartha Sutra (nine if punya and papa are listed separately).",
        "items": [
            {"n": 1, "name": "Soul", "native": "jiva", "summary": "Conscious, eternal substance."},
            {"n": 2, "name": "Non-soul", "native": "ajiva", "summary": "Matter, motion, rest, space, time."},
            {"n": 3, "name": "Influx", "native": "asrava", "summary": "Inflow of karmic matter by activity of mind, speech and body."},
            {"n": 4, "name": "Bondage", "native": "bandha", "summary": "Binding of karma by passions."},
            {"n": 5, "name": "Stoppage", "native": "samvara", "summary": "Blocking influx by restraint."},
            {"n": 6, "name": "Shedding", "native": "nirjara", "summary": "Removal of bound karma by austerity."},
            {"n": 7, "name": "Liberation", "native": "moksha", "summary": "Freedom from all karma."}],
        "sources": ["tattvartha", "jaini1979"], "related": ["jain_tattvas"]},

    "jain_eight_karmas": {
        "title": "The eight Jain karmas (148 sub-types, Digambara count)", "category": "karma_classification", "traditions": ["jainism"],
        "description": "Four destructive (ghati) karmas obscure the soul's own qualities; four non-destructive (aghati) karmas determine embodiment.",
        "items": [
            {"n": 1, "name": "Knowledge-obscuring", "native": "jnanavaraniya", "summary": "5 sub-types (ghati): obscure the five knowledges; produces ignorance."},
            {"n": 2, "name": "Perception-obscuring", "native": "darshanavaraniya", "summary": "9 sub-types (ghati): includes five kinds of sleep."},
            {"n": 3, "name": "Feeling-producing", "native": "vedaniya", "summary": "2 sub-types (aghati): pleasure and pain."},
            {"n": 4, "name": "Deluding", "native": "mohaniya", "summary": "28 sub-types (ghati): false belief and passions; the king of karmas."},
            {"n": 5, "name": "Life-span", "native": "ayu", "summary": "4 sub-types (aghati): heavenly, human, animal, hellish life."},
            {"n": 6, "name": "Body-making / name", "native": "nama", "summary": "93 sub-types (aghati; Digambara; Svetambara 103): body, form, fame."},
            {"n": 7, "name": "Status", "native": "gotra", "summary": "2 sub-types (aghati): high and low family."},
            {"n": 8, "name": "Obstructive", "native": "antaraya", "summary": "5 sub-types (ghati): obstruct giving, gain, enjoyment, repeated enjoyment, energy."}],
        "note": "5+9+2+28+4+93+2+5 = 148. Ghati total 47; aghati total 101.",
        "sources": ["tattvartha", "gommatasara", "karmagrantha"], "related": ["jain_eight_karmas"]},

    "jain_gunasthanas": {
        "title": "The 14 Jain gunasthanas", "category": "path", "traditions": ["jainism"],
        "description": "Stages of spiritual development from wrong belief to liberation.",
        "items": [
            {"n": 1, "name": "Wrong belief", "native": "mithyadrishti", "summary": "Lacks right faith."},
            {"n": 2, "name": "Falling from right belief", "native": "sasvadana", "summary": "Brief taste of right faith lost."},
            {"n": 3, "name": "Mixed belief", "native": "mishra", "summary": "Right and wrong belief mixed."},
            {"n": 4, "name": "Right belief without vows", "native": "avirata samyagdrishti", "summary": "Faith without restraint."},
            {"n": 5, "name": "Partial vows", "native": "deshavirata", "summary": "Layperson's vows."},
            {"n": 6, "name": "Monk with negligence", "native": "pramatta-samyata", "summary": "Full vows, occasional lapses."},
            {"n": 7, "name": "Monk without negligence", "native": "apramatta-samyata", "summary": "Fully alert."},
            {"n": 8, "name": "Unprecedented purity", "native": "apurvakarana", "summary": "New levels of purity."},
            {"n": 9, "name": "Advanced purity", "native": "anivrittikarana", "summary": "Further purification."},
            {"n": 10, "name": "Subtle passion", "native": "sukshma-samparaya", "summary": "Only subtle greed remains."},
            {"n": 11, "name": "Calmed passions", "native": "upashanta-kashaya", "summary": "Passions suppressed; a fall is possible."},
            {"n": 12, "name": "Destroyed passions", "native": "kshina-kashaya", "summary": "Passions eliminated."},
            {"n": 13, "name": "Omniscient with activity", "native": "sayogi-kevali", "summary": "Kevalajnana; body still active."},
            {"n": 14, "name": "Omniscient without activity", "native": "ayogi-kevali", "summary": "Activity stopped; liberation follows."}],
        "sources": ["gommatasara", "jaini1979"], "related": ["jain_gunasthanas"]},

    "jain_leshyas": {
        "title": "The six Jain leshyas (karmic colours)", "category": "psychology", "traditions": ["jainism"],
        "description": "Colourings of the soul by mental state; first three are inauspicious.",
        "items": [
            {"n": 1, "name": "Black", "native": "krishna", "summary": "Cruel; would cut down the whole tree."},
            {"n": 2, "name": "Blue", "native": "nila", "summary": "Envious and lazy; cuts the trunk."},
            {"n": 3, "name": "Grey", "native": "kapota", "summary": "Crooked; cuts large branches."},
            {"n": 4, "name": "Yellow / fiery", "native": "tejas", "summary": "Kind; cuts small branches."},
            {"n": 5, "name": "Pink / lotus", "native": "padma", "summary": "Calm and gentle; picks the fruit."},
            {"n": 6, "name": "White", "native": "shukla", "summary": "Passionless; picks only fallen fruit."}],
        "sources": ["uttaradhyayana", "jaini1979"], "related": ["jain_leshya"]},

    "six_realms": {
        "title": "The six realms of rebirth (Buddhism)", "category": "cosmology", "traditions": ["buddhism_early", "theravada", "vajrayana", "mahayana"],
        "description": "Destinations in samsara according to karma, with the dominant affliction of each (Tibetan scheme).",
        "items": [
            {"n": 1, "name": "Gods", "native": "deva", "summary": "Pleasure and long life; pride (and complacency)."},
            {"n": 2, "name": "Demigods", "native": "asura", "summary": "Power and conflict; jealousy."},
            {"n": 3, "name": "Humans", "native": "manusya", "summary": "Mixed pleasure and pain; desire; the best for practice."},
            {"n": 4, "name": "Animals", "native": "tiryagyoni", "summary": "Ignorance and fear."},
            {"n": 5, "name": "Hungry ghosts", "native": "preta", "summary": "Craving and deprivation."},
            {"n": 6, "name": "Hell beings", "native": "naraka", "summary": "Aggression and extreme pain."}],
        "sources": ["gethin1998", "lamrim"], "related": ["six_realms_buddhist"]},

    "thirty_one_planes": {
        "title": "The 31 planes of existence (Theravada Abhidhamma)", "category": "cosmology", "traditions": ["theravada"],
        "description": "Eleven sense-sphere, sixteen fine-material, four formless planes.",
        "items": [
            {"n": 1, "name": "Four woeful planes", "native": "apaya", "summary": "Hell, animals, hungry ghosts, asuras.", "members": ["niraya", "tiracchana-yoni", "pettivisaya", "asurakaya"]},
            {"n": 2, "name": "Human plane", "native": "manussa", "summary": "The human world."},
            {"n": 3, "name": "Six deva planes", "native": "kamavacara deva", "summary": "Sensual heavens.", "members": ["Catummaharajika", "Tavatimsa", "Yama", "Tusita", "Nimmanarati", "Paranimmitavasavatti"]},
            {"n": 4, "name": "First jhana planes (3)", "native": "rupavacara", "summary": "Brahma planes of the first jhana.", "members": ["Brahmaparisajja", "Brahmapurohita", "Mahabrahma"]},
            {"n": 5, "name": "Second jhana planes (3)", "native": "rupavacara", "summary": "Planes of the second jhana.", "members": ["Parittabha", "Appamanabha", "Abhassara"]},
            {"n": 6, "name": "Third jhana planes (3)", "native": "rupavacara", "summary": "Planes of the third jhana.", "members": ["Parittasubha", "Appamanasubha", "Subhakinha"]},
            {"n": 7, "name": "Fourth jhana planes (7)", "native": "rupavacara", "summary": "Includes the non-percipient beings and the five Pure Abodes of non-returners.", "members": ["Vehapphala", "Asannasatta", "Aviha", "Atappa", "Sudassa", "Sudassi", "Akanittha"]},
            {"n": 8, "name": "Four formless planes", "native": "arupavacara", "summary": "Immaterial attainments.", "members": ["Infinite space", "Infinite consciousness", "Nothingness", "Neither perception nor non-perception"]}],
        "note": "4 + 1 + 6 = 11 sense-sphere; 3 + 3 + 3 + 7 = 16 fine-material; 4 formless; total 31.",
        "sources": ["abhidhammattha", "gethin1998"], "related": ["thirty_one_planes"]},

    "six_bardos": {
        "title": "The six bardos (Tibetan)", "category": "cosmology", "traditions": ["vajrayana"],
        "description": "The states of 'between': three during life, three around death.",
        "items": [
            {"n": 1, "name": "Natural bardo of this life", "native": "kyenay bardo", "summary": "From birth to death; the time to practice."},
            {"n": 2, "name": "Bardo of meditation", "native": "samten bardo", "summary": "Meditative states."},
            {"n": 3, "name": "Bardo of dream", "native": "milam bardo", "summary": "The dream state."},
            {"n": 4, "name": "Bardo of the moment of dying", "native": "chikhai bardo", "summary": "Dissolution of elements and the clear light."},
            {"n": 5, "name": "Bardo of luminous reality", "native": "chonyid bardo", "summary": "Visions of peaceful and wrathful deities."},
            {"n": 6, "name": "Bardo of becoming", "native": "sidpa bardo", "summary": "Karma-driven search for rebirth; up to 49 days in total after death."}],
        "sources": ["bardo", "dorje2005"], "related": ["six_bardos"]},

    "four_opponent_powers": {
        "title": "The four opponent powers (Tibetan purification)", "category": "practice", "traditions": ["vajrayana"],
        "description": "Four components of a complete purification of negative karma.",
        "items": [
            {"n": 1, "name": "Power of the support", "native": "rten stobs", "summary": "Refuge and bodhicitta."},
            {"n": 2, "name": "Power of regret", "native": "rnam par sun 'byin pa'i stobs", "summary": "Honest remorse for the act."},
            {"n": 3, "name": "Power of resolve", "native": "nyes pa las slar ldog pa'i stobs", "summary": "Commitment to avoid repeating."},
            {"n": 4, "name": "Power of the remedy", "native": "gnyen po kun spyod pa'i stobs", "summary": "Antidote practice such as Vajrasattva mantra."}],
        "sources": ["lamrim"], "related": ["four_opponent_powers"]},

    "lamrim_four_principles": {
        "title": "The four principles of karma (Lamrim)", "category": "karma_classification", "traditions": ["vajrayana", "mahayana"],
        "description": "Tsongkhapa's summary of how karma works.",
        "items": [
            {"n": 1, "name": "Karma is definite", "native": "las nges pa", "summary": "Virtuous causes bring happiness; non-virtuous, suffering."},
            {"n": 2, "name": "Karma increases", "native": "las 'phel ba che ba", "summary": "Small causes can bring large results."},
            {"n": 3, "name": "No result without a cause", "native": "ma byas pa dang mi 'phrad pa", "summary": "You will not experience what you have not made."},
            {"n": 4, "name": "Karma is not lost", "native": "byas pa chud mi za ba", "summary": "A deed does not vanish until it ripens or is purified."}],
        "sources": ["lamrim"], "related": ["lamrim_karma_four_principles"]},

    "five_niyamas": {
        "title": "The five niyamas (orders of natural law)", "category": "karma_classification", "traditions": ["theravada"],
        "description": "A commentarial scheme placing kamma as one natural order among five.",
        "items": [
            {"n": 1, "name": "Physical order", "native": "utu niyama", "summary": "Seasons, weather, inorganic change."},
            {"n": 2, "name": "Biological order", "native": "bija niyama", "summary": "Seeds, heredity."},
            {"n": 3, "name": "Kammic order", "native": "kamma niyama", "summary": "Action and result."},
            {"n": 4, "name": "Mental order", "native": "citta niyama", "summary": "How consciousness works."},
            {"n": 5, "name": "Order of nature", "native": "dhamma niyama", "summary": "Natural regularities such as gravity and arising."}],
        "sources": ["visuddhimagga", "bodhi_kamma"], "related": ["five_niyamas"]},

    "five_aggregates": {
        "title": "The five aggregates (what a person is made of, in Buddhism)", "category": "psychology", "traditions": ["buddhism_early", "theravada", "mahayana"],
        "description": "The analysis behind no-self: none of the five is a self.",
        "items": [
            {"n": 1, "name": "Form", "native": "rupa", "summary": "Body and matter."},
            {"n": 2, "name": "Feeling", "native": "vedana", "summary": "Pleasant, unpleasant, neutral."},
            {"n": 3, "name": "Perception", "native": "sanna / samjna", "summary": "Recognising."},
            {"n": 4, "name": "Volitional formations", "native": "sankhara", "summary": "Intentions: kamma."},
            {"n": 5, "name": "Consciousness", "native": "vinnana", "summary": "Awareness of objects."}],
        "sources": ["gethin1998", "collins1982"], "related": ["anatta_and_rebirth"]},

    "buddha_three_knowledges": {
        "title": "The three knowledges of the Buddha's awakening", "category": "text", "traditions": ["buddhism_early"],
        "description": "In the Pali accounts (e.g., MN 36), the Buddha gained three knowledges in the three watches of the night of awakening.",
        "items": [
            {"n": 1, "name": "Recollection of past lives", "native": "pubbenivasanussati-nana", "summary": "Remembering many former existences."},
            {"n": 2, "name": "Divine eye", "native": "cutupapata-nana", "summary": "Seeing beings pass away and reappear according to their kamma."},
            {"n": 3, "name": "Destruction of the taints", "native": "asavakkhaya-nana", "summary": "Knowing the four noble truths and being freed."}],
        "note": "Rebirth and karma are thus the first two knowledges that prepare for the third: liberation.",
        "sources": ["access_to_insight", "gethin1998"], "related": ["buddhist_karma_intention"]},

    "chandogya_five_fires": {
        "title": "The five fires (Chandogya Upanishad 5.4-8)", "category": "cosmology", "traditions": ["vedic"],
        "description": "The sequence through which, in the Upanishadic account, the person comes to be: five offerings into five fires.",
        "items": [
            {"n": 1, "name": "Heaven (the other world)", "native": "dyuloka", "summary": "Offering: faith (shraddha), giving rise to soma."},
            {"n": 2, "name": "Rain cloud", "native": "parjanya", "summary": "Offering: soma, giving rain."},
            {"n": 3, "name": "Earth", "native": "prithivi", "summary": "Offering: rain, giving food."},
            {"n": 4, "name": "Man", "native": "purusha", "summary": "Offering: food, giving semen."},
            {"n": 5, "name": "Woman", "native": "yosha", "summary": "Offering: semen, giving the new person."}],
        "sources": ["chu"], "related": ["five_fires_two_paths"]},

    "sikh_five_khands": {
        "title": "The five khands (realms) of the Japji", "category": "path", "traditions": ["sikhism"],
        "description": "Stages of spiritual ascent in the Japji's closing stanzas (Pauri 34-37).",
        "items": [
            {"n": 1, "name": "Realm of duty / righteousness", "native": "dharam khand", "summary": "The moral order where karma is weighed."},
            {"n": 2, "name": "Realm of knowledge", "native": "gian khand", "summary": "Wonder at the vastness of creation."},
            {"n": 3, "name": "Realm of effort / beauty", "native": "saram khand", "summary": "Refinement of intellect and will."},
            {"n": 4, "name": "Realm of grace / action", "native": "karam khand", "summary": "Realm of divine grace and the power of the soul."},
            {"n": 5, "name": "Realm of truth", "native": "sach khand", "summary": "Union with the Formless One."}],
        "sources": ["ggs", "eos"], "related": ["karma_and_grace_sikh"]},

    "five_subjects_for_recollection": {
        "title": "The five subjects for frequent recollection (AN 5.57)", "category": "practice", "traditions": ["buddhism_early", "theravada"],
        "description": "A daily reflection for monastics and laypeople.",
        "items": [
            {"n": 1, "name": "I am subject to ageing", "native": "jaradhammomhi", "summary": "I have not gone beyond ageing."},
            {"n": 2, "name": "I am subject to illness", "native": "byadhidhammomhi", "summary": "I have not gone beyond illness."},
            {"n": 3, "name": "I am subject to death", "native": "maranadhammomhi", "summary": "I have not gone beyond death."},
            {"n": 4, "name": "All that is dear to me will change and separate", "native": "sabbehi me piyehi manapehi nanabhavo vinabhavo", "summary": "Separation from the beloved."},
            {"n": 5, "name": "I am the owner of my kamma", "native": "kammassakomhi", "summary": "Heir of kamma, born of it, bound by it, supported by it; whatever I do I shall inherit."}],
        "sources": ["access_to_insight"], "related": ["five_subjects_for_recollection"]},
}
