"""Curated study paths: ordered steps, each pointing to entry ids (validated)."""

STUDY_PATHS = {
    "beginner_overview": {
        "title": "Start here: karma and reincarnation in one sitting", "level": "beginner", "minutes": 45,
        "audience": "Someone new to the subject who wants an accurate map before details.",
        "steps": [
            {"title": "What the words mean", "entries": ["karma_meaning_and_usage", "term_reincarnation", "term_rebirth", "term_samsara"], "note": "Karma is action; rebirth is not always reincarnation of a soul."},
            {"title": "Where the idea comes from", "entries": ["origin_of_karma_doctrine", "yajnavalkya_artabhaga", "five_fires_two_paths"], "note": "The earliest texts and the scholarly debate about origins."},
            {"n": 3, "title": "Three major pictures", "entries": ["advaita", "buddhism_early", "jainism"], "note": "Soul and Self, no-self and intention, and karmic matter."},
            {"title": "Misconceptions to drop", "entries": ["myth_karma_is_fate", "myth_everything_is_karma", "myth_karma_instant_payback"], "note": "Fate, blame and payback are not the classical doctrine."},
            {"title": "Is it true? The honest state of the evidence", "entries": ["stevenson_cases_overview", "cases_critique_methodology", "pew_belief_surveys"], "note": "Contested research; belief figures are lower than assumed."}]},
    "buddhist_karma": {
        "title": "Buddhist karma and rebirth, from the suttas to Tibet", "level": "intermediate", "minutes": 120,
        "audience": "Readers who want the textual and doctrinal detail.",
        "steps": [
            {"title": "Kamma is intention", "entries": ["buddhist_karma_intention", "buddhist_three_roots", "ten_courses_of_action"]},
            {"title": "Not fate: how results work", "entries": ["kamma_not_determinism", "salt_crystal_simile", "culakammavibhanga_results", "mahakammavibhanga_four_persons", "mn_101_devadaha_critique"]},
            {"title": "Rebirth without a self", "entries": ["dependent_origination", "anatta_and_rebirth", "milinda_rebirth_similes", "continuity_theories_buddhist"]},
            {"title": "Classification and the cosmos", "entries": ["kamma_classification_theravada", "five_niyamas", "six_realms_buddhist", "thirty_one_planes"]},
            {"title": "Ending kamma", "entries": ["buddhist_nirvana_end_of_kamma", "buddhist_arahant_end_of_kamma", "angulimala_story"]},
            {"title": "Mahayana and Tibetan developments", "entries": ["karma_madhyamaka", "alaya_vijnana_seeds", "merit_transfer", "pure_land_other_power", "lamrim_karma_four_principles", "four_opponent_powers"]},
            {"title": "Dying, bardo and tulkus", "entries": ["bardo_antarabhava_debate", "six_bardos", "bardo_thodol_text", "tulku_system"]}]},
    "hindu_vedanta": {
        "title": "Hindu and Vedantic views of karma and liberation", "level": "intermediate", "minutes": 100,
        "audience": "Readers wanting the Indian philosophical schools.",
        "steps": [
            {"title": "From Vedic ritual to Upanishadic karma", "entries": ["vedic", "punarmrityu_redeath", "five_fires_two_paths", "yajnavalkya_artabhaga", "katha_nachiketa_yama"]},
            {"title": "The Gita's answer", "entries": ["gita_rebirth_garments", "karma_yoga_nishkama", "gita_five_factors_of_action", "gita_fallen_yogi"]},
            {"title": "Karma in the schools", "entries": ["karma_three_kinds_hindu", "yoga_karmashaya_three_fruits", "adrishta_apurva", "arguments_for_rebirth_classical"]},
            {"title": "Liberation compared", "entries": ["moksha_in_hindu_schools", "jivanmukti", "karma_and_grace_theistic", "brahmasutra_cruelty_objection"]},
            {"title": "Dharma, death rites and society", "entries": ["karma_manu_three_doors", "garuda_purana_afterlife", "shraddha_pinda_dana", "caste_and_karma_critique"]}]},
    "jain_path": {
        "title": "Jain karma doctrine", "level": "intermediate", "minutes": 60,
        "audience": "Readers interested in the most literal karma system.",
        "steps": [
            {"title": "The framework", "entries": ["jain_tattvas", "jain_asrava_bandha"]},
            {"title": "Eight karmas", "entries": ["jain_eight_karmas", "jain_digambara_svetambara_karma"]},
            {"title": "Stopping and shedding", "entries": ["jain_samvara_nirjara", "jain_gunasthanas", "jain_leshya"]},
            {"title": "Comparison and practice", "entries": ["jain_karma_vs_buddhist_karma", "jain_no_creator_karma_alone", "jain_pratikramana", "jain_sallekhana"]}]},
    "comparative": {
        "title": "Comparative study across traditions", "level": "intermediate", "minutes": 90,
        "audience": "Comparative religion and philosophy students.",
        "steps": [
            {"title": "Indian schools", "entries": ["advaita", "vishishtadvaita", "buddhism_early", "jainism", "sikhism"]},
            {"title": "Greek and Western", "entries": ["greek_vs_indian_rebirth", "plato_myth_of_er", "gilgul_lurianic", "origen_preexistence", "cathars_bogomils"]},
            {"title": "Middle East and indigenous", "entries": ["druze_taqammus", "sufi_rumi_evolution", "indigenous_lineage_rebirth", "caesar_druids_claim"]},
            {"title": "Modern forms", "entries": ["theosophy_karma_reincarnation", "spiritism_kardec", "anthroposophy_steiner", "secular_buddhist_karma"]},
            {"title": "Where traditions disagree", "entries": ["interval_between_lives_compared", "myth_always_human_next", "problem_of_evil_and_karma"]}]},
    "critical_inquiry": {
        "title": "Critical inquiry: evidence, philosophy and psychology", "level": "advanced", "minutes": 120,
        "audience": "Sceptics and researchers.",
        "steps": [
            {"title": "The research programme", "entries": ["stevenson_cases_overview", "case_features_patterns", "birthmark_cases", "haraldsson_replication", "cases_scoping_review"]},
            {"title": "The critique", "entries": ["cases_critique_methodology", "past_life_regression_critique", "american_cases_leininger", "near_death_experiences_adjacent"]},
            {"title": "Philosophical problems", "entries": ["personal_identity_problem", "mind_body_and_rebirth", "population_objection", "problem_of_memory_and_justice", "hume_metempsychosis", "mctaggart_preexistence"]},
            {"title": "Karma as ethics and psychology", "entries": ["problem_of_evil_and_karma", "karma_as_natural_or_moral_law", "just_world_psychology", "buddhist_ethics_theory"]}]},
    "death_and_dying": {
        "title": "Dying, death rites and the passage between lives", "level": "intermediate", "minutes": 70,
        "audience": "Chaplains, carers and anyone preparing for or thinking about death.",
        "steps": [
            {"title": "Contemplating death", "entries": ["maranasati_death_contemplation", "five_subjects_for_recollection", "last_thoughts_at_death"]},
            {"title": "The passage described", "entries": ["six_bardos", "garuda_purana_afterlife", "interval_between_lives_compared", "bardo_antarabhava_debate"]},
            {"title": "Rites compared", "entries": ["death_rites_compared", "shraddha_pinda_dana", "merit_transfer", "phowa_transference", "jain_sallekhana"]}]},
    "everyday_ethics": {
        "title": "Karma as a practice for daily life", "level": "beginner", "minutes": 40,
        "audience": "People who want the practical teachings, whatever they think about rebirth.",
        "steps": [
            {"title": "Reflecting on actions", "entries": ["rahula_advice_reflect_on_action", "buddhist_karma_intention", "five_subjects_for_recollection"]},
            {"title": "Acting without clinging", "entries": ["karma_yoga_nishkama", "sikh_seva_simran_practice", "metta_as_antidote"]},
            {"title": "Repair and forgiveness", "entries": ["four_opponent_powers", "jain_pratikramana", "prayashchitta_expiation"]},
            {"title": "Compassion and its limits", "entries": ["should_we_help_karma_objection", "kamma_not_determinism", "caste_and_karma_critique"]}]},
    "western_history": {
        "title": "Reincarnation in Western history", "level": "intermediate", "minutes": 60,
        "audience": "History and philosophy readers.",
        "steps": [
            {"title": "Greek origins", "entries": ["pythagoras_metempsychosis", "orphic_tradition", "plato_phaedo_arguments", "plato_myth_of_er", "plotinus_neoplatonism"]},
            {"title": "Jewish and Christian currents", "entries": ["gilgul_jewish_debate", "gilgul_lurianic", "origen_preexistence", "myth_553_council", "christian_objections_to_reincarnation"]},
            {"title": "Modern West", "entries": ["hume_metempsychosis", "palingenesis_vs_recurrence", "theosophy_karma_reincarnation", "spiritism_kardec", "past_life_regression_critique"]}]},
}
