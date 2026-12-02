"""Side-by-side comparison of the karma types along standard dimensions."""

TYPES = ["sanchita", "prarabdha", "kriyamana", "agami"]

DIMENSIONS: list[dict] = [
    {"id": "definition", "label": "Definition",
     "values": {
         "sanchita": "The whole accumulated store of past karma that has not yet begun to bear fruit.",
         "prarabdha": "The portion of the store that has begun to fructify and produced this body and life.",
         "kriyamana": "Karma being done now by present, intentional action.",
         "agami": "Popularly: coming karma (= kriyamāṇa or its result). In Tattvabodha: post-knowledge action by the knower's body."}},
    {"id": "time", "label": "Position in time",
     "values": {"sanchita": "Past, stored", "prarabdha": "Past karma now ripening (present)", "kriyamana": "Present", "agami": "Present-to-future"}},
    {"id": "control", "label": "Degree of control",
     "values": {
         "sanchita": "No direct control; addressed through knowledge, grace, tapas, prāyaścitta.",
         "prarabdha": "Frame fixed; felt weight and response are adjustable.",
         "kriyamana": "The class of real choice.",
         "agami": "As kriyamāṇa; for the knower it does not bind."}},
    {"id": "exhaustion", "label": "How it is exhausted",
     "values": {
         "sanchita": "Advaita: destroyed by knowledge; devotional schools: by grace; Jainism: by saṃvara/nirjarā; Yoga: by burning kleśa.",
         "prarabdha": "By experience (BS 4.1.19; Tattvabodha 'bhogād eva kṣaya').",
         "kriyamana": "Ripens (some in this life) or joins the store; made non-binding by niṣkāma, īśvara-arpaṇa and non-doership.",
         "agami": "Destroyed or non-clinging for the knower (Tattvabodha)."}},
    {"id": "knowledge_effect", "label": "Effect of liberating knowledge (Advaita)",
     "values": {
         "sanchita": "Destroyed (BS 4.1.13–15; BG 4.37).",
         "prarabdha": "Continues until spent (classical view); transcended in truth (Ramana/Holenarsipur view).",
         "kriyamana": "Ceases to bind (lotus-leaf).",
         "agami": "Does not cling; result passes to praisers/abusers of the knower."}},
    {"id": "analogy", "label": "Classic image",
     "values": {"sanchita": "Granary or arrows in the quiver; seeds that can be burnt", "prarabdha": "Arrow already shot; potter's wheel still turning",
                "kriyamana": "Arrow now on the string; seed being sown", "agami": "Water on a lotus leaf (for the knower)"}},
    {"id": "yoga", "label": "Yoga counterpart",
     "values": {"sanchita": "Karmāśaya / vāsanā", "prarabdha": "Ripening as jāti-āyus-bhoga (YS 2.13)", "kriyamana": "New volitional action; four colours (YS 4.7)", "agami": "Aśukla-akṛṣṇa karma of the yogi"}},
    {"id": "jain", "label": "Jain counterpart (by analogy)",
     "values": {"sanchita": "Sattā", "prarabdha": "Udaya", "kriyamana": "Bandha (fresh binding)", "agami": "Bandha (fresh binding)"}},
    {"id": "jyotisha", "label": "Jyotiṣa reading (interpretive)",
     "values": {"sanchita": "D60, 5th/9th, nodes (interpretive)", "prarabdha": "Natal chart and daśā", "kriyamana": "Upacaya houses, remedies, transits as conditions", "agami": "Future unfolding / remedies"}},
    {"id": "misconception", "label": "Common misconception",
     "values": {
         "sanchita": "That it is a debt that must be fully paid.",
         "prarabdha": "That every event is prārabdha and effort is pointless.",
         "kriyamana": "That it is harmless because it is 'mere action'.",
         "agami": "That every text means 'future karma' by the word."}},
    {"id": "practice", "label": "Primary practice",
     "values": {"sanchita": "Self-knowledge, devotion, tapas", "prarabdha": "Equanimity (samatva), acceptance with right effort", "kriyamana": "Niṣkāma karma, offering, pratipakṣa-bhāvanā", "agami": "Non-doership, witnessing"}},
]
