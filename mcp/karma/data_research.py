"""Empirical research, surveys and critique on reincarnation claims. Nothing here is established science; each entry says so."""

from kb_engine import E

SC = "science_secular"

ENTRIES = [
    E("stevenson_cases_overview", "research", "Ian Stevenson and the 'cases of the reincarnation type' research programme",
      "A University of Virginia programme (from 1960) collecting more than 2,500 cases of children who say they remember a previous life; the most extensive research collection, controversial and not accepted by mainstream science.",
      """Ian Stevenson (1918-2007), a Canadian-American psychiatrist, published a 1960 review of 44 cases and then Twenty Cases Suggestive of
      Reincarnation (1966), Cases of the Reincarnation Type (4 vols. 1975-83: India, Sri Lanka, Lebanon and Turkey, Thailand and Burma),
      Reincarnation and Biology (1997) and European Cases (2003). The University of Virginia Division of Perceptual Studies states that over 2,500 cases
      have been studied. Jim Tucker continued the work with American cases (Life Before Life, 2005; Return to Life, 2013), and
      Erlendur Haraldsson (Iceland) did independent fieldwork in Sri Lanka and Lebanon. Method: interview the child and relatives, identify a
      candidate previous person, check statements against records and witnesses, and compare marks or behaviours. Reviewers note that the work is
      carefully documented but that the evidential value is disputed: it relies on field investigation, usually after the claims have been
      discussed in the families, and no mainstream journal-level replication exists.""",
      traditions=(SC,), tags=("stevenson", "tucker", "haraldsson", "children", "cases", "university of virginia"),
      aliases=("ian stevenson", "jim tucker", "cases of the reincarnation type", "dops", "past life memories children", "children who remember previous lives", "university of virginia reincarnation"),
      related=("case_features_patterns", "birthmark_cases", "cases_critique_methodology", "haraldsson_replication", "cases_scoping_review"),
      sources=("stevenson1960", "stevenson1966", "stevenson1975", "stevenson1997", "stevenson2003", "tucker2005", "tucker2013", "uva_dops", "haraldsson2016"),
      confidence="empirical_claim"),

    E("case_features_patterns", "research", "Typical features reported in the child-memory cases",
      "Children usually start speaking of a previous life at about 2-4 and stop by 6-8; many describe a violent or early death; the stated interval between lives is often under a few years; behaviours and phobias are said to match.",
      """Tucker's 2008 review and the case literature list recurring features: early onset of statements (before age 5), fading by age 6 to 8, the previous
      life often being in a nearby community in Asian cases, an unusually high share of unnatural deaths among the reported previous personalities,
      same-sex rebirth in most cases (with notable variation by culture), emotional or behavioural features (phobias, preferences, play)
      linked to the previous life, and, in a subset, birthmarks. Cultural variations are large: in Burma and Thailand, sex-change
      cases are more commonly reported; Druze cases show a short interval; Tlingit cases focus on clan membership. Critics argue that the patterns
      (violent death, short intervals, nearby families) are what one expects from stories that circulate within communities and from
      selective reporting; defenders say the cultural variation is itself a feature to explain.""",
      traditions=(SC,), tags=("patterns", "age", "phobias", "violent death", "cultural variation"),
      aliases=("typical features of cases", "past life memory features", "age children stop remembering", "violent death previous life", "phobias past life"),
      related=("stevenson_cases_overview", "cases_critique_methodology", "interval_between_lives_compared", "indigenous_lineage_rebirth"),
      sources=("tucker2008", "stevenson1975", "matlock2019", "sadeghi_timing"), confidence="empirical_claim"),

    E("birthmark_cases", "research", "Birthmarks and birth defects cases (Stevenson, 1997)",
      "Stevenson reported more than 200 cases in which a child's birthmark or defect was said to correspond to a wound on the previous person, sometimes supported by autopsy reports; critics question documentation and chance.",
      """Reincarnation and Biology (1997) presents cases where a child's mark corresponds to a fatal wound reported for the claimed previous person (gunshot
      entry and exit wounds, stab marks, amputations), and compares them to autopsy or medical records when obtainable. Critics note that
      birthmarks are common and irregular, that the identification of the previous person often comes after the mark was noticed, that
      records are sometimes incomplete or unavailable, and that the sample was selected from what families brought forward. Supporters point to the
      number of cases with medical documentation. The work has not been replicated independently, so these cases are best seen
      as claims awaiting evaluation.""",
      traditions=(SC,), tags=("birthmarks", "birth defects", "autopsy", "biology"),
      aliases=("birthmarks past life", "birth defects reincarnation", "reincarnation and biology", "wounds birthmarks"),
      related=("stevenson_cases_overview", "cases_critique_methodology"), sources=("stevenson1997", "edwards1996"), confidence="empirical_claim"),

    E("haraldsson_replication", "research", "Haraldsson: independent fieldwork in Sri Lanka and Lebanon",
      "An Icelandic psychologist who investigated child cases himself and tested psychological explanations such as fantasy proneness; co-author of the 2016 overview with Matlock.",
      """Erlendur Haraldsson (University of Iceland) did fieldwork in Sri Lanka and Lebanon and, in the standard overview The Children Who Remember
      Previous Lives (2nd ed. with James Matlock), summarises the work. He tested ordinary explanations (fantasy-proneness, suggestibility) with
      psychological scales and reports that they did not clearly account for the cases, and noted weaknesses in individual cases, such
      as the timing of verification. Sceptics respond that these are small samples drawn from reincarnation-believing cultures and that
      verification came after families had already linked the child to the previous person.""",
      traditions=(SC,), tags=("haraldsson", "lebanon", "sri lanka", "replication"),
      aliases=("haraldsson", "erlendur haraldsson", "matlock", "james matlock", "lebanon cases", "sri lanka cases"),
      related=("stevenson_cases_overview", "cases_critique_methodology", "druze_taqammus"), sources=("haraldsson2016", "matlock2019"), confidence="empirical_claim"),

    E("cases_scoping_review", "research", "How much academic work exists? The 2021 scoping review",
      "A systematic mapping (Moraes et al., Explore 2021) of the academic literature on claimed past-life memories found work concentrated in a few research groups and areas.",
      """Moraes and colleagues mapped what had been published on claimed past-life memories, including the case studies, regression, and
      related psychological work. The review documents that the literature is small, comes mostly from a handful of authors, and spans several
      methods with varying quality. Its use here is as a guide to the state of the field: there is a body of published case material but
      not a large independent research community.""",
      traditions=(SC,), tags=("review", "literature", "state of the field"),
      aliases=("scoping review", "moraes", "state of research past life memories"),
      related=("stevenson_cases_overview", "cases_critique_methodology"), sources=("moraes2021",), confidence="scholarly_consensus"),

    E("american_cases_leininger", "research", "American cases: the James Leininger case (as reported by Tucker)",
      "A Louisiana boy (b. 1998) with intense plane-crash nightmares and aviation knowledge was reported by his parents to identify a WWII pilot killed in 1945; widely publicised and contested.",
      """Tucker's Return to Life (2013) and the book Soul Survivor (2009) describe the case: from about age two the boy had nightmares and said he had
      been a pilot who was shot down; the family traced details to a US Navy pilot who died in the Pacific in 1945. Sceptics point to the
      parents' prior interest, to family discussion influencing the child's statements and to the lack of independent documentation before
      the identification, and note that the case was publicised through TV and books. As with most cases the material is available
      but the interpretation is contested. Included for completeness, as a widely cited Western example.""",
      traditions=(SC,), tags=("leininger", "american cases", "wwii", "media"),
      aliases=("james leininger", "leininger", "soul survivor", "pilot past life boy", "american reincarnation case"),
      related=("stevenson_cases_overview", "cases_critique_methodology"), sources=("tucker2013",), confidence="disputed"),

    E("cases_critique_methodology", "research", "Methodological criticism of the child-memory cases",
      "Main objections: cultural contamination, leading questions and retrospective matching, selective reporting, weak or late documentation, reliance on interpreters, and the existence of simpler explanations.",
      """Paul Edwards (Reincarnation: A Critical Examination, 1996) and others argue: (1) most cases occur in cultures that already believe in rebirth,
      and the families are motivated; (2) the identification of a previous person often follows the child's statements through the families' own
      inquiries, so the child may have picked up details; (3) statements are recorded after the fact and by an investigator who uses interpreters;
      (4) the best-evidenced cases are few, and the sample is selected by those who bring cases forward; (5) social reasons exist for families to
      link (status, compensation, grief); (6) Stevenson's results have not been replicated by sceptical teams; (7) the explanation requires a
      mechanism that physics and neuroscience have no support for. Leonard Angel's examination of a flagship case reports lapses in its
      documentation. Responses from the researchers: fraud and contamination were examined case by case, many cases were studied before the
      families met, and cultural differences are controlled by comparing families. The honest state of play is 'unresolved, with the burden
      on proponents'.""",
      traditions=(SC,), tags=("critique", "skepticism", "edwards", "contamination", "methodology"),
      aliases=("critique of stevenson", "skeptic reincarnation", "cultural contamination", "reincarnation criticism", "paul edwards", "problems with reincarnation evidence"),
      related=("stevenson_cases_overview", "birthmark_cases", "past_life_regression_critique", "personal_identity_problem"),
      sources=("edwards1996", "angel1994", "tucker_stevenson_essay", "haraldsson2016"), confidence="empirical_critique"),

    E("past_life_regression_critique", "research", "Past-life regression under hypnosis: what the evidence shows",
      "Regression narratives are explained by suggestion, imagination, expectations and forgotten material (cryptomnesia); they do not provide reliable historical evidence, and the Bridey Murphy and 'Livonia' cases were traced to ordinary sources.",
      """Spanos and colleagues (1991) found that hypnotic past-life regressions reflect what subjects are told to expect: the details of the 'previous
      identity' change with the suggestions, and verifiable facts are often wrong. The 1950s Bridey Murphy case (Virginia Tighe, regressed by Morey
      Bernstein) was traced by journalists to a neighbour and relatives in Tighe's childhood. A 1970s BBC case (Jane Evans, 'Livonia') was traced by
      Melvin Harris to details in a popular novel. General research on false memory shows that hypnotic and imagination exercises can generate
      vivid but false memories. Therapists such as Brian Weiss and Michael Newton present regression as healing or insight; ethically, the
      main concerns are creating false memories and misdirecting treatment. Whatever its value as a symbolic or narrative practice, it is
      not evidence for reincarnation.""",
      traditions=(SC, "modern_esoteric"), tags=("regression", "hypnosis", "cryptomnesia", "bridey murphy", "false memory", "weiss", "newton"),
      aliases=("past life regression", "regression therapy", "hypnosis past lives", "bridey murphy", "cryptomnesia", "brian weiss", "michael newton", "life between lives", "livonia"),
      related=("cases_critique_methodology", "theosophy_karma_reincarnation", "spiritism_kardec"),
      sources=("spanos1991", "bernstein1956", "weiss1988", "newton1994"), confidence="empirical_critique"),

    E("near_death_experiences_adjacent", "research", "Near-death experiences: related but not evidence for reincarnation",
      "Studies of cardiac-arrest survivors report that a minority recall experiences during clinical death; the findings are debated and bear on consciousness and dying, not on rebirth.",
      """Dutch and later studies of cardiac arrest survivors (van Lommel et al., Lancet 2001; the AWARE studies led by Parnia) report that a
      minority of survivors recall vivid experiences, and that a very small number had verifiable claims of awareness during arrest. Interpretations
      range from neurophysiological (hypoxia, REM intrusion) to claims of consciousness independent of the brain. Parallels with the Tibetan clear-light
      account are sometimes drawn. The topic is mentioned because people link it with rebirth, but it addresses what happens in dying,
      not what happens after, and cannot show that anything is reborn.""",
      traditions=(SC,), tags=("near-death", "nde", "dying", "consciousness"),
      aliases=("nde", "near death experience", "near-death experiences", "aware study", "van lommel", "cardiac arrest"),
      related=("six_bardos", "cases_critique_methodology"), sources=("dalai_lama2002",), confidence="disputed"),

    E("pew_belief_surveys", "research", "How many people believe? Pew surveys on karma and reincarnation",
      "Pew 2025 (35 countries): median 33% believe in reincarnation, 31% in the US. Pew India 2021: 77% of Hindus and 77% of Muslims believe in karma; only 40% of Hindus, 23% of Jains and 18% each of Buddhists and Sikhs say they believe in reincarnation.",
      """Pew's 2021 India study found karma belief widespread across religions (Hindus 77%, Muslims 77%, Jains 75%) with the South of India
      the exception (51%). Despite reincarnation being a core teaching in several Indian religions, in no community does a majority say it
      believes in it (Hindus 40%, Jains 23%, Buddhists 18%, Sikhs 18%, Christians 29%, Muslims 27%). Moksha: Hindus 47%, Jains 56%,
      Sikhs 17%; nirvana: 39% of Buddhists. 70% of Indians believe in fate. In the 2025 multi-country report, belief in
      reincarnation has a median of 33% across 35 countries and 31% in the United States. These figures show that beliefs in karma,
      rebirth, fate and moksha are not the same belief, and that doctrine and self-report differ.""",
      traditions=(SC,), tags=("survey", "pew", "belief", "statistics", "india", "karma belief"),
      aliases=("pew reincarnation", "belief in reincarnation percent", "belief in karma survey", "how many believe in reincarnation", "pew india karma"),
      related=("sikh_rebirth_debate", "christian_objections_to_reincarnation", "stevenson_cases_overview"),
      sources=("pew2025", "pew2021india"), confidence="historical_fact"),
]
