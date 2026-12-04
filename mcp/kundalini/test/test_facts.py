"""Regression guards for facts that were checked against sources on 2026-12-02.

If one of these fails, either the data was edited (re-check the source) or the source figure changed.
"""
import re

import pytest

from conftest import call


def body(topic_id):
    return call("get_topic", topic_id=topic_id)


def text_of(topic_id):
    return str(body(topic_id))


def all_text(kb):
    return " ".join(t.body for t in kb.topics.values())


CHECKED_FIGURES = [
    # (regex that must appear somewhere in the knowledge base, what it protects)
    (r"8\.3%", "Farias 2020 pooled adverse-event prevalence"),
    (r"3\.7%", "Farias 2020 experimental studies"),
    (r"33\.2%", "Farias 2020 observational studies"),
    (r"54\.2%", "Simon 2021 yoga response"),
    (r"70\.8%", "Simon 2021 CBT response"),
    (r"32\.3%", "Goldberg 2022 general item"),
    (r"10\.4%", "Goldberg 2022 lasting a month or more"),
    (r"1\.2%", "Goldberg 2022 impairment a month or more"),
    (r"152", "Corneille and Luke sample"),
    (r"\b80\b.{0,40}Ananda Marga|Ananda Marga.{0,60}\b80\b", "Maxwell and Katyal sample"),
    (r"38\.3", "Kozhevnikov peak axillary temperature"),
    (r"153 near-death", "Greyson 1993 NDE group"),
    (r"\b55\b.{0,40}close to death", "Greyson 1993 close-to-death group"),
    (r"\b113\b", "Greyson 1993 control group"),
    (r"1964", "Bihar School founding"),
    (r"1923-2009", "Satyananda lifespan"),
    (r"21 March 1923 - 23 February 2011", "Nirmala Devi lifespan"),
]


@pytest.mark.parametrize("pattern,what", CHECKED_FIGURES)
def test_checked_figure_present(kb, pattern, what):
    assert re.search(pattern, all_text(kb), re.S), f"{what}: {pattern} not found"


def test_unverified_dsm_claim_stays_hedged(kb):
    txt = all_text(kb)
    assert "widened to" not in txt
    assert "later wording changes have not been verified" in txt


def test_simon_arm_size_is_hedged(kb):
    assert "NIH summary says 230" in all_text(kb)


def test_gheranda_dating(kb):
    t = kb.topics["gheranda-samhita"].body
    assert "late seventeenth century" in t


def test_sources_with_checked_figures_were_checked_online(kb):
    for sid, s in kb.sources.items():
        if s.get("figures_checked"):
            if s["check"] == "reference":
                assert "not confirmed" in s["figures_checked"].lower(), sid
            else:
                assert s["check"] in ("registry", "web"), sid


def test_figures_checked_visible_through_tool():
    out = call("list_sources", check="registry")["sources"]
    ids = {s["id"] for s in out if s.get("figures_checked")}
    assert {"goldberg2022", "corneille2021", "maxwell2022", "farias2020", "simon2021"} <= ids


def test_hotlines_checked_flags():
    out = call("crisis_resources", country="IN")
    assert "14416" in str(out)
    for c, n in (("US", "988"), ("GB", "116 123"), ("AU", "13 11 14"), ("CA", "988")):
        assert n in str(call("crisis_resources", country=c)), c


def test_allegations_not_stated_as_findings(kb):
    txt = all_text(kb)
    assert re.search(r"allegation\b.{0,20}not a finding", txt)
    assert "more likely than not" in txt


def test_britton_figures_corrected(kb):
    txt = all_text(kb)
    assert "6-14%" not in txt          # unconfirmed range was removed
    assert re.search(r"58% reported at least one meditation-related adverse effect", txt)
    assert re.search(r"about 6% had lasting impairment", txt)


def test_unverified_claims_stay_hedged(kb):
    txt = all_text(kb)
    assert "not re-verified" in txt                       # Woollacott 85%
    assert "do not use the word kundalini" in txt         # Yoga Sutras wording
    assert "do not mention it" not in txt


def test_johnson_case_report_details(kb):
    t = kb.topics["kapalabhati-breath-of-fire"].body
    assert "29-year-old" in t and "pneumothorax" in t and "only such case" in t


def test_yang_trial_sizes(kb):
    assert re.search(r"14 completed yogic meditation, 11 memory training", all_text(kb))


def test_royal_commission_wording(kb):
    t = kb.topics
    txt = " ".join(x.body for x in t.values())
    assert "Akhandananda abused children" in txt
    assert re.search(r"allegation heard, not a finding", txt)


def test_muktananda_allegations_dated(kb):
    txt = all_text(kb)
    assert "1908-1982" in txt and ("1994 magazine" in txt or "1994 New Yorker" in txt)


def test_every_figures_checked_note_has_a_date(kb):
    for sid, s in kb.sources.items():
        note = s.get("figures_checked")
        if note:
            assert re.search(r"2026-12-0[23]", note) or "not confirmed" in note.lower(), sid
