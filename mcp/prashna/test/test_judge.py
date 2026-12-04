import random
from datetime import datetime, timedelta

import pytest

import astro as A
import judge as J
import qtypes as Q
from state import Moment


def test_qtype_aliases_resolve():
    assert Q.resolve_qtype("Roga") == "health" and Q.resolve_qtype("sex_of_child") == "pregnancy" and Q.resolve_qtype("nashta") == "lost_article"
    with pytest.raises(ValueError):
        Q.resolve_qtype("flying carpets")


def test_sweep_all_types_references_relations():
    random.seed(3)
    base = datetime(2026, 1, 1)
    for _ in range(6):
        t = base + timedelta(minutes=random.randrange(0, 365 * 24 * 60))
        ch = A.build_chart(Moment(date=t.date(), time=t.time().replace(second=0, microsecond=0), place_name=random.choice(["Mumbai", "Kochi", "Pune"])))
        for qt in Q.QTYPES:
            for ref, ar in (("udaya", None), ("arudha", random.randrange(12)), ("moon", None)):
                for rel in (None, "father"):
                    r = J.analyze(ch, qt, ref, ar, rel, querist_gender="female")
                    assert r["lean"] and isinstance(r["score"], float) and r["evidence"]


def test_lean_labels_are_calibrated():
    from collections import Counter
    random.seed(11)
    base = datetime(2026, 1, 1)
    c = Counter()
    for _ in range(120):
        t = base + timedelta(minutes=random.randrange(0, 365 * 24 * 60))
        ch = A.build_chart(Moment(date=t.date(), time=t.time().replace(second=0, microsecond=0), place_name="Delhi"))
        c[J.analyze(ch, "general")["lean"]] += 1
    n = sum(c.values())
    # designed 10/20/40/20/10: no label may dominate
    assert max(c.values()) / n < 0.6
    assert c["strongly favourable"] / n < 0.25 and c["strongly unfavourable"] / n < 0.25


def test_percentile_monotonic():
    ps = [J.percentile_of("general", x) for x in (-30, -8, -5, -2, 0, 5, 30)]
    assert ps == sorted(ps) and ps[0] == 0.0 and ps[-1] == 100.0


def test_radicality_uses_hostile_vs_friendly_aspect():
    ch = A.build_chart(Moment(date="2026-12-02", time="11:30", place_name="Mumbai"))
    rows = J.radicality(ch)
    names = [r["check"] for r in rows]
    assert any(n.startswith("insincere (d)") for n in names) and any(n.startswith("sincere (c)") for n in names)


def test_sex_of_child_tally_consistent():
    ch = A.build_chart(Moment(date="2026-12-02", time="11:30", place_name="Mumbai"))
    r = J.sex_of_child(ch)
    assert r["male_points"] + r["female_points"] == len(r["tally"])
    assert r["indication"] in ("male", "female", "indeterminate")


def test_derived_house_reference():
    ch = A.build_chart(Moment(date="2026-12-02", time="11:30", place_name="Mumbai"))
    ref, label = J.reference_sign(ch, "udaya", None, "father")
    assert ref == (ch.lagna_sign + 8) % 12 and "house 9" in label
    with pytest.raises(A.PrashnaError):
        J.reference_sign(ch, "udaya", None, "alien")
