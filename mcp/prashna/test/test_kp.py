"""KP 249 table: generated, and checked against known structure."""
import kp
import astro as A
from state import Moment


def test_table_has_249_rows_and_243_subs():
    t = kp.sub_table()
    assert len(t) == 249
    assert len([r for r in t if not r["split"]]) + len({(r["nakshatra"], r["sub_lord"]) for r in t if r["split"]}) >= 243


def test_contiguous_and_full_circle():
    t = kp.sub_table()
    assert abs(t[0]["start"]) < 1e-9 and abs(t[-1]["end"] - 360) < 1e-9
    assert all(abs(t[i]["end"] - t[i + 1]["start"]) < 1e-9 for i in range(248))


def test_known_rows():
    t = kp.sub_table()
    assert (t[0]["sign"], t[0]["star_lord"], t[0]["sub_lord"]) == ("Aries", "Ketu", "Ketu")
    assert A.dms(t[0]["end"]) == "0°46'40\""
    assert (t[248]["sign"], t[248]["nakshatra"], t[248]["sub_lord"]) == ("Pisces", "Revati", "Saturn")


def test_six_split_subs_at_known_numbers():
    t = kp.sub_table()
    pairs = [(t[i]["number"], t[i + 1]["number"]) for i in range(248)
             if t[i]["split"] and t[i + 1]["split"] and t[i]["sub_lord"] == t[i + 1]["sub_lord"] and t[i]["nakshatra"] == t[i + 1]["nakshatra"]]
    assert pairs == [(22, 23), (62, 63), (105, 106), (145, 146), (188, 189), (228, 229)]


def test_lords_at():
    assert kp.lords_at(0.1)["sub_lord"] == "Ketu"
    assert kp.lords_at(29.99)["number"] == 22 and kp.lords_at(30.01)["number"] == 23


def test_horary_ascendant_solver_roundtrip():
    m = Moment(date="2026-12-02", time="11:30", place_name="Mumbai")
    for n in (1, 22, 100, 150, 249):
        c = kp.kp_chart(m, n)
        want = kp.number_to_lagna(n)
        assert abs((c["ascendant"] - want + 180) % 360 - 180) < 1e-3
        assert kp.lords_at(c["ascendant"])["number"] == n


def test_event_judgement_runs_for_all_events():
    m = Moment(date="2026-12-02", time="11:30", place_name="Mumbai")
    c = kp.kp_chart(m, 88)
    for ev in kp.EVENTS:
        j = kp.judge_event(c, ev)
        assert j["verdict"] in ("promised", "denied", "doubtful/mixed")


def test_ruling_planets():
    m = Moment(date="2026-12-02", time="11:30", place_name="Mumbai")
    rp = kp.ruling_planets(A.build_chart(m.model_copy(update={"ayanamsa": "KP_NEW"})))
    assert rp["list"][0] == {"role": "day lord", "planet": "Mercury"}
