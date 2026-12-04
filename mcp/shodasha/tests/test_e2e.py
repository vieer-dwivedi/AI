"""End-to-end: launch the real server over stdio with the official MCP client and call every tool."""

import asyncio
import json
import os
import sys

import pytest
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

HERE = os.path.dirname(os.path.abspath(__file__))
MAIN = os.path.join(HERE, "..", "main.py")
STATE = {"date": "1990-05-15", "time": "10:30", "latitude": 19.076, "longitude": 72.8777, "timezone": "Asia/Kolkata"}

EXPECTED_TOOLS = {
    "list_vargas", "explain_varga", "varga_deity_table", "shodasha_principles", "topic_to_vargas", "varga_for_longitude",
    "explain_varga_calculation", "calculate_chart", "get_varga_chart", "get_varga_houses", "get_shodashavarga_table", "get_vargottama",
    "get_varga_dignities", "get_vimshopaka_bala", "get_vimshopaka_all_schemes", "get_saptavargaja_bala", "get_shashtiamsa_analysis",
    "get_trimsamsa_analysis", "get_hora_analysis", "get_planet_varga_report", "get_bhava_lord_varga_check", "compare_varga_methods",
    "get_full_varga_report", "pushkara_reference", "get_pushkara_analysis", "get_chara_karakas", "get_upagrahas",
}


def payload(res):
    assert not res.isError, res.content
    if res.structuredContent is not None:
        sc = res.structuredContent
        return sc.get("result", sc) if isinstance(sc, dict) and set(sc) == {"result"} else sc
    return json.loads(res.content[0].text)


async def run_all():
    params = StdioServerParameters(command=sys.executable, args=[MAIN])
    out = {}
    async with stdio_client(params) as (r, w):
        async with ClientSession(r, w) as s:
            await s.initialize()
            tools = {t.name: t for t in (await s.list_tools()).tools}
            out["tools"] = set(tools)
            for t in tools.values():
                assert t.description and len(t.description) > 20, t.name
            call = lambda name, args=None: s.call_tool(name, args or {})

            out["list"] = payload(await call("list_vargas"))
            out["explain9"] = payload(await call("explain_varga", {"varga": "navamsa"}))
            out["explain60"] = payload(await call("explain_varga", {"varga": "D60"}))
            out["deity60"] = payload(await call("varga_deity_table", {"varga": 60}))
            out["principles"] = payload(await call("shodasha_principles"))
            out["topic"] = payload(await call("topic_to_vargas", {"topic": "marriage"}))
            out["lon"] = payload(await call("varga_for_longitude", {"sign": "Taurus", "degree": 0.39}))
            out["lon2"] = payload(await call("varga_for_longitude", {"longitude": 150.5, "vargas": ["navamsa", 60]}))
            out["walk"] = payload(await call("explain_varga_calculation", {"longitude": 150.5, "varga": 9}))
            out["chart"] = payload(await call("calculate_chart", {"state": STATE}))
            out["d9"] = payload(await call("get_varga_chart", {"state": STATE, "varga": "D9"}))
            out["d60"] = payload(await call("get_varga_chart", {"state": STATE, "varga": 60}))
            out["houses"] = payload(await call("get_varga_houses", {"state": STATE, "varga": 10}))
            out["table"] = payload(await call("get_shodashavarga_table", {"state": STATE}))
            out["table_extra"] = payload(await call("get_shodashavarga_table", {"state": STATE, "vargas": [5, 6, 8, 11]}))
            out["varg"] = payload(await call("get_vargottama", {"state": STATE}))
            out["dig"] = payload(await call("get_varga_dignities", {"state": STATE, "vargas": [1, 9]}))
            out["vim"] = payload(await call("get_vimshopaka_bala", {"state": STATE}))
            out["vim_dasha"] = payload(await call("get_vimshopaka_bala", {"state": STATE, "scheme": "dashavarga", "detail": False}))
            out["vim_all"] = payload(await call("get_vimshopaka_all_schemes", {"state": STATE}))
            out["sapta"] = payload(await call("get_saptavargaja_bala", {"state": STATE}))
            out["d60a"] = payload(await call("get_shashtiamsa_analysis", {"state": STATE}))
            out["d30"] = payload(await call("get_trimsamsa_analysis", {"state": STATE}))
            out["hora"] = payload(await call("get_hora_analysis", {"state": STATE}))
            out["prep"] = payload(await call("get_planet_varga_report", {"state": STATE, "planet": "Venus"}))
            out["bhava"] = payload(await call("get_bhava_lord_varga_check", {"state": STATE}))
            out["cmp"] = payload(await call("compare_varga_methods", {"state": STATE, "varga": 3}))
            out["full"] = payload(await call("get_full_varga_report", {"state": STATE}))
            manual = {"manual_longitudes": {"Lagna": 92.4, "Sun": 30.4, "Moon": 269.8, "Mars": 324.4, "Mercury": 14.3, "Jupiter": 75.7,
                                            "Venus": 348.7, "Saturn": 271.5, "Rahu": 287.6}}
            out["manual"] = payload(await call("get_varga_chart", {"state": manual, "varga": 9}))

            out["push_ref"] = payload(await call("pushkara_reference"))
            out["push"] = payload(await call("get_pushkara_analysis", {"state": STATE}))
            out["push_jp"] = payload(await call("get_pushkara_analysis", {"state": STATE, "bhaga_scheme": "jataka_parijata"}))
            out["karaka"] = payload(await call("get_chara_karakas", {"state": STATE}))
            out["karaka7"] = payload(await call("get_chara_karakas", {"state": STATE, "scheme": "seven"}))
            out["upa"] = payload(await call("get_upagrahas", {"state": STATE, "vargas": [9, 60]}))
            out["upa_manual"] = payload(await call("get_upagrahas", {"state": manual}))
            bad = await call("get_upagrahas", {"state": manual, "include_solar": False})
            out["upa_bad"] = (bad.isError, bad.content[0].text)
            bad = await call("get_chara_karakas", {"state": STATE, "scheme": "nope"})
            out["karaka_bad"] = bad.isError
            # error paths must come back as clean tool errors, not crashes
            bad = await call("get_varga_chart", {"state": STATE, "varga": 99})
            out["bad_varga"] = (bad.isError, bad.content[0].text)
            bad = await call("get_varga_chart", {"state": {"date": "1990-05-15"}, "varga": 9})
            out["bad_state"] = bad.isError
            bad = await call("get_varga_chart", {"state": STATE, "varga": 9, "method": "jagannatha"})
            out["bad_method"] = (bad.isError, bad.content[0].text)
            out["d81"] = payload(await call("get_varga_chart", {"state": STATE, "varga": "D81"}))
            out["d108"] = payload(await call("get_varga_chart", {"state": STATE, "varga": 108}))
            out["d3j"] = payload(await call("get_varga_chart", {"state": STATE, "varga": 3, "method": "jagannatha"}))
            bad = await call("get_vimshopaka_bala", {"state": STATE, "scheme": "nope"})
            out["bad_scheme"] = bad.isError
            # server still alive after errors
            out["after"] = payload(await call("list_vargas", {"include_extra": False}))
    return out


@pytest.fixture(scope="module")
def res():
    return asyncio.run(run_all())


def test_tool_registry(res):
    assert res["tools"] == EXPECTED_TOOLS


def test_knowledge(res):
    assert len(res["list"]["vargas"]) == 24 and res["list"]["count_core"] == 16
    assert {v["tier"] for v in res["list"]["vargas"]} == {"classical-16", "extra", "extended"}
    assert len(res["after"]["vargas"]) == 16
    assert res["explain9"]["divisions_per_sign"] == 9 and "Capricorn" in res["explain9"]["calculation"]
    assert res["explain9"]["vimshopaka_weights"] == {"shadvarga": 5, "saptavarga": 2.5, "dashavarga": 1.5, "shodashavarga": 3}
    assert res["explain60"]["vimshopaka_weights"]["dashavarga"] == 5
    assert len(res["deity60"]["reference"]["odd_signs_in_order"]) == 60
    assert res["principles"]["vimshopaka_schemes"]["shodashavarga"]["D60"] == 4
    assert res["topic"]["matches"][0]["vargas"][0]["varga"] == "D9"


def test_longitude_tools(res):
    rows = {r["varga"]: r["sign"] for r in res["lon"]["vargas"]}
    assert rows["D9"] == "Capricorn" and rows["D2"] == "Cancer" and rows["D30"] == "Taurus" and rows["D60"] == "Taurus"
    r2 = {r["varga"]: r for r in res["lon2"]["vargas"]}
    assert set(r2) == {"D9", "D60"} and r2["D60"]["nature"] in ("benefic", "malefic")
    assert any("Result:" in s for s in res["walk"]["steps"])


def test_chart_tools(res):
    assert len(res["chart"]["bodies"]) == 10 and res["chart"]["ayanamsa"] == "LAHIRI"
    sun = next(b for b in res["chart"]["bodies"] if b["body"] == "Sun")
    assert sun["sign"] == "Taurus"
    d9 = {b["body"]: b for b in res["d9"]["bodies"]}
    assert d9["Sun"]["d9_sign"] == "Capricorn" and d9["Moon"]["vargottama"] is True
    d60 = {b["body"]: b for b in res["d60"]["bodies"]}
    # Sun 0°23' Taurus (even sign): part 1, name = #60 of the BPHS list (reversed in even signs)
    assert d60["Sun"]["shashtiamsa"] == {"part_number": 1, "bphs_list_position": 60, "name": "Chandrarekha", "nature": "benefic"}
    # Moon 29°50' Sagittarius (odd sign): part 60, name = #60
    assert d60["Moon"]["shashtiamsa"]["part_number"] == 60 and d60["Moon"]["shashtiamsa"]["bphs_list_position"] == 60
    assert len(res["houses"]["houses"]) == 12
    assert len(res["table"]["table"]["Sun"]) == 16
    assert set(res["table_extra"]["vargas"]) == {"D5", "D6", "D8", "D11"}
    assert "Moon" in res["varg"]["navamsa_vargottama"]


def test_strength_tools(res):
    for k in ("vim", "vim_dasha"):
        assert set(res[k]["planets"]) == {"Sun", "Moon", "Mars", "Mercury", "Jupiter", "Venus", "Saturn"}
        assert all(0 < v["score"] <= 20 for v in res[k]["planets"].values())
    assert len(res["vim"]["planets"]["Sun"]["vargas"]) == 16
    assert "vargas" not in res["vim_dasha"]["planets"]["Sun"]
    assert set(res["vim_all"]["scores_out_of_20"]["Sun"]) == {"shadvarga", "saptavarga", "dashavarga", "shodashavarga"}
    assert res["sapta"]["planets"]["Venus"]["virupas"] > 0
    assert len(res["dig"]["planets"]["Sun"]) == 2


def test_analysis_tools(res):
    assert set(res["d60a"]["benefic"]) | set(res["d60a"]["malefic"]) == {"Lagna", "Sun", "Moon", "Mars", "Mercury", "Jupiter", "Venus", "Saturn", "Rahu", "Ketu"}
    assert len(res["d30"]["bodies"]) == 10 and len(res["hora"]["planets"]) == 7
    assert res["prep"]["body"] == "Venus" and len(res["prep"]["vargas"]) == 16
    assert len(res["bhava"]["houses"]) == 12
    assert {"parashara", "cyclic", "even_reversed", "somanatha", "jagannatha"} == set(res["cmp"]["methods"])
    assert "vimshopaka_scores" in res["full"] and res["full"]["shodashavarga_table"]["Sun"]["D9"] == "Capricorn"


def test_manual_state(res):
    d = {b["body"]: b for b in res["manual"]["bodies"]}
    assert res["manual"]["source"] == "manual" and d["Lagna"]["d9_sign"]


def test_errors_are_clean(res):
    assert res["bad_varga"][0] and "not supported" in res["bad_varga"][1]
    assert res["bad_state"]
    assert res["bad_method"][0] and "D3" in res["bad_method"][1]
    assert res["bad_scheme"]


def test_extended_and_variants(res):
    for k in ("d81", "d108"):
        assert len(res[k]["bodies"]) == 10 and all(f"d{res[k]['varga'][1:]}_sign" in b for b in res[k]["bodies"])
    assert res["d3j"]["method"] == "jagannatha"
    assert "methods_available" in res["explain9"] and "krishna_mishra" in res["explain9"]["methods_available"]


def test_pushkara_karaka_upagraha_tools(res):
    assert len(res["push_ref"]["arcs"]) == 24 and set(res["push_ref"]["pushkara_bhaga_tables"]) == {"element", "jataka_parijata"}
    assert len(res["push"]["bodies"]) == 10 and res["push_jp"]["bhaga_scheme"] == "jataka_parijata"
    k = res["karaka"]
    assert k["scheme"] == "eight" and len(k["karakas"]) == 8 and k["atmakaraka"] == k["karakas"][0]["planet"]
    assert k["karakamsa"]["sign"] and len(k["houses_from_karakamsa_in_navamsa"]) == 12
    assert res["karaka7"]["karakas"][4]["planet"] is None                      # no Pitrikaraka in the 7-karaka scheme
    u = res["upa"]
    assert u["gulika_mandi_details"]["birth_in"] == "day" and u["gulika_mandi_details"]["vedic_weekday"] == "Marsday"
    assert set(u["upagrahas"]) == {"Gulika", "Mandi", "Dhuma", "Vyatipata", "Parivesha", "Indrachapa", "Upaketu"}
    assert set(u["upagrahas"]["Gulika"]) == {"natal", "D9", "D60"}
    assert set(res["upa_manual"]["upagrahas"]) == {"Dhuma", "Vyatipata", "Parivesha", "Indrachapa", "Upaketu"}
    assert res["upa_bad"][0] and "birth data" in res["upa_bad"][1]
    assert res["karaka_bad"]
