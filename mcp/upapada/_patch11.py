p = '/workspaces/AI/mcp/upapada/up_core.py'
s = open(p).read()

a = 'LORDSHIP_METHODS = ("stronger_colord", "classical")'
b = 'LORDSHIP_METHODS = ("stronger_colord", "stronger_colord_jupiter", "classical")'
assert a in s
s = s.replace(a, b)

# narayana years helper, placed before _colord_scores
a = 'def _colord_scores(chart: Chart, planet: str) -> dict[str, Any]:'
b = '''ODD_FOOTED_SIGNS = {0, 1, 2, 6, 7, 8}  # Aries, Taurus, Gemini, Libra, Scorpio, Sagittarius


def narayana_years_for(chart: Chart, sign: int, lord: str) -> int:
    """Narayana dasa years of `sign` if `lord` is taken as its lord (PVR): count from the sign to the lord (forward for odd-footed signs,
    backward for even-footed), minus one; the lord in its own sign gives 12; +1 if the lord is exalted, -1 if debilitated (Mercury in Virgo
    counts as own sign: no adjustment). May be 0 (e.g. a debilitated lord 2 signs away) - a legitimate Narayana outcome."""
    ls = chart.sign_of(lord)
    count = (ls - sign) % 12 + 1 if sign in ODD_FOOTED_SIGNS else (sign - ls) % 12 + 1
    years = count - 1
    if years <= 0:
        years = 12
    d = dignity(lord, ls)
    if d == "exalted" and ls not in OWN[lord]:
        years += 1
    elif d == "debilitated":
        years -= 1
    return years


def _colord_scores(chart: Chart, planet: str) -> dict[str, Any]:'''
assert a in s
s = s.replace(a, b, 1)

a = 'def resolve_lord(chart: Chart, sign: int, method: str = "stronger_colord", override: Optional[str] = None) -> dict[str, Any]:'
b = 'def resolve_lord(chart: Chart, sign: int, method: str = "stronger_colord", override: Optional[str] = None, during_dasa: bool = False) -> dict[str, Any]:'
assert a in s
s = s.replace(a, b)

a = '''    `override` forces a specific planet (must be one of the two co-lords of a dual-lord sign).
    Note: one published reading adds own-sign/moolatrikona next to exaltation in step 3; the engine follows the exalted-only reading.
    """'''
b = '''    `override` forces a specific planet (must be one of the two co-lords of a dual-lord sign).
    method 'stronger_colord_jupiter' additionally applies Sanjay Rath's rule (Narayana Dasa Resources 1.5.1/1.6): if Jupiter conjoins or
    rasi-aspects a node, that node 'falls' and Mars/Saturn is the lord. It is applied before the basic rule.
    during_dasa=True inserts PVR's Narayana-dasa rule 'the sign giving more years is stronger' between the sign-type and advancement steps.
    Note: one published reading adds own-sign/moolatrikona next to exaltation in step 3; the engine follows the exalted-only reading.
    """'''
assert a in s
s = s.replace(a, b)

a = '''    in_sign = [p for p in (a, b) if chart.sign_of(p) == sign]
    if len(in_sign) == 1:'''
b = '''    if method == "stronger_colord_jupiter":
        jup = chart.sign_of("Jupiter")
        fallen = [n for n in (a, b) if n in ("Rahu", "Ketu") and (chart.sign_of(n) == jup or rasi_aspects(jup, chart.sign_of(n)))]
        if fallen:
            other = b if fallen[0] == a else a
            trace.append(f"Jupiter conjoins/aspects {fallen[0]}: the node falls, so {other} is the lord (Rath).")
            return {"lord": other, "co_lords": [a, b], "trace": trace}
    in_sign = [p for p in (a, b) if chart.sign_of(p) == sign]
    if len(in_sign) == 1:'''
assert a in s
s = s.replace(a, b, 1)

a = '''        ("modality_rank", "in a dual sign (dual > fixed > movable)"),
        ("advancement", "more advanced in its sign (nodes counted from the end)"),
    ]
    for key, label in steps:'''
b = '''        ("modality_rank", "in a dual sign (dual > fixed > movable)"),
        ("dasa_years", "giving more Narayana dasa years to this sign"),
        ("advancement", "more advanced in its sign (nodes counted from the end)"),
    ]
    if not during_dasa:
        steps = [x for x in steps if x[0] != "dasa_years"]
    else:
        sa["dasa_years"] = narayana_years_for(chart, sign, a)
        sb["dasa_years"] = narayana_years_for(chart, sign, b)
    for key, label in steps:'''
assert a in s
s = s.replace(a, b, 1)
open(p, 'w').write(s)
print("ok")
