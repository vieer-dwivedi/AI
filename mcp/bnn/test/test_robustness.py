"""Run: python mcp/bnn/test/test_robustness.py   (seeded randomized invariants; ~20 s)
Random manual charts and random birth data must never crash a tool and must keep the structural invariants true."""
import os, random, sys, time
from datetime import datetime, timedelta
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import bnn_astro as A
import bnn_chart as C
import bnn_data as D
import bnn_events as E
import bnn_rules as R
import bnn_timing as G
import bnn_transit as T

F = []
def check(n, c, d=""):
    print("ok   " if c else "FAIL ", n, "" if c else d)
    if not c: F.append(n)

rnd = random.Random(20261202)
OPTS = [R.Opt(w, f, nd, pv, na) for w in D.WEIGHT_PROFILES for f in D.FRIENDSHIP_SCHOOLS for nd in ("none", "taurus_scorpio") for pv in (False, True) for na in D.NODE_ASPECT_MODES]

# ------------------------------------------------------------------ random manual charts
def rand_chart(with_deg):
    pos = {}
    for p in D.SEVEN:
        s = rnd.randrange(12)
        pos[p] = {"sign": s + 1, "degree": rnd.uniform(0, 29.99), "retro": rnd.random() < 0.2 and p not in ("Sun", "Moon")} if with_deg else s + 1
    r = rnd.randrange(12)
    pos["Rahu"] = {"sign": r + 1, "degree": rnd.uniform(0, 29.99)} if with_deg else r + 1
    return C.build_manual(pos, rnd.choice(["male", "female"]))

errors, n_charts = [], 0
sym_ok = recip_ok = seq_ok = side_ok = parv_ok = tone_ok = True
for i in range(300):
    ch = rand_chart(i % 2 == 0)
    o = rnd.choice(OPTS)
    n_charts += 1
    try:
        R.describe_chart(ch, o); R.movement(ch); R.rk_axis(ch); R.parivartana(ch, o.friendship)
        if ch.has_degrees:
            R.nakshatra_exchange(ch)
        for pl_ in ("Jupiter", "Saturn", "Rahu", "Ketu"):
            T.macro_micro(ch, pl_, rnd.uniform(0, 90))
        G.progression(ch, [3.3, 40.0], o, ("Jupiter", "Saturn", "Rahu"), 15.0, "macro_micro")
        for p in ch.planets:
            R.read_planet(ch, p, o); R.sequence(ch, p); R.kartari(ch, p, o)
        R.pair_themes(ch, o); R.linked_pairs(ch, o); R.matrix(ch, o)
        for fn in (E.marriage, E.children, E.career, E.education, E.parents, E.pilgrimage, E.wealth_property, E.siblings, E.body_signatures):
            fn(ch, o)
        for ev in E.EVENTS:
            E.event_signatures(ch, ev)
        G.progression(ch, [0, 5.5, 31, 77], o)
    except Exception as exc:
        errors.append((i, repr(exc)[:200]))
        continue
    # invariants
    w = D.weights(o.weights)
    for a in ch.planets:
        for b in ch.planets:
            if a != b:
                n, m = D.pos_from(ch.sign(a), ch.sign(b)), D.pos_from(ch.sign(b), ch.sign(a))
                recip_ok &= (w[n] == w[m]) if o.weights != "check_order" or True else True
                recip_ok &= (n + m == 14) or (n == 1 and m == 1)
    for a in ch.planets:
        for b in ch.planets:
            if a != b:
                n, m = D.pos_from(ch.sign(a), ch.sign(b)), D.pos_from(ch.sign(b), ch.sign(a))
                sym_ok &= R.eff_weight(o, a, b, n) == R.eff_weight(o, b, a, m)
    for pair in R.linked_pairs(ch, R.Opt(weights="rao_percent")):
        a, b = pair["pair"]
        sym_ok &= D.WEIGHT_PROFILES["rao_percent"][pair["position_of_second_from_first"]] == D.WEIGHT_PROFILES["rao_percent"][pair["position_of_first_from_second"]]
    for p in ch.planets:
        sq = R.sequence(ch, p)
        flat = [x["planet"] for x in sq["ahead_order"]]
        others = [q for q in ch.planets if q != p]
        same_behind = [q for g in sq["groups"] if g["offset"] == 0 for q in g.get("same_sign_behind_by_degree", [])]
        seq_ok &= sorted(flat + same_behind) == sorted(others)
    ax = R.rk_axis(ch)
    parts = ax["rahu_side"] + ax["ketu_side"] + ax["in_node_signs_sign_only"]
    side_ok &= sorted(parts) == sorted(p for p in D.SEVEN if ch.has(p))
    for pv in R.parivartana(ch):
        a, b = pv["planets"]
        parv_ok &= D.SIGN_LORD[ch.sign(a)] == b and D.SIGN_LORD[ch.sign(b)] == a
    for p in ch.planets:
        tone_ok &= R.kartari(ch, p, o)["tone"] in ("support", "damage", "mixed", "none")
check("300 random charts: no tool raised (%d errors)" % len(errors), not errors, errors[:3])
check("hierarchy weights are symmetric and positions reciprocal (n + back = 14)", recip_ok and sym_ok)
check("sequence lists every other planet exactly once (ahead + same-sign-behind)", seq_ok)
check("node-axis sides partition the seven planets", side_ok)
check("every reported parivartana is a true mutual exchange", parv_ok)
check("kartari tone always one of four values", tone_ok)

# ------------------------------------------------------------------ random birth data
tzs = ["Asia/Kolkata", "UTC", "America/New_York", "Europe/London", "Australia/Sydney", "Asia/Kathmandu", "Pacific/Auckland", "America/Sao_Paulo"]
ayas = list(D.AYANAMSAS)
bad, retro_bad, node_bad, cnt = [], [], [], 0
t0 = time.time()
for i in range(60):
    y = rnd.randint(1800, 2100)
    local = datetime(y, rnd.randint(1, 12), rnd.randint(1, 28), rnd.randint(0, 23), rnd.randint(0, 59))
    tz, aya, node = rnd.choice(tzs), rnd.choice(ayas), rnd.choice(["mean", "true"])
    try:
        ch = C.build(C.ChartInput(birth=local.isoformat(), timezone=tz, gender=rnd.choice(["male", "female"]), ayanamsa=aya, node=node,
                                  latitude=rnd.uniform(-60, 60), longitude=rnd.uniform(-179, 179)))
        cnt += 1
        retro_bad.append(i) if ch.retro("Sun") or ch.retro("Moon") else None
        node_bad.append(i) if abs(((ch.lon("Rahu") - ch.lon("Ketu")) % 360) - 180) > 1e-6 or not ch.retro("Rahu") else None
        R.describe_chart(ch, R.Opt()); E.marriage(ch, R.Opt()); E.career(ch, R.Opt()); G.bhrigu_report(ch, R.Opt())
    except Exception as exc:
        bad.append((i, str(local), tz, repr(exc)[:150]))
check("60 random birth data sets (1800-2100, 8 zones, 6 ayanamsas): built and read without error (%d bad)" % len(bad), not bad, bad[:3])
rb = []
for i in range(4):
    local = datetime(rnd.randint(1900, 2050), rnd.randint(1, 12), rnd.randint(1, 28), 12, 0)
    chb = C.build(C.ChartInput(birth=local.isoformat(), timezone="UTC", gender="female"))
    j0b, j1b = T.resolve_range(chb, None, None, 0, 30)
    for pl_ in ("Mercury", "Jupiter", "Mars"):
        eps_ = G.retrograde_episodes(chb, pl_, j0b, j1b)["episodes"]
        rb.append(all(e["days"] > 0 and e["arc_deg"] > 0 for e in eps_) and [e["from"] for e in eps_] == sorted(e["from"] for e in eps_))
    G.exchange_triggers(chb, R.Opt(), j0b, j1b)
check("retrograde episodes on random birth data: positive durations and arcs, in date order; exchange triggers run", all(rb), rb)
check("Sun and Moon never retrograde; nodes always opposite and retrograde", not retro_bad and not node_bad, (retro_bad, node_bad))

# ------------------------------------------------------------------ transit invariants on random charts
tb, tfail = [], []
for i in range(6):
    local = datetime(rnd.randint(1940, 2005), rnd.randint(1, 12), rnd.randint(1, 28), rnd.randint(0, 23), 0)
    ch = C.build(C.ChartInput(birth=local.isoformat(), timezone="Asia/Kolkata", gender="male"))
    j0, j1 = T.resolve_range(ch, None, None, 0, 80)
    ctx = T.ctx_for(ch)
    for tp in ("Jupiter", "Saturn", "Rahu", "Mars"):
        segs = T.sign_segments(ctx, tp, j0, j1) if tp != "Mars" else T.sign_segments(ctx, tp, j0, j0 + 10 * 365.2425)
        c1 = all(abs(a["end"] - b["start"]) < 1e-9 for a, b in zip(segs, segs[1:]))
        c2 = all(a["sign"] != b["sign"] for a, b in zip(segs, segs[1:]))
        c3 = all((b["sign"] - a["sign"]) % 12 in (1, 11) for a, b in zip(segs, segs[1:]))
        tb.append(c1 and c2 and c3)
        if not (c1 and c2 and c3):
            tfail.append((str(local), tp, "contiguous", c1, "distinct", c2, "adjacent", c3))
    ew = G.event_windows(ch, "marriage", R.Opt(), *T.resolve_range(ch, None, None, 18, 60))
    okw = all(w["score"] > 0 for w in ew["windows_by_score"]) and all(w["days"] > 0 and w["age_from"] <= w["age_to"] for w in ew["windows_chronological"])
    tb.append(okw)
    if not okw:
        tfail.append((str(local), "event_windows", [(w["score"], w["days"]) for w in ew["windows_chronological"] if not (w["score"] > 0 and w["days"] > 0)][:3]))
    for w in T.contact_windows(ch, "Jupiter", "Venus", [1], j0, j1, ctx)[:5]:
        mid = (w["start"] + w["end"]) / 2
        good = ctx.sign("Jupiter", mid) == ch.sign("Venus")
        tb.append(good)
        if not good:
            tfail.append((str(local), "window mid-sign", w))
check("transit segments contiguous, one sign per step; windows lie in the right sign; scores positive", all(tb), tfail[:3])

# ------------------------------------------------------------------ performance guards
ch = C.build(C.ChartInput(birth="1985-07-20T06:15", timezone="Asia/Kolkata", gender="female"))
t = time.time()
G.event_windows(ch, "marriage", R.Opt(), *T.resolve_range(ch, None, None, 0, 100), max_windows=50)
d1 = time.time() - t
t = time.time()
G.slow_rounds(ch, "Saturn", *T.resolve_range(ch, None, None, 0, 100))
d2 = time.time() - t
check("100-year marriage windows in under 20 s (%.1f s) and Saturn rounds under 20 s (%.1f s)" % (d1, d2), d1 < 20 and d2 < 20)

print("ALL PASSED" if not F else "FAILED %d" % len(F))
sys.exit(1 if F else 0)
