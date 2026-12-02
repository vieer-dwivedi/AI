"""Shared helpers: build comparable charts with PyJHora (independent implementation used as an oracle)."""

import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

try:
    from jhora import const, utils
    from jhora.horoscope.chart import arudhas as jarudhas, charts
    from jhora.panchanga import drik

    HAVE_JHORA = True
except Exception:  # pragma: no cover
    HAVE_JHORA = False

import arudha_core as C  # noqa: E402
from arudha_astro import sky_at, utc_to_jd  # noqa: E402
from datetime import datetime, timedelta, timezone  # noqa: E402


def random_births(n: int, seed: int = 7):
    rnd = random.Random(seed)
    out = []
    for _ in range(n):
        y = rnd.randint(1900, 2030)
        dt = datetime(y, rnd.randint(1, 12), rnd.randint(1, 28), rnd.randint(0, 23), rnd.randint(0, 59))
        lat = rnd.uniform(-50, 62)
        lon = rnd.uniform(-170, 170)
        tz = round(lon / 15.0 * 2) / 2.0
        out.append((dt, lat, lon, tz))
    return out


def setup_jhora():
    drik.set_ayanamsa_mode("LAHIRI")
    const.set_node_mode(False)  # mean node, like our default


def jhora_chart(dt, lat, lon, tz, factor=1):
    place = drik.Place("t", lat, lon, tz)
    jd = utils.julian_day_number((dt.year, dt.month, dt.day), (dt.hour, dt.minute, dt.second))
    pp = charts.divisional_chart(jd, place, divisional_chart_factor=factor)[:10]
    return jd, place, pp


def mine_sky(dt, lat, lon, tz):
    utc = (dt - timedelta(hours=tz)).replace(tzinfo=timezone.utc)
    return sky_at(utc_to_jd(utc), "LAHIRI", "MEAN", lat, lon)


def chart_from_jhora(pp) -> C.Chart:
    """PyJHora planet_positions [['L',(sign,deg)],[0,(sign,deg)],...] -> our Chart."""
    planets = {p: C.PlanetPos(int(pp[p + 1][1][0]), float(pp[p + 1][1][1])) for p in range(9)}
    return C.Chart(int(pp[0][1][0]), planets, lagna_deg=float(pp[0][1][1]))
