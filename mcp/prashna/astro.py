"""Swiss Ephemeris engine for the Prashna MCP (free, local, Moshier fallback when no .se1 files are installed).

Everything is SIDEREAL. The module builds a `Chart` for a `Moment`: planets, lagna, whole-sign houses, divisional
signs, dignities, combustion, avasthas, sunrise/sunset, Gulika & Mandi, the sphutas used by Prasna Marga, and the
five panchanga elements. No predictions here: only facts.
"""

from __future__ import annotations

import math
import threading
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any, Optional

import swisseph as swe

import data as D
from state import Moment

_LOCK = threading.RLock()
_FLAGS = swe.FLG_MOSEPH | swe.FLG_SIDEREAL | swe.FLG_SPEED
_SIDM = {"LAHIRI": swe.SIDM_LAHIRI, "KP_NEW": swe.SIDM_KRISHNAMURTI_VP291, "KP_OLD": swe.SIDM_KRISHNAMURTI,
         "RAMAN": swe.SIDM_RAMAN}
_BODY = {"Sun": swe.SUN, "Moon": swe.MOON, "Mars": swe.MARS, "Mercury": swe.MERCURY, "Jupiter": swe.JUPITER,
         "Venus": swe.VENUS, "Saturn": swe.SATURN}


class PrashnaError(ValueError):
    """Clean, user-facing error."""


# ------------------------------------------------------------------------------------ small helpers
def norm360(x: float) -> float:
    return x % 360.0


def sign_of(lon: float) -> int:
    return int(norm360(lon) // 30)


def deg_in_sign(lon: float) -> float:
    return norm360(lon) % 30.0


def dms(x: float) -> str:
    x = abs(x)
    d = int(x)
    m = int((x - d) * 60)
    s = round(((x - d) * 60 - m) * 60)
    if s == 60:
        s, m = 0, m + 1
    if m == 60:
        m, d = 0, d + 1
    return f"{d}°{m:02d}'{s:02d}\""


def fmt_lon(lon: float) -> str:
    s = sign_of(lon)
    return f"{dms(deg_in_sign(lon))} {D.SIGN_NAMES[s]}"


def nak_index(lon: float) -> int:
    return int(norm360(lon) // (360.0 / 27))


def nak_pada(lon: float) -> int:
    return int((norm360(lon) % (360.0 / 27)) // (360.0 / 108)) + 1


def angular_sep(a: float, b: float) -> float:
    d = abs(norm360(a) - norm360(b)) % 360.0
    return min(d, 360.0 - d)


def julian_day(utc: datetime) -> float:
    return swe.julday(utc.year, utc.month, utc.day, utc.hour + utc.minute / 60.0 + utc.second / 3600.0)


def jd_to_utc(jd: float) -> datetime:
    y, m, d, h = swe.revjul(jd)
    return datetime(y, m, d) + timedelta(hours=h)


# ------------------------------------------------------------------------------------ divisional signs
def navamsa_sign(lon: float) -> int:
    s = sign_of(lon)
    start = {0: 0, 1: 9, 2: 6, 3: 3}[s % 4]  # fire->Aries, earth->Capricorn, air->Libra, water->Cancer
    return (start + int(deg_in_sign(lon) // (30.0 / 9))) % 12


def navamsa_number(lon: float) -> int:
    """1..108 counted from 0 Aries (the 108-number system: number n's navamsa)."""
    return int(norm360(lon) // (30.0 / 9)) + 1


def drekkana_sign(lon: float) -> tuple[int, int]:
    s = sign_of(lon)
    part = int(deg_in_sign(lon) // 10)
    return (s + 4 * part) % 12, part + 1


def dwadashamsa_sign(lon: float) -> int:
    return (sign_of(lon) + int(deg_in_sign(lon) // 2.5)) % 12


def hora_of(lon: float) -> str:
    odd = sign_of(lon) % 2 == 0
    first = deg_in_sign(lon) < 15
    return ("Sun" if first else "Moon") if odd else ("Moon" if first else "Sun")


def trimshamsa_lord(lon: float) -> str:
    d = deg_in_sign(lon)
    odd = sign_of(lon) % 2 == 0
    if odd:
        table = [(5, "Mars"), (10, "Saturn"), (18, "Jupiter"), (25, "Mercury"), (30, "Venus")]
    else:
        table = [(5, "Venus"), (12, "Mercury"), (20, "Jupiter"), (25, "Saturn"), (30, "Mars")]
    for lim, p in table:
        if d < lim:
            return p
    return table[-1][1]


# ------------------------------------------------------------------------------------ dignity & avasthas
def dignity(planet: str, lon: float) -> dict[str, Any]:
    """Sign-level dignity with naisargika friendship of the sign lord (no temporary friendship)."""
    s = sign_of(lon)
    deg = deg_in_sign(lon)
    if planet in D.EXALT:
        if D.EXALT[planet][0] == s:
            return {"state": "exalted", "score": 5, "note": f"exalted (deepest at {D.EXALT[planet][1]:.0f}°)"}
        if D.DEBIL[planet][0] == s:
            return {"state": "debilitated", "score": 0, "note": "debilitated"}
        ms, a, b = D.MOOLA[planet]
        if s == ms and a <= deg < b:
            return {"state": "moolatrikona", "score": 4.5, "note": "in moolatrikona"}
        if s in D.OWN[planet]:
            return {"state": "own", "score": 4, "note": "in own sign"}
        lord = D.SIGN_LORDS[s]
        rel = _relation(planet, lord)
        score = {"friend": 3, "neutral": 2, "enemy": 1}[rel]
        return {"state": f"{rel} sign", "score": score, "note": f"in a {rel}'s sign ({lord})"}
    # nodes: classify by sign lord only; exaltation varies by school, so it is reported, not scored
    lord = D.SIGN_LORDS[s]
    friends = {"Rahu": ["Venus", "Saturn", "Mercury"], "Ketu": ["Venus", "Saturn", "Mercury"]}[planet]
    enemies = ["Sun", "Moon", "Mars"]
    rel = "friend" if lord in friends else "enemy" if lord in enemies else "neutral"
    return {"state": f"{rel} sign", "score": {"friend": 3, "neutral": 2, "enemy": 1}[rel],
            "note": f"node in {rel}'s sign ({lord}); exaltation of nodes varies by school"}


def _relation(a: str, b: str) -> str:
    if a == b:
        return "friend"
    f = D.FRIENDS.get(a)
    if not f:
        return "neutral"
    if b in f["friend"]:
        return "friend"
    if b in f["enemy"]:
        return "enemy"
    return "neutral"


def baladi_avastha(lon: float) -> str:
    d = deg_in_sign(lon)
    idx = min(int(d // 6), 4)
    names = ["Bala (infant)", "Kumara (youth)", "Yuva (adult)", "Vriddha (old)", "Mrita (dead)"]
    return names[idx] if sign_of(lon) % 2 == 0 else names[4 - idx]


def jagradadi_avastha(dig: dict[str, Any]) -> str:
    st = dig["state"]
    if st in ("exalted", "own", "moolatrikona"):
        return "Jagrat (awake)"
    if st in ("debilitated", "enemy sign"):
        return "Sushupti (asleep)"
    return "Swapna (dreaming)"


# ------------------------------------------------------------------------------------ Chart object
@dataclass
class Body:
    name: str
    lon: float
    speed: float
    lat: float = 0.0
    house: int = 0
    combust: bool = False
    dignity: dict[str, Any] = field(default_factory=dict)

    @property
    def sign(self) -> int:
        return sign_of(self.lon)

    @property
    def deg(self) -> float:
        return deg_in_sign(self.lon)

    @property
    def retro(self) -> bool:
        return self.speed < 0 or self.name in ("Rahu", "Ketu")  # nodes are always retrograde in mean motion

    @property
    def true_retro(self) -> bool:
        return self.speed < 0 and self.name not in ("Rahu", "Ketu")

    @property
    def nak(self) -> int:
        return nak_index(self.lon)

    def to_dict(self) -> dict[str, Any]:
        n = self.nak
        d = {"planet": self.name, "longitude": round(self.lon, 4), "position": fmt_lon(self.lon),
             "sign": D.SIGN_NAMES[self.sign], "sign_index": self.sign, "degree_in_sign": round(self.deg, 4),
             "house": self.house, "nakshatra": D.NAKSHATRAS[n], "pada": nak_pada(self.lon),
             "nakshatra_lord": D.NAK_LORDS[n], "sign_lord": D.SIGN_LORDS[self.sign],
             "navamsa": D.SIGN_NAMES[navamsa_sign(self.lon)], "speed_deg_per_day": round(self.speed, 4),
             "retrograde": self.true_retro if self.name not in ("Rahu", "Ketu") else True,
             "combust": self.combust, "dignity": self.dignity.get("state"),
             "dignity_score": self.dignity.get("score"),
             "baladi_avastha": baladi_avastha(self.lon)}
        return d


@dataclass
class Chart:
    moment: Moment
    local: datetime
    jd: float
    aya_value: float
    lagna: float
    planets: dict[str, Body]
    cusps_placidus: Optional[list[float]] = None
    sunrise: Optional[float] = None          # jd_ut of sunrise on the (civil) local date
    sunset: Optional[float] = None
    next_sunrise: Optional[float] = None
    prev_sunset: Optional[float] = None
    prev_sunrise: Optional[float] = None
    vedic_weekday: int = 0                    # Sunday=0, but counted from sunrise
    is_day: bool = True
    ramc: float = 0.0

    # ---- convenience
    @property
    def lagna_sign(self) -> int:
        return sign_of(self.lagna)

    def p(self, name: str) -> Body:
        return self.planets[name]

    def house_of_sign(self, sign: int, ref: Optional[int] = None) -> int:
        return D.house_of(sign, self.lagna_sign if ref is None else ref)

    def sign_of_house(self, house: int, ref: Optional[int] = None) -> int:
        return ((self.lagna_sign if ref is None else ref) + house - 1) % 12

    def lord_of_house(self, house: int, ref: Optional[int] = None) -> str:
        return D.SIGN_LORDS[self.sign_of_house(house, ref)]

    def occupants(self, house: int, ref: Optional[int] = None) -> list[str]:
        s = self.sign_of_house(house, ref)
        return [n for n, b in self.planets.items() if b.sign == s]

    def houses_from(self, ref_sign: int) -> dict[str, int]:
        return {n: D.house_of(b.sign, ref_sign) for n, b in self.planets.items()}

    def day_lord(self) -> str:
        return D.WEEKDAY_LORDS[self.vedic_weekday]


def _ayanamsa_at(jd: float, aya: str) -> float:
    swe.set_sid_mode(_SIDM[aya], 0, 0)
    return swe.get_ayanamsa_ut(jd)


def _calc(jd: float, body: int) -> tuple[float, float, float]:
    xx, _ = swe.calc_ut(jd, body, _FLAGS)
    return xx[0], xx[1], xx[3]


def planet_longitudes(jd: float, aya: str, node_type: str = "mean") -> dict[str, Body]:
    with _LOCK:
        swe.set_sid_mode(_SIDM[aya], 0, 0)
        out: dict[str, Body] = {}
        for name, bid in _BODY.items():
            lon, lat, spd = _calc(jd, bid)
            out[name] = Body(name, norm360(lon), spd, lat)
        nid = swe.MEAN_NODE if node_type == "mean" else swe.TRUE_NODE
        lon, lat, spd = _calc(jd, nid)
        out["Rahu"] = Body("Rahu", norm360(lon), spd if spd else -0.053, lat)
        out["Ketu"] = Body("Ketu", norm360(lon + 180.0), spd if spd else -0.053, -lat)
    sun = out["Sun"].lon
    for n in D.COMBUST_ORB:
        b = out[n]
        direct, retro = D.COMBUST_ORB[n]
        orb = retro if b.speed < 0 else direct
        b.combust = angular_sep(b.lon, sun) <= orb
    for n, b in out.items():
        b.dignity = dignity(n, b.lon)
    return out


def ascendant(jd: float, lat: float, lon: float, aya: str) -> tuple[float, float, list[float]]:
    """(sidereal ascendant, ramc, 12 Placidus sidereal cusps) for a given instant and place."""
    with _LOCK:
        swe.set_sid_mode(_SIDM[aya], 0, 0)
        try:
            cusps, ascmc = swe.houses_ex(jd, lat, lon, b"P", swe.FLG_SIDEREAL)
        except Exception:
            cusps, ascmc = swe.houses_ex(jd, lat, lon, b"O", swe.FLG_SIDEREAL)  # Porphyry fallback
        return norm360(ascmc[0]), ascmc[2], [norm360(c) for c in cusps]


def _rise_set(jd_start: float, lat: float, lon: float, kind: int) -> Optional[float]:
    with _LOCK:
        try:
            res, tret = swe.rise_trans(jd_start, swe.SUN, kind, (lon, lat, 0.0), 0.0, 0.0, swe.FLG_MOSEPH)
        except Exception:
            return None
        if res < 0:
            return None
        return tret[0]


def sun_times(local_midnight_jd_ut: float, lat: float, lon: float) -> tuple[Optional[float], Optional[float]]:
    rise = _rise_set(local_midnight_jd_ut, lat, lon, swe.CALC_RISE)
    sset = _rise_set(local_midnight_jd_ut, lat, lon, swe.CALC_SET)
    return rise, sset


def build_chart(moment: Moment) -> Chart:
    local = moment.local_datetime
    utc = local - timedelta(hours=moment.tz_at(local))
    jd = julian_day(utc)
    aya = moment.ayanamsa
    lat, lon = float(moment.latitude), float(moment.longitude)
    planets = planet_longitudes(jd, aya, moment.node_type)
    asc, ramc, cusps = ascendant(jd, lat, lon, aya)
    ch = Chart(moment, local, jd, _ayanamsa_at(jd, aya), asc, planets, cusps, ramc=ramc)
    for n, b in planets.items():
        b.house = D.house_of(b.sign, ch.lagna_sign)
    # collect sunrise/sunset events in [jd-1.5, jd+1.5] (each call returns the next event after its start)
    rises, sets = [], []
    for start in (jd - 1.5, jd - 0.5, jd + 0.5):
        r, s = sun_times(start, lat, lon)
        if r is not None:
            rises.append(r)
        if s is not None:
            sets.append(s)
    rises = sorted(set(round(x, 6) for x in rises))
    sets = sorted(set(round(x, 6) for x in sets))
    last_rise = max((r for r in rises if r <= jd), default=None)
    next_rise = min((r for r in rises if r > jd), default=None)
    last_set = max((s for s in sets if s <= jd), default=None)
    next_set = min((s for s in sets if s > jd), default=None)
    ch.sunrise, ch.next_sunrise = last_rise, next_rise
    ch.sunset, ch.prev_sunset = next_set, last_set
    if last_rise is not None:
        # day if the last sunrise is more recent than the last sunset
        ch.is_day = (last_set is None) or (last_rise > last_set)
        ch.vedic_weekday = _weekday_for_jd(last_rise, moment.tz_at(local))
    else:  # polar / no rise: fall back to civil weekday
        ch.is_day = True
        ch.vedic_weekday = (local.weekday() + 1) % 7
    return ch


def _weekday_for_jd(jd_ut: float, tz_hours: float) -> int:
    """Sunday=0 weekday (civil, in local time) of a jd_ut instant."""
    loc = jd_to_utc(jd_ut) + timedelta(hours=tz_hours)
    return (loc.weekday() + 1) % 7


# ------------------------------------------------------------------------------------ Gulika / Mandi
def gulika_positions(ch: Chart) -> dict[str, Any]:
    """Ascendant at the start / middle / end of Saturn's eighth-part of the day or night.

    Day: eight equal parts from sunrise to sunset, lords in weekday order beginning with the weekday lord
    (the eighth part has no planetary lord). Night: eight parts from sunset to next sunrise, lords beginning
    from the fifth planet from the weekday lord. Schools differ on whether Gulika is the start, middle or end
    of Saturn's part (Prasna Marga reading: end), so all three are returned.
    """
    if ch.sunrise is None or ch.sunset is None or ch.next_sunrise is None:
        return {"available": False, "reason": "no sunrise/sunset at this latitude/date"}
    lat, lon = float(ch.moment.latitude), float(ch.moment.longitude)
    order = D.WEEKDAY_LORDS
    day_idx = ch.vedic_weekday
    if ch.is_day:
        t0, t1 = ch.sunrise, ch.sunset
        first = day_idx
    else:
        t0 = ch.prev_sunset if ch.prev_sunset is not None else ch.sunset
        t1 = ch.next_sunrise
        first = (day_idx + 4) % 7   # night parts begin with the 5th planet from the (Vedic) weekday lord
    if t0 is None or t1 is None or t1 <= t0:
        return {"available": False, "reason": "could not delimit the day/night"}
    part = (t1 - t0) / 8.0
    sat_part = (order.index("Saturn") - first) % 7  # 0-based part number of Saturn (0..6)
    res: dict[str, Any] = {"available": True, "is_day_part": ch.is_day, "part_number": sat_part + 1,
                           "part_start_ut": jd_to_utc(t0 + part * sat_part).isoformat(timespec="seconds")}
    for tag, frac in (("start", 0.0), ("middle", 0.5), ("end", 1.0)):
        t = t0 + part * (sat_part + frac)
        asc, _, _ = ascendant(t, lat, lon, ch.moment.ayanamsa)
        res[tag] = {"longitude": round(asc, 4), "position": fmt_lon(asc), "sign": D.SIGN_NAMES[sign_of(asc)]}
    return res


# ------------------------------------------------------------------------------------ sphutas (Prasna Marga ch. V-VI)
def sphutas(ch: Chart, gulika_lon: float) -> dict[str, Any]:
    """Prana, Deha, Mrityu, Trisphuta, Chatursphuta, Panchasphuta.

    Prana sphuta  = 5 x Lagna + Gulika
    Deha sphuta   = 8 x Moon  + Gulika
    Mrityu sphuta = 7 x Gulika + Sun
    Trisphuta = Prana + Deha + Mrityu; Chatursphuta = Trisphuta + Sun; Panchasphuta = Chatursphuta + Rahu
    (all longitudes sidereal, modulo 360).
    """
    L, M, G, S, R = ch.lagna, ch.p("Moon").lon, gulika_lon, ch.p("Sun").lon, ch.p("Rahu").lon
    prana = norm360(5 * L + G)
    deha = norm360(8 * M + G)
    mrityu = norm360(7 * G + S)
    tri = norm360(prana + deha + mrityu)
    chatur = norm360(tri + S)
    pancha = norm360(chatur + R)
    out = {}
    for k, v in (("prana", prana), ("deha", deha), ("mrityu", mrityu), ("trisphuta", tri),
                 ("chatursphuta", chatur), ("panchasphuta", pancha)):
        n = nak_index(v)
        out[k] = {"longitude": round(v, 4), "position": fmt_lon(v), "sign": D.SIGN_NAMES[sign_of(v)],
                  "sign_index": sign_of(v), "nakshatra": D.NAKSHATRAS[n], "nakshatra_lord": D.NAK_LORDS[n],
                  "navamsa": D.SIGN_NAMES[navamsa_sign(v)], "house_from_lagna": D.house_of(sign_of(v), ch.lagna_sign)}
    return out


# ------------------------------------------------------------------------------------ panchanga & hora
def panchanga(ch: Chart) -> dict[str, Any]:
    sun, moon = ch.p("Sun").lon, ch.p("Moon").lon
    diff = norm360(moon - sun)
    t = int(diff // 12)                           # 0..29
    paksha = "Shukla (waxing)" if t < 15 else "Krishna (waning)"
    num = t % 15
    tname = D.TITHI_NAMES[num] if num != 14 else ("Purnima" if t == 14 else "Amavasya")
    tcls = D.TITHI_CLASS[(t % 15) % 5] if num != 14 else "Purna"
    nak = nak_index(moon)
    yoga = int(norm360(sun + moon) // (360.0 / 27))
    k = int(diff // 6)                            # 0..59
    if k == 0:
        kar = "Kimstughna"
    elif k >= 57:
        kar = ["Shakuni", "Chatushpada", "Naga"][k - 57]
    else:
        kar = D.KARANA_MOVABLE[(k - 1) % 7]
    return {"tithi": {"number": t + 1, "name": tname, "paksha": paksha, "class": tcls,
                      "elongation_deg": round(diff, 3)},
            "vara": {"weekday": D.WEEKDAY_NAMES[ch.vedic_weekday], "lord": ch.day_lord(),
                     "note": "Vedic weekday runs sunrise to sunrise"},
            "nakshatra": {"name": D.NAKSHATRAS[nak], "pada": nak_pada(moon), "lord": D.NAK_LORDS[nak],
                          "nature": D.nak_nature(D.NAKSHATRAS[nak]), "gana": D.nak_gana(D.NAKSHATRAS[nak])},
            "yoga": {"name": D.YOGA_NAMES[yoga], "inauspicious": D.YOGA_NAMES[yoga] in D.INAUSPICIOUS_YOGAS},
            "karana": {"name": kar, "vishti_bhadra": kar.startswith("Vishti")},
            "moon_waxing": t < 15}


def hora_lord(ch: Chart) -> Optional[dict[str, Any]]:
    """Planetary hora (unequal hours: daytime/12 and night/12), lords in Chaldean order from the weekday lord."""
    if ch.sunrise is None or ch.sunset is None or ch.next_sunrise is None:
        return None
    if ch.is_day:
        t0, t1, base = ch.sunrise, ch.sunset, 0
    else:
        t0 = ch.prev_sunset if ch.prev_sunset is not None else ch.sunset
        t1, base = ch.next_sunrise, 12
    if t0 is None or t1 <= t0:
        return None
    k = int((ch.jd - t0) // ((t1 - t0) / 12.0))
    k = max(0, min(11, k)) + base
    day_lord = ch.day_lord()
    start = D.HORA_ORDER.index(day_lord)
    return {"lord": D.HORA_ORDER[(start + k) % 7], "number_from_sunrise": k + 1}


# ------------------------------------------------------------------------------------ aspects (graha drishti)
_SPECIAL = {"Mars": (4, 7, 8), "Jupiter": (5, 7, 9), "Saturn": (3, 7, 10), "Rahu": (5, 7, 9), "Ketu": (5, 7, 9)}


def aspect_houses(planet: str, include_node_special: bool = True) -> tuple[int, ...]:
    """House offsets (counted inclusively from the planet's own sign) that the planet aspects (Parashari)."""
    if planet in ("Rahu", "Ketu") and not include_node_special:
        return (7,)
    return _SPECIAL.get(planet, (7,))


def aspects_on_sign(ch: Chart, sign: int, include_nodes: bool = True) -> list[str]:
    """Planets that cast a graha drishti onto `sign` (not counting a planet sitting in it)."""
    out = []
    for n, b in ch.planets.items():
        if n in ("Rahu", "Ketu") and not include_nodes:
            continue
        if b.sign == sign:
            continue
        if D.count_from(b.sign, sign) in aspect_houses(n):
            out.append(n)
    return out


def planet_aspects(ch: Chart, planet: str, include_nodes: bool = True) -> list[str]:
    """Planets (other than itself) aspecting `planet` by graha drishti."""
    return aspects_on_sign(ch, ch.p(planet).sign, include_nodes) if planet in ch.planets else []


def is_benefic(ch: Chart, planet: str) -> bool:
    if planet in ("Jupiter", "Venus"):
        return True
    if planet == "Moon":
        return ch_moon_waxing(ch)
    if planet == "Mercury":
        # Mercury is benefic unless joined with malefics (Parashara)
        mates = [n for n, b in ch.planets.items() if n != "Mercury" and b.sign == ch.p("Mercury").sign]
        return not any(m in D.MALEFICS for m in mates)
    return False


def ch_moon_waxing(ch: Chart) -> bool:
    return norm360(ch.p("Moon").lon - ch.p("Sun").lon) < 180.0


def strength(ch: Chart, planet: str, ref: Optional[int] = None) -> dict[str, Any]:
    """A transparent 0-10 heuristic (not Shadbala): dignity, house, combustion, retrogression note, aspects."""
    b = ch.p(planet)
    h = D.house_of(b.sign, ch.lagna_sign if ref is None else ref)
    pts = b.dignity.get("score", 2) * 1.2             # 0..6
    notes = [f"{b.dignity.get('state')} ({b.dignity.get('score')})"]
    if h in D.KENDRA or h in (5, 9):
        pts += 1.5
        notes.append(f"in house {h} (kendra/trikona) +1.5")
    elif h in D.DUSTHANA:
        pts -= 1.5
        notes.append(f"in dusthana {h} -1.5")
    elif h in (3, 11):
        pts += 0.5
        notes.append(f"in house {h} (upachaya-type) +0.5")
    if b.combust:
        pts -= 2
        notes.append("combust -2")
    if b.true_retro:
        notes.append("retrograde (Tajika: weakness for yogas; Parashari: cheshta bala)")
    ben = [a for a in planet_aspects(ch, planet) if a in ("Jupiter", "Venus") or (a == "Mercury" and is_benefic(ch, "Mercury"))]
    mal = [a for a in planet_aspects(ch, planet) if a in ("Saturn", "Mars", "Rahu", "Ketu")]
    # conjunctions
    mates = [n for n, o in ch.planets.items() if n != planet and o.sign == b.sign]
    ben += [m for m in mates if m in ("Jupiter", "Venus")]
    mal += [m for m in mates if m in ("Saturn", "Mars", "Rahu", "Ketu", "Sun") and planet != "Sun"]
    if ben:
        pts += min(1.5, 0.75 * len(ben))
        notes.append(f"benefic influence {sorted(set(ben))} +")
    if mal:
        pts -= min(1.5, 0.75 * len(mal))
        notes.append(f"malefic influence {sorted(set(mal))} -")
    return {"score": round(max(0.0, min(10.0, pts)), 2), "notes": notes}


# ------------------------------------------------------------------------------------ public chart dict
def chart_to_dict(ch: Chart, ref_sign: Optional[int] = None, include_placidus: bool = False) -> dict[str, Any]:
    ref = ch.lagna_sign if ref_sign is None else ref_sign
    lag = ch.lagna
    n = nak_index(lag)
    dk, dk_part = drekkana_sign(lag)
    planets = {}
    for name, b in ch.planets.items():
        d = b.to_dict()
        d["house"] = D.house_of(b.sign, ref)
        d["aspects_houses"] = [((b.sign + o - 1) % 12) for o in aspect_houses(name)]
        d["aspects_on_it"] = planet_aspects(ch, name)
        d["strength"] = strength(ch, name, ref) if name not in ("Rahu", "Ketu") else None
        planets[name] = d
    houses = {}
    for h in range(1, 13):
        s = (ref + h - 1) % 12
        houses[h] = {"sign": D.SIGN_NAMES[s], "sign_sanskrit": D.SIGN_SANSKRIT[s], "lord": D.SIGN_LORDS[s],
                     "lord_house": D.house_of(ch.p(D.SIGN_LORDS[s]).sign, ref), "occupants": ch.occupants(h, ref),
                     "aspected_by": aspects_on_sign(ch, s), "name": D.HOUSE_INFO[h]["name"]}
    out = {
        "moment": ch.moment.summary(),
        "julian_day_ut": round(ch.jd, 6), "ayanamsa_value": round(ch.aya_value, 5),
        "lagna": {"longitude": round(lag, 4), "position": fmt_lon(lag), "sign": D.SIGN_NAMES[ch.lagna_sign],
                  "sign_sanskrit": D.SIGN_SANSKRIT[ch.lagna_sign], "sign_index": ch.lagna_sign,
                  "degree_in_sign": round(deg_in_sign(lag), 4), "lord": D.SIGN_LORDS[ch.lagna_sign],
                  "nakshatra": D.NAKSHATRAS[n], "pada": nak_pada(lag), "nakshatra_lord": D.NAK_LORDS[n],
                  "mode": D.SIGN_MODE[ch.lagna_sign], "rising": D.SIGN_RISING[ch.lagna_sign],
                  "gender": D.SIGN_GENDER[ch.lagna_sign], "element": D.SIGN_ELEMENT[ch.lagna_sign],
                  "feet": D.SIGN_FEET[ch.lagna_sign], "direction": D.SIGN_DIRECTION[ch.lagna_sign],
                  "navamsa": D.SIGN_NAMES[navamsa_sign(lag)], "navamsa_sign_index": navamsa_sign(lag),
                  "drekkana": D.SIGN_NAMES[dk], "drekkana_part": dk_part, "drekkana_sign_index": dk,
                  "dwadashamsa": D.SIGN_NAMES[dwadashamsa_sign(lag)], "hora": hora_of(lag),
                  "trimshamsa_lord": trimshamsa_lord(lag),
                  "vargottama": navamsa_sign(lag) == ch.lagna_sign},
        "reference_sign_for_houses": D.SIGN_NAMES[ref],
        "planets": planets, "houses": houses,
        "panchanga": panchanga(ch), "hora": hora_lord(ch),
        "daylight": {"is_day": ch.is_day,
                     "sunrise_utc": jd_to_utc(ch.sunrise).isoformat(timespec="seconds") if ch.sunrise else None,
                     "sunset_utc": jd_to_utc(ch.sunset).isoformat(timespec="seconds") if ch.sunset else None},
    }
    if include_placidus and ch.cusps_placidus:
        out["placidus_cusps_sidereal"] = [fmt_lon(c) for c in ch.cusps_placidus]
    return out
