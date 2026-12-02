"""Astronomy core for the Panchang MCP: ephemeris access, root finding, rise/set, day frames.

Everything numeric in the server sits on this module. It talks to pyswisseph directly (no PyJHora), so it
is fast and has no hidden global state: every call that depends on the sidereal mode sets it inside a lock.

Time convention: a Julian Day (JD) is always Universal Time unless a name says `local`.
Proleptic Gregorian calendar is used for every date.
"""

from __future__ import annotations

import math
import threading
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone, tzinfo
from typing import Callable, Optional

import swisseph as swe

from state import Location, PanchangError, PanchangOptions

UTC = timezone.utc
_JD_UNIX_EPOCH_ORDINAL = 730120  # date(2000, 1, 1).toordinal()
_JD_2000_MIDNIGHT = 2451544.5  # JD at 2000-01-01 00:00 UT

# ---------------------------------------------------------------------------------------------------
# constants
# ---------------------------------------------------------------------------------------------------
AYANAMSA_CODES: dict[str, int] = {
    "LAHIRI": swe.SIDM_LAHIRI,
    "RAMAN": swe.SIDM_RAMAN,
    "KP": swe.SIDM_KRISHNAMURTI,
    "FAGAN_BRADLEY": swe.SIDM_FAGAN_BRADLEY,
    "YUKTESHWAR": swe.SIDM_YUKTESHWAR,
    "JN_BHASIN": swe.SIDM_JN_BHASIN,
    "SURYASIDDHANTA": swe.SIDM_SURYASIDDHANTA,
    "ARYABHATA": swe.SIDM_ARYABHATA,
    "TRUE_CITRA": swe.SIDM_TRUE_CITRA,
    "TRUE_REVATI": swe.SIDM_TRUE_REVATI,
    "TRUE_PUSHYA": swe.SIDM_TRUE_PUSHYA,
    "LAHIRI_1940": swe.SIDM_LAHIRI_1940,
    "SS_CITRA": swe.SIDM_SS_CITRA,
    "DELUCE": swe.SIDM_DELUCE,
}

SUN, MOON, MARS, MERCURY, JUPITER, VENUS, SATURN = (
    swe.SUN, swe.MOON, swe.MARS, swe.MERCURY, swe.JUPITER, swe.VENUS, swe.SATURN,
)
MEAN_NODE, TRUE_NODE = swe.MEAN_NODE, swe.TRUE_NODE

NAK_SPAN = 360.0 / 27.0  # 13 deg 20'
PADA_SPAN = NAK_SPAN / 4.0
_FLAGS = swe.FLG_SWIEPH | swe.FLG_SPEED
_LOCK = threading.RLock()

SIGNS = ["Mesha", "Vrishabha", "Mithuna", "Karka", "Simha", "Kanya", "Tula", "Vrischika", "Dhanu", "Makara", "Kumbha", "Meena"]
SIGNS_EN = ["Aries", "Taurus", "Gemini", "Cancer", "Leo", "Virgo", "Libra", "Scorpio", "Sagittarius", "Capricorn", "Aquarius", "Pisces"]


def ephemeris_in_use() -> str:
    """'swiss' when Swiss Ephemeris data files are found, otherwise 'moshier' (built in, ~1 arc-second Sun / ~3 Moon)."""
    with _LOCK:
        flag = swe.calc_ut(2451545.0, swe.SUN, swe.FLG_SWIEPH)[1]
    return "moshier" if (flag & swe.FLG_MOSEPH) else "swiss"


# ---------------------------------------------------------------------------------------------------
# time conversion
# ---------------------------------------------------------------------------------------------------
def date_to_jd0(d: date) -> float:
    """JD at 00:00 UT of the calendar date."""
    return _JD_2000_MIDNIGHT + (d.toordinal() - _JD_UNIX_EPOCH_ORDINAL)


def dt_to_jd(dt: datetime) -> float:
    """Aware datetime -> JD (UT)."""
    if dt.tzinfo is None:
        raise PanchangError("internal: naive datetime")
    u = dt.astimezone(UTC)
    return date_to_jd0(u.date()) + (u.hour * 3600 + u.minute * 60 + u.second + u.microsecond / 1e6) / 86400.0


def jd_to_dt(jd: float, tz: tzinfo) -> datetime:
    """JD (UT) -> aware datetime in `tz`, rounded to the nearest second."""
    base = datetime(2000, 1, 1, tzinfo=UTC) + timedelta(days=jd - _JD_2000_MIDNIGHT)
    base = (base + timedelta(milliseconds=500)).replace(microsecond=0)
    return base.astimezone(tz)


def local_midnight_jd(d: date, tz: tzinfo) -> float:
    return dt_to_jd(datetime(d.year, d.month, d.day, tzinfo=tz))


def weekday_index(d: date) -> int:
    """0 = Sunday ... 6 = Saturday."""
    return d.isoweekday() % 7


def norm360(x: float) -> float:
    return x % 360.0


def wrap180(x: float) -> float:
    return ((x + 180.0) % 360.0) - 180.0


# ---------------------------------------------------------------------------------------------------
# ephemeris
# ---------------------------------------------------------------------------------------------------
class Ephem:
    """Planet longitudes for one ayanamsa. Cheap to create; keeps a small result cache."""

    _CACHE_MAX = 200_000

    def __init__(self, ayanamsa: str = "LAHIRI") -> None:
        if ayanamsa not in AYANAMSA_CODES:
            raise PanchangError(f"Unknown ayanamsa '{ayanamsa}'")
        self.ayanamsa = ayanamsa
        self._code = AYANAMSA_CODES[ayanamsa]
        self._cache: dict[tuple, tuple[float, float]] = {}

    # -- basic positions --
    def tropical(self, body: int, jd: float) -> tuple[float, float]:
        """(longitude, speed deg/day), tropical."""
        key = (body, jd, 0)
        hit = self._cache.get(key)
        if hit is not None:
            return hit
        with _LOCK:
            res = swe.calc_ut(jd, body, _FLAGS)[0]
        out = (res[0], res[3])
        if len(self._cache) < self._CACHE_MAX:
            self._cache[key] = out
        return out

    def sidereal(self, body: int, jd: float) -> tuple[float, float]:
        """(longitude, speed deg/day), sidereal in this ayanamsa."""
        key = (body, jd, 1)
        hit = self._cache.get(key)
        if hit is not None:
            return hit
        with _LOCK:
            swe.set_sid_mode(self._code)
            res = swe.calc_ut(jd, body, _FLAGS | swe.FLG_SIDEREAL)[0]
        out = (res[0], res[3])
        if len(self._cache) < self._CACHE_MAX:
            self._cache[key] = out
        return out

    def sun(self, jd: float) -> float:
        return self.sidereal(SUN, jd)[0]

    def moon(self, jd: float) -> float:
        return self.sidereal(MOON, jd)[0]

    def ayanamsa_value(self, jd: float) -> float:
        with _LOCK:
            swe.set_sid_mode(self._code)
            return swe.get_ayanamsa_ut(jd)

    def ketu_from_rahu(self, rahu_lon: float) -> float:
        return norm360(rahu_lon + 180.0)

    # -- angles used by the five limbs --
    def elongation(self, jd: float) -> float:
        """Moon minus Sun, 0..360 (independent of ayanamsa)."""
        return norm360(self.tropical(MOON, jd)[0] - self.tropical(SUN, jd)[0])

    def yoga_sum(self, jd: float) -> float:
        """Sidereal Sun + sidereal Moon, 0..360."""
        return norm360(self.sun(jd) + self.moon(jd))

    def moon_phase_info(self, jd: float) -> dict:
        e = self.elongation(jd)
        illum = (1.0 - math.cos(math.radians(e))) / 2.0
        return {"elongation_deg": round(e, 4), "illumination_pct": round(illum * 100.0, 2)}

    # -- generic angle functions for crossing search --
    def angle_fn(self, kind: str) -> tuple[Callable[[float], float], float]:
        """Return (f(jd) -> angle in degrees, width of one division) for 'tithi','karana','nakshatra','yoga','pada','sun_sign'."""
        if kind == "tithi":
            return self.elongation, 12.0
        if kind == "karana":
            return self.elongation, 6.0
        if kind == "nakshatra":
            return self.moon, NAK_SPAN
        if kind == "pada":
            return self.moon, PADA_SPAN
        if kind == "yoga":
            return self.yoga_sum, NAK_SPAN
        if kind == "moon_sign":
            return self.moon, 30.0
        if kind == "sun_sign":
            return self.sun, 30.0
        raise PanchangError(f"internal: unknown angle kind '{kind}'")


# ---------------------------------------------------------------------------------------------------
# root finding
# ---------------------------------------------------------------------------------------------------
def find_crossing(
    f: Callable[[float], float],
    target: float,
    jd0: float,
    direction: int = 1,
    step: float = 0.25,
    limit_days: float = 400.0,
    tol: float = 1e-8,
) -> float:
    """Find the time the (monotonically increasing, wrapping) angle f(jd) passes `target` degrees.

    direction=+1: first crossing strictly after jd0. direction=-1: latest crossing at or before jd0.
    `step` must be small enough that f moves less than 180 deg per step.
    """
    t = norm360(target)

    def g(j: float) -> float:
        return wrap180(f(j) - t)

    if direction >= 0:
        a, ga = jd0, g(jd0)
        limit = jd0 + limit_days
        # move out of the "already past target" half-turn so we look for the NEXT crossing
        while ga >= 0.0:
            a2 = a + step
            if a2 > limit:
                raise PanchangError("crossing search ran past its limit")
            a, ga = a2, g(a2)
        while True:
            b = a + step
            if b > limit:
                raise PanchangError("crossing search ran past its limit")
            gb = g(b)
            if gb >= 0.0:
                lo, hi = a, b
                break
            a, ga = b, gb
    else:
        b, gb = jd0, g(jd0)
        limit = jd0 - limit_days
        while gb < 0.0:  # step back until we are past (after) a crossing, i.e. g >= 0
            b2 = b - step
            if b2 < limit:
                raise PanchangError("crossing search ran past its limit")
            b, gb = b2, g(b2)
        while True:
            a = b - step
            if a < limit:
                raise PanchangError("crossing search ran past its limit")
            ga = g(a)
            if ga < 0.0:
                lo, hi = a, b
                break
            b, gb = a, ga
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if g(mid) >= 0.0:
            hi = mid
        else:
            lo = mid
        if hi - lo < tol:
            break
    return 0.5 * (lo + hi)


# ---------------------------------------------------------------------------------------------------
# rise / set / transit
# ---------------------------------------------------------------------------------------------------
_RISE_FLAGS = {
    "drik": 0,
    "center": swe.BIT_DISC_CENTER | swe.BIT_NO_REFRACTION,
    "center_refraction": swe.BIT_DISC_CENTER,
}
_TWILIGHT_FLAGS = {"civil": swe.BIT_CIVIL_TWILIGHT, "nautical": swe.BIT_NAUTIC_TWILIGHT, "astronomical": swe.BIT_ASTRO_TWILIGHT}


def rise_set(
    body: int,
    event: str,
    jd_from: float,
    loc: Location,
    definition: str = "drik",
    twilight: Optional[str] = None,
) -> Optional[float]:
    """Next `event` ('rise' | 'set' | 'transit') of `body` after jd_from, as JD UT. None if it does not occur (polar)."""
    rsmi = {"rise": swe.CALC_RISE, "set": swe.CALC_SET, "transit": swe.CALC_MTRANSIT}[event]
    if event != "transit":
        rsmi |= _TWILIGHT_FLAGS[twilight] if twilight else _RISE_FLAGS[definition]
    geopos = (float(loc.longitude), float(loc.latitude), float(loc.elevation_m))
    with _LOCK:
        res, tret = swe.rise_trans(jd_from, body, rsmi, geopos, 0.0, 0.0, swe.FLG_SWIEPH)
    if res == -2:
        return None
    if res < 0:
        raise PanchangError("rise/set calculation failed for this place and date")
    return tret[0]


# ---------------------------------------------------------------------------------------------------
# the Vedic day
# ---------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class DayFrame:
    """One Panchang day: sunrise to next sunrise at a place."""

    date: date
    tz: tzinfo
    weekday: int  # 0 = Sunday
    sunrise: float
    sunset: float
    next_sunrise: float
    prev_sunset: float

    @property
    def day_len(self) -> float:  # days
        return self.sunset - self.sunrise

    @property
    def night_len(self) -> float:  # sunset to next sunrise, days
        return self.next_sunrise - self.sunset

    @property
    def prev_night_len(self) -> float:  # previous sunset to this sunrise
        return self.sunrise - self.prev_sunset

    @property
    def midday(self) -> float:
        return 0.5 * (self.sunrise + self.sunset)

    @property
    def midnight(self) -> float:
        return 0.5 * (self.sunset + self.next_sunrise)


_FRAME_CACHE: dict[tuple, DayFrame] = {}


def _sunrise_on(d: date, loc: Location, definition: str) -> float:
    start = local_midnight_jd(d, loc.tz)
    jd = rise_set(SUN, "rise", start, loc, definition)
    if jd is None:
        raise PanchangError(
            f"The Sun does not rise on {d.isoformat()} at {loc.place_name} (polar day or night). "
            "Panchang days are measured sunrise to sunrise, so this place/date cannot be calculated."
        )
    return jd


def _sunset_after(jd_sunrise: float, loc: Location, definition: str) -> float:
    jd = rise_set(SUN, "set", jd_sunrise, loc, definition)
    if jd is None:
        raise PanchangError("The Sun does not set on this date at this place (polar day).")
    return jd


def day_frame(d: date, loc: Location, options: Optional[PanchangOptions] = None) -> DayFrame:
    definition = (options.sunrise_definition if options else "drik")
    key = (d, loc.fingerprint(), definition)
    hit = _FRAME_CACHE.get(key)
    if hit is not None:
        return hit
    sunrise = _sunrise_on(d, loc, definition)
    sunset = _sunset_after(sunrise, loc, definition)
    next_sunrise = _sunrise_on(d + timedelta(days=1), loc, definition)
    prev_sunrise = _sunrise_on(d - timedelta(days=1), loc, definition)
    prev_sunset = _sunset_after(prev_sunrise, loc, definition)
    frame = DayFrame(d, loc.tz, weekday_index(d), sunrise, sunset, next_sunrise, prev_sunset)
    if len(_FRAME_CACHE) > 20000:
        _FRAME_CACHE.clear()
    _FRAME_CACHE[key] = frame
    return frame


def vedic_date_of(dt_local: datetime, loc: Location, options: Optional[PanchangOptions] = None) -> date:
    """The Panchang (sunrise-to-sunrise) date a local moment belongs to."""
    jd = dt_to_jd(dt_local)
    d = dt_local.date()
    frame = day_frame(d, loc, options)
    if jd < frame.sunrise:
        return d - timedelta(days=1)
    return d


def moon_events(frame: DayFrame, loc: Location, definition: str = "drik") -> dict[str, Optional[float]]:
    """Moonrise and moonset inside the Panchang day [sunrise, next sunrise) (Drik style: may fall after midnight)."""
    # Drik Panchang convention: the Moon's rise/set uses the disc centre without refraction (this offsets lunar parallax);
    # the Sun uses the upper limb with refraction. Validated: New Delhi 19 Dec 2026 moonrise 13:22, moonset 02:45.
    mdef = "center" if definition == "drik" else definition
    mr = rise_set(MOON, "rise", frame.sunrise - 1e-6, loc, mdef)
    ms = rise_set(MOON, "set", frame.sunrise - 1e-6, loc, mdef)
    if mr is not None and mr >= frame.next_sunrise:
        mr = None
    if ms is not None and ms >= frame.next_sunrise:
        ms = None
    return {"moonrise": mr, "moonset": ms}


# ---------------------------------------------------------------------------------------------------
# ascendant (for the lagna table)
# ---------------------------------------------------------------------------------------------------
def ascendant(ephem: Ephem, jd: float, loc: Location) -> float:
    """Sidereal ascendant longitude."""
    with _LOCK:
        swe.set_sid_mode(AYANAMSA_CODES[ephem.ayanamsa])
        _, ascmc = swe.houses_ex(jd, float(loc.latitude), float(loc.longitude), b"P", swe.FLG_SIDEREAL)
    return ascmc[0]


def sign_of(lon: float) -> int:
    return int(norm360(lon) // 30)


def nakshatra_of(lon: float) -> tuple[int, int]:
    """(nakshatra index 0..26, pada 1..4) of a sidereal longitude."""
    lon = norm360(lon)
    n = int(lon // NAK_SPAN)
    pada = int((lon - n * NAK_SPAN) // PADA_SPAN) + 1
    return min(n, 26), min(pada, 4)
