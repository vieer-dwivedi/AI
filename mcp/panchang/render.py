"""Rendering helpers: JD -> local ISO strings, Drik-style clocks, ghati-pala, recursive conversion of results."""

from __future__ import annotations

from datetime import date, tzinfo
from typing import Any, Optional

from astro import dt_to_jd, jd_to_dt, local_midnight_jd


def iso(jd: Optional[float], tz: tzinfo) -> Optional[str]:
    if jd is None:
        return None
    return jd_to_dt(jd, tz).isoformat()


def clock(jd: Optional[float], tz: tzinfo, base_date: date, seconds: bool = False) -> Optional[str]:
    """Drik Panchang style 24h clock relative to the Panchang date: after midnight shows 24+ hours and a '+'.

    e.g. 28:46+ means 04:46 on the following civil day.
    """
    if jd is None:
        return None
    dt = jd_to_dt(jd, tz)
    extra_days = (dt.date() - base_date).days
    hours = dt.hour + 24 * max(extra_days, 0) if extra_days >= 0 else dt.hour
    txt = f"{hours:02d}:{dt.minute:02d}" + (f":{dt.second:02d}" if seconds else "")
    if extra_days > 0:
        txt += "+"
    elif extra_days < 0:
        txt += "-"
    return txt


def duration_text(days: float) -> str:
    total = int(round(days * 86400))
    h, rem = divmod(total, 3600)
    m, s = divmod(rem, 60)
    return f"{h}h {m:02d}m {s:02d}s"


def minutes(days: float) -> float:
    return round(days * 1440.0, 2)


def ghati_pala(jd: float, sunrise_jd: float) -> str:
    """Traditional time since sunrise: 60 ghati = 24 hours, 1 ghati = 60 pala (24 min / 24 s)."""
    pala_total = round((jd - sunrise_jd) * 86400.0 / 24.0)
    sign = "-" if pala_total < 0 else ""
    pala_total = abs(pala_total)
    g, p = divmod(pala_total, 60)
    return f"{sign}{g} ghati {p} pala"


def humanize(obj: Any, tz: tzinfo, sunrise_jd: Optional[float] = None) -> Any:
    """Recursively replace every `<name>_jd` float with a local ISO string under `<name>`.

    When `sunrise_jd` is given every `end_jd` also gets `end_ghati_pala`.
    """
    if isinstance(obj, dict):
        out: dict[str, Any] = {}
        for k, v in obj.items():
            if k.endswith("_jd") and (isinstance(v, (int, float)) or v is None):
                base = k[:-3]
                out[base] = iso(v, tz)
                if sunrise_jd is not None and base == "end" and v is not None:
                    out["end_ghati_pala"] = ghati_pala(v, sunrise_jd)
            else:
                out[k] = humanize(v, tz, sunrise_jd)
        return out
    if isinstance(obj, list):
        return [humanize(x, tz, sunrise_jd) for x in obj]
    if isinstance(obj, tuple):
        return [humanize(x, tz, sunrise_jd) for x in obj]
    return obj


def window(start_jd: Optional[float], end_jd: Optional[float], tz: tzinfo, **extra: Any) -> dict[str, Any]:
    """A start/end window with duration in minutes."""
    out: dict[str, Any] = {"start": iso(start_jd, tz), "end": iso(end_jd, tz)}
    if start_jd is not None and end_jd is not None:
        out["minutes"] = minutes(end_jd - start_jd)
    out.update(extra)
    return out
