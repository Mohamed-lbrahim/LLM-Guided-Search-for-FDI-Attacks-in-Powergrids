"""Load profile reader — German standard load profiles (Haushalt/Gewerbe).
Provides load % at any datetime + text summaries for LLM prompts.
"""

import datetime, json, math
from pathlib import Path
from typing import Dict, Tuple

PROFILE_PATH = Path(__file__).parent / "load.json"
_cache: Dict = {}

def load_profiles() -> Dict:
    if not _cache:
        with open(PROFILE_PATH) as f:
            _cache.update(json.load(f))
    return _cache

def get_day_class(dt: datetime.datetime) -> str:
    wd = dt.weekday()
    if wd < 5:
        return "weekday"
    return "saturday" if wd == 5 else "sunday"

def get_season_weights(dt: datetime.datetime) -> Dict[str, float]:
    seasons = ["winter", "spring", "summer", "autumn"]
    mids = [1, 4, 7, 10]
    month = dt.month + dt.day / 30.0
    weights = {}
    for i, s in enumerate(seasons):
        mid = mids[i]
        dist = min(abs(month - mid), 12 - abs(month - mid))
        w = max(0, 1 - dist / 3.0)
        weights[s] = w
    total = sum(weights.values()) or 1
    return {s: v / total for s, v in weights.items()}

def raw_load_value(load_data: Dict, day_cls: str, season_w: Dict[str, float],
                    time_str: str) -> float:
    entry = load_data.get(time_str, {})
    day_entry = entry.get(day_cls, {})
    return sum(day_entry.get(s, 75) * w for s, w in season_w.items())

_peak_cache: Dict[str, float] = {}

def get_daily_peak(load_data: Dict, day_cls: str, season_w: Dict[str, float]) -> float:
    cache_key = f"{day_cls}_{hash(tuple(sorted(season_w.items())))}"
    if cache_key not in _peak_cache:
        peak = 0.0
        for t in load_data:
            if ":" not in t:
                continue
            v = raw_load_value(load_data, day_cls, season_w, t)
            if v > peak:
                peak = v
        _peak_cache[cache_key] = peak or 1.0
    return _peak_cache[cache_key]

def get_load_percentage(dt: datetime.datetime, profile_class: str = "Haushalt") -> float:
    """Return load as % of daily peak (0-100) for given datetime."""
    profiles = load_profiles()
    load_data = profiles.get("load", {}).get(profile_class, {})
    if not load_data:
        return 75.0

    day_cls = get_day_class(dt)
    season_w = get_season_weights(dt)
    time_str = nearest_time(dt, load_data)
    value = raw_load_value(load_data, day_cls, season_w, time_str)
    peak = get_daily_peak(load_data, day_cls, season_w)
    return (value / peak) * 100.0

def nearest_time(dt: datetime.datetime, profile: Dict) -> str:
    target_min = dt.hour * 60 + dt.minute
    best_key, best_dist = "12:00:00", 9999
    for key in profile:
        parts = key.split(":")
        if len(parts) != 3:
            continue
        slot_min = int(parts[0]) * 60 + int(parts[1])
        dist = abs(slot_min - target_min)
        if dist < best_dist:
            best_dist = dist
            best_key = key
    return best_key

def get_load_at_time(dt: datetime.datetime) -> float:
    return get_load_percentage(dt)

def get_load_trend(dt: datetime.datetime) -> str:
    now = get_load_percentage(dt)
    future = get_load_percentage(dt + datetime.timedelta(hours=1))
    if future > now + 3:
        return "rising"
    elif future < now - 3:
        return "falling"
    elif now > 90:
        return "peak"
    elif now < 65:
        return "trough"
    return "stable"

def get_load_summary(dt: datetime.datetime) -> str:
    pct = get_load_percentage(dt)
    trend = get_load_trend(dt)
    day_cls = get_day_class(dt)
    season_w = get_season_weights(dt)
    season = max(season_w, key=season_w.get)
    forecast_1h = get_load_percentage(dt + datetime.timedelta(hours=1))
    forecast_2h = get_load_percentage(dt + datetime.timedelta(hours=2))
    return (
        f"Time: {dt.strftime('%Y-%m-%d %H:%M')} ({day_cls}, {season})\n"
        f"Load: {pct:.0f}% of peak | Trend: {trend}\n"
        f"Forecast: +1h={forecast_1h:.0f}%, +2h={forecast_2h:.0f}%"
    )
