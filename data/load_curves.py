"""Load curve generation and onset selection."""

import numpy as np


def make_curve(
    n_steps: int,
    base: float,
    morning_amp: float, morning_center: float, morning_width: float,
    evening_amp: float, evening_center: float, evening_width: float,
    afternoon_amp: float, afternoon_center: float, afternoon_width: float,
    night_dip_amp: float, night_dip_center: float, night_dip_width: float,
) -> np.ndarray:
    t = np.linspace(0, 24, n_steps, endpoint=False)
    morning = morning_amp * np.exp(-0.5 * ((t - morning_center) / morning_width) ** 2)
    evening = evening_amp * np.exp(-0.5 * ((t - evening_center) / evening_width) ** 2)
    afternoon = afternoon_amp * np.exp(-0.5 * ((t - afternoon_center) / afternoon_width) ** 2)
    night_dip = night_dip_amp * np.exp(-0.5 * ((t - night_dip_center) / night_dip_width) ** 2)
    curve = base + morning + evening + afternoon + night_dip
    curve = 0.3 + 0.7 * (curve - curve.min()) / (curve.max() - curve.min())
    return curve


def get_load_curve(n_steps: int = 96, family: str = "base") -> np.ndarray:
    """Synthetic daily load curve with multiple families."""
    family = family.lower()
    if family == "summer":
        return make_curve(
            n_steps,
            base=0.55,
            morning_amp=0.18, morning_center=8, morning_width=2.0,
            evening_amp=0.25, evening_center=19, evening_width=2.0,
            afternoon_amp=0.28, afternoon_center=14, afternoon_width=2.5,
            night_dip_amp=-0.15, night_dip_center=3, night_dip_width=3.5,
        )
    if family == "winter":
        return make_curve(
            n_steps,
            base=0.48,
            morning_amp=0.30, morning_center=7, morning_width=2.0,
            evening_amp=0.40, evening_center=18, evening_width=1.7,
            afternoon_amp=0.10, afternoon_center=13, afternoon_width=2.0,
            night_dip_amp=-0.25, night_dip_center=2, night_dip_width=3.0,
        )
    if family == "weekend":
        return make_curve(
            n_steps,
            base=0.45,
            morning_amp=0.15, morning_center=9, morning_width=2.5,
            evening_amp=0.25, evening_center=19, evening_width=2.0,
            afternoon_amp=0.20, afternoon_center=14, afternoon_width=2.5,
            night_dip_amp=-0.18, night_dip_center=3, night_dip_width=3.0,
        )
    return make_curve(
        n_steps,
        base=0.5,
        morning_amp=0.25, morning_center=8, morning_width=2.0,
        evening_amp=0.35, evening_center=18, evening_width=1.5,
        afternoon_amp=0.15, afternoon_center=13, afternoon_width=2.0,
        night_dip_amp=-0.20, night_dip_center=3, night_dip_width=3.0,
    )


def parse_families(raw: str) -> list:
    if not raw:
        return []
    return [item.strip().lower() for item in raw.split(",") if item.strip()]


def select_curve_family(curve_mode: str, curve_family: str, curve_families, rng) -> str:
    valid = {"base", "summer", "winter", "weekend"}
    curve_mode = curve_mode.lower()
    if curve_mode == "single":
        return curve_family if curve_family in valid else "base"
    families = [f for f in (curve_families or []) if f in valid]
    if not families:
        families = sorted(valid)
    return rng.choice(families)


def choose_onsets(
    max_onset: int,
    onset_variants: int,
    mode: str,
    load_curve: np.ndarray,
    min_onset: int = 10,
    rng=None,
) -> np.ndarray:
    mode = mode.lower()
    rng = rng or np.random.default_rng()
    if max_onset < min_onset:
        return np.array([], dtype=int)
    if mode == "linspace":
        return np.linspace(min_onset, max_onset, onset_variants, dtype=int)

    candidates = np.arange(min_onset, max_onset + 1)
    if mode == "random":
        replace = len(candidates) < onset_variants
        return np.sort(rng.choice(candidates, size=onset_variants, replace=replace))

    loads = load_curve[candidates]
    order = np.argsort(loads)
    ordered = candidates[order]
    bins = np.array_split(ordered, onset_variants)
    picks = []
    for group in bins:
        if len(group) == 0:
            picks.append(rng.choice(candidates))
        else:
            picks.append(rng.choice(group))
    return np.sort(np.array(picks, dtype=int))
