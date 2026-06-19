"""Series generation and attack injection utilities."""

import os
os.environ["NUMBA_DISABLE_JIT"] = "1"

from typing import List

import numpy as np
import pandapower as pp

from core.fdi_grid import get_state_vector, get_measurement_vector
from core.fdi_attack import build_c_vector

STD_DEV = {"v": 0.001, "p": 0.03, "q": 0.03}


def get_measurement_columns(net) -> list:
    """Column names for the measurement vector, interleaved [V,P,Q] per bus."""
    cols = []
    n_buses = len(net.bus)
    for i in range(1, n_buses + 1):
        cols.append(f"V{i}")
        cols.append(f"P{i}")
        cols.append(f"Q{i}")
    return cols


def add_noise(z: np.ndarray, std_dev=None) -> np.ndarray:
    """Add realistic Gaussian measurement noise (interleaved V,P,Q per bus)."""
    std_dev = std_dev or STD_DEV
    n_buses = len(z) // 3
    noisy = z.copy()
    for i in range(n_buses):
        noisy[3 * i] += np.random.normal(0, std_dev["v"])
        noisy[3 * i + 1] += np.random.normal(0, std_dev["p"])
        noisy[3 * i + 2] += np.random.normal(0, std_dev["q"])
    return noisy


def compute_bdd_residual(z: np.ndarray, H: np.ndarray, x: np.ndarray) -> float:
    """Compute BDD residual ||z - Hx||^2."""
    residual = z - H @ x
    return float(np.sum(residual ** 2))


def generate_clean_series(net, n_steps: int = 96, load_curve: np.ndarray = None):
    """Generate clean measurement time-series driven by load profile."""
    n_meas = len(get_measurement_vector(net))
    n_state = len(get_state_vector(net))
    series = np.zeros((n_steps, n_meas))
    states = np.zeros((n_steps, n_state))

    orig_p = net.load.p_mw.copy()
    orig_q = net.load.q_mvar.copy()

    for t in range(n_steps):
        if t % 20 == 0:
            print(f"      Clean series step {t}/{n_steps}...", flush=True)

        net.load.p_mw = orig_p * load_curve[t]
        net.load.q_mvar = orig_q * load_curve[t]
        try:
            pp.runpp(net, enforce_q_lims=False)
        except Exception:
            pp.runpp(net, enforce_q_lims=False, init="flat")

        states[t] = get_state_vector(net)
        z = get_measurement_vector(net)
        z = add_noise(z)
        series[t] = z

    net.load.p_mw = orig_p
    net.load.q_mvar = orig_q

    return series, states


def inject_attack(clean_series: np.ndarray, net, H: np.ndarray, recipe: dict,
                  onset_step: int, zones: list) -> np.ndarray:
    """Inject attack into a clean measurement series."""
    attacked = clean_series.copy()
    n_steps = len(clean_series)

    zone = None
    if "zone_id" in recipe:
        zone = next((z for z in zones if z.zone_id == recipe["zone_id"]), None)

    c = build_c_vector(net, zone, recipe["targets"], recipe["c"])
    a_full = H @ c

    ramp = recipe.get("ramp_steps", 1)
    duration = recipe.get("attack_duration", 20)
    end_step = min(onset_step + ramp + duration, n_steps)

    for t in range(onset_step, end_step):
        steps_since_onset = t - onset_step
        if steps_since_onset < ramp:
            scale = (steps_since_onset + 1) / ramp
        else:
            scale = 1.0
        attacked[t] += scale * a_full

    return attacked


def create_labels(n_steps: int, onset_step: int, ramp_steps: int,
                  attack_duration: int) -> np.ndarray:
    """Create per-step labels: 0=clean, 1=attack."""
    labels = np.zeros(n_steps, dtype=int)
    end_step = min(onset_step + ramp_steps + attack_duration, n_steps)
    labels[onset_step:end_step] = 1
    return labels
