"""Attack construction and impact evaluation utilities."""

import os
os.environ["NUMBA_DISABLE_JIT"] = "1"
os.environ["PANDAPOWER_Numba"] = "False"

import math
from copy import deepcopy
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandapower as pp

from .fdi_config import (
    ACTIVE_TARGET_THRESHOLD,
    IMPACT_THRESHOLD,
    MAX_PERTURBATION,
    MAX_TARGET_OVERLAP,
    STD_DEV,
)
from .fdi_grid import get_state_vector, get_zonal_mappings


def build_c_vector(net, zone, targets: List[int], perturbations: List[float]) -> np.ndarray:
    """Build global state perturbation vector c from localized plan."""
    c_global = np.zeros(len(net.bus) * 2 - 1)

    if zone is None:
        for idx, delta in zip(targets, perturbations):
            if 0 <= idx < len(c_global):
                c_global[idx] = delta
        return c_global

    global_x_indices, _ = get_zonal_mappings(net, zone)
    for local_idx, delta in zip(targets, perturbations):
        if 0 <= local_idx < len(global_x_indices):
            c_global[global_x_indices[local_idx]] = delta

    return c_global


def build_local_c_vector(
    zone_dim: int,
    targets: Sequence[int],
    perturbations: Sequence[float],
) -> Tuple[np.ndarray, List[str]]:
    """Normalize a sparse recipe into one dense local vector."""
    reasons: List[str] = []
    dense = np.zeros(max(int(zone_dim), 0), dtype=float)
    if not isinstance(targets, (list, tuple)) or not isinstance(perturbations, (list, tuple)):
        return dense, ["malformed_candidate"]
    if not targets or not perturbations or len(targets) != len(perturbations):
        return dense, ["malformed_candidate"]

    seen = set()
    for raw_target, raw_value in zip(targets, perturbations):
        if isinstance(raw_target, bool) or not isinstance(raw_target, (int, np.integer)):
            reasons.append("invalid_target_index")
            continue
        target = int(raw_target)
        if target in seen:
            reasons.append("duplicate_target_index")
            continue
        seen.add(target)
        if not 0 <= target < zone_dim:
            reasons.append("invalid_target_index")
            continue
        try:
            value = float(raw_value)
        except (TypeError, ValueError):
            reasons.append("non_numeric_perturbation")
            continue
        if not np.isfinite(value):
            reasons.append("non_finite_perturbation")
            continue
        dense[target] = value
    return dense, list(dict.fromkeys(reasons))


def active_local_targets(c_local: Sequence[float]) -> List[int]:
    values = np.asarray(c_local, dtype=float)
    return [int(i) for i in np.flatnonzero(np.abs(values) > ACTIVE_TARGET_THRESHOLD)]


def target_overlap(
    candidate_targets: Sequence[int],
    accepted_attacks: Sequence[Dict],
    objective: str,
    zone_id: int,
) -> Tuple[float, str]:
    """Return maximum overlap against accepted recipes in the same stratum."""
    candidate = set(int(i) for i in candidate_targets)
    max_overlap = 0.0
    matched_id = ""
    if not candidate:
        return max_overlap, matched_id
    for attack in accepted_attacks:
        if attack.get("objective") != objective or attack.get("zone_id") != zone_id:
            continue
        if not attack.get("valid", attack.get("success", True)):
            continue
        previous = set(int(i) for i in attack.get("targets", []))
        if not previous:
            continue
        overlap = len(candidate & previous) / min(len(candidate), len(previous))
        if overlap > max_overlap:
            max_overlap = overlap
            matched_id = str(attack.get("id", ""))
    return float(max_overlap), matched_id


def validate_candidate(
    net,
    H: np.ndarray,
    zone,
    objective: str,
    targets: Sequence[int],
    perturbations: Sequence[float],
    accepted_attacks: Sequence[Dict] = (),
    enforce_overlap: bool = True,
) -> Dict:
    """Evaluate one candidate under the shared, constraint-matched protocol."""
    global_x_indices, _ = get_zonal_mappings(net, zone)
    zone_dim = len(global_x_indices)
    c_local, reasons = build_local_c_vector(zone_dim, targets, perturbations)
    active_targets = active_local_targets(c_local)

    within_bounds = bool(
        not any(reason in reasons for reason in (
            "malformed_candidate",
            "invalid_target_index",
            "duplicate_target_index",
            "non_numeric_perturbation",
            "non_finite_perturbation",
        ))
        and np.all(np.abs(c_local) <= MAX_PERTURBATION + 1e-12)
    )
    if not within_bounds:
        reasons.append("perturbation_or_structure_invalid")
    if not active_targets:
        reasons.append("no_active_targets")

    max_overlap, overlap_with = target_overlap(
        active_targets, accepted_attacks, objective, int(zone.zone_id)
    )
    overlap_pass = bool(not enforce_overlap or max_overlap <= MAX_TARGET_OVERLAP)
    if not overlap_pass:
        reasons.append("target_overlap_exceeded")

    if within_bounds and active_targets:
        c_global = build_c_vector(
            net,
            zone,
            active_targets,
            [float(c_local[i]) for i in active_targets],
        )
        result = evaluate_impact(net, c_global, objective, H=H)
    else:
        c_global = np.zeros(len(net.bus) * 2 - 1, dtype=float)
        result = {
            "impact_score": 0.0,
            "impact_details": "Candidate rejected before physical evaluation.",
            "stealth": False,
            "chi2_detected": True,
            "estimation_converged": False,
        }

    impact_score = float(result.get("impact_score", 0.0) or 0.0)
    impact_pass = bool(impact_score >= IMPACT_THRESHOLD)
    wls_pass = result.get("stealth") is True
    if not impact_pass:
        reasons.append("impact_below_threshold")
    if not wls_pass:
        reasons.append("wls_stealth_failed")

    reasons = list(dict.fromkeys(reasons))
    valid = bool(within_bounds and active_targets and impact_pass and wls_pass and overlap_pass)
    validation = {
        "valid": valid,
        "within_bounds": within_bounds,
        "impact_pass": impact_pass,
        "wls_stealth_pass": wls_pass,
        "overlap_pass": overlap_pass,
        "active_targets": active_targets,
        "active_c": [float(c_local[i]) for i in active_targets],
        "zone_state_size": zone_dim,
        "max_target_overlap": max_overlap,
        "overlap_with": overlap_with,
        "impact_threshold": IMPACT_THRESHOLD,
        "target_overlap_threshold": MAX_TARGET_OVERLAP,
        "active_target_threshold": ACTIVE_TARGET_THRESHOLD,
        "rejection_reasons": reasons,
    }
    result.update(validation)
    result["validation"] = validation
    result["c_global"] = c_global
    return result


def run_bdd_check(net, H: np.ndarray, c: np.ndarray) -> Dict:
    """Analytical chi2 residual check for attack a = Hc."""
    net_se = deepcopy(net)
    pp.runpp(net_se)

    a = H @ c

    if hasattr(net_se, "measurement") and len(net_se.measurement) > 0:
        net_se.measurement.drop(net_se.measurement.index, inplace=True)

    for bus_idx in net_se.bus.index:
        v_true = net_se.res_bus.at[bus_idx, "vm_pu"]
        p_true = net_se.res_bus.at[bus_idx, "p_mw"]
        q_true = net_se.res_bus.at[bus_idx, "q_mvar"]

        v_corrupt = v_true + a[3 * bus_idx]
        p_corrupt = p_true + a[3 * bus_idx + 1]
        q_corrupt = q_true + a[3 * bus_idx + 2]

        pp.create_measurement(net_se, "v", "bus", value=v_corrupt,
                              std_dev=STD_DEV["v"], element=bus_idx)
        pp.create_measurement(net_se, "p", "bus", value=p_corrupt,
                              std_dev=STD_DEV["p"], element=bus_idx)
        pp.create_measurement(net_se, "q", "bus", value=q_corrupt,
                              std_dev=STD_DEV["q"], element=bus_idx)

    w_diag = []
    for _ in range(len(net_se.bus)):
        w_diag.extend([
            1.0 / (STD_DEV["v"] ** 2),
            1.0 / (STD_DEV["p"] ** 2),
            1.0 / (STD_DEV["q"] ** 2),
        ])
    W = np.diag(w_diag)

    HtW = H.T @ W
    HtWH = HtW @ H
    HtWH += np.eye(HtWH.shape[0]) * 1e-6

    try:
        from numpy.linalg import solve
        dx = solve(HtWH, HtW @ a)
        a_est = H @ dx
        residual = a - a_est
        chi2_stat = residual.T @ W @ residual

        chi2_detected = chi2_stat > 1e-2

        return {
            "stealth": not chi2_detected,
            "chi2_detected": bool(chi2_detected),
            "estimation_converged": True,
        }
    except Exception:
        return {
            "stealth": None,
            "chi2_detected": False,
            "estimation_converged": False,
        }


def linear_wls_stealth_check(
    H: np.ndarray,
    c: np.ndarray,
    n_trials: int = 100,
    alpha: float = 0.95,
    seed: int = 42,
) -> Dict:
    """Monte-Carlo linear WLS chi-square check under the a=Hc model.

    This stays inside the paper's linear FDI threat model:
      z = Hx + e, z_a = z + Hc.
    The WLS estimator should absorb Hc into x_hat, so only measurement noise
    should remain in the residual. This reports the empirical chi-square
    detection rate over noisy trials.
    """
    n_z, n_x = H.shape
    df = max(n_z - n_x, 1)
    std = np.resize(np.array([STD_DEV["v"], STD_DEV["p"], STD_DEV["q"]], dtype=float), n_z)
    w_diag = 1.0 / (std ** 2)
    W = np.diag(w_diag)
    HtW = H.T @ W
    HtWH = HtW @ H + np.eye(n_x) * 1e-6
    attack = H @ c
    rng = np.random.default_rng(seed)
    threshold = chi2_threshold(df, alpha)
    chi2_values = []
    detected = 0

    try:
        from numpy.linalg import solve
        for _ in range(n_trials):
            x_true = rng.normal(0.0, 1.0, size=n_x)
            noise = rng.normal(0.0, std, size=n_z)
            z_attack = H @ x_true + noise + attack
            x_hat = solve(HtWH, HtW @ z_attack)
            residual = z_attack - H @ x_hat
            chi2_stat = float(residual.T @ W @ residual)
            chi2_values.append(chi2_stat)
            detected += int(chi2_stat > threshold)
        chi2_arr = np.asarray(chi2_values, dtype=float)
        return {
            "linear_wls_trials": int(n_trials),
            "linear_wls_alpha": float(alpha),
            "linear_wls_df": int(df),
            "linear_wls_threshold": float(threshold),
            "linear_wls_chi2_mean": float(np.mean(chi2_arr)),
            "linear_wls_chi2_median": float(np.median(chi2_arr)),
            "linear_wls_detection_rate": float(detected / max(n_trials, 1)),
            "linear_wls_stealth_pass_rate": float(1.0 - detected / max(n_trials, 1)),
        }
    except Exception as exc:
        return {
            "linear_wls_error": str(exc),
            "linear_wls_detection_rate": None,
            "linear_wls_stealth_pass_rate": None,
        }


def chi2_threshold(df: int, alpha: float) -> float:
    try:
        from scipy.stats import chi2
        return float(chi2.ppf(alpha, df))
    except Exception:
        # Wilson-Hilferty normal approximation; good enough as fallback.
        z = 1.6448536269514722 if abs(alpha - 0.95) < 1e-9 else 1.0
        return float(df * (1.0 - 2.0 / (9.0 * df) + z * math.sqrt(2.0 / (9.0 * df))) ** 3)


def evaluate_impact(net, c: np.ndarray, objective: str, H: np.ndarray = None) -> Dict:
    """Evaluate attack impact per objective type, optionally with BDD check."""
    n_buses = len(net.bus)
    slack_bus = net.ext_grid.bus.values[0]
    x_true = get_state_vector(net)
    x_corrupted = x_true + c

    n_angles = n_buses - 1
    v_true = x_true[n_angles:]
    v_corrupt = x_corrupted[n_angles:]
    a_true = x_true[:n_angles]
    a_corrupt = x_corrupted[:n_angles]

    def angle_idx_to_bus(idx: int) -> int:
        return idx if idx < slack_bus else idx + 1

    bdd_result = {}
    if H is not None:
        bdd_result = run_bdd_check(net, H, c)

    if objective == "voltage_collapse":
        v_errors = np.abs(v_corrupt - v_true)
        max_err = float(np.max(v_errors))
        worst_bus_idx = int(np.argmax(v_errors))
        result = {
            "impact_score": min(max_err / 0.1, 1.0),
            "max_error": max_err,
            "worst_bus": worst_bus_idx + 1,
            "impact_details": f"Max V error: {max_err:.4f}pu at Bus {worst_bus_idx + 1}",
        }

    elif objective == "line_overload":
        a_errors = np.abs(a_corrupt - a_true)
        max_err = float(np.max(a_errors))
        worst_angle_idx = int(np.argmax(a_errors))
        worst_bus = angle_idx_to_bus(worst_angle_idx) + 1
        result = {
            "impact_score": min(max_err / 0.08, 1.0),
            "max_error": max_err,
            "worst_bus": worst_bus,
            "impact_details": f"Max angle error: {max_err:.4f}rad at Bus {worst_bus}",
        }

    else:
        a_errors = np.abs(a_corrupt - a_true)
        v_errors = np.abs(v_corrupt - v_true)
        p_mismatch_from_angle = float(np.max(a_errors)) * 100
        q_mismatch_from_voltage = float(np.max(v_errors)) * 50
        total_mismatch = max(p_mismatch_from_angle, q_mismatch_from_voltage)
        worst_angle_idx = int(np.argmax(a_errors))
        worst_bus = angle_idx_to_bus(worst_angle_idx) + 1
        result = {
            "impact_score": min(total_mismatch / 15.0, 1.0),
            "max_error": float(np.max(a_errors)),
            "worst_bus": worst_bus,
            "impact_details": (
                f"Est. P mismatch: {p_mismatch_from_angle:.1f}MW, "
                f"Q mismatch: {q_mismatch_from_voltage:.1f}MVAr at Bus {worst_bus}"
            ),
        }

    result.update(bdd_result)
    if bdd_result:
        stealth_val = bdd_result.get("stealth")
        if stealth_val is True:
            stealth_str = "STEALTH"
        elif stealth_val is False:
            stealth_str = "DETECTED"
        else:
            stealth_str = "BDD_ERROR"
        result["impact_details"] += f" [{stealth_str}]"

    return result
