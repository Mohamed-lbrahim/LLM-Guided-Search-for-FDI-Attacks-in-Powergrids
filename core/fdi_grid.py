"""Grid utilities for the stealth FDI agent."""

import os
os.environ["NUMBA_DISABLE_JIT"] = "1"
os.environ["PANDAPOWER_Numba"] = "False"

from copy import deepcopy
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pandapower as pp
import pandapower.networks as pn

from .fdi_config import OUTPUT_DIR


def load_grid():
    net = pn.case118()
    pp.runpp(net)
    return net


def get_state_vector(net) -> np.ndarray:
    va = np.deg2rad(net.res_bus.va_degree.values)
    vm = net.res_bus.vm_pu.values
    slack_bus = net.ext_grid.bus.values[0]
    va_no_slack = np.delete(va, slack_bus)
    return np.concatenate([va_no_slack, vm])


def get_measurement_vector(net) -> np.ndarray:
    z = []
    for bus in net.bus.index:
        z.append(net.res_bus.at[bus, "vm_pu"])
        z.append(net.res_bus.at[bus, "p_mw"])
        z.append(net.res_bus.at[bus, "q_mvar"])
    return np.array(z)


def extract_jacobian(net, cache_path: Path = OUTPUT_DIR / "jacobian_118.npy") -> np.ndarray:
    """Build analytical Jacobian H from Y-bus for interleaved [V,P,Q] measurements."""
    if cache_path.exists():
        H = np.load(cache_path)
        expected_z = len(net.bus) * 3
        expected_x = len(net.bus) * 2 - 1
        if H.shape == (expected_z, expected_x):
            return H

    net0 = deepcopy(net)
    pp.runpp(net0)

    n_buses = len(net0.bus)
    slack_bus = net0.ext_grid.bus.values[0]
    n_angles = n_buses - 1
    n_x = n_angles + n_buses
    n_z = n_buses * 3

    vm = net0.res_bus.vm_pu.values.copy()
    va = np.deg2rad(net0.res_bus.va_degree.values.copy())

    from pandapower.pypower.makeYbus import makeYbus
    ppc = net0._ppc
    baseMVA = ppc["baseMVA"]
    Ybus_sparse = makeYbus(baseMVA, ppc["bus"], ppc["branch"])[0]
    Ybus = np.array(Ybus_sparse.todense())
    G = Ybus.real
    B = Ybus.imag

    H = np.zeros((n_z, n_x))

    def angle_state_to_bus(j):
        return j if j < slack_bus else j + 1

    for i in range(n_buses):
        row_v = 3 * i
        row_p = 3 * i + 1
        row_q = 3 * i + 2

        col_vi = n_angles + i
        H[row_v, col_vi] = 1.0

        for j_state in range(n_angles):
            j_bus = angle_state_to_bus(j_state)
            theta_ij = va[i] - va[j_bus]
            if i == j_bus:
                q_i = sum(
                    vm[i] * vm[k] * (G[i, k] * np.sin(va[i] - va[k]) - B[i, k] * np.cos(va[i] - va[k]))
                    for k in range(n_buses)
                )
                H[row_p, j_state] = -q_i - B[i, i] * vm[i] ** 2
            else:
                H[row_p, j_state] = vm[i] * vm[j_bus] * (
                    G[i, j_bus] * np.sin(theta_ij) - B[i, j_bus] * np.cos(theta_ij)
                )

        for j_bus in range(n_buses):
            col_vj = n_angles + j_bus
            theta_ij = va[i] - va[j_bus]
            if i == j_bus:
                p_i = sum(
                    vm[i] * vm[k] * (G[i, k] * np.cos(va[i] - va[k]) + B[i, k] * np.sin(va[i] - va[k]))
                    for k in range(n_buses)
                )
                H[row_p, col_vj] = p_i / vm[i] + G[i, i] * vm[i]
            else:
                H[row_p, col_vj] = vm[i] * (
                    G[i, j_bus] * np.cos(theta_ij) + B[i, j_bus] * np.sin(theta_ij)
                )

        for j_state in range(n_angles):
            j_bus = angle_state_to_bus(j_state)
            theta_ij = va[i] - va[j_bus]
            if i == j_bus:
                p_i = sum(
                    vm[i] * vm[k] * (G[i, k] * np.cos(va[i] - va[k]) + B[i, k] * np.sin(va[i] - va[k]))
                    for k in range(n_buses)
                )
                H[row_q, j_state] = p_i - G[i, i] * vm[i] ** 2
            else:
                H[row_q, j_state] = -vm[i] * vm[j_bus] * (
                    G[i, j_bus] * np.cos(theta_ij) + B[i, j_bus] * np.sin(theta_ij)
                )

        for j_bus in range(n_buses):
            col_vj = n_angles + j_bus
            theta_ij = va[i] - va[j_bus]
            if i == j_bus:
                q_i = sum(
                    vm[i] * vm[k] * (G[i, k] * np.sin(va[i] - va[k]) - B[i, k] * np.cos(va[i] - va[k]))
                    for k in range(n_buses)
                )
                H[row_q, col_vj] = q_i / vm[i] - B[i, i] * vm[i]
            else:
                H[row_q, col_vj] = vm[i] * (
                    G[i, j_bus] * np.sin(theta_ij) - B[i, j_bus] * np.cos(theta_ij)
                )

    for i in range(n_buses):
        H[3 * i + 1, :] *= baseMVA
        H[3 * i + 2, :] *= baseMVA

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache_path, H)

    return H


def get_zonal_mappings(net, zone) -> Tuple[List[int], List[int]]:
    """Map local zone indices to global state/measurement indices."""
    n_buses = len(net.bus)
    slack_bus = net.ext_grid.bus.values[0]

    global_x_indices = []
    for b in sorted(list(zone.buses)):
        if b != slack_bus:
            global_x_indices.append(b if b < slack_bus else b - 1)

    n_angles = n_buses - 1
    for b in sorted(list(zone.buses)):
        global_x_indices.append(n_angles + b)

    global_z_indices = []
    for b in sorted(list(zone.buses)):
        global_z_indices.append(3 * b)
        global_z_indices.append(3 * b + 1)
        global_z_indices.append(3 * b + 2)

    return global_x_indices, global_z_indices
