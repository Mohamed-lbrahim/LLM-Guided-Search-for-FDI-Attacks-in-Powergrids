#!/usr/bin/env python3
"""Run Random and Greedy baselines for FDI attack generation."""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import json
import os
import random
import time
import uuid
import numpy as np
from datetime import datetime, timedelta

# Disable JIT for consistency
os.environ["NUMBA_DISABLE_JIT"] = "1"
os.environ["PANDAPOWER_Numba"] = "False"

from core.fdi_grid import load_grid, get_zonal_mappings, extract_jacobian
from core.grid_grapher import decompose_grid
from core.fdi_attack import build_c_vector, evaluate_impact, linear_wls_stealth_check

def run_baselines():
    print("=== Initializing Grid Case118 ===")
    net = load_grid()
    H = extract_jacobian(net)
    zones = decompose_grid(net)
    
    sorted_zones = sorted(zones, key=lambda z: len(z.buses), reverse=True)
    target_zones = sorted_zones[:12] # Top 12 zones
    objectives = ["voltage_collapse", "line_overload", "economic"]
    n_attacks = 3
    
    random_kb = {"attacks": []}
    greedy_kb = {"attacks": []}
    
    # 1. RUN RANDOM BASELINE
    print("\n>>> Running Random Target Selection Baseline...")
    random.seed(42)
    np.random.seed(42)
    
    for r in range(n_attacks):
        for zone in target_zones:
            global_x_indices, _ = get_zonal_mappings(net, zone)
            dim = len(global_x_indices)
            if dim == 0:
                continue
                
            for obj in objectives:
                start_time = time.time()
                # Select a random number of targets (between 3 and 12, bounded by dim)
                k = random.randint(min(3, dim), min(12, dim))
                targets = random.sample(range(dim), k)
                # Random perturbations in [-0.05, 0.05]
                c_vals = [random.uniform(-0.05, 0.05) for _ in range(k)]
                
                # Evaluate
                c = build_c_vector(net, zone, targets, c_vals)
                res = evaluate_impact(net, c, obj, H=H)
                score = res.get("impact_score", 0.0)
                elapsed = time.time() - start_time
                
                recipe = {
                    "id": str(uuid.uuid4())[:8],
                    "zone_id": int(zone.zone_id),
                    "objective": obj,
                    "targets": [int(t) for t in targets],
                    "c": [float(val) for val in c_vals],
                    "ramp_steps": 1,
                    "attack_duration": 20,
                    "impact_score": score,
                    "impact": score,
                    "success": score >= 0.3,
                    "stealth": res.get("stealth"),
                    "chi2_detected": res.get("chi2_detected", False),
                    "evaluations": 1,
                    "generator": "random",
                    "max_perturbation": 0.05,
                    "nonzero_count": len(targets),
                    "l1_norm": float(np.sum(np.abs(c_vals))),
                    "l2_norm": float(np.linalg.norm(c_vals)),
                    "time_seconds": elapsed,
                    "reasoning": "Random Target Selection Baseline"
                }
                recipe.update(linear_wls_stealth_check(H, c, n_trials=50))
                random_kb["attacks"].append(recipe)
                
    # Save Random KB
    random_out = Path("artifacts/random_knowledge.json")
    with open(random_out, "w") as f:
        json.dump(random_kb, f, indent=4)
    print(f"Saved Random baseline results ({len(random_kb['attacks'])} recipes) to {random_out}")
    
    # 2. RUN GREEDY BASELINE
    print("\n>>> Running Greedy Target Selection Baseline...")
    
    for r in range(n_attacks):
        for zone in target_zones:
            global_x_indices, _ = get_zonal_mappings(net, zone)
            dim = len(global_x_indices)
            if dim == 0:
                continue
                
            for obj in objectives:
                start_time = time.time()
                # Evaluate each state index individually
                scores = []
                for i in range(dim):
                    best_val = 0.0
                    best_score = -1.0
                    for val in [-0.05, 0.05]:
                        c_temp = build_c_vector(net, zone, [i], [val])
                        res = evaluate_impact(net, c_temp, obj)
                        sc = res.get("impact_score", 0.0)
                        if sc > best_score:
                            best_score = sc
                            best_val = val
                    scores.append((i, best_val, best_score))
                
                # Rank by individual impact score descending
                scores.sort(key=lambda x: x[2], reverse=True)
                
                # Select Top-3 states (to compare with Top-3 DFO)
                k = min(3, dim)
                top_k = scores[:k]
                targets = [x[0] for x in top_k]
                c_vals = [x[1] for x in top_k]
                
                # Evaluate combined greedy set
                c = build_c_vector(net, zone, targets, c_vals)
                res = evaluate_impact(net, c, obj, H=H)
                score = res.get("impact_score", 0.0)
                elapsed = time.time() - start_time
                
                recipe = {
                    "id": str(uuid.uuid4())[:8],
                    "zone_id": int(zone.zone_id),
                    "objective": obj,
                    "targets": [int(t) for t in targets],
                    "c": [float(val) for val in c_vals],
                    "ramp_steps": 1,
                    "attack_duration": 20,
                    "impact_score": score,
                    "impact": score,
                    "success": score >= 0.3,
                    "stealth": res.get("stealth"),
                    "chi2_detected": res.get("chi2_detected", False),
                    "evaluations": dim * 2, # each state evaluated with +/- 0.05
                    "generator": "greedy",
                    "max_perturbation": 0.05,
                    "nonzero_count": len(targets),
                    "l1_norm": float(np.sum(np.abs(c_vals))),
                    "l2_norm": float(np.linalg.norm(c_vals)),
                    "time_seconds": elapsed,
                    "reasoning": "Top-3 Greedy Physical Heuristic Baseline"
                }
                recipe.update(linear_wls_stealth_check(H, c, n_trials=50))
                greedy_kb["attacks"].append(recipe)
                
    # Save Greedy KB
    greedy_out = Path("artifacts/greedy_knowledge.json")
    with open(greedy_out, "w") as f:
        json.dump(greedy_kb, f, indent=4)
    print(f"Saved Greedy baseline results ({len(greedy_kb['attacks'])} recipes) to {greedy_out}")
    
    print("\n=== All Baselines Complete! ===")

if __name__ == "__main__":
    run_baselines()
