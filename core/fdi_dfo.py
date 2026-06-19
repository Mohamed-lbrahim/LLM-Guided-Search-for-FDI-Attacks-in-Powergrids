import cma
import json
import uuid
import time
from datetime import datetime, timedelta
import random
from typing import List, Optional
import numpy as np

from data.profiles import get_load_percentage, get_load_trend
from core.grid_grapher import decompose_grid
from core.fdi_attack import build_c_vector, evaluate_impact, linear_wls_stealth_check
from core.fdi_config import OBJECTIVES, MAX_PERTURBATION
from core.fdi_grid import extract_jacobian, load_grid, get_zonal_mappings

class DFOAgent:
    def __init__(self, sim_time: Optional[datetime] = None, l1_penalty: float = 0.0,
                 l0_penalty: float = 0.0, max_active_targets: Optional[int] = None,
                 budget: int = 20):
        self.net = None
        self.H = None
        self.zones: List = []
        self.kb_data = {"attacks": []}
        self.sim_time = sim_time or datetime(2023, 3, 24, 10, 0, 0)
        self.l1_penalty = float(l1_penalty)
        self.l0_penalty = float(l0_penalty)
        self.max_active_targets = max_active_targets
        self.budget = int(budget)
        self.stats = {"attempts": 0, "high_impact": 0, "total_score": 0.0, "total_time": 0.0}

    def initialize(self):
        self.net = load_grid()
        self.H = extract_jacobian(self.net)
        self.zones = decompose_grid(self.net)
        load_pct = get_load_percentage(self.sim_time)
        load_trend = get_load_trend(self.sim_time)
        print(
            f"Initialized grid for DFO: H={self.H.shape}, zones={len(self.zones)}, "
            f"load={load_pct:.0f}% ({load_trend})"
        )

    def run(self, objectives=None, n_attacks=3, n_zones=3):
        sorted_zones = sorted(self.zones, key=lambda z: len(z.buses), reverse=True)
        target_zones = sorted_zones[:n_zones]
        
        for i in range(n_attacks):
            random.shuffle(target_zones)
            for zone in target_zones:
                for obj in (objectives or OBJECTIVES):
                    print(f"\nDFO Round {i+1} | Zone {zone.zone_id} | Objective: {obj}", flush=True)
                    self.optimize_zone(obj, zone)
                    self.sim_time += timedelta(minutes=15)
        self.summary()

    def optimize_zone(self, objective: str, zone):
        start_time = time.time()
        
        # Determine the number of local state variables in this zone
        global_x_indices, _ = get_zonal_mappings(self.net, zone)
        target_state_indices = list(range(len(global_x_indices)))
        
        dim = len(target_state_indices)
        
        # We need exactly 10 evaluations
        # CMA-ES evaluates a population per generation. 
        # If we set popsize=5, and maxiter=2, that's 10 evaluations.
        # Alternatively, we can manually bound the number of objective calls.
        budget = self.budget
        eval_count = 0
        best_score = -1.0
        best_fitness = float("inf")
        best_c_local = None
        best_result = None

        def objective_func(c_local):
            nonlocal eval_count, best_score, best_fitness, best_c_local, best_result
            eval_count += 1
            self.stats["attempts"] += 1
            
            c_eval = self.project_sparse(np.asarray(c_local, dtype=float))
            c = build_c_vector(self.net, zone, target_state_indices, list(c_eval))
            result = evaluate_impact(self.net, c, objective, H=self.H)
            score = result.get("impact_score", 0.0)
            nonzero = int(np.sum(np.abs(c_eval) > 1e-4))
            l1_norm = float(np.sum(np.abs(c_eval)))
            fitness = -score + self.l1_penalty * l1_norm + self.l0_penalty * nonzero
            
            if fitness < best_fitness:
                best_fitness = fitness
                best_score = score
                best_c_local = c_eval.copy()
                best_result = result.copy()
            
            # CMA-ES minimizes, so return negative score
            return fitness

        # Ensure we stay strictly inside [-0.05, 0.05]
        options = {
            'bounds': [-MAX_PERTURBATION, MAX_PERTURBATION],
            'maxfevals': budget,
            'popsize': 5, # 4 generations of 5 = 20 evals
            'verbose': -9,
            'seed': random.randint(0, 10000)
        }
        
        # Start at 0, sigma=0.02 to explore the bound space effectively
        es = cma.CMAEvolutionStrategy(np.zeros(dim), 0.02, inopts=options)
        
        while not es.stop() and eval_count < budget:
            solutions = es.ask()
            # If ask() returns more solutions than we have budget for, truncate
            if eval_count + len(solutions) > budget:
                solutions = solutions[:budget - eval_count]
                
            fitnesses = [objective_func(x) for x in solutions]
            
            if len(solutions) == es.popsize:
                es.tell(solutions, fitnesses)

        end_time = time.time()
        elapsed = end_time - start_time
        self.stats["total_time"] += elapsed
        
        if best_c_local is not None:
            self.stats["total_score"] += best_score
            if best_score >= 0.3:
                self.stats["high_impact"] += 1
                
            print(f"    Best score={best_score:.2f} (Time: {elapsed:.2f}s) {best_result.get('impact_details', '')}")
            
            # Log recipe to memory
            active_mask = np.abs(best_c_local) > 1e-4
            active_targets = [int(i) for i, active in enumerate(active_mask) if active]
            active_c = [float(best_c_local[i]) for i in active_targets]
            recipe = {
                "id": str(uuid.uuid4())[:8],
                "zone_id": int(zone.zone_id),
                "objective": objective,
                "targets": active_targets,
                "c": active_c,
                "ramp_steps": 1,
                "attack_duration": 20,
                "impact_score": best_score,
                "impact": best_score,
                "optimization_fitness": float(best_fitness),
                "success": best_score >= 0.3,
                "stealth": best_result.get("stealth"),
                "chi2_detected": best_result.get("chi2_detected", False),
                "evaluations": eval_count,
                "generator": self.generator_name(),
                "max_perturbation": MAX_PERTURBATION,
                "sparsity_l1_penalty": self.l1_penalty,
                "sparsity_l0_penalty": self.l0_penalty,
                "max_active_targets": self.max_active_targets,
                "nonzero_count": len(active_targets),
                "l1_norm": float(np.sum(np.abs(best_c_local))),
                "l2_norm": float(np.linalg.norm(best_c_local)),
                "time_seconds": elapsed,
                "reasoning": "DFO CMA-ES Numerical Optimization Baseline"
            }
            recipe.update(linear_wls_stealth_check(self.H, build_c_vector(self.net, zone, active_targets, active_c), n_trials=50))
            self.kb_data["attacks"].append(recipe)

    def project_sparse(self, c_local: np.ndarray) -> np.ndarray:
        clipped = np.clip(c_local, -MAX_PERTURBATION, MAX_PERTURBATION)
        if self.max_active_targets is None or self.max_active_targets <= 0 or self.max_active_targets >= len(clipped):
            return clipped
        keep = np.argsort(np.abs(clipped))[-int(self.max_active_targets):]
        sparse = np.zeros_like(clipped)
        sparse[keep] = clipped[keep]
        return sparse

    def generator_name(self) -> str:
        parts = ["dfo_cmaes"]
        if self.l1_penalty:
            parts.append("l1")
        if self.l0_penalty:
            parts.append("l0")
        if self.max_active_targets:
            parts.append(f"top{self.max_active_targets}")
        return "_".join(parts)

    def summary(self):
        attempts = self.stats["attempts"]
        high_impact = self.stats["high_impact"]
        avg_score = self.stats["total_score"] / max(len(self.kb_data["attacks"]), 1)
        print(f"\nDFO Done. attempts={attempts} high_impact={high_impact} avg_score={avg_score:.2f}")
        print(f"Total optimization runtime: {self.stats['total_time']:.2f}s")
        print(f"Knowledge base: {len(self.kb_data['attacks'])} attacks generated.")

    def save_kb(self, filepath: str):
        with open(filepath, "w") as f:
            json.dump(self.kb_data, f, indent=4)
        print(f"DFO recipes saved to {filepath}")
