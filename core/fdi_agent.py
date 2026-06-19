"""Orchestration logic for the stealth FDI agent."""

from datetime import datetime, timedelta
import random
from pathlib import Path
from typing import List, Optional

from data.profiles import get_load_summary, get_load_percentage, get_load_trend

from .grid_grapher import decompose_grid
from .fdi_attack import build_c_vector, evaluate_impact
from .fdi_ablation import AblationSettings, get_ablation_settings
from .fdi_config import OBJECTIVES, MAX_PERTURBATION, MAX_TARGET_OVERLAP
from .fdi_grid import extract_jacobian, load_grid
from .fdi_kb import KnowledgeBase
from .fdi_llm import LLMClient


class StealthFDIAgent:
    def __init__(self, api_key: Optional[str] = None, sim_time: Optional[datetime] = None,
                 kb_path: Optional[str] = None, ablation: str = "full",
                 ablation_settings: Optional[AblationSettings] = None):
        self.net = None
        self.H = None
        self.zones: List = []
        self.ablation = ablation_settings or get_ablation_settings(ablation)
        self.kb = KnowledgeBase(Path(kb_path)) if kb_path else KnowledgeBase()
        self.llm = LLMClient(api_key, ablation_settings=self.ablation)
        self.sim_time = sim_time or datetime(2023, 3, 24, 10, 0, 0)
        self.stats = {"attempts": 0, "high_impact": 0, "total_score": 0.0}

    def initialize(self):
        self.net = load_grid()
        self.H = extract_jacobian(self.net)
        self.zones = decompose_grid(self.net)
        load_pct = get_load_percentage(self.sim_time)
        load_trend = get_load_trend(self.sim_time)
        print(
            f"Initialized grid: H={self.H.shape}, zones={len(self.zones)}, "
            f"load={load_pct:.0f}% ({load_trend}), ablation={self.ablation.name}"
        )

    def run(self, objectives=None, n_attacks=3, n_zones=3):
        sorted_zones = sorted(self.zones, key=lambda z: len(z.buses), reverse=True)
        target_zones = sorted_zones[:n_zones]
        
        # Diversity upgrade: Loop through attacks first, then rotate zones
        for i in range(n_attacks):
            random.shuffle(target_zones)
            for zone in target_zones:
                for obj in (objectives or OBJECTIVES):
                    # Smart Skip: Ensure balance by checking KB count
                    existing_count = len([a for a in self.kb.data.get("attacks", []) 
                                        if a.get("zone_id") == zone.zone_id 
                                        and a.get("objective") == obj])
                    
                    if existing_count >= n_attacks:
                        print(f"Skipping Zone {zone.zone_id} | {obj} (Already has {existing_count} recipes)", flush=True)
                        continue
                        
                    print(f"\nRound {i+1} | Zone {zone.zone_id} | Objective: {obj} (Current: {existing_count})", flush=True)
                    try:
                        self.attack(obj, zone)
                    except Exception as e:
                        print(f"  ERROR: {e}", flush=True)
                        print(f"  Skipping Zone {zone.zone_id} | {obj} — will retry next round.", flush=True)
                    self.sim_time += timedelta(minutes=15)
        self.summary()

    def attack(self, objective: str, zone):
        load_ctx = get_load_summary(self.sim_time)
        knowledge_ctx = self.knowledge_context(objective, zone.zone_id)

        self.llm.init_session(zone.summary(self.net), knowledge_ctx, load_ctx)

        plan = self.llm.generate(objective, knowledge_ctx, load_ctx)
        if "error" in plan:
            print(f"    LLM error: {plan['error']}", flush=True)
            return

        plan["objective"] = objective
        plan["zone_id"] = zone.zone_id

        best_plan, best_result, best_score = None, None, -1.0
        best_attempt = 0
        reasoning_trace = []

        for attempt in range(self.ablation.max_refinements):
            self.stats["attempts"] += 1
            
            # Strict Stealth Enforcement: configured perturbation limit
            perturbations = plan.get("c_vector", [])
            violation = any(abs(v) > MAX_PERTURBATION for v in perturbations)
            
            # Target Overlap Enforcement (only if zone has > 4 state variables)
            slack_bus = self.net.ext_grid.bus.values[0]
            n_zone = len(zone.buses)
            n_angles = sum(1 for b in zone.buses if b != slack_bus)
            state_size = n_angles + n_zone
            
            overlap_violation = False
            overlap_details = ""
            if self.ablation.enforce_target_overlap and state_size > 4:
                existing_attacks = [
                    a for a in self.kb.data.get("attacks", [])
                    if a.get("zone_id") == zone.zone_id and a.get("objective") == objective
                ]
                candidate_targets = set(plan.get("target_state_indices", []))
                for prev_attack in existing_attacks:
                    prev_targets = set(prev_attack.get("targets", []))
                    if prev_targets and candidate_targets:
                        intersection_size = len(candidate_targets & prev_targets)
                        min_size = min(len(candidate_targets), len(prev_targets))
                        overlap_pct = intersection_size / min_size if min_size > 0 else 0.0
                        if overlap_pct > MAX_TARGET_OVERLAP:
                            overlap_violation = True
                            overlap_details = (
                                f"REJECTED: target overlap with prior attack '{prev_attack.get('id', '?')}' "
                                f"is {overlap_pct:.1%}, exceeding the limit of {MAX_TARGET_OVERLAP:.1%}."
                            )
                            break
            
            if violation:
                result = {
                    "impact_score": 0.0,
                    "stealth": False,
                    "impact_details": f"REJECTED: perturbation exceeds stealth limit of {MAX_PERTURBATION:.3f}. Attack is too loud.",
                    "chi2_detected": True
                }
                score = 0.0
            elif overlap_violation:
                result = {
                    "impact_score": 0.0,
                    "stealth": False,
                    "impact_details": overlap_details,
                    "chi2_detected": True
                }
                score = 0.0
            else:
                c = build_c_vector(
                    self.net, zone,
                    plan.get("target_state_indices", []),
                    perturbations,
                )
                result = evaluate_impact(self.net, c, objective, H=self.H)
                score = result.get("impact_score", 0)
                self.stats["total_score"] += score

            reasoning_trace.append({
                "attempt": attempt + 1,
                "attack_id": plan.get("attack_id", ""),
                "objective": objective,
                "zone_id": zone.zone_id,
                "targets": plan.get("target_state_indices", []),
                "c": plan.get("c_vector", []),
                "ramp_steps": plan.get("ramp_steps", 1),
                "attack_duration": plan.get("attack_duration"),
                "reasoning": plan.get("reasoning", ""),
                "impact_score": score,
                "stealth": result.get("stealth"),
                "chi2_detected": result.get("chi2_detected", False),
                "impact_details": result.get("impact_details", ""),
            })

            if score > best_score:
                best_plan = plan.copy()
                best_result = result.copy()
                best_score = score
                best_attempt = attempt + 1

            if score >= 0.3:
                self.stats["high_impact"] += 1

            if attempt < self.ablation.max_refinements - 1:
                plan = self.llm.refine(plan, result, load_ctx)
                plan["objective"] = objective
                plan["zone_id"] = zone.zone_id

        if best_plan is not None:
            best_plan["best_attempt"] = best_attempt
            best_plan["refinement_steps"] = len(reasoning_trace)
            best_plan.update(self.ablation.metadata())
            best_plan["reasoning"] = self.llm.summarize_reasoning(
                objective=objective,
                zone_id=zone.zone_id,
                best_plan=best_plan,
                best_result=best_result,
                reasoning_trace=reasoning_trace,
            )
            print(
                f"    Best: {best_plan.get('attack_id', '?')} score={best_score:.2f} "
                f"{best_result.get('impact_details', '')}"
            )
            self.kb.log(best_plan, best_result, success=(best_score >= 0.3))

    def knowledge_context(self, objective: Optional[str] = None,
                           zone_id: Optional[int] = None) -> str:
        if not self.ablation.use_knowledge_context:
            return ""
        if objective is not None and zone_id is not None:
            return self.kb.retrieval_context(objective, zone_id, limit=3)
        return self.kb.summary()

    def summary(self):
        attempts = self.stats["attempts"]
        high_impact = self.stats["high_impact"]
        avg_score = self.stats["total_score"] / max(attempts, 1)
        print(f"\nDone. attempts={attempts} high_impact={high_impact} avg_score={avg_score:.2f}")
        kb_n = len(self.kb.data.get("attacks", []))
        print(f"Knowledge base: {kb_n} attacks in {self.kb.path}")
