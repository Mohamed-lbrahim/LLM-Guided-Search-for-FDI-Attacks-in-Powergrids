"""Knowledge base for attack plans and results."""

import json
import os
import re
import shutil
from datetime import datetime
from pathlib import Path
from typing import Dict, List

from .fdi_config import OUTPUT_DIR, OBJECTIVES, MAX_PERTURBATION, LLM_MODEL


class AttemptLog:
    """Atomic JSON log for all generator sessions/runs, including failures."""

    def __init__(self, kb_path: Path):
        self.path = kb_path.with_name(f"{kb_path.stem}_attempts.json")
        self.data: Dict[str, list] = {"attempts": []}
        if self.path.exists():
            try:
                loaded = json.loads(self.path.read_text(encoding="utf-8"))
                if isinstance(loaded.get("attempts"), list):
                    self.data = loaded
            except Exception:
                pass

    def log(self, record: Dict) -> None:
        self.data["attempts"].append(record)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = self.path.with_suffix(self.path.suffix + ".tmp")
        tmp_path.write_text(json.dumps(self.data, indent=2), encoding="utf-8")
        os.replace(tmp_path, self.path)


class KnowledgeBase:
    def __init__(self, path: Path = OUTPUT_DIR / "attack_knowledge.json"):
        self.path = path
        self.attempt_log = AttemptLog(path)
        self.data: Dict[str, list] = {"attacks": []}
        self.session_failures: List[Dict] = []
        if path.exists():
            try:
                loaded = json.loads(path.read_text())
                if "attacks" in loaded:
                    self.data = loaded
                elif "successes" in loaded:
                    self.data = {"attacks": loaded["successes"]}
            except Exception:
                pass

    def log(self, plan: Dict, result: Dict, success: bool):
        if plan.get("_llm_fallback") or "[DRY RUN]" in plan.get("reasoning", ""):
            print("    KB skip: dry-run/fallback attack was not saved as research data.", flush=True)
            return
        warnings = self.validate_plan(plan, result)
        for warning in warnings:
            print(f"    KB warning: {warning}", flush=True)

        impact = float(result.get("impact_score", result.get("impact", 0.0)) or 0.0)
        validation = result.get("validation", {})
        success = bool(success and validation.get("valid", success))
        entry = {
            "ts": datetime.now().isoformat(),
            "id": plan.get("attack_id", ""),
            "objective": plan.get("objective", ""),
            "zone_id": plan.get("zone_id", None),
            "targets": plan.get("target_state_indices", []),
            "c": plan.get("c_vector", []),
            "ramp_steps": plan.get("ramp_steps", 1),
            "attack_duration": plan.get("attack_duration", 20),
            "reasoning": plan.get("reasoning", ""),
            "impact": impact,
            "impact_score": impact,
            "success": bool(success),
            "valid": bool(validation.get("valid", success)),
            "validation": validation,
            "stealth": result.get("stealth"),
            "chi2_detected": result.get("chi2_detected", False),
            "best_attempt": plan.get("best_attempt"),
            "refinement_steps": plan.get("refinement_steps"),
            "generator": "llm",
            "model": LLM_MODEL,
            "max_perturbation": MAX_PERTURBATION,
            "ablation": plan.get("ablation"),
            "ablation_max_refinements": plan.get("max_refinements"),
            "kb_context_enabled": plan.get("kb_context_enabled"),
            "target_overlap_enabled": plan.get("target_overlap_enabled"),
            "prompt_magnitude_variation_enabled": plan.get("prompt_magnitude_variation_enabled"),
            "prompt_diversity_enabled": plan.get("prompt_diversity_enabled"),
        }
        entry = {k: v for k, v in entry.items() if v is not None}
        if success:
            self.data["attacks"].append(entry)
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.atomic_write()
        else:
            self.session_failures.append(entry)

    def log_attempt(self, record: Dict) -> None:
        self.attempt_log.log(record)

    def validate_plan(self, plan: Dict, result: Dict) -> List[str]:
        warnings: List[str] = []
        objective = plan.get("objective", "")
        targets = plan.get("target_state_indices", [])
        c_vec = plan.get("c_vector", [])
        if objective not in OBJECTIVES:
            warnings.append(f"objective '{objective}' is not one of {OBJECTIVES}")
        if not isinstance(targets, list) or not targets:
            warnings.append("targets are empty or not a list")
        if not isinstance(c_vec, list) or not c_vec:
            warnings.append("c_vector is empty or not a list")
        if isinstance(targets, list) and isinstance(c_vec, list) and len(targets) != len(c_vec):
            warnings.append(f"targets/c length mismatch: {len(targets)} vs {len(c_vec)}")
        too_large = [v for v in c_vec if isinstance(v, (int, float)) and abs(v) > MAX_PERTURBATION]
        if too_large:
            warnings.append(f"{len(too_large)} perturbation(s) exceed max {MAX_PERTURBATION}")
        if int(plan.get("ramp_steps", 1) or 0) <= 0:
            warnings.append("ramp_steps must be positive")
        if int(plan.get("attack_duration", 20) or 0) <= 0:
            warnings.append("attack_duration must be positive")
        if plan.get("zone_id") is None:
            warnings.append("zone_id is missing")
        if result.get("impact_score", result.get("impact")) is None:
            warnings.append("impact score missing from result")

        text = f"{plan.get('attack_id', '')} {plan.get('reasoning', '')}".lower()
        aliases = {
            "voltage_collapse": ["voltage_collapse", "voltage collapse", "v_collapse", "volt_collapse"],
            "line_overload": ["line_overload", "line overload", "thermal", "overload"],
            "economic": ["economic", "econ", "dispatch"],
        }
        mentioned = {obj for obj, pats in aliases.items() if any(re.search(rf"\b{re.escape(p)}\b", text) for p in pats)}
        mismatches = sorted(obj for obj in mentioned if obj != objective)
        if mismatches:
            warnings.append(f"id/reasoning mentions {mismatches} but saved objective is '{objective}'")
        return warnings

    def atomic_write(self):
        if self.path.exists():
            backup_path = self.path.with_suffix(self.path.suffix + ".bak")
            shutil.copy2(self.path, backup_path)
        tmp_path = self.path.with_suffix(self.path.suffix + ".tmp")
        tmp_path.write_text(json.dumps(self.data, indent=2), encoding="utf-8")
        os.replace(tmp_path, self.path)

    def summary(self) -> str:
        attacks = self.data["attacks"]
        if not attacks:
            return "No prior successful attacks in knowledge base."

        by_obj: Dict[str, list] = {}
        for attack in attacks:
            by_obj.setdefault(attack.get("objective", "unknown"), []).append(attack)

        lines = [f"KNOWLEDGE BASE ({len(attacks)} successful attacks):"]
        for obj, group in by_obj.items():
            best = max(group, key=lambda x: x.get("impact", 0))
            lines.append(f"\n  [{obj}] {len(group)} attacks, best impact={best['impact']:.2f}")
            lines.append(f"    Best targets={best['targets']}")
            lines.append(f"    Strategy: {best.get('reasoning', '')}")

        if self.session_failures:
            lines.append(f"\n  THIS SESSION: {len(self.session_failures)} failed attempts")
            for fail in self.session_failures[-2:]:
                lines.append(f"    AVOID: targets={fail['targets']}, impact={fail['impact']:.2f}")

        return "\n".join(lines)

    def retrieval_context(self, objective: str, zone_id: int, limit: int = 3) -> str:
        """Return the highest-impact recipes for the current objective and zone."""
        matches = [
            attack for attack in self.data.get("attacks", [])
            if attack.get("objective") == objective
            and attack.get("zone_id") == zone_id
            and attack.get("success", True)
        ]
        matches.sort(
            key=lambda attack: float(
                attack.get("impact_score", attack.get("impact", 0.0)) or 0.0
            ),
            reverse=True,
        )
        selected = matches[:max(int(limit), 0)]
        if not selected:
            return (
                "KNOWLEDGE BASE RETRIEVAL:\n"
                f"No prior successful recipes match objective={objective}, zone_id={zone_id}."
            )

        examples = []
        for attack in selected:
            examples.append({
                "id": attack.get("id", ""),
                "objective": attack.get("objective", ""),
                "zone_id": attack.get("zone_id"),
                "targets": attack.get("targets", []),
                "c": attack.get("c", []),
                "ramp_steps": attack.get("ramp_steps", 1),
                "attack_duration": attack.get("attack_duration", 20),
                "impact": float(
                    attack.get("impact_score", attack.get("impact", 0.0)) or 0.0
                ),
                "reasoning": attack.get("reasoning", ""),
                "stealth": attack.get("stealth"),
            })

        return (
            "KNOWLEDGE BASE RETRIEVAL:\n"
            f"Top {len(examples)} successful recipe(s) for objective={objective}, "
            f"zone_id={zone_id}, ranked by impact. Use them as evidence, but do not "
            "copy their target sets verbatim when diversity constraints are active.\n"
            f"{json.dumps(examples, ensure_ascii=False, indent=2)}"
        )
