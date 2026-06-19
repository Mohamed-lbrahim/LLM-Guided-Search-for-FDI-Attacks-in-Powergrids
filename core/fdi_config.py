"""Configuration loader for the stealth FDI agent."""

import json
from pathlib import Path

CONFIG_PATH = Path(__file__).resolve().parents[1] / "config.json"
with open(CONFIG_PATH) as f:
    CONFIG = json.load(f)

OBJECTIVES = CONFIG.get("objectives", ["voltage_collapse", "line_overload", "economic"])
STD_DEV = CONFIG.get("std_dev", {"v": 0.001, "p": 0.03, "q": 0.03})
PERTURBATION_BOUNDS = CONFIG.get(
    "perturbation_bounds",
    {
        "max_abs": 0.05,
        "angle_min_abs": 0.005,
        "angle_max_abs": 0.05,
        "voltage_min_abs": 0.01,
        "voltage_max_abs": 0.05,
    },
)
MAX_PERTURBATION = float(PERTURBATION_BOUNDS.get("max_abs", 0.05))
MAX_REFINEMENTS = CONFIG.get("max_refinements", 5)
MAX_SESSIONS_PER_RECIPE = int(CONFIG.get("max_sessions_per_recipe", 5))
IMPACT_THRESHOLD = float(CONFIG.get("impact_threshold", 0.3))
ACTIVE_TARGET_THRESHOLD = float(CONFIG.get("active_target_threshold", 1e-4))
MAX_TARGET_OVERLAP = float(CONFIG.get("max_target_overlap", 0.60))
OUTPUT_DIR = Path("artifacts")
LLM_MODEL = CONFIG.get("llm_model", "gemini-3.1-flash-lite-preview")
SYSTEM_PROMPT = CONFIG.get("system_prompt", "")
OBJ_HINTS = CONFIG.get("obj_hints", {})
