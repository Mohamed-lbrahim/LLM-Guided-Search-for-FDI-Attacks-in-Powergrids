"""Stealth FDI Agent — CLI entrypoint."""

import argparse
import os
import random
from datetime import datetime

os.environ["NUMBA_DISABLE_JIT"] = "1"
os.environ["PANDAPOWER_Numba"] = "False"
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

from core.fdi_agent import StealthFDIAgent
from core.fdi_ablation import ABLATION_MODES
from core.fdi_config import OBJECTIVES


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Stealth FDI Attack Generator")
    parser.add_argument("--objectives", nargs="+", choices=OBJECTIVES, default=OBJECTIVES)
    parser.add_argument("--attacks", type=int, default=3)
    parser.add_argument("--zones", type=int, default=3, help="Number of top zones to target")
    parser.add_argument("--api-key", type=str, default=None)
    parser.add_argument("--sim-time", type=str, default="2023-03-24 10:00:00")
    parser.add_argument("--kb-output", type=str, default=None,
                        help="Attack knowledge JSON path. Use output/attack_knowledge_v2.json for conservative regeneration.")
    parser.add_argument("--ablation", choices=sorted(ABLATION_MODES), default="full",
                        help="LLM-agent ablation mode to execute.")
    parser.add_argument("--seed", type=int, default=None,
                        help="Optional random seed for zone ordering.")
    args = parser.parse_args()

    from core.fdi_config import LLM_MODEL
    is_groq = not ("gemini" in LLM_MODEL.lower() or "gemma" in LLM_MODEL.lower())
    if is_groq:
        api_key = args.api_key or os.environ.get("GROQ_API_KEY")
        mode = "Groq" if api_key else "dry-run"
    else:
        api_key = args.api_key or os.environ.get("GEMINI_API_KEY")
        mode = "Gemini" if api_key else "dry-run"

    sim_t = datetime.strptime(args.sim_time, "%Y-%m-%d %H:%M:%S")
    if args.seed is not None:
        random.seed(args.seed)
    print(f"Stealth FDI Agent [{mode}] ablation={args.ablation} objectives: {', '.join(args.objectives)}")

    agent = StealthFDIAgent(
        api_key=api_key,
        sim_time=sim_t,
        kb_path=args.kb_output,
        ablation=args.ablation,
    )
    agent.initialize()
    agent.run(objectives=args.objectives, n_attacks=args.attacks, n_zones=args.zones)
