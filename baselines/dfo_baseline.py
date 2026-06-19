"""DFO Baseline — CLI entrypoint."""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import os
from datetime import datetime

os.environ["NUMBA_DISABLE_JIT"] = "1"
os.environ["PANDAPOWER_Numba"] = "False"

from core.fdi_dfo import DFOAgent
from core.fdi_config import OBJECTIVES


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="DFO Baseline Attack Generator")
    parser.add_argument("--objectives", nargs="+", choices=OBJECTIVES, default=OBJECTIVES)
    parser.add_argument("--attacks", type=int, default=3)
    parser.add_argument("--zones", type=int, default=3, help="Number of top zones to target")
    parser.add_argument("--sim-time", type=str, default="2023-03-24 10:00:00")
    parser.add_argument("--output", type=str, default="artifacts/dfo_knowledge.json")
    parser.add_argument("--budget", type=int, default=20, help="CMA-ES objective evaluation budget per recipe")
    parser.add_argument("--l1", type=float, default=0.0, help="L1 sparsity penalty coefficient")
    parser.add_argument("--l0", type=float, default=0.0, help="L0-like nonzero-count penalty coefficient")
    parser.add_argument("--max-active-targets", type=int, default=None,
                        help="Top-k projection budget for active local state targets")
    args = parser.parse_args()

    sim_t = datetime.strptime(args.sim_time, "%Y-%m-%d %H:%M:%S")
    print(f"DFO Baseline Agent objectives: {', '.join(args.objectives)}")

    agent = DFOAgent(
        sim_time=sim_t,
        l1_penalty=args.l1,
        l0_penalty=args.l0,
        max_active_targets=args.max_active_targets,
        budget=args.budget,
    )
    agent.initialize()
    agent.run(objectives=args.objectives, n_attacks=args.attacks, n_zones=args.zones)
    
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    agent.save_kb(str(out_path))
