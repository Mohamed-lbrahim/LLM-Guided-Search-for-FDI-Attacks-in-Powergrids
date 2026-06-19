#!/usr/bin/env python3
"""Automate running the DFO/CMA variations and performing a fair comparison."""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import subprocess
import os

# Disable JIT for consistency
os.environ["NUMBA_DISABLE_JIT"] = "1"
os.environ["PANDAPOWER_Numba"] = "False"

VARIATIONS = {
    "DenseDFO": {
        "output": "artifacts/dfo_knowledge.json",
        "args": []
    },
    "SparseDFO_L1": {
        "output": "artifacts/dfo_sparse_l1.json",
        "args": ["--l1", "0.05"]
    },
    "SparseDFO_L0": {
        "output": "artifacts/dfo_sparse_l0.json",
        "args": ["--l0", "0.02"]
    },
    "SparseDFO_Top3": {
        "output": "artifacts/dfo_sparse_top.json",
        "args": ["--max-active-targets", "3"]
    }
}

def run_dfo(attacks=3, zones=12, budget=20):
    print(f"=== Starting DFO Variations Sweep (attacks={attacks}, zones={zones}, budget={budget}) ===")
    
    for name, config in VARIATIONS.items():
        print(f"\n>>> Running DFO variation: {name} ...")
        cmd = [
            "python3", os.path.join(os.path.dirname(__file__), "dfo_baseline.py"),
            "--attacks", str(attacks),
            "--zones", str(zones),
            "--budget", str(budget),
            "--output", config["output"]
        ] + config["args"]
        
        print(f"Command: {' '.join(cmd)}")
        subprocess.run(cmd, check=True)
        print(f"Finished {name}. Saved to {config['output']}")

    print("\n=== All DFO Variations Complete! ===")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Run DFO variations sweep")
    parser.add_argument("--attacks", type=int, default=3)
    parser.add_argument("--zones", type=int, default=12)
    parser.add_argument("--budget", type=int, default=20)
    args = parser.parse_args()
    
    run_dfo(attacks=args.attacks, zones=args.zones, budget=args.budget)
