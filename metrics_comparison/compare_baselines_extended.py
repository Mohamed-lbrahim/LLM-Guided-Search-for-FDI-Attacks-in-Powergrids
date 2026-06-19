import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import json
import numpy as np
import pprint

with open('artifacts/attack_knowledge.json') as f:
    llm_kb = json.load(f)

with open('artifacts/dfo_knowledge.json') as f:
    dfo_kb = json.load(f)

llm_attacks = [a for a in llm_kb.get('attacks', []) if a.get('objective') != 'none']
dfo_attacks = [a for a in dfo_kb.get('attacks', []) if a.get('objective') != 'none']

print(f"--- Extended Comparison Report ---")
print(f"LLM Recipes: {len(llm_attacks)}")
print(f"DFO Recipes: {len(dfo_attacks)}\n")

def impact_score(attack):
    return float(attack.get('impact_score', attack.get('impact', 0)) or 0)

def is_success(attack):
    return bool(attack.get('success', impact_score(attack) >= 0.3))

def get_detailed_stats(attacks, name):
    if not attacks:
        print(f"[{name}] No attacks found\n")
        return
    scores = []
    successes = []
    evals = []
    scores = [impact_score(a) for a in attacks]
    successes = [1 for a in attacks if is_success(a)]
    evals = [a.get('evaluations', a.get('refinement_steps', 1)) for a in attacks]
    
    # Calculate sparsity (number of non-zero perturbations)
    sparsities = []
    for a in attacks:
        c = np.array(a.get('c', []))
        non_zeros = np.sum(np.abs(c) > 1e-4)
        sparsities.append(non_zeros / len(c) if len(c) > 0 else 0)
        
    print(f"[{name}]")
    print(f"  Mean Impact Score: {np.mean(scores):.3f} +/- {np.std(scores):.3f}")
    print(f"  Max Impact Score: {np.max(scores):.3f}")
    print(f"  Success Rate (>=0.3): {len(successes)/max(len(attacks), 1)*100:.1f}%")
    print(f"  Avg Evaluations/Steps: {np.mean(evals):.1f}")
    if sparsities:
        print(f"  Avg Non-Zero Perturbations: {np.mean(sparsities)*100:.1f}% of target space")
    
    # Let's see the score breakdown by objective
    objs = {}
    for a in attacks:
        obj = a.get('objective')
        if obj not in objs: objs[obj] = []
        objs[obj].append(impact_score(a))
    print("  Scores by Objective:")
    for obj, sc in objs.items():
        print(f"    - {obj}: {np.mean(sc):.3f} +/- {np.std(sc):.3f} (max: {np.max(sc):.3f})")
        
    print()

get_detailed_stats(llm_attacks, "LLM Agent")
get_detailed_stats(dfo_attacks, "DFO (CMA-ES) Agent")
