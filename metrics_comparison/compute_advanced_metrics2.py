import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import json
import numpy as np
import collections

with open('artifacts/attack_knowledge.json') as f:
    llm_kb = json.load(f)

with open('artifacts/dfo_knowledge.json') as f:
    dfo_kb = json.load(f)

# Need to figure out zone sizes from DFO recipes since they target the full zone
zone_sizes = {}
for a in dfo_kb.get('attacks', []):
    z = a.get('zone_id')
    c = a.get('c', [])
    if z not in zone_sizes:
        zone_sizes[z] = len(c)

llm_attacks = [a for a in llm_kb.get('attacks', []) if a.get('objective') != 'none']
dfo_attacks = [a for a in dfo_kb.get('attacks', []) if a.get('objective') != 'none']

def impact_score(attack):
    return float(attack.get('impact_score', attack.get('impact', 0)) or 0)

def is_success(attack):
    return bool(attack.get('success', impact_score(attack) >= 0.3))

def get_detailed_stats(attacks, name):
    if not attacks:
        print(f"[{name}] No attacks found\n")
        return
    scores = [impact_score(a) for a in attacks]
    successes = [1 for a in attacks if is_success(a)]
    evals = [a.get('evaluations', a.get('refinement_steps', 1)) for a in attacks]
    
    # Calculate sparsity relative to the full zone
    sparsities = []
    for a in attacks:
        c = np.array(a.get('c', []))
        non_zeros = np.sum(np.abs(c) > 1e-4)
        z_size = zone_sizes.get(a.get('zone_id'), len(c))
        sparsities.append(non_zeros / z_size if z_size > 0 else 0)
        
    # Calculate Bus-Target Entropy
    all_targets = []
    for a in attacks:
        all_targets.extend(a.get('targets', []))
    
    target_counts = collections.Counter(all_targets)
    total_targets = sum(target_counts.values())
    if total_targets > 0:
        probs = [count / total_targets for count in target_counts.values()]
        entropy = -sum(p * np.log2(p) for p in probs)
    else:
        entropy = 0.0

    valid = [1 for a in attacks if a.get('stealth', True) is True]
    feasibility_rate = len(valid) / len(attacks) if attacks else 0.0

    successful_attacks = [a for a in attacks if is_success(a)]
    conv_speeds = [a.get('evaluations', a.get('refinement_steps', 1)) for a in successful_attacks]
    avg_conv_speed = np.mean(conv_speeds) if conv_speeds else 0.0

    print(f"[{name}]")
    print(f"  Mean Impact Score: {np.mean(scores):.3f} +/- {np.std(scores):.3f}")
    print(f"  Success Rate (>=0.3): {len(successes)/max(len(attacks), 1)*100:.1f}%")
    print(f"  Physical Feasibility Rate: {feasibility_rate*100:.1f}%")
    print(f"  Convergence Speed (Avg evals for success): {avg_conv_speed:.1f}")
    print(f"  Avg Evaluations (Total): {np.mean(evals):.1f}")
    if sparsities:
        print(f"  Avg Non-Zero Perturbations: {np.mean(sparsities)*100:.1f}% of Zone State Space")
    print(f"  Bus-Target Entropy: {entropy:.3f} bits")
    print()

get_detailed_stats(llm_attacks, "LLM Agent")
get_detailed_stats(dfo_attacks, "DFO (CMA-ES) Agent")
