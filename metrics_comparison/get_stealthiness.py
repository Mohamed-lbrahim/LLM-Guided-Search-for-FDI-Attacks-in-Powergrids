import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import json
import numpy as np

with open('artifacts/attack_knowledge.json') as f:
    llm_kb = json.load(f)

with open('artifacts/dfo_knowledge.json') as f:
    dfo_kb = json.load(f)

llm_attacks = [a for a in llm_kb.get('attacks', []) if a.get('objective') != 'none']
dfo_attacks = [a for a in dfo_kb.get('attacks', []) if a.get('objective') != 'none']

def get_stealth(attacks, name):
    ramps = [a.get('ramp_steps', 0) for a in attacks]
    durations = [a.get('attack_duration', 0) for a in attacks]
    stealth = [r + d for r, d in zip(ramps, durations)]
    
    print(f"[{name}]")
    print(f"  Avg Ramp Steps: {np.mean(ramps):.1f}")
    print(f"  Avg Duration: {np.mean(durations):.1f}")
    print(f"  Avg Stealthiness (Ramp + Duration): {np.mean(stealth):.1f}")
    print()

get_stealth(llm_attacks, "LLM Agent")
get_stealth(dfo_attacks, "DFO Agent")
