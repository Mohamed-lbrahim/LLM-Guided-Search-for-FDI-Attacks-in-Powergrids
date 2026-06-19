#!/usr/bin/env python3
"""Validation test suite for stealth_fdi_agent.py.
Run: python run_tests.py
"""

import os, sys, json, time, tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

os.environ["NUMBA_DISABLE_JIT"] = "1"
os.environ["PANDAPOWER_Numba"] = "False"
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import numpy as np

PASS = 0
FAIL = 0

def check(name, condition, detail=""):
    global PASS, FAIL
    if condition:
        PASS += 1
        print(f"  ✅ {name}")
    else:
        FAIL += 1
        print(f"  ❌ {name} — {detail}")


# ── Test 1: Imports ─────────────────────────────────────────────────────────

print("\n1. IMPORTS")
try:
    from core.fdi_grid import (
        load_grid, get_state_vector, get_measurement_vector,
        extract_jacobian, get_zonal_mappings,
    )
    from core.fdi_attack import build_c_vector, evaluate_impact
    from core.fdi_kb import KnowledgeBase
    from core.fdi_llm import LLMClient
    from core.fdi_agent import StealthFDIAgent
    from core.fdi_ablation import get_ablation_settings
    from core.grid_grapher import decompose_grid, Zone
    from data.profiles import get_load_summary, get_load_percentage, get_load_trend
    check("All imports succeed", True)
except Exception as e:
    check("All imports succeed", False, str(e))
    sys.exit(1)

# ── Test 2: Grid loading ────────────────────────────────────────────────────

print("\n2. GRID LOADING")
net = load_grid()
n_buses = len(net.bus)
check(f"case118 has 118 buses", n_buses == 118, f"got {n_buses}")
check("Power flow converged", net.converged)

# ── Test 3: State vector ────────────────────────────────────────────────────

print("\n3. STATE VECTOR")
x = get_state_vector(net)
expected_x = n_buses * 2 - 1  # 117 angles + 118 voltages = 235
check(f"State vector length = {expected_x}", len(x) == expected_x, f"got {len(x)}")
check("State vector has no NaN", not np.any(np.isnan(x)))
check("Voltages are ~1.0 pu", 0.85 < np.mean(x[n_buses-1:]) < 1.15,
      f"mean V = {np.mean(x[n_buses-1:]):.3f}")

# ── Test 4: Measurement vector ──────────────────────────────────────────────

print("\n4. MEASUREMENT VECTOR")
z = get_measurement_vector(net)
expected_z = n_buses * 3  # V, P, Q per bus = 354
check(f"Measurement vector length = {expected_z}", len(z) == expected_z, f"got {len(z)}")
check("Measurement vector has no NaN", not np.any(np.isnan(z)))

# Verify interleaved order: z[0]=V_bus0, z[1]=P_bus0, z[2]=Q_bus0
v_bus0 = net.res_bus.at[0, "vm_pu"]
check(f"z[0] = V_bus0 (interleaved)", abs(z[0] - v_bus0) < 1e-10,
      f"z[0]={z[0]:.6f} vs vm_pu={v_bus0:.6f}")

# ── Test 5: Zone decomposition ──────────────────────────────────────────────

print("\n5. ZONE DECOMPOSITION")
zones = decompose_grid(net)
check(f"Grid decomposes into >1 zones", len(zones) > 1, f"got {len(zones)}")
all_buses = set()
for z in zones:
    all_buses |= z.buses
check(f"All {n_buses} buses covered", len(all_buses) == n_buses,
      f"covered {len(all_buses)}")

# Test zone summary
zone = sorted(zones, key=lambda z: len(z.buses), reverse=True)[0]
summary = zone.summary(net)
check("Zone.summary() includes STATE VECTOR", "STATE VECTOR" in summary)
check("Zone.summary() includes BUSES", "BUSES" in summary)
check("Zone.summary() mentions bus count", f"{len(zone.buses)} buses" in summary)

# ── Test 6: Zonal mappings ──────────────────────────────────────────────────

print("\n6. ZONAL MAPPINGS")
gx, gz = get_zonal_mappings(net, zone)
n_zone = len(zone.buses)
slack_bus = net.ext_grid.bus.values[0]
n_zone_angles = sum(1 for b in zone.buses if b != slack_bus)
expected_gx = n_zone_angles + n_zone
check(f"Global x indices len = {expected_gx}", len(gx) == expected_gx,
      f"got {len(gx)}")
check(f"Global z indices len = {n_zone*3}", len(gz) == n_zone * 3,
      f"got {len(gz)}")
check("All x indices in range [0, 235)", all(0 <= i < 235 for i in gx),
      f"max={max(gx)}")
check("All z indices in range [0, 354)", all(0 <= i < 354 for i in gz),
      f"max={max(gz)}")

# ── Test 7: build_c_vector ──────────────────────────────────────────────────

print("\n7. BUILD_C_VECTOR")
# Zonal mode
c = build_c_vector(net, zone, [0, 1, 2], [0.01, 0.02, 0.03])
check("c_global has correct length", len(c) == 235, f"got {len(c)}")
check("c has 3 non-zero entries", np.count_nonzero(c) == 3,
      f"got {np.count_nonzero(c)}")
check("Values placed at correct global indices",
      c[gx[0]] == 0.01 and c[gx[1]] == 0.02 and c[gx[2]] == 0.03)

# Legacy mode (zone=None)
c_legacy = build_c_vector(net, None, [5, 10], [0.05, 0.08])
check("Legacy mode works (zone=None)", c_legacy[5] == 0.05 and c_legacy[10] == 0.08)

# Out-of-range targets
c_safe = build_c_vector(net, zone, [999], [0.01])
check("Out-of-range target is ignored", np.count_nonzero(c_safe) == 0)

# ── Test 8: evaluate_impact ─────────────────────────────────────────────────

print("\n8. EVALUATE_IMPACT")
# Voltage collapse
c_v = np.zeros(235)
c_v[200] = 0.05  # perturb a voltage magnitude
r = evaluate_impact(net, c_v, "voltage_collapse")
check("voltage_collapse returns score", "impact_score" in r)
check("voltage_collapse score > 0", r["impact_score"] > 0,
      f"got {r['impact_score']:.4f}")
check("voltage_collapse has details", "Max V error" in r.get("impact_details", ""))

# Line overload
c_a = np.zeros(235)
c_a[5] = 0.05  # perturb an angle
r2 = evaluate_impact(net, c_a, "line_overload")
check("line_overload returns score", "impact_score" in r2)
check("line_overload score > 0", r2["impact_score"] > 0,
      f"got {r2['impact_score']:.4f}")
check("line_overload has details", "angle error" in r2.get("impact_details", ""))

# Economic
r3 = evaluate_impact(net, c_a, "economic")
check("economic returns score", "impact_score" in r3)
check("economic has P+Q mismatch", "P mismatch" in r3.get("impact_details", ""),
      f"got: {r3.get('impact_details', '')}")

# Zero perturbation
r0 = evaluate_impact(net, np.zeros(235), "voltage_collapse")
check("Zero c → zero impact", r0["impact_score"] == 0.0)

# ── Test 9: Jacobian caching ────────────────────────────────────────────────

print("\n9. JACOBIAN CACHING")
from pathlib import Path
cache_path = Path("output/jacobian_118.npy")
if cache_path.exists():
    check("Jacobian cache file exists", True)
    H = np.load(cache_path)
    check(f"Cached H shape = (354, 235)", H.shape == (354, 235), f"got {H.shape}")
    check("H has non-zero entries", np.count_nonzero(H) > 100,
          f"non-zero={np.count_nonzero(H)}")
else:
    print("  ⏭️  No cached Jacobian — will be created on first agent run")

# ── Test 10: KnowledgeBase ──────────────────────────────────────────────────

print("\n10. KNOWLEDGE BASE")
kb = KnowledgeBase()
check("KB loads without error", True)
check("KB has attacks list", "attacks" in kb.data)
n_attacks = len(kb.data["attacks"])
print(f"     Current KB: {n_attacks} attacks")
if n_attacks > 0:
    entry = kb.data["attacks"][0]
    check("Entry has zone_id field", "zone_id" in entry, f"keys: {list(entry.keys())}")
    check("Entry has targets", "targets" in entry and len(entry["targets"]) > 0)
    check("Entry has c vector", "c" in entry and len(entry["c"]) > 0)

summary = kb.summary()
check("KB.summary() returns string", isinstance(summary, str) and len(summary) > 0)

retrieval_kb = KnowledgeBase()
retrieval_kb.data = {"attacks": [
    {"id": "low", "objective": "economic", "zone_id": 2, "targets": [1],
     "c": [0.01], "impact": 0.31, "success": True, "reasoning": "low impact rationale"},
    {"id": "best", "objective": "economic", "zone_id": 2, "targets": [2, 3],
     "c": [0.04, -0.03], "impact": 0.49, "success": True,
     "reasoning": "complete reasoning retained through the final sentence"},
    {"id": "wrong-zone", "objective": "economic", "zone_id": 3, "targets": [4],
     "c": [0.05], "impact": 0.60, "success": True, "reasoning": "exclude me"},
]}
retrieved = retrieval_kb.retrieval_context("economic", 2, limit=2)
check("KB retrieval filters objective and zone", "best" in retrieved and "wrong-zone" not in retrieved)
check("KB retrieval ranks by impact", retrieved.index("best") < retrieved.index("low"))
check("KB retrieval preserves complete reasoning", "final sentence" in retrieved)
check("KB retrieval includes complete targets and perturbations", '"targets"' in retrieved and '"c"' in retrieved)

# ── Test 11: LLM Client (dry-run only) ──────────────────────────────────────

print("\n11. LLM CLIENT (dry run)")
llm = LLMClient(api_key=None)  # force dry-run
check("LLMClient creates without API key", llm.client is None)

# Mock _chat to emulate dry-run behavior for testing
def mock_chat(msg):
    objective = "voltage_collapse"
    if "line_overload" in msg:
        objective = "line_overload"
    elif "economic" in msg:
        objective = "economic"
    return {
        "attack_id": "dry_run_attack",
        "objective": objective,
        "target_state_indices": [0, 1, 2],
        "c_vector": [0.01, 0.02, 0.03],
        "ramp_steps": 1,
        "attack_duration": 20,
        "reasoning": "[DRY RUN] Mock reasoning for " + objective
    }
llm.chat = mock_chat

llm.init_session("Test topo", "No knowledge", "Load: 80%")
check("init_session sets history", len(llm.history) == 1)

plan = llm.generate("voltage_collapse", "No knowledge", "Load: 80%")
check("Dry-run generate returns plan", "attack_id" in plan)
check("Dry-run is voltage_collapse", plan["objective"] == "voltage_collapse")
check("Dry-run has [DRY RUN] tag", "[DRY RUN]" in plan.get("reasoning", ""))

plan2 = llm.generate("line_overload", "No knowledge", "Load: 80%")
check("Dry-run detects objective from msg", plan2["objective"] == "line_overload")

plan3 = llm.generate("economic", "No knowledge", "Load: 80%")
check("Dry-run detects economic", plan3["objective"] == "economic")

# Test _normalize_plan
raw = {"target_indices": [1, 2], "perturbation_vector": [0.01, 0.02], "attack_objective": "test"}
norm = llm.normalize_plan(raw)
check("_normalize_plan maps target_indices", "target_state_indices" in norm)
check("_normalize_plan maps perturbation_vector", "c_vector" in norm)
check("_normalize_plan maps attack_objective", norm.get("objective") == "test")

# Test _parse
json_text = '```json\n{"attack_id": "test", "c_vector": [0.01]}\n```'
parsed = llm.parse(json_text)
check("_parse strips markdown fences", "attack_id" in parsed)

# Ablation prompt controls
captured_prompt = {}
llm_nc = LLMClient(api_key=None, ablation_settings=get_ablation_settings("no_constraints"))
llm_nc.chat = lambda msg: captured_prompt.setdefault("msg", msg) or {
    "attack_id": "nc",
    "objective": "voltage_collapse",
    "target_state_indices": [0],
    "c_vector": [0.01],
}
llm_nc.generate("voltage_collapse", "Prior KB text", "Load: 80%")
check("no_constraints removes DIVERSIFY prompt", "DIVERSIFY" not in captured_prompt["msg"])
check("no_constraints removes same-magnitude prompt", "same magnitude" not in captured_prompt["msg"])

tmp_zero_kb_file = Path(tempfile.gettempdir()) / "mock_zero_kb_attack_knowledge.json"
agent_zero_kb = StealthFDIAgent(api_key=None, kb_path=str(tmp_zero_kb_file), ablation="zero_kb")
agent_zero_kb.kb.data = {"attacks": [{"id": "prior", "objective": "economic", "targets": [1, 2]}]}
check("zero_kb clears knowledge context", agent_zero_kb.knowledge_context("economic", 1) == "")

# ── Test 12: Profiles ───────────────────────────────────────────────────────

print("\n12. PROFILES")
from datetime import datetime
dt = datetime(2023, 3, 24, 10, 0, 0)
pct = get_load_percentage(dt)
check("Load % is reasonable", 30 < pct < 120, f"got {pct:.1f}%")
trend = get_load_trend(dt)
check("Trend is valid", trend in ["rising", "falling", "peak", "trough", "stable"],
      f"got '{trend}'")
summary = get_load_summary(dt)
check("Summary contains time", "2023-03-24" in summary)
check("Summary contains load %", "%" in summary)


# ── Test 13: Target Overlap Constraint ──────────────────────────────────────

print("\n13. TARGET OVERLAP CONSTRAINT")
tmp_kb_file = Path(tempfile.gettempdir()) / "mock_attack_knowledge.json"
if tmp_kb_file.exists():
    tmp_kb_file.unlink()

agent = StealthFDIAgent(api_key=None, kb_path=str(tmp_kb_file))
agent.initialize()

# Take the largest zone (> 4 state variables)
zone = sorted(agent.zones, key=lambda z: len(z.buses), reverse=True)[0]

# Pre-populate KB with a successful attack in this zone
mock_prev = {
    "id": "mock_vc_prev",
    "objective": "voltage_collapse",
    "zone_id": zone.zone_id,
    "targets": [10, 11, 12, 13],
    "c": [0.03, 0.03, 0.03, 0.03],
    "impact": 0.5,
    "impact_score": 0.5,
    "success": True,
}
agent.kb.data = {"attacks": [mock_prev]}

class MockLLM:
    def __init__(self, initial_plan):
        self.plan = initial_plan
        self.refine_calls = 0
    def init_session(self, *args, **kwargs):
        pass
    def generate(self, *args, **kwargs):
        return self.plan
    def refine(self, *args, **kwargs):
        self.refine_calls += 1
        self.plan = {
            "attack_id": "mock_vc_refined",
            "objective": "voltage_collapse",
            "target_state_indices": [30, 31, 32],
            "c_vector": [0.03, 0.03, 0.03],
        }
        return self.plan
    def summarize_reasoning(self, *args, **kwargs):
        return "Reasoning summary"

# Initial plan has 75% overlap (targets [11, 12, 13, 14] vs [10, 11, 12, 13])
overlapping_plan = {
    "attack_id": "mock_vc_new",
    "objective": "voltage_collapse",
    "target_state_indices": [11, 12, 13, 14],
    "c_vector": [0.03, 0.03, 0.03, 0.03],
}

agent.llm = MockLLM(overlapping_plan)
agent.attack("voltage_collapse", zone)

check("Overlapping plan triggered refinement", agent.llm.refine_calls > 0)
check("Refined, non-overlapping plan was saved", any(a.get("id") == "mock_vc_refined" for a in agent.kb.data["attacks"]))

# ── Summary ──────────────────────────────────────────────────────────────────

print(f"\n{'='*50}")
print(f"RESULTS: {PASS} passed, {FAIL} failed out of {PASS+FAIL} tests")
print(f"{'='*50}")
if FAIL == 0:
    print("🎉 ALL TESTS PASSED")
else:
    print(f"⚠️  {FAIL} TESTS FAILED — review above")
