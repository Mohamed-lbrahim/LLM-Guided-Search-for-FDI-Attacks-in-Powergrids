#!/usr/bin/env python3
"""Dataset Generator — converts KB attack recipes into time-series IDS training data.

Usage:
    python dataset_generator.py --kb output/attack_knowledge.json \
        --output output/ids_dataset.csv --window 10 --days 1
"""

import argparse
import json
import sys
import os
import csv
from datetime import datetime, timezone
from pathlib import Path

os.environ["NUMBA_DISABLE_JIT"] = "1"

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np

from core.fdi_grid import load_grid, extract_jacobian
from core.grid_grapher import decompose_grid
from data.load_curves import (
    get_load_curve,
    choose_onsets,
    select_curve_family,
    parse_families,
)
from data.series_utils import (
    get_measurement_columns,
    compute_bdd_residual,
    generate_clean_series,
    inject_attack,
    create_labels,
)
from core.fdi_attack import build_c_vector, evaluate_impact


# Main dataset generation

def generate_dataset(
    kb_path: str,
    output_path: str,
    n_days: int = 1,
    onset_variants: int = 5,
    bdd_mode: str = "true_state",
    onset_mode: str = "random",
    curve_mode: str = "mixed",
    curve_family: str = "base",
    curve_families: list = None,
    seed: int = 42,
    include_bdd_residual: bool = True,
    include_load_pct: bool = True,
    verify_impact: bool = True,
    min_impact: float = 0.0,
    skip_low_impact: bool = False,
):
    """Generate IDS training dataset from KB recipes.

    Output format: one row per timestep, columns:
      [day, step, load_pct, recipe_id, label, V1,P1,Q1, V2,P2,Q2, ..., V118,P118,Q118]

    The IDS model handles windowing/sequencing internally.
    """
    # Load KB
    kb = json.loads(Path(kb_path).read_text())
    recipes = kb.get("attacks", [])
    if not recipes:
        print("No recipes in KB. Run the agent first.")
        sys.exit(1)

    print(f"Loaded {len(recipes)} recipes from {kb_path}", flush=True)

    # Load grid and compute Jacobian
    print("Loading grid and computing Jacobian...", flush=True)
    net = load_grid()
    H = extract_jacobian(net)
    zones = decompose_grid(net)
    meas_cols = get_measurement_columns(net)
    n_meas = len(meas_cols)
    steps_per_day = 96  # 15-min intervals

    print(f"Grid: {len(net.bus)} buses, measurements: {n_meas}, H: {H.shape}", flush=True)
    if include_bdd_residual and bdd_mode == "oracle":
        print(
            "[LEAKAGE WARNING] bdd_mode=oracle with bdd_residual enabled can leak labels. "
            "Prefer --bdd_mode true_state or train with --drop_features bdd_residual.",
            flush=True,
        )

    print(
        f"Config: days={n_days}, onset_variants={onset_variants}, "
        f"bdd_mode={bdd_mode}, onset_mode={onset_mode}, curve_mode={curve_mode}, "
        f"include_bdd={include_bdd_residual}, include_load_pct={include_load_pct}",
        flush=True,
    )

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    
    fieldnames = ["day", "step"]
    if include_load_pct:
        fieldnames.append("load_pct")
    fieldnames += ["series_id", "recipe_id", "zone_id", "attack_type", "label"]
    if include_bdd_residual:
        fieldnames.append("bdd_residual")
    fieldnames += meas_cols
    
    n_clean = 0
    n_attack = 0
    series_ids = set()
    total_rows = 0

    with open(out, mode='w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for day in range(n_days):
            print(f"\n  Day {day + 1}/{n_days}: generating clean series...", flush=True)
            np.random.seed(seed + day)
            rng = np.random.default_rng(seed + day)
            family = select_curve_family(curve_mode, curve_family, curve_families, rng)
            load_curve = get_load_curve(steps_per_day, family=family)

            # Bug #3 fix: unpack per-step states alongside measurements
            clean, clean_states = generate_clean_series(net, steps_per_day, load_curve=load_curve)

            # ── Clean day (full 96-step series, label=0) ──
            series_id_clean = f"clean_d{day}"
            series_ids.add(series_id_clean)
            for t in range(steps_per_day):
                z_t = clean[t]
                x_t = clean_states[t]   # Bug #3 fix: use correct per-step state
                row = {
                    "day": day,
                    "step": t,
                    "series_id": series_id_clean,
                    "recipe_id": "clean",
                    "zone_id": 0,
                    "attack_type": "clean",
                    "label": 0,
                }
                if include_load_pct:
                    row["load_pct"] = round(load_curve[t] * 100, 1)
                if include_bdd_residual:
                    bdd = compute_bdd_residual(z_t, H, x_t)
                    row["bdd_residual"] = round(bdd, 6)
                for ci, col in enumerate(meas_cols):
                    row[col] = round(float(z_t[ci]), 6)
                
                writer.writerow(row)
                n_clean += 1
                total_rows += 1

            # ── Attacked series (one full series per recipe × onset) ──
            for ri, recipe in enumerate(recipes):
                ramp = recipe.get("ramp_steps", 1)
                duration = recipe.get("attack_duration", 20)
                attack_len = ramp + duration
                attack_type = recipe.get("objective", "economic")
                recipe_id = recipe.get("id", f"recipe_{ri}")
                zone_id = recipe.get("zone_id", 0)

                # Bug #4 fix: skip recipes whose total length exceeds one day
                max_onset = steps_per_day - attack_len
                if max_onset <= 0:
                    print(f"  [SKIP] Recipe {recipe_id}: attack_len={attack_len} > "
                          f"steps_per_day={steps_per_day}. Recipe is malformed — "
                          f"fix ramp_steps/attack_duration in the KB.", flush=True)
                    continue
                onsets = choose_onsets(
                    max_onset,
                    onset_variants,
                    mode=onset_mode,
                    load_curve=load_curve,
                    min_onset=10,
                    rng=rng,
                )

                # Build c vector once per recipe (same for all onsets / timesteps)
                zone = None
                if "zone_id" in recipe and recipe["zone_id"] is not None:
                    zone = next((z for z in zones if z.zone_id == recipe["zone_id"]), None)
                c = build_c_vector(net, zone, recipe["targets"], recipe["c"])

                if verify_impact:
                    impact = evaluate_impact(net, c, attack_type, H=None)
                    impact_score = float(impact.get("impact_score", 0.0))
                    if impact_score < min_impact:
                        print(
                            f"  [WARN] Recipe {recipe_id} impact {impact_score:.2f} "
                            f"< {min_impact:.2f}",
                            flush=True,
                        )
                        if skip_low_impact:
                            continue

                for oi, onset in enumerate(onsets):
                    attacked = inject_attack(clean, net, H, recipe, onset, zones)
                    labels = create_labels(steps_per_day, onset, ramp, duration)
                    series_id = f"{recipe_id}_d{day}_o{oi}"
                    series_ids.add(series_id)

                    for t in range(steps_per_day):
                        z_t = attacked[t]
                        # Bug #2 fix: do NOT add noise again
                        x_true = clean_states[t]
                        row = {
                            "day": day,
                            "step": t,
                            "series_id": series_id,
                            "recipe_id": recipe_id,
                            "zone_id": zone_id,
                            "attack_type": attack_type,
                            "label": int(labels[t]),
                        }
                        if include_load_pct:
                            row["load_pct"] = round(load_curve[t] * 100, 1)
                        if include_bdd_residual:
                            if bdd_mode == "oracle":
                                if labels[t] == 1:
                                    x_state = x_true + c
                                else:
                                    x_state = x_true
                            elif bdd_mode == "true_state":
                                x_state = x_true
                            else:
                                raise ValueError("bdd_mode must be 'oracle' or 'true_state'")
                            bdd = compute_bdd_residual(z_t, H, x_state)
                            row["bdd_residual"] = round(bdd, 6)
                        for ci, col in enumerate(meas_cols):
                            row[col] = round(float(z_t[ci]), 6)
                        
                        writer.writerow(row)
                        if labels[t] == 1:
                            n_attack += 1
                        else:
                            n_clean += 1
                        total_rows += 1

                print(f"    Recipe {ri + 1}/{len(recipes)} [{recipe_id}]: "
                      f"{onset_variants} onset variants, "
                      f"ramp={ramp}, duration={duration}", flush=True)

    n_series = len(series_ids)
    print(f"\nDataset: {total_rows} rows, {len(fieldnames)} cols, {n_series} series")
    print(f"  Clean steps:  {n_clean}")
    print(f"  Attack steps: {n_attack}")
    print(f"  Balance: {n_attack / max(n_clean, 1):.2f} (attack/clean)")
    print(f"\nSaved: {out} ({total_rows} rows × {len(fieldnames)} cols)")

    manifest = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "kb_path": str(Path(kb_path).resolve()),
        "output_path": str(out.resolve()),
        "recipes": len(recipes),
        "days": n_days,
        "onset_variants": onset_variants,
        "bdd_mode": bdd_mode,
        "include_bdd_residual": include_bdd_residual,
        "include_load_pct": include_load_pct,
        "onset_mode": onset_mode,
        "curve_mode": curve_mode,
        "curve_family": curve_family,
        "curve_families": curve_families or [],
        "seed": seed,
        "rows": total_rows,
        "columns": len(fieldnames),
        "series": n_series,
        "clean_steps": n_clean,
        "attack_steps": n_attack,
        "attack_clean_balance": n_attack / max(n_clean, 1),
        "leakage_warning": include_bdd_residual and bdd_mode == "oracle",
    }
    manifest_path = out.with_suffix(out.suffix + ".manifest.json")
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Manifest saved: {manifest_path}")

    return None


# CLI

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Generate IDS training dataset from attack KB")
    parser.add_argument("--kb", type=str,
                        default="artifacts/attack_knowledge.json",
                        help="Path to attack knowledge base JSON")
    parser.add_argument("--output", type=str,
                        default="output/ids_dataset.csv",
                        help="Output CSV path")
    parser.add_argument("--days", type=int, default=1,
                        help="Number of simulated days")
    parser.add_argument("--onsets", type=int, default=5,
                        help="Attack onset variants per recipe per day")
    parser.add_argument("--bdd_mode", type=str, default="true_state",
                        choices=["oracle", "true_state"],
                        help="BDD residual mode. true_state is leakage-safer; oracle can leak labels if bdd_residual is used as a feature")
    parser.add_argument("--onset_mode", type=str, default="random",
                        choices=["linspace", "random", "stratified"],
                        help="Onset selection mode")
    parser.add_argument("--curve_mode", type=str, default="mixed",
                        choices=["single", "mixed"],
                        help="Load curve selection mode")
    parser.add_argument("--curve_family", type=str, default="base",
                        help="Curve family for single mode: base|summer|winter|weekend")
    parser.add_argument("--curve_families", type=str, default="",
                        help="Comma-separated families for mixed mode")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for curve and onset selection")
    parser.add_argument("--no_bdd_residual", action="store_true",
                        help="Exclude bdd_residual column from output")
    parser.add_argument("--no_load_pct", action="store_true",
                        help="Exclude load_pct column from output")
    parser.add_argument("--verify_impact", action="store_true", default=True,
                        help="Verify recipe impact before generating attacks")
    parser.add_argument("--no_verify_impact", action="store_false", dest="verify_impact",
                        help="Disable recipe impact verification")
    parser.add_argument("--min_impact", type=float, default=0.0,
                        help="Warn or skip recipes below this impact score")
    parser.add_argument("--skip_low_impact", action="store_true",
                        help="Skip recipes below --min_impact")
    args = parser.parse_args()

    print(f"IDS Dataset Generator")
    print(f"  KB: {args.kb}")
    print(f"  Output: {args.output}")
    print(
        f"  Days: {args.days}, Onsets: {args.onsets}, BDD Mode: {args.bdd_mode}, "
        f"Onset Mode: {args.onset_mode}, Curve Mode: {args.curve_mode}"
    )
    print()

    generate_dataset(
        kb_path=args.kb,
        output_path=args.output,
        n_days=args.days,
        onset_variants=args.onsets,
        bdd_mode=args.bdd_mode,
        onset_mode=args.onset_mode,
        curve_mode=args.curve_mode,
        curve_family=args.curve_family.lower(),
        curve_families=parse_families(args.curve_families),
        seed=args.seed,
        include_bdd_residual=not args.no_bdd_residual,
        include_load_pct=not args.no_load_pct,
        verify_impact=args.verify_impact,
        min_impact=args.min_impact,
        skip_low_impact=args.skip_low_impact,
    )

