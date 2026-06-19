#!/usr/bin/env python3
"""Compare LLM-agent ablation recipe files.

The default output mirrors the experiment draft table:
scenarios, mean impact, sparsity, and target entropy.

Example:
    python compare_llm_ablations.py \
      --kb OneShot:output/attack_knowledge_one_shot.json \
      --kb ZeroKB:output/attack_knowledge_zero_kb.json \
      --kb NoConstraints:output/attack_knowledge_no_constraints.json \
      --tex output/llm_ablation_comparison.tex
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import csv
import json
import math
import os
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import numpy as np

from compare_methods_fair import impact_score, nonzero_count, pairwise_jaccard, success, target_entropy


def load_attacks(path: Path) -> List[dict]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, list):
        attacks = data
    elif "attacks" in data:
        attacks = data["attacks"]
    elif "successes" in data:
        attacks = data["successes"]
    else:
        raise ValueError(f"{path} does not look like a knowledge-base JSON file")
    return [a for a in attacks if a.get("objective") != "none"]


def zone_state_sizes_from_grid() -> Dict[int, int]:
    """Return zone_id -> state dimension using the same zone logic as the agent."""
    try:
        os.environ.setdefault("NUMBA_DISABLE_JIT", "1")
        os.environ.setdefault("PANDAPOWER_Numba", "False")
        os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
        from core.fdi_grid import load_grid
        from core.grid_grapher import decompose_grid

        net = load_grid()
        slack_bus = net.ext_grid.bus.values[0]
        sizes = {}
        for zone in decompose_grid(net):
            n_zone = len(zone.buses)
            n_angles = sum(1 for bus in zone.buses if bus != slack_bus)
            sizes[int(zone.zone_id)] = int(n_angles + n_zone)
        return sizes
    except Exception as exc:
        print(f"warning: could not derive zone sizes from grid ({exc}); falling back to recipe dimensions")
        return {}


def infer_zone_sizes(attacks_by_method: Dict[str, List[dict]], grid_sizes: Dict[int, int]) -> Dict[int, int]:
    sizes = dict(grid_sizes)
    for attacks in attacks_by_method.values():
        for attack in attacks:
            zone_id = attack.get("zone_id")
            if zone_id is None:
                continue
            try:
                zone_id = int(zone_id)
            except (TypeError, ValueError):
                continue
            if zone_id in sizes:
                continue

            c_len = len(attack.get("c", []) or [])
            targets = attack.get("targets", []) or []
            target_dim = max([int(t) for t in targets], default=-1) + 1 if targets else 0
            explicit = attack.get("zone_state_size", attack.get("state_size", attack.get("zone_dim")))
            candidates = [c_len, target_dim, int(explicit) if explicit else 0]
            sizes[zone_id] = max(sizes.get(zone_id, 0), max(candidates))
    return sizes


def sparsity(attack: dict, zone_sizes: Dict[int, int]) -> float:
    """Paper definition: 1 - active state variables / zone state dimension."""
    active = nonzero_count(attack)
    zone_id = attack.get("zone_id")
    try:
        zone_dim = zone_sizes.get(int(zone_id)) if zone_id is not None else None
    except (TypeError, ValueError):
        zone_dim = None
    if not zone_dim:
        zone_dim = max(len(attack.get("c", []) or []), active, 1)
    return float(np.clip(1.0 - (active / max(zone_dim, 1)), 0.0, 1.0))


def summarize(name: str, attacks: List[dict], zone_sizes: Dict[int, int]) -> dict:
    if not attacks:
        return {
            "method": name,
            "n": 0,
            "impact_mean": float("nan"),
            "impact_std": float("nan"),
            "sparsity_mean": float("nan"),
            "target_entropy_bits": 0.0,
            "effective_target_count": 0.0,
        }

    impacts = np.asarray([impact_score(a) for a in attacks], dtype=float)
    sparsities = np.asarray([sparsity(a, zone_sizes) for a in attacks], dtype=float)
    entropy = target_entropy(attacks)
    evals = np.asarray([a.get("evaluations", a.get("refinement_steps", 1)) for a in attacks], dtype=float)

    return {
        "method": name,
        "n": len(attacks),
        "impact_mean": float(np.mean(impacts)),
        "impact_std": float(np.std(impacts)),
        "sparsity_mean": float(np.mean(sparsities)),
        "target_entropy_bits": float(entropy),
        "effective_target_count": float(2 ** entropy) if entropy > 0 else 0.0,
        "success_rate": float(np.mean([success(a) for a in attacks])),
        "evals_mean": float(np.mean(evals)),
        "target_jaccard_mean": pairwise_jaccard(attacks),
    }


def fmt_float(value: float, digits: int = 3) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "nan"
    return f"{value:.{digits}f}"


def print_table(rows: Iterable[dict], include_recommended: bool = False) -> None:
    cols = ["method", "n", "impact", "sparsity", "entropy"]
    if include_recommended:
        cols.extend(["success_rate", "evals_mean", "target_jaccard_mean"])
    print("\t".join(cols))
    for row in rows:
        vals = [
            row["method"],
            str(row["n"]),
            f"{row['impact_mean']:.3f} +/- {row['impact_std']:.3f}",
            f"{row['sparsity_mean'] * 100:.1f}%",
            f"{row['target_entropy_bits']:.3f} bits (~{row['effective_target_count']:.0f} targets)",
        ]
        if include_recommended:
            vals.extend([
                f"{row['success_rate'] * 100:.1f}%",
                fmt_float(row["evals_mean"], 1),
                fmt_float(row["target_jaccard_mean"], 3),
            ])
        print("\t".join(vals))


def write_csv(rows: Iterable[dict], path: Path) -> None:
    rows = list(rows)
    fieldnames = [
        "method",
        "n",
        "impact_mean",
        "impact_std",
        "sparsity_mean",
        "target_entropy_bits",
        "effective_target_count",
        "success_rate",
        "evals_mean",
        "target_jaccard_mean",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k) for k in fieldnames})


def latex_escape(text: str) -> str:
    replacements = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
    }
    return "".join(replacements.get(ch, ch) for ch in text)


def write_latex(rows: Iterable[dict], path: Path, caption: str, label: str) -> None:
    lines = [
        r"\begin{table}[!t]",
        r"\centering",
        rf"\caption{{{latex_escape(caption)}}}",
        rf"\label{{{label}}}",
        "",
        r"\small",
        r"\setlength{\tabcolsep}{4.5pt}",
        r"\renewcommand{\arraystretch}{1.1}",
        "",
        r"\begin{tabular}{lcccc}",
        r"\toprule",
        r"\textbf{Ablation} & \textbf{Scenarios ($n$)} & \textbf{Mean Impact} & \textbf{Sparsity} & \textbf{Target Entropy} \\",
        r"\midrule",
    ]
    for row in rows:
        method = latex_escape(row["method"])
        impact = rf"${row['impact_mean']:.3f} \pm {row['impact_std']:.3f}$"
        sparsity_text = rf"${row['sparsity_mean'] * 100:.1f}\%$"
        entropy_text = rf"${row['target_entropy_bits']:.3f}$ bits ($\approx {row['effective_target_count']:.0f}$ targets)"
        lines.append(
            f"{method} & {row['n']} & {impact} & {sparsity_text} & {entropy_text} \\\\"
        )
    lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        "",
        r"\end{table}",
        "",
    ])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare LLM-agent ablations using the experiment-table metrics."
    )
    parser.add_argument(
        "--kb",
        action="append",
        required=True,
        help="Named KB in NAME:PATH form. Can be repeated.",
    )
    parser.add_argument("--json", dest="json_out", help="Optional JSON output path")
    parser.add_argument("--csv", dest="csv_out", help="Optional CSV output path")
    parser.add_argument("--tex", dest="tex_out", help="Optional LaTeX table output path")
    parser.add_argument(
        "--no-grid-zone-sizes",
        action="store_true",
        help="Do not import the grid; infer zone dimensions from the recipe files only.",
    )
    parser.add_argument(
        "--include-recommended",
        action="store_true",
        help="Also print success rate, mean evaluator calls, and target Jaccard overlap.",
    )
    parser.add_argument(
        "--caption",
        default=(
            "LLM-agent ablation comparison in terms of physical impact, sparsity, "
            "and target-distribution entropy."
        ),
        help="Caption used for --tex output.",
    )
    parser.add_argument("--label", default="tab:llm_ablation_comparison", help="LaTeX label for --tex output.")
    args = parser.parse_args()

    attacks_by_method = {}
    for item in args.kb:
        name, raw_path = item.split(":", 1) if ":" in item else (Path(item).stem, item)
        attacks_by_method[name] = load_attacks(Path(raw_path))

    grid_sizes = {} if args.no_grid_zone_sizes else zone_state_sizes_from_grid()
    zone_sizes = infer_zone_sizes(attacks_by_method, grid_sizes)
    rows = [summarize(name, attacks, zone_sizes) for name, attacks in attacks_by_method.items()]

    print_table(rows, include_recommended=args.include_recommended)

    if args.json_out:
        Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json_out).write_text(json.dumps(rows, indent=2), encoding="utf-8")
    if args.csv_out:
        write_csv(rows, Path(args.csv_out))
    if args.tex_out:
        write_latex(rows, Path(args.tex_out), args.caption, args.label)


if __name__ == "__main__":
    main()
