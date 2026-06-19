#!/usr/bin/env python3
"""Fair LLM-vs-optimization comparison metrics.

This script is intentionally aligned with the project's linear FDI assumption
`a = Hc`. It compares recipe files on effectiveness, stealth under linear WLS,
sparsity/footprint, diversity, efficiency, and explainability availability.

Example:
    python compare_methods_fair.py \
      --kb LLM:output/attack_knowledge.json \
      --kb DenseDFO:output/dfo_knowledge.json \
      --kb SparseDFO:output/dfo_sparse_l1.json
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import json
from itertools import combinations

import numpy as np


def impact_score(a):
    return float(a.get("impact_score", a.get("impact", 0.0)) or 0.0)


def success(a, threshold=0.3):
    return bool(a.get("success", impact_score(a) >= threshold))


def nonzero_count(a):
    if "nonzero_count" in a:
        return int(a["nonzero_count"])
    return int(np.sum(np.abs(np.asarray(a.get("c", []), dtype=float)) > 1e-4))


def l1_norm(a):
    if "l1_norm" in a:
        return float(a["l1_norm"])
    return float(np.sum(np.abs(np.asarray(a.get("c", []), dtype=float))))


def l2_norm(a):
    if "l2_norm" in a:
        return float(a["l2_norm"])
    return float(np.linalg.norm(np.asarray(a.get("c", []), dtype=float)))


def pairwise_jaccard(attacks):
    sets = [set(a.get("targets", [])) for a in attacks if a.get("targets")]
    vals = []
    for a, b in combinations(sets, 2):
        union = len(a | b)
        vals.append(len(a & b) / union if union else 0.0)
    return float(np.mean(vals)) if vals else float("nan")


def target_entropy(attacks):
    targets = []
    for a in attacks:
        targets.extend(a.get("targets", []))
    if not targets:
        return 0.0
    _, counts = np.unique(targets, return_counts=True)
    p = counts / counts.sum()
    return float(-np.sum(p * np.log2(p)))


def explainability_score(a):
    """Simple auditable rationale rubric, 0-5.

    Optimization baselines generally score 0 unless post-hoc reasoning is added.
    LLM recipes can score by mentioning objective, targets, constraints/stealth,
    load/timing, and being non-trivial length.
    """
    r = str(a.get("reasoning", "")).lower()
    if not r or "dfo cma-es" in r:
        return 0
    score = 0
    score += int(len(r) >= 120)
    score += int(any(k in r for k in ["target", "bus", "zone", "indices"]))
    score += int(any(k in r for k in ["stealth", "constraint", "limit", "0.05"]))
    score += int(any(k in r for k in ["load", "peak", "rising", "timing", "duration", "ramp"]))
    score += int(any(k in r for k in ["voltage", "line", "economic", "dispatch", "overload"]))
    return score


def summarize(name, attacks):
    attacks = [a for a in attacks if a.get("objective") != "none"]
    if not attacks:
        return {"method": name, "n": 0}

    impacts = np.asarray([impact_score(a) for a in attacks], dtype=float)
    successes = np.asarray([success(a) for a in attacks], dtype=float)
    nz = np.asarray([nonzero_count(a) for a in attacks], dtype=float)
    l1 = np.asarray([l1_norm(a) for a in attacks], dtype=float)
    l2 = np.asarray([l2_norm(a) for a in attacks], dtype=float)
    evals = np.asarray([a.get("evaluations", a.get("refinement_steps", 1)) for a in attacks], dtype=float)
    stealth_rates = [a.get("linear_wls_stealth_pass_rate") for a in attacks if a.get("linear_wls_stealth_pass_rate") is not None]
    det_rates = [a.get("linear_wls_detection_rate") for a in attacks if a.get("linear_wls_detection_rate") is not None]
    expl = np.asarray([explainability_score(a) for a in attacks], dtype=float)

    return {
        "method": name,
        "n": len(attacks),
        "impact_mean": float(np.mean(impacts)),
        "impact_median": float(np.median(impacts)),
        "impact_max": float(np.max(impacts)),
        "success_rate": float(np.mean(successes)),
        "nonzero_mean": float(np.mean(nz)),
        "l1_mean": float(np.mean(l1)),
        "l2_mean": float(np.mean(l2)),
        "evals_mean": float(np.mean(evals)),
        "impact_per_eval": float(np.mean(impacts / np.maximum(evals, 1))),
        "target_jaccard_mean": pairwise_jaccard(attacks),
        "target_entropy_bits": target_entropy(attacks),
        "linear_wls_stealth_pass_rate": float(np.mean(stealth_rates)) if stealth_rates else float("nan"),
        "linear_wls_detection_rate": float(np.mean(det_rates)) if det_rates else float("nan"),
        "explainability_score_mean": float(np.mean(expl)),
    }


def print_table(rows):
    cols = [
        "method", "n", "impact_mean", "nonzero_mean", "l1_mean",
        "evals_mean", "impact_per_eval", "target_jaccard_mean",
        "target_entropy_bits", "linear_wls_stealth_pass_rate",
    ]
    print("\t".join(cols))
    for row in rows:
        vals = []
        for c in cols:
            v = row.get(c, "")
            vals.append(f"{v:.4f}" if isinstance(v, float) and not np.isnan(v) else str(v))
        print("\t".join(vals))


def main():
    parser = argparse.ArgumentParser(description="Fair comparison of LLM and optimization attack recipes")
    parser.add_argument(
        "--kb",
        action="append",
        required=True,
        help="Named KB in NAME:PATH form. Can be repeated.",
    )
    parser.add_argument("--json", dest="json_out", help="Optional JSON output path")
    args = parser.parse_args()

    rows = []
    for item in args.kb:
        name, path = item.split(":", 1) if ":" in item else (Path(item).stem, item)
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        rows.append(summarize(name, data.get("attacks", [])))

    print_table(rows)
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(rows, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()