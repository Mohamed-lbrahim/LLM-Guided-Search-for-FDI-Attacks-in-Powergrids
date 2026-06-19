#!/usr/bin/env python3
"""Run the LLM-agent ablation study sweep.

This script executes each ablation mode with identical experiment settings and
writes one knowledge-base file per mode. It can also call
compare_llm_ablations.py at the end to generate JSON/CSV/LaTeX summaries.

Example:
    python3 run_llm_ablations.py --attacks 3 --zones 3 --seed 42 --overwrite
"""

import argparse
import os
import subprocess
import sys
from pathlib import Path
from typing import List

from core.fdi_ablation import ABLATION_MODES
from core.fdi_config import OBJECTIVES


DEFAULT_MODES = ["one_shot", "zero_kb", "no_constraints"]


def output_path(output_dir: Path, prefix: str, mode: str) -> Path:
    return output_dir / f"{prefix}_{mode}.json"


def build_agent_command(args: argparse.Namespace, mode: str, kb_path: Path) -> List[str]:
    cmd = [
        sys.executable,
        "stealth_fdi_agent.py",
        "--ablation",
        mode,
        "--kb-output",
        str(kb_path),
        "--attacks",
        str(args.attacks),
        "--zones",
        str(args.zones),
        "--sim-time",
        args.sim_time,
    ]
    if args.objectives:
        cmd.extend(["--objectives", *args.objectives])
    if args.api_key:
        cmd.extend(["--api-key", args.api_key])
    if args.seed is not None:
        cmd.extend(["--seed", str(args.seed)])
    return cmd


def build_compare_command(args: argparse.Namespace, outputs: List[tuple]) -> List[str]:
    cmd = [sys.executable, "metrics_comparison/compare_llm_ablations.py"]
    for mode, path in outputs:
        cmd.extend(["--kb", f"{mode}:{path}"])
    if args.compare_json:
        cmd.extend(["--json", args.compare_json])
    if args.compare_csv:
        cmd.extend(["--csv", args.compare_csv])
    if args.compare_tex:
        cmd.extend(["--tex", args.compare_tex])
    if args.include_recommended:
        cmd.append("--include-recommended")
    return cmd


def run_command(cmd: List[str], dry_run: bool) -> None:
    printable = " ".join(cmd)
    print(f"\n$ {printable}", flush=True)
    if dry_run:
        return
    subprocess.run(cmd, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run LLM-agent ablation studies.")
    parser.add_argument("--modes", nargs="+", choices=sorted(ABLATION_MODES), default=DEFAULT_MODES)
    parser.add_argument("--objectives", nargs="+", choices=OBJECTIVES, default=OBJECTIVES)
    parser.add_argument("--attacks", type=int, default=3)
    parser.add_argument("--zones", type=int, default=3)
    parser.add_argument("--api-key", type=str, default=None)
    parser.add_argument("--sim-time", type=str, default="2023-03-24 10:00:00")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts"))
    parser.add_argument("--prefix", default="attack_knowledge")
    parser.add_argument("--overwrite", action="store_true",
                        help="Delete an existing mode output before running it.")
    parser.add_argument("--resume", action="store_true",
                        help="Allow an existing mode output to be reused/continued.")
    parser.add_argument("--dry-run", action="store_true", help="Print commands without executing them.")
    parser.add_argument("--skip-compare", action="store_true", help="Do not run compare_llm_ablations.py after the sweep.")
    parser.add_argument("--include-recommended", action="store_true",
                        help="Include success rate, evaluator calls, and target Jaccard in comparison output.")
    parser.add_argument("--compare-json", default="artifacts/llm_ablation_comparison.json")
    parser.add_argument("--compare-csv", default="artifacts/llm_ablation_comparison.csv")
    parser.add_argument("--compare-tex", default="docs/llm_ablation_comparison.tex")
    args = parser.parse_args()

    if args.overwrite and args.resume:
        raise SystemExit("--overwrite and --resume are mutually exclusive")

    os.environ.setdefault("NUMBA_DISABLE_JIT", "1")
    os.environ.setdefault("PANDAPOWER_Numba", "False")
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    outputs = []
    for mode in args.modes:
        path = output_path(args.output_dir, args.prefix, mode)
        outputs.append((mode, path))

        if path.exists() and args.overwrite:
            if args.dry_run:
                print(f"would remove existing {path}")
            else:
                path.unlink()
        elif path.exists() and not args.resume:
            raise SystemExit(
                f"{path} already exists. Use --overwrite for a clean rerun or --resume to continue it."
            )

        run_command(build_agent_command(args, mode, path), dry_run=args.dry_run)

    if not args.skip_compare:
        run_command(build_compare_command(args, outputs), dry_run=args.dry_run)

    print("\nAblation sweep complete." if not args.dry_run else "\nDry run complete.")


if __name__ == "__main__":
    main()
