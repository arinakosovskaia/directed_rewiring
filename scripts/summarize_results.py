"""CLI entry point for aggregating experiment outputs into paper tables."""

import argparse
import json
import re
from pathlib import Path
from typing import Iterable, List

import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from chain_rewire.summary import (
    aggregate_curve_metrics,
    aggregate_critical_depths,
    aggregate_depth_rows,
    align_mechanism_rows,
    load_experiment_rows,
    load_stage0_rows,
    mechanism_ranking_rows,
    mechanism_summary_stats,
    write_csv,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize experiment CSVs and stage-0 analytics.")
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/summary"))
    parser.add_argument("--threshold", type=float, default=0.9)
    parser.add_argument("--fixed-depths", type=int, nargs="+", default=[2, 3, 4, 6, 8, 10, 12])
    return parser.parse_args()


def _canonical_name(path: Path) -> str:
    name = re.sub(r"\(\d+\)(?=\.[^.]+$)", "", path.name)
    return name


def _priority(path: Path) -> tuple:
    name = path.name
    return (
        0 if re.search(r"\(\d+\)(?=\.[^.]+$)", name) else 1,
        path.stat().st_mtime,
    )


def _existing_files(directories: Iterable[Path], suffix: str, recursive: bool = False) -> List[Path]:
    selected = {}
    for directory in directories:
        if directory.exists():
            iterator = directory.rglob(f"*{suffix}") if recursive else directory.glob(f"*{suffix}")
            for path in sorted(iterator):
                key = str(path.parent / _canonical_name(path))
                incumbent = selected.get(key)
                if incumbent is None or _priority(path) > _priority(incumbent):
                    selected[key] = path
    return sorted(selected.values())


def main() -> None:
    args = parse_args()
    csv_dirs = [
        args.results_dir,
        args.results_dir / "main_backward",
        args.results_dir / "forward_control",
        args.results_dir / "k_sweep_backward",
        args.results_dir / "span_ablation_main",
        args.results_dir / "span_ablation_forward",
    ]
    csv_recursive_dirs = [
        args.results_dir / "clique_size",
        args.results_dir / "horizon_sweep",
    ]
    stage0_dir = args.results_dir / "stage0"
    stage0_span_dir = args.results_dir / "stage0_span"
    stage0_recursive_dirs = [
        args.results_dir / "clique_size",
        args.results_dir / "horizon_sweep",
    ]

    csv_paths = _existing_files(csv_dirs, ".csv") + _existing_files(csv_recursive_dirs, ".csv", recursive=True)
    if not csv_paths:
        raise FileNotFoundError(f"No experiment CSVs found under {args.results_dir}.")
    experiment_rows = load_experiment_rows(csv_paths)
    depth_rows = aggregate_depth_rows(experiment_rows)
    critical_rows = aggregate_critical_depths(depth_rows, threshold=args.threshold)
    curve_rows = aggregate_curve_metrics(depth_rows, fixed_depths=args.fixed_depths)

    stage0_paths = _existing_files([stage0_dir, stage0_span_dir], ".json") + _existing_files(stage0_recursive_dirs, ".json", recursive=True)
    stage0_rows = load_stage0_rows(stage0_paths)
    aligned_rows = align_mechanism_rows(critical_rows, stage0_rows)
    ranking_rows = mechanism_ranking_rows(aligned_rows)
    stats = mechanism_summary_stats(aligned_rows)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.output_dir / "depth_summary.csv", depth_rows)
    write_csv(args.output_dir / "critical_depths.csv", critical_rows)
    write_csv(args.output_dir / "curve_summary.csv", curve_rows)
    write_csv(args.output_dir / "analytical_summary.csv", stage0_rows)
    write_csv(args.output_dir / "mechanism_alignment.csv", aligned_rows)
    write_csv(args.output_dir / "mechanism_rankings.csv", ranking_rows)
    (args.output_dir / "summary_stats.json").write_text(json.dumps(stats, indent=2))
    print(f"Wrote summaries to {args.output_dir}")


if __name__ == "__main__":
    main()
