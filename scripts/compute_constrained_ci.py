"""Compute bootstrap confidence intervals for the main constrained setting."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np


def _trapezoid_auc(values: np.ndarray, depths: np.ndarray) -> float:
    trapezoid = getattr(np, "trapezoid", None)
    if trapezoid is not None:
        return float(trapezoid(values, depths))
    return float(np.trapz(values, depths))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--summary-output", type=Path, required=True)
    parser.add_argument("--pairwise-output", type=Path, required=True)
    parser.add_argument("--num-bootstrap", type=int, default=10000)
    parser.add_argument("--threshold", type=float, default=0.9)
    return parser.parse_args()


def _bootstrap_ci(values: np.ndarray, num_bootstrap: int) -> Tuple[float, float]:
    rng = np.random.RandomState(0)
    n = len(values)
    samples = np.empty(num_bootstrap, dtype=np.float64)
    for idx in range(num_bootstrap):
        draw = values[rng.randint(0, n, size=n)]
        samples[idx] = float(np.mean(draw))
    return float(np.quantile(samples, 0.025)), float(np.quantile(samples, 0.975))


def main() -> None:
    args = parse_args()
    rows = list(csv.DictReader(args.input.open()))

    by_method_budget_seed: Dict[Tuple[str, int, int], Dict[int, float]] = defaultdict(dict)
    for row in rows:
        method = row["method"]
        budget = int(row["budget_blocks"])
        seed = int(row["seed"])
        depth = int(row["depth"])
        by_method_budget_seed[(method, budget, seed)][depth] = float(row["accuracy"])

    summary_rows: List[Dict[str, object]] = []
    auc_by_method_budget_seed: Dict[Tuple[str, int], Dict[int, float]] = defaultdict(dict)

    for (method, budget, seed), depth_map in sorted(by_method_budget_seed.items()):
        depths = np.asarray(sorted(depth_map), dtype=np.float64)
        accs = np.asarray([depth_map[int(depth)] for depth in depths], dtype=np.float64)
        auc = _trapezoid_auc(accs, depths)
        auc_by_method_budget_seed[(method, budget)][seed] = auc

    grouped: Dict[Tuple[str, int], List[int]] = defaultdict(list)
    for method, budget in auc_by_method_budget_seed:
        grouped[(method, budget)] = sorted(auc_by_method_budget_seed[(method, budget)])

    for (method, budget), seeds in sorted(grouped.items()):
        auc_values = np.asarray([auc_by_method_budget_seed[(method, budget)][seed] for seed in seeds], dtype=np.float64)
        auc_low, auc_high = _bootstrap_ci(auc_values, args.num_bootstrap)

        acc4 = np.asarray(
            [by_method_budget_seed[(method, budget, seed)].get(4, np.nan) for seed in seeds],
            dtype=np.float64,
        )
        acc6 = np.asarray(
            [by_method_budget_seed[(method, budget, seed)].get(6, np.nan) for seed in seeds],
            dtype=np.float64,
        )
        acc4_low, acc4_high = _bootstrap_ci(acc4[~np.isnan(acc4)], args.num_bootstrap)
        acc6_low, acc6_high = _bootstrap_ci(acc6[~np.isnan(acc6)], args.num_bootstrap)

        mean_by_depth: Dict[int, float] = {}
        for depth in sorted({depth for depth_map in by_method_budget_seed.values() for depth in depth_map}):
            vals = [
                by_method_budget_seed[(method, budget, seed)][depth]
                for seed in seeds
                if depth in by_method_budget_seed[(method, budget, seed)]
            ]
            if vals:
                mean_by_depth[depth] = float(np.mean(vals))

        critical_label = f">{max(mean_by_depth)}"
        for depth in sorted(mean_by_depth):
            if mean_by_depth[depth] >= args.threshold:
                critical_label = str(depth)
                break

        summary_rows.append(
            {
                "budget": budget,
                "method": method,
                "num_seeds": len(seeds),
                "critical_depth_label": critical_label,
                "auc_mean": float(np.mean(auc_values)),
                "auc_ci_low": auc_low,
                "auc_ci_high": auc_high,
                "acc_at_4_mean": float(np.mean(acc4)),
                "acc_at_4_ci_low": acc4_low,
                "acc_at_4_ci_high": acc4_high,
                "acc_at_6_mean": float(np.mean(acc6)),
                "acc_at_6_ci_low": acc6_low,
                "acc_at_6_ci_high": acc6_high,
            }
        )

    pairwise_rows: List[Dict[str, object]] = []
    methods = sorted({method for method, _ in grouped})
    budgets = sorted({budget for _, budget in grouped})
    for budget in budgets:
        available_methods = [method for method in methods if (method, budget) in auc_by_method_budget_seed]
        for idx, method_a in enumerate(available_methods):
            for method_b in available_methods[idx + 1:]:
                common_seeds = sorted(
                    set(auc_by_method_budget_seed[(method_a, budget)]).intersection(
                        auc_by_method_budget_seed[(method_b, budget)]
                    )
                )
                if not common_seeds:
                    continue
                diffs = np.asarray(
                    [
                        auc_by_method_budget_seed[(method_a, budget)][seed]
                        - auc_by_method_budget_seed[(method_b, budget)][seed]
                        for seed in common_seeds
                    ],
                    dtype=np.float64,
                )
                low, high = _bootstrap_ci(diffs, args.num_bootstrap)
                pairwise_rows.append(
                    {
                        "budget": budget,
                        "method_a": method_a,
                        "method_b": method_b,
                        "num_paired_seeds": len(common_seeds),
                        "delta_auc_mean": float(np.mean(diffs)),
                        "delta_auc_ci_low": low,
                        "delta_auc_ci_high": high,
                    }
                )

    args.summary_output.parent.mkdir(parents=True, exist_ok=True)
    with args.summary_output.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    with args.pairwise_output.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(pairwise_rows[0].keys()))
        writer.writeheader()
        writer.writerows(pairwise_rows)

    print(f"Wrote {args.summary_output}")
    print(f"Wrote {args.pairwise_output}")


if __name__ == "__main__":
    main()
