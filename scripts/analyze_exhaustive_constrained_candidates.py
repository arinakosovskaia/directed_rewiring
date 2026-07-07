"""Exhaustively analyze restricted shortcut sets on the quotient chain."""

import argparse
import csv
import json
import math
import sys
from itertools import combinations
from pathlib import Path
from typing import Iterable, List, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from chain_rewire.analytics import (
    calibrate_tau_from_signal,
    directed_shortest_paths,
    finite_depth_signal,
    linear_critical_depth,
    mean_first_passage_time,
)
from chain_rewire.experiment import select_shortcuts
from chain_rewire.graph import ChainConfig, Shortcut, backward_candidates, build_quotient_chain


def _format_shortcuts(shortcuts: Iterable[Shortcut]) -> str:
    return ";".join(f"{src}->{dst}" for src, dst in shortcuts)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--num-cliques", type=int, required=True)
    parser.add_argument("--clique-size", type=int, default=50)
    parser.add_argument("--forward-edges", type=int, required=True)
    parser.add_argument("--backward-edges", type=int, default=1)
    parser.add_argument("--span-limit", type=int, required=True)
    parser.add_argument("--budget-blocks", type=int, required=True)
    parser.add_argument("--finite-depth-l0", type=int, default=6)
    parser.add_argument("--tau-depth", type=int, default=6)
    parser.add_argument("--output-csv", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    args = parser.parse_args()

    config = ChainConfig(
        num_cliques=args.num_cliques,
        clique_size=args.clique_size,
        forward_edges=args.forward_edges,
        backward_edges=args.backward_edges,
    )
    start = config.num_cliques - 1
    target = 0
    candidates = backward_candidates(config, span_limit=args.span_limit)
    if args.budget_blocks > len(candidates):
        raise ValueError("budget exceeds number of admissible candidates")

    base_transition = build_quotient_chain(config)
    tau = calibrate_tau_from_signal(base_transition, start, target, args.tau_depth)
    base_linear_depth = linear_critical_depth(
        base_transition,
        start,
        target,
        tau,
        max_depth=max(64, 4 * config.num_cliques),
    )
    base_mfpt = mean_first_passage_time(base_transition, start, target)
    base_fd_signal = finite_depth_signal(base_transition, start, target, args.finite_depth_l0)
    base_distance = directed_shortest_paths(base_transition)[start, target]

    rows = []
    for shortcut_set in combinations(candidates, args.budget_blocks):
        transition = build_quotient_chain(config, list(shortcut_set))
        linear_depth = linear_critical_depth(
            transition,
            start,
            target,
            tau,
            max_depth=max(64, 4 * config.num_cliques),
        )
        delta_mfpt = base_mfpt - mean_first_passage_time(transition, start, target)
        fd_gain = finite_depth_signal(transition, start, target, args.finite_depth_l0) - base_fd_signal
        sp_gain = base_distance - directed_shortest_paths(transition)[start, target]
        rows.append(
            {
                "shortcuts": list(shortcut_set),
                "linear_critical_depth": linear_depth,
                "delta_mfpt": delta_mfpt,
                "finite_depth_gain": fd_gain,
                "shortest_path_gain": sp_gain,
            }
        )

    min_linear_depth = min(
        row["linear_critical_depth"]
        for row in rows
        if row["linear_critical_depth"] is not None
    )
    max_delta_mfpt = max(row["delta_mfpt"] for row in rows)
    max_fd_gain = max(row["finite_depth_gain"] for row in rows)

    selections = {}
    by_shortcuts = {frozenset(row["shortcuts"]): row for row in rows}
    for method in ["generic", "shortest_path", "finite_depth", "mfpt"]:
        picked = select_shortcuts(
            config=config,
            method=method,
            budget_blocks=args.budget_blocks,
            finite_depth_L0=args.finite_depth_l0,
            rewiring_task="backward",
            span_limit=args.span_limit,
        ).shortcuts
        selections[method] = {
            "shortcuts": picked,
            "metrics": by_shortcuts[frozenset(picked)],
        }

    sorted_rows = sorted(
        rows,
        key=lambda row: (
            math.inf if row["linear_critical_depth"] is None else row["linear_critical_depth"],
            -row["finite_depth_gain"],
            -row["delta_mfpt"],
            _format_shortcuts(row["shortcuts"]),
        ),
    )

    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.output_csv.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "shortcuts",
                "linear_critical_depth",
                "delta_mfpt",
                "finite_depth_gain",
                "shortest_path_gain",
            ],
        )
        writer.writeheader()
        for row in sorted_rows:
            writer.writerow(
                {
                    "shortcuts": _format_shortcuts(row["shortcuts"]),
                    "linear_critical_depth": row["linear_critical_depth"],
                    "delta_mfpt": row["delta_mfpt"],
                    "finite_depth_gain": row["finite_depth_gain"],
                    "shortest_path_gain": row["shortest_path_gain"],
                }
            )

    summary = {
        "config": {
            "num_cliques": args.num_cliques,
            "clique_size": args.clique_size,
            "forward_edges": args.forward_edges,
            "backward_edges": args.backward_edges,
            "span_limit": args.span_limit,
            "budget_blocks": args.budget_blocks,
            "finite_depth_l0": args.finite_depth_l0,
            "tau_depth": args.tau_depth,
        },
        "num_candidates": len(candidates),
        "num_sets": len(rows),
        "base_linear_critical_depth": base_linear_depth,
        "tau": tau,
        "best_values": {
            "min_linear_critical_depth": min_linear_depth,
            "max_delta_mfpt": max_delta_mfpt,
            "max_finite_depth_gain": max_fd_gain,
        },
        "argmins_and_argmaxes": {
            "linear_critical_depth": [
                _format_shortcuts(row["shortcuts"])
                for row in rows
                if row["linear_critical_depth"] == min_linear_depth
            ],
            "delta_mfpt": [
                _format_shortcuts(row["shortcuts"])
                for row in rows
                if abs(row["delta_mfpt"] - max_delta_mfpt) < 1e-15
            ],
            "finite_depth_gain": [
                _format_shortcuts(row["shortcuts"])
                for row in rows
                if abs(row["finite_depth_gain"] - max_fd_gain) < 1e-18
            ],
        },
        "method_selections": {
            method: {
                "shortcuts": _format_shortcuts(payload["shortcuts"]),
                "linear_critical_depth": payload["metrics"]["linear_critical_depth"],
                "delta_mfpt": payload["metrics"]["delta_mfpt"],
                "finite_depth_gain": payload["metrics"]["finite_depth_gain"],
                "shortest_path_gain": payload["metrics"]["shortest_path_gain"],
            }
            for method, payload in selections.items()
        },
    }

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    with args.output_json.open("w") as handle:
        json.dump(summary, handle, indent=2)


if __name__ == "__main__":
    main()
