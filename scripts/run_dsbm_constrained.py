"""Run constrained dSBM experiments with explicit train and graph seeds."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev
from typing import Dict, List, Sequence, Tuple
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from chain_rewire.analytics import (
    directed_shortest_paths,
    finite_depth_signal,
    global_connectivity_score,
    mean_first_passage_time,
)
from chain_rewire.experiment import make_balanced_binary_dataset
from chain_rewire.graph import (
    DSBMConfig,
    GraphData,
    Shortcut,
    approximate_quotient_chain,
    build_dsbm_graph,
    dsbm_backward_candidates,
)
from chain_rewire.model import DirectedReLUGNN, TrainingConfig


def _trapezoid_auc(values: np.ndarray, depths: np.ndarray) -> float:
    trapezoid = getattr(np, "trapezoid", None)
    if trapezoid is not None:
        return float(trapezoid(values, depths))
    return float(np.trapz(values, depths))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--num-blocks", type=int, default=6)
    parser.add_argument("--block-size", type=int, default=50)
    parser.add_argument("--p-within", type=float, default=0.6)
    parser.add_argument("--p-forward", type=float, default=0.25)
    parser.add_argument("--p-backward", type=float, default=0.05)
    parser.add_argument("--methods", nargs="+", default=["none", "generic", "mfpt", "finite_depth", "shortest_path"])
    parser.add_argument("--budgets", type=int, nargs="+", default=[2, 4])
    parser.add_argument("--span-limit", type=int, default=3)
    parser.add_argument("--depths", type=int, nargs="+", default=[1, 2, 3, 4, 6, 8, 10, 12])
    parser.add_argument("--graph-seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--train-seeds", type=int, nargs="+", default=list(range(10)))
    parser.add_argument("--finite-depth-l0", type=int, default=6)
    parser.add_argument("--epochs", type=int, default=250)
    parser.add_argument("--hidden-dim", type=int, default=8)
    parser.add_argument("--lr", type=float, default=0.05)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"], default="auto")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--summary-output", type=Path, required=True)
    return parser.parse_args()


def _score_dsbm_candidates(
    config: DSBMConfig,
    base_graph: GraphData,
    base_shortcuts: Sequence[Shortcut],
    candidates: Sequence[Shortcut],
    objective: str,
    task_start: int,
    task_target: int,
    depth: int,
    graph_seed: int,
) -> Dict[Shortcut, float]:
    base_chain = approximate_quotient_chain(base_graph)
    if objective == "mfpt":
        base_value = mean_first_passage_time(base_chain, task_start, task_target)
    elif objective == "shortest_path":
        base_value = directed_shortest_paths(base_chain)[task_start, task_target]
    elif objective == "generic":
        base_value = global_connectivity_score(base_chain)
    elif objective == "finite_depth":
        base_value = finite_depth_signal(base_chain, task_start, task_target, depth)
    else:
        raise ValueError(f"Unknown objective: {objective}")

    scores: Dict[Shortcut, float] = {}
    for candidate in candidates:
        rewired = build_dsbm_graph(
            config,
            seed=graph_seed,
            shortcuts=[*base_shortcuts, candidate],
        )
        rewired_chain = approximate_quotient_chain(rewired)
        if objective == "mfpt":
            scores[candidate] = base_value - mean_first_passage_time(
                rewired_chain,
                task_start,
                task_target,
            )
        elif objective == "shortest_path":
            scores[candidate] = base_value - directed_shortest_paths(rewired_chain)[
                task_start,
                task_target,
            ]
        elif objective == "generic":
            scores[candidate] = global_connectivity_score(rewired_chain) - base_value
        elif objective == "finite_depth":
            scores[candidate] = (
                finite_depth_signal(rewired_chain, task_start, task_target, depth)
                - base_value
            )
    return scores


def _greedy_select_dsbm_shortcuts(
    config: DSBMConfig,
    base_graph: GraphData,
    objective: str,
    budget: int,
    task_start: int,
    task_target: int,
    depth: int,
    graph_seed: int,
    span_limit: int,
) -> List[Shortcut]:
    remaining = dsbm_backward_candidates(config, span_limit=span_limit)
    selected: List[Shortcut] = []
    current_graph = base_graph
    for _ in range(min(budget, len(remaining))):
        scores = _score_dsbm_candidates(
            config=config,
            base_graph=current_graph,
            base_shortcuts=selected,
            candidates=remaining,
            objective=objective,
            task_start=task_start,
            task_target=task_target,
            depth=depth,
            graph_seed=graph_seed,
        )
        if not scores:
            break
        best_shortcut, _ = max(scores.items(), key=lambda item: (item[1], -item[0][0], -item[0][1]))
        selected.append(best_shortcut)
        remaining = [shortcut for shortcut in remaining if shortcut != best_shortcut]
        current_graph = build_dsbm_graph(config, seed=graph_seed, shortcuts=selected)
    return selected


def _train_and_evaluate(
    transition: np.ndarray,
    source_mask: np.ndarray,
    target_mask: np.ndarray,
    depth: int,
    seed: int,
    hidden_dim: int,
    epochs: int,
    lr: float,
    weight_decay: float,
    device: str,
) -> Tuple[float, str]:
    config = TrainingConfig(
        hidden_dim=hidden_dim,
        learning_rate=lr,
        epochs=epochs,
        weight_decay=weight_decay,
        seed=seed,
        device=device,
    )
    dataset = make_balanced_binary_dataset(64, transition.shape[0], source_mask)
    model = DirectedReLUGNN(config)
    model.fit(
        features=dataset["features"],
        labels=dataset["labels"],
        transition=transition,
        target_mask=target_mask,
        depth=depth,
    )
    probs = model.predict_proba(
        features=dataset["features"],
        transition=transition,
        target_mask=target_mask,
        depth=depth,
    )
    predictions = (probs >= 0.5).astype(np.float64)
    accuracy = float((predictions == dataset["labels"]).mean())
    return accuracy, model.device


def _critical_depth_label(rows: Sequence[Dict[str, object]], threshold: float = 0.9) -> str:
    by_depth = sorted(rows, key=lambda item: int(item["depth"]))
    for row in by_depth:
        if float(row["mean_acc"]) >= threshold:
            return str(int(row["depth"]))
    return f">{int(by_depth[-1]['depth'])}"


def _auc_over_depth(rows: Sequence[Dict[str, object]]) -> float:
    by_depth = sorted(rows, key=lambda item: int(item["depth"]))
    depths = np.asarray([int(row["depth"]) for row in by_depth], dtype=np.float64)
    accs = np.asarray([float(row["mean_acc"]) for row in by_depth], dtype=np.float64)
    return _trapezoid_auc(accs, depths)


def main() -> None:
    args = parse_args()
    config = DSBMConfig(
        num_blocks=args.num_blocks,
        block_size=args.block_size,
        p_within=args.p_within,
        p_forward=args.p_forward,
        p_backward=args.p_backward,
    )

    raw_rows: List[Dict[str, object]] = []

    for graph_seed in args.graph_seeds:
        base_graph = build_dsbm_graph(config, seed=graph_seed)
        source_mask = base_graph.clique_masks[-1]
        target_mask = base_graph.clique_masks[0]

        for budget in args.budgets:
            for method in args.methods:
                if method == "none":
                    shortcuts: List[Tuple[int, int]] = []
                    graph = base_graph
                else:
                    shortcuts = _greedy_select_dsbm_shortcuts(
                        config=config,
                        base_graph=base_graph,
                        objective=method,
                        budget=budget,
                        task_start=config.num_blocks - 1,
                        task_target=0,
                        depth=args.finite_depth_l0,
                        graph_seed=graph_seed,
                        span_limit=args.span_limit,
                    )
                    graph = build_dsbm_graph(config, seed=graph_seed, shortcuts=shortcuts)

                for depth in args.depths:
                    for train_seed in args.train_seeds:
                        accuracy, resolved_device = _train_and_evaluate(
                            transition=graph.transition,
                            source_mask=source_mask,
                            target_mask=target_mask,
                            depth=depth,
                            seed=train_seed,
                            hidden_dim=args.hidden_dim,
                            epochs=args.epochs,
                            lr=args.lr,
                            weight_decay=args.weight_decay,
                            device=args.device,
                        )
                        raw_rows.append(
                            {
                                "topology": "dsbm",
                                "num_blocks": args.num_blocks,
                                "block_size": args.block_size,
                                "p_within": args.p_within,
                                "p_forward": args.p_forward,
                                "p_backward": args.p_backward,
                                "r": config.asymmetry_ratio,
                                "span_limit": args.span_limit,
                                "finite_depth_l0": args.finite_depth_l0,
                                "budget": budget,
                                "method": method,
                                "depth": depth,
                                "graph_seed": graph_seed,
                                "train_seed": train_seed,
                                "device": resolved_device,
                                "accuracy": accuracy,
                                "shortcuts": ";".join(f"{src}->{dst}" for src, dst in shortcuts),
                            }
                        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(raw_rows[0].keys()))
        writer.writeheader()
        writer.writerows(raw_rows)

    grouped: Dict[Tuple[int, str, int], List[float]] = defaultdict(list)
    for row in raw_rows:
        grouped[(int(row["budget"]), str(row["method"]), int(row["depth"]))].append(float(row["accuracy"]))

    depth_rows: List[Dict[str, object]] = []
    for (budget, method, depth), accs in sorted(grouped.items()):
        depth_rows.append(
            {
                "budget": budget,
                "method": method,
                "depth": depth,
                "mean_acc": mean(accs),
                "std_acc": stdev(accs) if len(accs) > 1 else 0.0,
                "num_runs": len(accs),
            }
        )

    summary_rows: List[Dict[str, object]] = []
    summary_groups: Dict[Tuple[int, str], List[Dict[str, object]]] = defaultdict(list)
    for row in depth_rows:
        summary_groups[(int(row["budget"]), str(row["method"]))].append(row)

    for (budget, method), rows in sorted(summary_groups.items()):
        by_depth = {int(row["depth"]): row for row in rows}
        summary_rows.append(
            {
                "topology": "dsbm",
                "num_blocks": args.num_blocks,
                "block_size": args.block_size,
                "r": config.asymmetry_ratio,
                "span_limit": args.span_limit,
                "budget": budget,
                "method": method,
                "critical_depth_label": _critical_depth_label(rows),
                "auc_over_depth": _auc_over_depth(rows),
                "acc_at_4": by_depth.get(4, {}).get("mean_acc"),
                "acc_at_6": by_depth.get(6, {}).get("mean_acc"),
                "num_graphs": len(args.graph_seeds),
                "num_train_seeds": len(args.train_seeds),
            }
        )

    args.summary_output.parent.mkdir(parents=True, exist_ok=True)
    with args.summary_output.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    print(f"Wrote raw rows to {args.output}")
    print(f"Wrote summary to {args.summary_output}")


if __name__ == "__main__":
    main()
