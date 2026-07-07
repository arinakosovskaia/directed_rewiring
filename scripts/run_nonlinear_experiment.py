"""CLI entry point for nonlinear chain-of-cliques experiments."""

import argparse
import csv
from pathlib import Path
from typing import List
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from chain_rewire.experiment import run_single_experiment
from chain_rewire.graph import ChainConfig
from chain_rewire.model import TrainingConfig


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run nonlinear chain-of-cliques experiments.")
    parser.add_argument("--num-cliques", type=int, default=4)
    parser.add_argument("--clique-size", type=int, default=50)
    parser.add_argument("--forward-edges", type=int, default=3)
    parser.add_argument("--backward-edges", type=int, default=1)
    parser.add_argument("--task", choices=["forward", "backward"], default="backward")
    parser.add_argument("--rewiring-task", choices=["forward", "backward"], required=True)
    parser.add_argument("--methods", nargs="+", required=True)
    parser.add_argument("--budgets", type=int, nargs="+", required=True)
    parser.add_argument("--depths", type=int, nargs="+", required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--span-limit", type=int, default=None)
    parser.add_argument("--finite-depth-l0", type=int, default=6)
    parser.add_argument("--hidden-dim", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--lr", type=float, default=0.05)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"], default="auto")
    parser.add_argument("--no-self-term", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = ChainConfig(
        num_cliques=args.num_cliques,
        clique_size=args.clique_size,
        forward_edges=args.forward_edges,
        backward_edges=args.backward_edges,
    )
    train_config = TrainingConfig(
        hidden_dim=args.hidden_dim,
        learning_rate=args.lr,
        epochs=args.epochs,
        weight_decay=args.weight_decay,
        device=args.device,
        use_self_term=not args.no_self_term,
    )

    rows: List[dict] = []
    for method in args.methods:
        for budget in args.budgets:
            if method == "bidirectional" and budget % 2 != 0:
                continue
            for depth in args.depths:
                for seed in args.seeds:
                    result = run_single_experiment(
                        config=config,
                        method=method,
                        budget_blocks=budget,
                        task=args.task,
                        rewiring_task=args.rewiring_task,
                        depth=depth,
                        model_config=train_config,
                        finite_depth_L0=args.finite_depth_l0,
                        seed=seed,
                        span_limit=args.span_limit,
                    )
                    rows.append(
                        {
                            "num_cliques": args.num_cliques,
                            "clique_size": args.clique_size,
                            "forward_edges": args.forward_edges,
                            "backward_edges": args.backward_edges,
                            "span_limit": args.span_limit,
                            "finite_depth_l0": args.finite_depth_l0,
                            "method": result.method,
                            "budget_blocks": result.budget_blocks,
                            "depth": result.depth,
                            "seed": result.seed,
                            "task": result.task,
                            "rewiring_task": result.rewiring_task,
                            "device": result.device,
                            "accuracy": result.accuracy,
                            "loss_start": result.loss_start,
                            "loss_end": result.loss_end,
                            "shortcuts": ";".join(f"{src}->{dst}" for src, dst in result.shortcuts),
                        }
                    )

    if not rows:
        raise ValueError("No experiment rows were generated. Check method/budget compatibility.")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
