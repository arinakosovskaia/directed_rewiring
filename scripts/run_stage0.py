"""CLI entry point for stage-0 analytical summaries on the quotient chain."""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from chain_rewire.experiment import stage0_summary
from chain_rewire.graph import ChainConfig


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run analytical stage-0 precompute.")
    parser.add_argument("--num-cliques", type=int, default=4)
    parser.add_argument("--clique-size", type=int, default=50)
    parser.add_argument("--forward-edges", type=int, default=3)
    parser.add_argument("--backward-edges", type=int, default=1)
    parser.add_argument("--budgets", type=int, nargs="+", default=[1, 4])
    parser.add_argument("--span-limit", type=int, default=None)
    parser.add_argument("--finite-depth-l0", type=int, default=6)
    parser.add_argument("--tau-depth", type=int, default=6)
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
    summary = stage0_summary(
        config=config,
        budgets=args.budgets,
        finite_depth_L0=args.finite_depth_l0,
        tau_depth=args.tau_depth,
        span_limit=args.span_limit,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2))
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
