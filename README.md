# Task-aware directed rewiring on chains of cliques

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

All scripts write into a `results/` directory:

```bash
mkdir -p results
```

## Reproducing the experiments

Sanity check:

```bash
python scripts/run_stage0.py --output results/stage0.json
```

Train the GNN across depths and rewiring budgets, comparing shortcut-selection methods. `--rewiring-task` picks which direction the added edges are optimised for; `--task` (default `backward`) is what the model is actually asked to learn:

```bash
python scripts/run_nonlinear_experiment.py \
    --rewiring-task backward \
    --methods generic mfpt finite_depth shortest_path \
    --budgets 1 4 \
    --depths 2 4 6 8 10 12 \
    --seeds 0 1 2 \
    --output results/nonlinear_backward.csv
```

Swap `--rewiring-task forward` to rewire for the opposing task.

**Candidate analysis**: enumerate every admissible shortcut set under a span/budget constraint and score it:

```bash
python scripts/analyze_exhaustive_constrained_candidates.py \
    --num-cliques 6 --forward-edges 3 --span-limit 3 --budget-blocks 2 \
    --output-csv results/exhaustive.csv \
    --output-json results/exhaustive.json
```

**Aggregate everything into the report tables:**

```bash
python scripts/summarize_results.py --results-dir results --output-dir results/summary
```

```bash
python scripts/generate_budget_span_phase_diagram.py
python scripts/generate_perturbed_robustness_summary.py
```