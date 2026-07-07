"""Experiment orchestration for synthetic chain-of-cliques studies."""

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import numpy as np

from chain_rewire.analytics import (
    SelectionResult,
    bidirectional_control_shortcuts,
    calibrate_tau_from_signal,
    finite_depth_signal,
    greedy_select_shortcuts,
    linear_critical_depth,
    mean_first_passage_time,
)
from chain_rewire.graph import ChainConfig, Shortcut, backward_candidates, build_chain_graph, build_quotient_chain
from chain_rewire.model import DirectedReLUGNN, TrainingConfig


METHODS = {
    "generic": "generic",
    "shortest_path": "shortest_path",
    "finite_depth": "finite_depth",
    "mfpt": "mfpt",
}


@dataclass
class ExperimentResult:
    method: str
    budget_blocks: int
    depth: int
    seed: int
    task: str
    rewiring_task: str
    device: str
    accuracy: float
    loss_start: float
    loss_end: float
    shortcuts: List[Shortcut]


def make_balanced_binary_dataset(
    num_samples: int,
    num_nodes: int,
    source_mask: np.ndarray,
) -> Dict[str, np.ndarray]:
    labels = np.zeros(num_samples, dtype=np.float64)
    labels[num_samples // 2 :] = 1.0
    features = np.zeros((num_samples, num_nodes), dtype=np.float64)
    positive_indices = np.where(labels == 1.0)[0]
    for idx in positive_indices:
        features[idx, source_mask] = 1.0
    return {"features": features, "labels": labels}


def source_target_masks(config: ChainConfig, task: str) -> Dict[str, np.ndarray]:
    graph = build_chain_graph(config)
    if task == "backward":
        return {"source": graph.clique_masks[-1], "target": graph.clique_masks[0]}
    if task == "forward":
        return {"source": graph.clique_masks[0], "target": graph.clique_masks[-1]}
    raise ValueError(f"Unknown task: {task}")


def select_shortcuts(
    config: ChainConfig,
    method: str,
    budget_blocks: int,
    finite_depth_L0: int,
    rewiring_task: str = "backward",
    span_limit: Optional[int] = None,
) -> SelectionResult:
    if method == "none":
        return SelectionResult(shortcuts=[], scores=[])
    if method == "bidirectional":
        return bidirectional_control_shortcuts(config, budget_blocks, span_limit=span_limit)
    if method not in METHODS:
        raise ValueError(f"Unknown method: {method}")
    if rewiring_task == "backward":
        task_start = config.num_cliques - 1
        task_target = 0
    elif rewiring_task == "forward":
        task_start = 0
        task_target = config.num_cliques - 1
    else:
        raise ValueError(f"Unknown rewiring task: {rewiring_task}")
    objective = METHODS[method]
    return greedy_select_shortcuts(
        config=config,
        objective=objective,
        budget_blocks=budget_blocks,
        task_start=task_start,
        task_target=task_target,
        depth=finite_depth_L0 if objective == "finite_depth" else None,
        span_limit=span_limit,
    )


def run_single_experiment(
    config: ChainConfig,
    method: str,
    budget_blocks: int,
    task: str,
    rewiring_task: str,
    depth: int,
    model_config: TrainingConfig,
    finite_depth_L0: int,
    seed: int,
    num_samples: int = 64,
    span_limit: Optional[int] = None,
) -> ExperimentResult:
    selection = select_shortcuts(
        config=config,
        method=method,
        budget_blocks=budget_blocks,
        finite_depth_L0=finite_depth_L0,
        rewiring_task=rewiring_task,
        span_limit=span_limit,
    )
    graph = build_chain_graph(config, shortcuts=selection.shortcuts)
    masks = source_target_masks(config, task)
    dataset = make_balanced_binary_dataset(num_samples, config.num_nodes, masks["source"])
    model = DirectedReLUGNN(TrainingConfig(**{**model_config.__dict__, "seed": seed}))
    losses = model.fit(
        features=dataset["features"],
        labels=dataset["labels"],
        transition=graph.transition,
        target_mask=masks["target"],
        depth=depth,
    )
    probs = model.predict_proba(
        features=dataset["features"],
        transition=graph.transition,
        target_mask=masks["target"],
        depth=depth,
    )
    predictions = (probs >= 0.5).astype(np.float64)
    accuracy = float((predictions == dataset["labels"]).mean())
    return ExperimentResult(
        method=method,
        budget_blocks=budget_blocks,
        depth=depth,
        seed=seed,
        task=task,
        rewiring_task=rewiring_task,
        device=model.device,
        accuracy=accuracy,
        loss_start=float(losses[0]),
        loss_end=float(losses[-1]),
        shortcuts=selection.shortcuts,
    )


def stage0_summary(
    config: ChainConfig,
    budgets: Sequence[int],
    finite_depth_L0: int,
    tau_depth: int,
    span_limit: Optional[int] = None,
) -> Dict[str, object]:
    base_chain = build_quotient_chain(config)
    start = config.num_cliques - 1
    target = 0
    tau = calibrate_tau_from_signal(base_chain, start, target, tau_depth)
    base_mfpt = mean_first_passage_time(base_chain, start, target)
    base_linear_depth = linear_critical_depth(base_chain, start, target, tau, max_depth=max(64, 4 * config.num_cliques))
    base_finite_depth_signal = finite_depth_signal(base_chain, start, target, finite_depth_L0)
    candidates = []
    for candidate in backward_candidates(config, span_limit=span_limit):
        rewired = build_quotient_chain(config, [candidate])
        candidates.append(
            {
                "shortcut": candidate,
                "delta_mfpt": mean_first_passage_time(base_chain, start, target)
                - mean_first_passage_time(rewired, start, target),
                "finite_depth_gain": finite_depth_signal(rewired, start, target, finite_depth_L0)
                - finite_depth_signal(base_chain, start, target, finite_depth_L0),
            }
        )

    selections = {}
    method_metrics = {}
    for budget in budgets:
        methods = {
            "generic": select_shortcuts(
                config,
                "generic",
                budget,
                finite_depth_L0,
                rewiring_task="backward",
                span_limit=span_limit,
            ),
            "shortest_path": select_shortcuts(config, "shortest_path", budget, finite_depth_L0, rewiring_task="backward", span_limit=span_limit),
            "finite_depth": select_shortcuts(config, "finite_depth", budget, finite_depth_L0, rewiring_task="backward", span_limit=span_limit),
            "mfpt": select_shortcuts(config, "mfpt", budget, finite_depth_L0, rewiring_task="backward", span_limit=span_limit),
        }
        if budget % 2 == 0:
            methods["bidirectional"] = select_shortcuts(
                config,
                "bidirectional",
                budget,
                finite_depth_L0,
                rewiring_task="backward",
                span_limit=span_limit,
            )
        selections[str(budget)] = {
            method: result.shortcuts
            for method, result in methods.items()
        }
        method_metrics[str(budget)] = {}
        for method, result in methods.items():
            rewired = build_quotient_chain(config, result.shortcuts)
            method_linear_depth = linear_critical_depth(
                rewired,
                start,
                target,
                tau,
                max_depth=max(64, 4 * config.num_cliques),
            )
            method_metrics[str(budget)][method] = {
                "shortcuts": result.shortcuts,
                "delta_mfpt": base_mfpt - mean_first_passage_time(rewired, start, target),
                "finite_depth_gain": finite_depth_signal(rewired, start, target, finite_depth_L0)
                - base_finite_depth_signal,
                "linear_critical_depth": method_linear_depth,
                "delta_linear_critical_depth": None
                if base_linear_depth is None or method_linear_depth is None
                else base_linear_depth - method_linear_depth,
            }
    return {
        "config": {
            "num_cliques": config.num_cliques,
            "clique_size": config.clique_size,
            "forward_edges": config.forward_edges,
            "backward_edges": config.backward_edges,
            "span_limit": span_limit,
            "finite_depth_l0": finite_depth_L0,
        },
        "tau": tau,
        "tau_depth": tau_depth,
        "base_metrics": {
            "mfpt": base_mfpt,
            "linear_critical_depth": base_linear_depth,
            "finite_depth_signal": base_finite_depth_signal,
        },
        "candidates": candidates,
        "selections": selections,
        "method_metrics": method_metrics,
    }
