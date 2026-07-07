"""Analytical scoring and shortcut-selection utilities on the quotient chain."""

from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np

from chain_rewire.graph import ChainConfig, Shortcut, backward_candidates, build_quotient_chain


@dataclass
class SelectionResult:
    shortcuts: List[Shortcut]
    scores: List[float]


def mean_first_passage_time(
    transition: np.ndarray,
    start: int,
    target: int,
) -> float:
    if start == target:
        return 0.0
    states = [idx for idx in range(transition.shape[0]) if idx != target]
    transient = transition[np.ix_(states, states)]
    rhs = np.ones(len(states), dtype=np.float64)
    solution = np.linalg.solve(np.eye(len(states)) - transient, rhs)
    return float(solution[states.index(start)])


def directed_shortest_paths(transition: np.ndarray) -> np.ndarray:
    size = transition.shape[0]
    dists = np.full((size, size), np.inf, dtype=np.float64)
    for source in range(size):
        dists[source, source] = 0.0
        queue = [source]
        head = 0
        while head < len(queue):
            node = queue[head]
            head += 1
            next_nodes = np.where(transition[node] > 0)[0]
            for nxt in next_nodes:
                if dists[source, nxt] == np.inf:
                    dists[source, nxt] = dists[source, node] + 1.0
                    queue.append(int(nxt))
    return dists


def global_connectivity_score(transition: np.ndarray) -> float:
    dists = directed_shortest_paths(transition)
    total = 0.0
    for src in range(transition.shape[0]):
        for dst in range(transition.shape[0]):
            if src == dst or not np.isfinite(dists[src, dst]):
                continue
            total += 1.0 / dists[src, dst]
    return total


def finite_depth_signal(
    transition: np.ndarray,
    source: int,
    target: int,
    depth: int,
) -> float:
    return float(np.linalg.matrix_power(transition, depth)[source, target])


def linear_critical_depth(
    transition: np.ndarray,
    source: int,
    target: int,
    tau: float,
    max_depth: int = 256,
) -> Optional[int]:
    if source == target or tau <= 0.0:
        return 0
    state = np.zeros(transition.shape[0], dtype=np.float64)
    state[source] = 1.0
    for depth in range(1, max_depth + 1):
        state = state @ transition
        if float(state[target]) >= tau:
            return depth
    return None


def candidate_scores(
    config: ChainConfig,
    base_shortcuts: Sequence[Shortcut],
    candidates: Iterable[Shortcut],
    objective: str,
    task_start: Optional[int] = None,
    task_target: int = 0,
    depth: Optional[int] = None,
) -> Dict[Shortcut, float]:
    base_transition = build_quotient_chain(config, base_shortcuts)
    if task_start is None:
        task_start = config.num_cliques - 1

    scores: Dict[Shortcut, float] = {}
    base_connectivity = None
    base_distance = None
    base_mfpt = None
    base_signal = None
    if objective == "generic":
        base_connectivity = global_connectivity_score(base_transition)
    elif objective == "shortest_path":
        base_distance = directed_shortest_paths(base_transition)[task_start, task_target]
    elif objective == "mfpt":
        base_mfpt = mean_first_passage_time(base_transition, task_start, task_target)
    elif objective == "finite_depth":
        if depth is None:
            raise ValueError("finite_depth objective requires a depth.")
        base_signal = finite_depth_signal(base_transition, task_start, task_target, depth)
    else:
        raise ValueError(f"Unknown objective: {objective}")

    for candidate in candidates:
        transition = build_quotient_chain(config, [*base_shortcuts, candidate])
        if objective == "generic":
            assert base_connectivity is not None
            scores[candidate] = global_connectivity_score(transition) - base_connectivity
        elif objective == "shortest_path":
            assert base_distance is not None
            new_distance = directed_shortest_paths(transition)[task_start, task_target]
            scores[candidate] = base_distance - new_distance
        elif objective == "mfpt":
            assert base_mfpt is not None
            scores[candidate] = base_mfpt - mean_first_passage_time(transition, task_start, task_target)
        elif objective == "finite_depth":
            assert base_signal is not None and depth is not None
            scores[candidate] = finite_depth_signal(transition, task_start, task_target, depth) - base_signal
    return scores


def greedy_select_shortcuts(
    config: ChainConfig,
    objective: str,
    budget_blocks: int,
    task_start: Optional[int] = None,
    task_target: int = 0,
    depth: Optional[int] = None,
    span_limit: Optional[int] = None,
) -> SelectionResult:
    remaining = backward_candidates(config, span_limit=span_limit)
    selected: List[Shortcut] = []
    scores: List[float] = []

    effective_budget = min(budget_blocks, len(remaining))
    for _ in range(effective_budget):
        current_scores = candidate_scores(
            config=config,
            base_shortcuts=selected,
            candidates=remaining,
            objective=objective,
            task_start=task_start,
            task_target=task_target,
            depth=depth,
        )
        if not current_scores:
            break
        best_candidate, best_score = max(
            current_scores.items(),
            key=lambda item: (item[1], -item[0][0], -item[0][1]),
        )
        selected.append(best_candidate)
        scores.append(float(best_score))
        remaining = [candidate for candidate in remaining if candidate != best_candidate]

    return SelectionResult(shortcuts=selected, scores=scores)


def bidirectional_control_shortcuts(
    config: ChainConfig,
    budget_blocks: int,
    span_limit: Optional[int] = None,
) -> SelectionResult:
    if budget_blocks % 2 != 0:
        raise ValueError("Bidirectional control requires an even block budget.")
    backward_budget = budget_blocks // 2
    backward = greedy_select_shortcuts(
        config=config,
        objective="mfpt",
        budget_blocks=backward_budget,
        task_start=config.num_cliques - 1,
        task_target=0,
        span_limit=span_limit,
    )
    paired: List[Shortcut] = []
    for src, dst in backward.shortcuts:
        paired.append((src, dst))
        paired.append((dst, src))
    return SelectionResult(shortcuts=paired, scores=backward.scores)


def calibrate_tau_from_signal(
    transition: np.ndarray,
    start: int,
    target: int,
    reference_depth: int,
) -> float:
    return finite_depth_signal(transition, start, target, reference_depth)
