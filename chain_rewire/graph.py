"""Graph construction utilities for the directed chain-of-cliques study."""

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


Shortcut = Tuple[int, int]


@dataclass(frozen=True)
class ChainConfig:
    num_cliques: int
    clique_size: int
    forward_edges: int
    backward_edges: int

    @property
    def total_out_degree(self) -> int:
        return self.clique_size - 1 + self.forward_edges + self.backward_edges

    @property
    def num_nodes(self) -> int:
        return self.num_cliques * self.clique_size

    @property
    def asymmetry_ratio(self) -> float:
        return self.forward_edges / self.backward_edges


@dataclass
class GraphData:
    adjacency: np.ndarray
    transition: np.ndarray
    clique_masks: List[np.ndarray]
    shortcuts: List[Shortcut]


def clique_nodes(config: ChainConfig, clique_idx: int) -> np.ndarray:
    start = clique_idx * config.clique_size
    stop = start + config.clique_size
    return np.arange(start, stop, dtype=np.int64)


def build_clique_masks(config: ChainConfig) -> List[np.ndarray]:
    masks: List[np.ndarray] = []
    for clique_idx in range(config.num_cliques):
        mask = np.zeros(config.num_nodes, dtype=bool)
        mask[clique_nodes(config, clique_idx)] = True
        masks.append(mask)
    return masks


def backward_candidates(config: ChainConfig, span_limit: Optional[int] = None) -> List[Shortcut]:
    if span_limit is not None and span_limit < 1:
        raise ValueError("span_limit must be at least 1 when provided.")
    return [
        (src, dst)
        for src in range(1, config.num_cliques)
        for dst in range(src)
        if span_limit is None or (src - dst) <= span_limit
    ]


def _add_within_clique_edges(adjacency: np.ndarray, nodes: np.ndarray) -> None:
    for node_idx in nodes:
        adjacency[node_idx, nodes] = 1.0
        adjacency[node_idx, node_idx] = 0.0


def _add_circulant_block_edges(
    adjacency: np.ndarray,
    src_nodes: np.ndarray,
    dst_nodes: np.ndarray,
    num_edges: int,
) -> None:
    if num_edges <= 0:
        return
    size = len(src_nodes)
    for local_idx, src_node in enumerate(src_nodes):
        for offset in range(num_edges):
            dst_local = (local_idx + offset) % size
            adjacency[src_node, dst_nodes[dst_local]] += 1.0


def _delete_within_block_edge(
    adjacency: np.ndarray,
    src_nodes: np.ndarray,
    delete_slot: int,
) -> None:
    size = len(src_nodes)
    for local_idx, src_node in enumerate(src_nodes):
        dst_local = (local_idx + 1 + delete_slot) % size
        dst_node = src_nodes[dst_local]
        if adjacency[src_node, dst_node] <= 0:
            raise ValueError("Tried to delete a non-existent within-block edge.")
        adjacency[src_node, dst_node] -= 1.0


def build_chain_graph(
    config: ChainConfig,
    shortcuts: Sequence[Shortcut] = (),
) -> GraphData:
    adjacency = np.zeros((config.num_nodes, config.num_nodes), dtype=np.float64)
    clique_masks = build_clique_masks(config)
    nodes_by_clique = [clique_nodes(config, idx) for idx in range(config.num_cliques)]

    for clique_idx, nodes in enumerate(nodes_by_clique):
        _add_within_clique_edges(adjacency, nodes)
        if clique_idx < config.num_cliques - 1:
            _add_circulant_block_edges(
                adjacency,
                nodes,
                nodes_by_clique[clique_idx + 1],
                config.forward_edges,
            )
        else:
            adjacency[nodes, nodes] += config.forward_edges

        if clique_idx > 0:
            _add_circulant_block_edges(
                adjacency,
                nodes,
                nodes_by_clique[clique_idx - 1],
                config.backward_edges,
            )
        else:
            adjacency[nodes, nodes] += config.backward_edges

    used_slots: Dict[int, int] = {}
    for src_clique, dst_clique in shortcuts:
        if src_clique == dst_clique:
            raise ValueError("Shortcut must change clique.")
        if not (0 <= src_clique < config.num_cliques and 0 <= dst_clique < config.num_cliques):
            raise ValueError("Shortcut clique index out of bounds.")
        src_nodes = nodes_by_clique[src_clique]
        dst_nodes = nodes_by_clique[dst_clique]
        slot = used_slots.get(src_clique, 0)
        _delete_within_block_edge(adjacency, src_nodes, slot)
        used_slots[src_clique] = slot + 1
        for local_idx, src_node in enumerate(src_nodes):
            dst_node = dst_nodes[local_idx % len(dst_nodes)]
            adjacency[src_node, dst_node] += 1.0

    row_sums = adjacency.sum(axis=1, keepdims=True)
    transition = adjacency / row_sums
    return GraphData(
        adjacency=adjacency,
        transition=transition,
        clique_masks=clique_masks,
        shortcuts=list(shortcuts),
    )


def build_quotient_chain(
    config: ChainConfig,
    shortcuts: Sequence[Shortcut] = (),
) -> np.ndarray:
    size = config.num_cliques
    D = config.total_out_degree
    p = config.forward_edges / D
    q = config.backward_edges / D

    chain = np.zeros((size, size), dtype=np.float64)
    chain[0, 0] = 1.0 - p
    chain[0, 1] = p
    for idx in range(1, size - 1):
        chain[idx, idx - 1] = q
        chain[idx, idx] = 1.0 - p - q
        chain[idx, idx + 1] = p
    chain[size - 1, size - 2] = q
    chain[size - 1, size - 1] = 1.0 - q

    debit = 1.0 / D
    for src, dst in shortcuts:
        chain[src, src] -= debit
        chain[src, dst] += debit
    if any(value < -1e-12 for value in chain.diagonal()):
        raise ValueError("Shortcut budget exceeded the available diagonal mass.")
    return chain


# ---------------------------------------------------------------------------
# Directed stochastic block model (DSBM)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DSBMConfig:
    """Configuration for a directed stochastic block model with K blocks."""
    num_blocks: int
    block_size: int
    p_within: float       # within-block edge probability
    p_forward: float      # edge probability to next block
    p_backward: float     # edge probability to previous block

    @property
    def num_nodes(self) -> int:
        return self.num_blocks * self.block_size

    @property
    def asymmetry_ratio(self) -> float:
        return self.p_forward / self.p_backward


def build_dsbm_graph(
    config: DSBMConfig,
    seed: int = 0,
    shortcuts: Sequence[Shortcut] = (),
) -> GraphData:
    """Build a directed SBM graph with optional block-level shortcuts.

    Each shortcut (src_block, dst_block) adds one random edge per node in
    src_block to a random node in dst_block.
    """
    rng = np.random.RandomState(seed)
    n = config.num_nodes
    adjacency = np.zeros((n, n), dtype=np.float64)

    nodes_by_block = [
        np.arange(b * config.block_size, (b + 1) * config.block_size, dtype=np.int64)
        for b in range(config.num_blocks)
    ]

    # Sample edges (vectorized)
    for bi in range(config.num_blocks):
        for bj in range(config.num_blocks):
            if bi == bj:
                prob = config.p_within
            elif bj == bi + 1:
                prob = config.p_forward
            elif bj == bi - 1:
                prob = config.p_backward
            else:
                continue
            src = nodes_by_block[bi]
            dst = nodes_by_block[bj]
            block = rng.random((len(src), len(dst))) < prob
            if bi == bj:
                np.fill_diagonal(block, False)
            adjacency[np.ix_(src, dst)] = block.astype(np.float64)

    # Apply shortcuts: each adds one edge per source-block node
    for src_block, dst_block in shortcuts:
        for src_node in nodes_by_block[src_block]:
            dst_node = rng.choice(nodes_by_block[dst_block])
            adjacency[src_node, dst_node] = 1.0

    # Ensure no isolated nodes (add self-loop if row-sum is zero)
    row_sums = adjacency.sum(axis=1)
    for i in range(n):
        if row_sums[i] == 0:
            adjacency[i, i] = 1.0

    row_sums = adjacency.sum(axis=1, keepdims=True)
    transition = adjacency / row_sums

    # Build block masks
    masks: List[np.ndarray] = []
    for b in range(config.num_blocks):
        mask = np.zeros(n, dtype=bool)
        mask[nodes_by_block[b]] = True
        masks.append(mask)

    return GraphData(
        adjacency=adjacency,
        transition=transition,
        clique_masks=masks,
        shortcuts=list(shortcuts),
    )


def approximate_quotient_chain(graph: GraphData) -> np.ndarray:
    """Compute an empirical block-to-block transition matrix from a GraphData."""
    K = len(graph.clique_masks)
    quotient = np.zeros((K, K), dtype=np.float64)
    for bi in range(K):
        src_nodes = np.where(graph.clique_masks[bi])[0]
        for bj in range(K):
            dst_nodes = np.where(graph.clique_masks[bj])[0]
            quotient[bi, bj] = graph.transition[np.ix_(src_nodes, dst_nodes)].sum(axis=1).mean()
    return quotient


def dsbm_backward_candidates(config: DSBMConfig, span_limit: Optional[int] = None) -> List[Shortcut]:
    """Enumerate backward block-level shortcuts for a DSBM."""
    if span_limit is not None and span_limit < 1:
        raise ValueError("span_limit must be at least 1 when provided.")
    return [
        (src, dst)
        for src in range(1, config.num_blocks)
        for dst in range(src)
        if span_limit is None or (src - dst) <= span_limit
    ]
