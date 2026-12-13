"""Community detection algorithms for hypergraphs."""

from __future__ import annotations

import numpy as np
from scipy.sparse import csr_matrix, diags

from hyperviz.core.hypergraph import Hypergraph, NodeId


def _clique_matrix(hg: Hypergraph, weighted: bool) -> csr_matrix:
    """Build symmetric clique projection matrix with zero diagonal."""
    incidence = hg.incidence_matrix(weighted=False)
    if weighted:
        edge_weights = np.asarray(
            [hg.weights[edge_id] for edge_id in hg.edges],
            dtype=float,
        )
        adjacency = incidence @ diags(edge_weights) @ incidence.T
    else:
        adjacency = incidence @ incidence.T

    adjacency = adjacency.tocsr()
    adjacency.setdiag(0.0)
    adjacency.eliminate_zeros()
    return adjacency


def _louvain_one_level(
    neighbors: list[list[tuple[int, float]]],
    node_weights: np.ndarray,
    total_weight: float,
) -> tuple[list[int], bool]:
    """Run one local-moving pass of the Louvain modularity algorithm."""
    num_nodes = len(neighbors)
    communities = list(range(num_nodes))
    comm_totals = node_weights.copy()
    any_moved = False

    improved = True
    while improved:
        improved = False
        for node in range(num_nodes):
            current_comm = communities[node]
            k_i = float(node_weights[node])
            comm_totals[current_comm] -= k_i

            comm_weights: dict[int, float] = {current_comm: 0.0}
            for neighbor, weight in neighbors[node]:
                n_comm = communities[neighbor]
                comm_weights[n_comm] = comm_weights.get(n_comm, 0.0) + weight

            best_comm = current_comm
            best_gain = comm_weights[current_comm] - (
                k_i * float(comm_totals[current_comm]) / total_weight
            )

            for candidate_comm, k_i_in in comm_weights.items():
                if candidate_comm == current_comm:
                    continue
                gain = k_i_in - (
                    k_i * float(comm_totals[candidate_comm]) / total_weight
                )
                if gain > best_gain + 1e-12:
                    best_gain = gain
                    best_comm = candidate_comm

            communities[node] = best_comm
            comm_totals[best_comm] += k_i

            if best_comm != current_comm:
                improved = True
                any_moved = True

    return communities, any_moved


def detect_communities(hg: Hypergraph, weighted: bool = False) -> dict[NodeId, int]:
    """Detect vertex communities using Louvain modularity optimization.

    Args:
        hg: Input hypergraph.
        weighted: If True, use hyperedge weights when projecting pairwise links.

    Returns:
        Mapping of node identifiers to 0-indexed integer community labels.

    Raises:
        TypeError: If `weighted` is not a boolean.
    """
    if not isinstance(weighted, bool):
        raise TypeError("weighted must be a boolean")

    nodes = hg.nodes
    num_nodes = len(nodes)
    if num_nodes == 0:
        return {}

    adjacency = _clique_matrix(hg, weighted=weighted)
    total_weight = float(adjacency.sum())

    if total_weight == 0.0:
        return {node: idx for idx, node in enumerate(nodes)}

    node_to_super = list(range(num_nodes))
    current_adj = adjacency

    while True:
        size = current_adj.shape[0]
        neighbors: list[list[tuple[int, float]]] = [[] for _ in range(size)]
        coo = current_adj.tocoo()
        for row, col, weight in zip(coo.row, coo.col, coo.data):
            if row != col:
                neighbors[int(row)].append((int(col), float(weight)))

        node_weights = np.asarray(current_adj.sum(axis=1)).ravel()
        level_comms, moved = _louvain_one_level(neighbors, node_weights, total_weight)

        if not moved:
            break

        unique_comms = sorted(set(level_comms))
        if len(unique_comms) == size:
            break

        relabel = {old: new for new, old in enumerate(unique_comms)}
        mapped = [relabel[c] for c in level_comms]
        node_to_super = [mapped[super_id] for super_id in node_to_super]

        num_super = len(unique_comms)
        next_dense = np.zeros((num_super, num_super), dtype=float)
        for row, col, weight in zip(coo.row, coo.col, coo.data):
            next_dense[mapped[int(row)], mapped[int(col)]] += float(weight)

        current_adj = csr_matrix(next_dense)

    final_relabel: dict[int, int] = {}
    result: dict[NodeId, int] = {}
    for node, raw_comm in zip(nodes, node_to_super):
        if raw_comm not in final_relabel:
            final_relabel[raw_comm] = len(final_relabel)
        result[node] = final_relabel[raw_comm]

    return result
