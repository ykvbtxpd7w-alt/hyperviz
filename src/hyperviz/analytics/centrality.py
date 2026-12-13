"""Centrality measures for hypergraph vertices."""

from __future__ import annotations

from collections import deque

import numpy as np
from scipy.sparse import diags

from hyperviz.analytics.metrics import node_degrees
from hyperviz.core.hypergraph import Hypergraph, NodeId


def degree_centrality(hg: Hypergraph, weighted: bool = False) -> dict[NodeId, float]:
    """Compute normalized hypergraph degree centrality for each node.

    Unweighted centrality divides node degree by the total number of hyperedges.
    Weighted centrality divides weighted node degree by the total hyperedge weight.

    Args:
        hg: Input hypergraph.
        weighted: If True, account for hyperedge weights.

    Returns:
        Mapping of node identifiers to centrality values in [0.0, 1.0].
    """
    degrees = node_degrees(hg, weighted=weighted)
    if not degrees:
        return {}

    total = sum(hg.weights.values()) if weighted else float(len(hg.edges))
    if total == 0.0:
        return {node: 0.0 for node in degrees}

    return {node: float(deg / total) for node, deg in degrees.items()}


def closeness_centrality(hg: Hypergraph) -> dict[NodeId, float]:
    """Compute shortest-path closeness centrality for each node.

    Uses Wasserman-Faust normalization so disconnected hypergraphs produce
    well-defined values in [0.0, 1.0].

    Args:
        hg: Input hypergraph.

    Returns:
        Mapping of node identifiers to closeness centrality scores.
    """
    nodes = hg.nodes
    num_nodes = len(nodes)

    if num_nodes == 0:
        return {}
    if num_nodes == 1:
        return {nodes[0]: 0.0}

    neighbors_map = {node: hg.neighbors(node) for node in nodes}
    centrality: dict[NodeId, float] = {}

    for source in nodes:
        distances: dict[NodeId, int] = {source: 0}
        queue: deque[NodeId] = deque([source])

        while queue:
            current = queue.popleft()
            next_dist = distances[current] + 1
            for neighbor in neighbors_map[current]:
                if neighbor not in distances:
                    distances[neighbor] = next_dist
                    queue.append(neighbor)

        reachable = len(distances) - 1
        total_distance = sum(distances.values())

        if reachable == 0 or total_distance == 0:
            centrality[source] = 0.0
        else:
            norm = reachable / (num_nodes - 1)
            centrality[source] = float(norm * (reachable / total_distance))

    return centrality


def eigenvector_centrality(
    hg: Hypergraph,
    weighted: bool = False,
    max_iter: int = 1000,
    tol: float = 1e-6,
) -> dict[NodeId, float]:
    """Compute eigenvector centrality via power iteration on the clique projection.

    Args:
        hg: Input hypergraph.
        weighted: If True, weight pairwise connections by shared hyperedge weights.
        max_iter: Maximum number of power-iteration steps.
        tol: L2 convergence tolerance.

    Returns:
        Mapping of node identifiers to L2-normalized centrality scores.

    Raises:
        TypeError: If `weighted` is not a boolean.
        ValueError: If `max_iter` < 1 or `tol` <= 0.
        RuntimeError: If power iteration does not converge within `max_iter`.
    """
    if not isinstance(weighted, bool):
        raise TypeError("weighted must be a boolean")
    if max_iter < 1:
        raise ValueError("max_iter must be at least 1")
    if tol <= 0:
        raise ValueError("tol must be positive")

    nodes = hg.nodes
    num_nodes = len(nodes)
    if num_nodes == 0:
        return {}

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

    if adjacency.nnz == 0:
        return {node: 0.0 for node in nodes}

    vec = np.full(num_nodes, 1.0 / np.sqrt(num_nodes), dtype=float)

    for _ in range(max_iter):
        next_vec = adjacency @ vec
        norm = float(np.linalg.norm(next_vec))
        if norm == 0.0:
            return {node: 0.0 for node in nodes}

        next_vec = next_vec / norm
        if float(np.linalg.norm(next_vec - vec)) < tol:
            return {node: float(val) for node, val in zip(nodes, next_vec)}

        vec = next_vec

    raise RuntimeError(f"Eigenvector centrality did not converge in {max_iter} steps")
