"""Structural metrics and connectivity analysis for hypergraphs."""

from __future__ import annotations

from collections import deque

import numpy as np

from hyperviz.core.hypergraph import EdgeId, Hypergraph, NodeId


def node_degrees(hg: Hypergraph, weighted: bool = False) -> dict[NodeId, float]:
    """Compute the degree of each node in the hypergraph.

    Args:
        hg: Input hypergraph.
        weighted: If True, sum weights of incident hyperedges instead of counting.

    Returns:
        Mapping of node identifiers to their degrees as floats.
    """
    if not isinstance(weighted, bool):
        raise TypeError("weighted must be a boolean")

    nodes = hg.nodes
    if not nodes:
        return {}

    incidence = hg.incidence_matrix(weighted=weighted)
    degrees = np.asarray(incidence.sum(axis=1)).ravel()

    return {node: float(deg) for node, deg in zip(nodes, degrees)}


def edge_sizes(hg: Hypergraph) -> dict[EdgeId, int]:
    """Compute the cardinality (number of nodes) of each hyperedge.

    Args:
        hg: Input hypergraph.

    Returns:
        Mapping of hyperedge identifiers to their node counts.
    """
    return {edge_id: len(nodes) for edge_id, nodes in hg.edges.items()}


def density(hg: Hypergraph) -> float:
    """Compute the density of the hypergraph.

    Defined as |E| / (2^|V| - 1), the ratio of existing non-empty hyperedges
    to the maximum possible number of non-empty subsets of vertices.

    Args:
        hg: Input hypergraph.

    Returns:
        Hypergraph density in [0.0, 1.0], or 0.0 for an empty hypergraph.
    """
    num_nodes = len(hg.nodes)
    num_edges = len(hg.edges)

    if num_nodes == 0 or num_edges == 0:
        return 0.0

    if num_nodes >= 1024:
        return 0.0

    max_possible_edges = (1 << num_nodes) - 1
    return float(num_edges / max_possible_edges)


def s_connected_components(hg: Hypergraph, s: int = 1) -> list[set[NodeId]]:
    """Find s-connected vertex components of the hypergraph.

    Two vertices are s-adjacent if they co-occur in at least `s` hyperedges.

    Args:
        hg: Input hypergraph.
        s: Minimum number of shared hyperedges required for adjacency (>= 1).

    Returns:
        List of node sets representing each s-connected component, ordered by
        descending component size.

    Raises:
        TypeError: If `s` is not an integer.
        ValueError: If `s` is less than 1.
    """
    if isinstance(s, bool) or not isinstance(s, int):
        raise TypeError("s must be an integer")
    if s < 1:
        raise ValueError("s must be at least 1")

    nodes = hg.nodes
    if not nodes:
        return []

    incidence = hg.incidence_matrix(weighted=False)
    co_occurrence = (incidence @ incidence.T).tocsr()
    co_occurrence.setdiag(0)
    co_occurrence.eliminate_zeros()

    adjacency: dict[int, list[int]] = {idx: [] for idx in range(len(nodes))}
    coo = co_occurrence.tocoo()
    for row, col, count in zip(coo.row, coo.col, coo.data):
        if count >= s:
            adjacency[int(row)].append(int(col))

    visited: set[int] = set()
    components: list[set[NodeId]] = []

    for start_idx in range(len(nodes)):
        if start_idx in visited:
            continue

        component: set[NodeId] = set()
        queue: deque[int] = deque([start_idx])
        visited.add(start_idx)

        while queue:
            current = queue.popleft()
            component.add(nodes[current])

            for neighbor in adjacency[current]:
                if neighbor not in visited:
                    visited.add(neighbor)
                    queue.append(neighbor)

        components.append(component)

    components.sort(key=len, reverse=True)
    return components


def connected_components(hg: Hypergraph) -> list[set[NodeId]]:
    """Find connected vertex components of the hypergraph.

    Args:
        hg: Input hypergraph.

    Returns:
        List of node sets representing each connected component.
    """
    return s_connected_components(hg, s=1)
