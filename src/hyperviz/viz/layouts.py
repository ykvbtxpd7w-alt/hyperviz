"""Node layout algorithms for hypergraph visualization."""

from __future__ import annotations

import math

import networkx as nx

from hyperviz.core.hypergraph import Hypergraph, NodeId
from hyperviz.core.projections import bipartite_projection, clique_projection

Position = tuple[float, float]


def spring_layout(
    hg: Hypergraph,
    seed: int = 42,
    k: float | None = None,
) -> dict[NodeId, Position]:
    """Compute force-directed layout coordinates using the clique projection.

    Args:
        hg: Input hypergraph.
        seed: Random seed for reproducible positioning.
        k: Optimal distance between nodes.

    Returns:
        Mapping of node identifiers to (x, y) coordinate tuples.
    """
    nodes = hg.nodes
    if not nodes:
        return {}
    if len(nodes) == 1:
        return {nodes[0]: (0.0, 0.0)}

    spacing = k if k is not None else 1.8 / math.sqrt(len(nodes))
    graph = clique_projection(hg, weighted=True)
    raw_pos = nx.spring_layout(
        graph,
        seed=seed,
        k=spacing,
        iterations=120,
        weight="weight",
    )
    return {
        node: (float(coords[0]), float(coords[1])) for node, coords in raw_pos.items()
    }


def circular_layout(hg: Hypergraph) -> dict[NodeId, Position]:
    """Arrange hypergraph vertices evenly around a unit circle.

    Args:
        hg: Input hypergraph.

    Returns:
        Mapping of node identifiers to (x, y) coordinate tuples.
    """
    nodes = hg.nodes
    num_nodes = len(nodes)
    if num_nodes == 0:
        return {}
    if num_nodes == 1:
        return {nodes[0]: (0.0, 0.0)}

    positions: dict[NodeId, Position] = {}
    for index, node in enumerate(nodes):
        angle = 2.0 * math.pi * index / num_nodes
        positions[node] = (math.cos(angle), math.sin(angle))
    return positions


def kamada_kawai_layout(hg: Hypergraph) -> dict[NodeId, Position]:
    """Compute Kamada-Kawai path-length layout using the clique projection.

    Args:
        hg: Input hypergraph.

    Returns:
        Mapping of node identifiers to (x, y) coordinate tuples.
    """
    nodes = hg.nodes
    if not nodes:
        return {}
    if len(nodes) == 1:
        return {nodes[0]: (0.0, 0.0)}

    graph = clique_projection(hg, weighted=False)
    raw_pos = nx.kamada_kawai_layout(graph)
    return {
        node: (float(coords[0]), float(coords[1])) for node, coords in raw_pos.items()
    }


def bipartite_layout(hg: Hypergraph) -> dict[NodeId, Position]:
    """Compute bipartite layout coordinates for original hypergraph vertices.

    Args:
        hg: Input hypergraph.

    Returns:
        Mapping of node identifiers to (x, y) coordinate tuples.
    """
    nodes = hg.nodes
    if not nodes:
        return {}

    graph = bipartite_projection(hg)
    top_nodes = [("node", node) for node in nodes]
    raw_pos = nx.bipartite_layout(graph, top_nodes)
    return {
        node: (float(raw_pos[("node", node)][0]), float(raw_pos[("node", node)][1]))
        for node in nodes
    }


def compute_layout(
    hg: Hypergraph,
    layout: str = "spring",
    seed: int = 42,
) -> dict[NodeId, Position]:
    """Compute 2D coordinates for hypergraph vertices using a named algorithm.

    Args:
        hg: Input hypergraph.
        layout: Layout algorithm ('spring', 'circular', 'kamada_kawai', 'bipartite').
        seed: Random seed used when layout is 'spring'.

    Returns:
        Mapping of node identifiers to (x, y) coordinate tuples.

    Raises:
        ValueError: If `layout` is not supported.
    """
    if layout == "spring":
        return spring_layout(hg, seed=seed)
    if layout == "circular":
        return circular_layout(hg)
    if layout == "kamada_kawai":
        return kamada_kawai_layout(hg)
    if layout == "bipartite":
        return bipartite_layout(hg)

    raise ValueError(
        f"Unsupported layout '{layout}'. "
        "Choose from 'spring', 'circular', 'kamada_kawai', or 'bipartite'."
    )
