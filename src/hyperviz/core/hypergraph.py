
"""Core data structure for representing mathematical hypergraphs."""

from __future__ import annotations

import math
from collections.abc import Hashable, Iterable, Mapping

import numpy as np
from scipy.sparse import csr_matrix

NodeId = Hashable
EdgeId = Hashable


class Hypergraph:
    """Represent an undirected weighted hypergraph.

    Args:
        edges: Mapping of hyperedge IDs to node iterables.
        weights: Optional mapping of hyperedge IDs to positive weights.

    Example:
        >>> hg = Hypergraph({"e1": ["A", "B", "C"], "e2": ["B", "D"]})
        >>> hg.nodes
        ['A', 'B', 'C', 'D']
    """

    def __init__(
        self,
        edges: Mapping[EdgeId, Iterable[NodeId]] | None = None,
        weights: Mapping[EdgeId, float] | None = None,
    ) -> None:
        """Initialize a hypergraph and validate its input data."""
        if edges is None:
            edges = {}

        if not isinstance(edges, Mapping):
            raise TypeError("edges must be a mapping")

        if weights is not None and not isinstance(weights, Mapping):
            raise TypeError("weights must be a mapping")

        self._edges = {}
        self._nodes = []
        known_nodes = set()

        for edge_id, edge_nodes in edges.items():
            if isinstance(edge_nodes, (str, bytes)) or not isinstance(
                edge_nodes, Iterable
            ):
                raise TypeError("Each hyperedge must contain an iterable of nodes")

            node_set = set()

            for node in edge_nodes:
                try:
                    hash(node)
                except TypeError as exc:
                    raise TypeError("Node identifiers must be hashable") from exc

                node_set.add(node)

                if node not in known_nodes:
                    known_nodes.add(node)
                    self._nodes.append(node)

            if not node_set:
                raise ValueError("Hyperedges cannot be empty")

            self._edges[edge_id] = node_set

        supplied_weights = {} if weights is None else dict(weights)

        unknown_ids = set(supplied_weights) - set(self._edges)
        if unknown_ids:
            raise ValueError("Weight provided for an unknown hyperedge")

        self._weights = {}

        for edge_id in self._edges:
            weight = supplied_weights.get(edge_id, 1.0)

            if isinstance(weight, bool) or not isinstance(weight, (int, float)):
                raise TypeError("Hyperedge weights must be numeric")

            weight = float(weight)

            if not math.isfinite(weight) or weight <= 0:
                raise ValueError("Hyperedge weights must be positive and finite")

            self._weights[edge_id] = weight

    @property
    def nodes(self) -> list[NodeId]:
        """Return all unique nodes in insertion order."""
        return list(self._nodes)

    @property
    def edges(self) -> dict[EdgeId, set[NodeId]]:
        """Return a copy of the hyperedge mapping."""
        return {
            edge_id: set(nodes)
            for edge_id, nodes in self._edges.items()
        }

    @property
    def weights(self) -> dict[EdgeId, float]:
        """Return a copy of hyperedge weights."""
        return dict(self._weights)

    def incidence_matrix(self, weighted: bool = False) -> csr_matrix:
        """Build a sparse node-by-hyperedge incidence matrix.

        Args:
            weighted: If True, use hyperedge weights instead of ones.

        Returns:
            SciPy CSR sparse matrix.

        Example:
            >>> hg = Hypergraph({"e1": ["A", "B"]})
            >>> hg.incidence_matrix().toarray()
            array([[1.],
                   [1.]])
        """
        if not isinstance(weighted, bool):
            raise TypeError("weighted must be a boolean")

        node_positions = {
            node: index for index, node in enumerate(self._nodes)
        }

        rows = []
        columns = []
        values = []

        for column, (edge_id, edge_nodes) in enumerate(self._edges.items()):
            value = self._weights[edge_id] if weighted else 1.0

            for node in edge_nodes:
                rows.append(node_positions[node])
                columns.append(column)
                values.append(value)

        return csr_matrix(
            (
                np.asarray(values, dtype=float),
                (rows, columns),
            ),
            shape=(len(self._nodes), len(self._edges)),
            dtype=float,
        )

    def neighbors(self, node: NodeId) -> set[NodeId]:
        """Return all nodes sharing a hyperedge with the given node.

        Args:
            node: Existing node identifier.

        Returns:
            Set of neighboring nodes.

        Raises:
            KeyError: If the node does not exist.

        Example:
            >>> hg = Hypergraph({"e1": ["A", "B", "C"]})
            >>> hg.neighbors("A")
            {'B', 'C'}
        """
        try:
            hash(node)
        except TypeError as exc:
            raise TypeError("Node identifier must be hashable") from exc

        if node not in self._nodes:
            raise KeyError(f"Unknown node: {node!r}")

        result = set()

        for edge_nodes in self._edges.values():
            if node in edge_nodes:
                result.update(edge_nodes)

        result.discard(node)
        return result

    def __len__(self) -> int:
        """Return the number of nodes."""
        return len(self._nodes)

    def __repr__(self) -> str:
        """Return a readable representation of the hypergraph."""
        return (
            f"Hypergraph(nodes={len(self._nodes)}, "
            f"edges={len(self._edges)})"
        )
