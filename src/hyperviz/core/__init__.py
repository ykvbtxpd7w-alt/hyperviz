"""Core data structures, matrices, and projections for hypergraphs."""

from hyperviz.core.hypergraph import Hypergraph
from hyperviz.core.matrices import (
    bipartite_adjacency_matrix,
    clique_adjacency_matrix,
    incidence_matrix,
    node_degree_matrix,
)
from hyperviz.core.projections import bipartite_projection, clique_projection

__all__ = [
    "Hypergraph",
    "bipartite_adjacency_matrix",
    "bipartite_projection",
    "clique_adjacency_matrix",
    "clique_projection",
    "incidence_matrix",
    "node_degree_matrix",
]
