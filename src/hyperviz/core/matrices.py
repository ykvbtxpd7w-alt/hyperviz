"""Matrix representations and operations for hypergraphs."""

from __future__ import annotations

from scipy.sparse import bmat, csr_matrix, diags


def incidence_matrix(hg, weighted: bool = False) -> csr_matrix:
    """Return the node-by-hyperedge incidence matrix."""
    if not hasattr(hg, "incidence_matrix"):
        raise TypeError("hg must provide an incidence_matrix method")

    return hg.incidence_matrix(weighted=weighted)


def bipartite_adjacency_matrix(
    hg, weighted: bool = False
) -> csr_matrix:
    """Build the adjacency matrix of the bipartite representation."""
    incidence = incidence_matrix(hg, weighted=weighted)

    zero_nodes = csr_matrix(
        (incidence.shape[0], incidence.shape[0]),
        dtype=float,
    )
    zero_edges = csr_matrix(
        (incidence.shape[1], incidence.shape[1]),
        dtype=float,
    )

    return bmat(
        [
            [zero_nodes, incidence],
            [incidence.T, zero_edges],
        ],
        format="csr",
    )


def clique_adjacency_matrix(
    hg, weighted: bool = False
) -> csr_matrix:
    """Build the adjacency matrix of the clique projection."""
    incidence = incidence_matrix(hg, weighted=weighted)

    adjacency = incidence @ incidence.T

    adjacency.setdiag(0)
    adjacency.eliminate_zeros()

    if not weighted:
        adjacency.data[:] = 1.0

    return adjacency.tocsr()


def node_degree_matrix(
    hg, weighted: bool = False
) -> csr_matrix:
    """Return a diagonal matrix of node degrees."""
    adjacency = clique_adjacency_matrix(hg, weighted=weighted)

    degrees = adjacency.sum(axis=1).A1

    return diags(degrees, format="csr")
