"""Graph projections for mathematical hypergraphs."""

from itertools import combinations

import networkx as nx


def clique_projection(hg, weighted: bool = False) -> nx.Graph:
    """
    Convert a hypergraph into its clique projection.

    Two nodes are connected if they belong to the same hyperedge.

    Parameters
    ----------
    hg : Hypergraph
        Input hypergraph.
    weighted : bool, default=False
        If True, edge weights are calculated using hyperedge weights.
        Otherwise, weights represent the number of shared hyperedges.

    Returns
    -------
    nx.Graph
        Undirected graph representing the clique projection.
    """
    graph = nx.Graph()

    graph.add_nodes_from(hg.nodes)

    for edge_id, nodes in hg.edges.items():
        node_list = list(nodes)
        edge_weight = hg.weights.get(edge_id, 1.0)

        for u, v in combinations(node_list, 2):
            if graph.has_edge(u, v):
                if weighted:
                    graph[u][v]["weight"] += edge_weight
                else:
                    graph[u][v]["weight"] += 1
            else:
                graph.add_edge(
                    u,
                    v,
                    weight=edge_weight if weighted else 1
                )

    return graph


def bipartite_projection(hg) -> nx.Graph:
    """
    Convert a hypergraph into its bipartite representation.

    The resulting graph contains two types of nodes:
    original hypergraph nodes and hyperedge nodes.

    Parameters
    ----------
    hg : Hypergraph
        Input hypergraph.

    Returns
    -------
    nx.Graph
        Bipartite graph representation of the hypergraph.
    """
    graph = nx.Graph()

    # Add original nodes.
    for node in hg.nodes:
        graph.add_node(
            ("node", node),
            bipartite=0,
            original_id=node,
        )

    # Add hyperedge nodes and incidence connections.
    for edge_id, nodes in hg.edges.items():
        edge_node = ("edge", edge_id)

        graph.add_node(
            edge_node,
            bipartite=1,
            original_id=edge_id,
        )

        weight = hg.weights.get(edge_id, 1.0)

        for node in nodes:
            graph.add_edge(
                ("node", node),
                edge_node,
                weight=weight,
            )

    return graph
