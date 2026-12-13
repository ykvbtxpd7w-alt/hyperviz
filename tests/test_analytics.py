"""Unit tests for the hyperviz.analytics module."""

import pytest

from hyperviz.analytics import (
    closeness_centrality,
    connected_components,
    degree_centrality,
    density,
    detect_communities,
    edge_sizes,
    eigenvector_centrality,
    node_degrees,
    s_connected_components,
)
from hyperviz.core.hypergraph import Hypergraph


def test_node_degrees_unweighted_and_weighted():
    hg = Hypergraph(
        {"e1": ["A", "B", "C"], "e2": ["B", "D"]},
        weights={"e1": 2.0, "e2": 3.5},
    )

    assert node_degrees(hg) == {"A": 1.0, "B": 2.0, "C": 1.0, "D": 1.0}
    assert node_degrees(hg, weighted=True) == {
        "A": 2.0,
        "B": 5.5,
        "C": 2.0,
        "D": 3.5,
    }


def test_edge_sizes():
    hg = Hypergraph({"e1": ["A", "B", "C"], "e2": ["B", "D"], "e3": ["E"]})
    assert edge_sizes(hg) == {"e1": 3, "e2": 2, "e3": 1}


def test_density():
    empty_hg = Hypergraph()
    assert density(empty_hg) == 0.0

    hg = Hypergraph({"e1": ["A", "B"], "e2": ["B", "C"], "e3": ["A", "B", "C"]})
    # 3 nodes -> 2^3 - 1 = 7 possible non-empty hyperedges
    assert density(hg) == pytest.approx(3.0 / 7.0)


def test_connected_and_s_connected_components():
    hg = Hypergraph(
        {
            "e1": ["A", "B", "C"],
            "e2": ["B", "C"],
            "e3": ["D", "E"],
        }
    )

    comps = connected_components(hg)
    assert comps == [{"A", "B", "C"}, {"D", "E"}]

    # Only B and C share >= 2 hyperedges (e1 and e2)
    s2_comps = s_connected_components(hg, s=2)
    assert s2_comps == [{"B", "C"}, {"A"}, {"D"}, {"E"}]

    with pytest.raises(ValueError):
        s_connected_components(hg, s=0)


def test_degree_centrality():
    hg = Hypergraph(
        {"e1": ["A", "B"], "e2": ["B", "C"]},
        weights={"e1": 1.0, "e2": 3.0},
    )

    assert degree_centrality(hg) == {"A": 0.5, "B": 1.0, "C": 0.5}
    assert degree_centrality(hg, weighted=True) == {
        "A": 0.25,
        "B": 1.0,
        "C": 0.75,
    }


def test_closeness_centrality():
    # Path A - B - C via e1={A, B}, e2={B, C}
    hg = Hypergraph({"e1": ["A", "B"], "e2": ["B", "C"]})
    closeness = closeness_centrality(hg)

    assert closeness["B"] == pytest.approx(1.0)
    assert closeness["A"] == pytest.approx(2.0 / 3.0)
    assert closeness["C"] == pytest.approx(2.0 / 3.0)


def test_eigenvector_centrality():
    hg = Hypergraph({"e1": ["A", "B", "C"], "e2": ["B", "D"]})
    eig = eigenvector_centrality(hg)

    # B is the hub connecting both hyperedges
    assert eig["B"] > eig["A"]
    assert eig["B"] > eig["D"]
    assert eig["A"] == pytest.approx(eig["C"])


def test_detect_communities():
    hg = Hypergraph(
        {
            "e1": ["A", "B", "C"],
            "e2": ["A", "B"],
            "e3": ["D", "E", "F"],
            "e4": ["E", "F"],
        }
    )
    comms = detect_communities(hg)

    assert set(comms.keys()) == {"A", "B", "C", "D", "E", "F"}
    assert comms["A"] == comms["B"] == comms["C"]
    assert comms["D"] == comms["E"] == comms["F"]
    assert comms["A"] != comms["D"]


def test_empty_hypergraph_analytics():
    hg = Hypergraph()

    assert node_degrees(hg) == {}
    assert edge_sizes(hg) == {}
    assert density(hg) == 0.0
    assert connected_components(hg) == []
    assert degree_centrality(hg) == {}
    assert closeness_centrality(hg) == {}
    assert eigenvector_centrality(hg) == {}
    assert detect_communities(hg) == {}
