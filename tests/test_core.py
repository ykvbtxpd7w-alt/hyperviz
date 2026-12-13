import numpy as np
import pytest

from hyperviz.core.hypergraph import Hypergraph


def test_package_import():
    import hyperviz

    assert hyperviz is not None


def test_create_hypergraph():
    hg = Hypergraph({"e1": ["A", "B"], "e2": ["B", "C"]})

    assert hg.nodes == ["A", "B", "C"]
    assert len(hg) == 3
    assert len(hg.edges) == 2


def test_empty_hypergraph():
    hg = Hypergraph()

    assert hg.nodes == []
    assert len(hg) == 0
    assert hg.edges == {}


def test_duplicate_nodes():
    hg = Hypergraph({"e1": ["A", "B", "A"]})

    assert hg.nodes == ["A", "B"]
    assert hg.edges["e1"] == {"A", "B"}


def test_weights():
    hg = Hypergraph(
        {"e1": ["A", "B"], "e2": ["B", "C"]},
        {"e1": 2.5},
    )

    assert hg.weights == {"e1": 2.5, "e2": 1.0}


def test_incidence_matrix():
    hg = Hypergraph({"e1": ["A", "B"], "e2": ["B", "C"]})

    matrix = hg.incidence_matrix().toarray()

    expected = np.array(
        [
            [1, 0],
            [1, 1],
            [0, 1],
        ]
    )

    np.testing.assert_array_equal(matrix, expected)


def test_weighted_incidence_matrix():
    hg = Hypergraph({"e1": ["A", "B"]}, {"e1": 3.0})

    matrix = hg.incidence_matrix(weighted=True).toarray()

    np.testing.assert_array_equal(
        matrix,
        np.array([[3.0], [3.0]]),
    )


def test_neighbors():
    hg = Hypergraph({"e1": ["A", "B", "C"], "e2": ["B", "D"]})

    assert hg.neighbors("A") == {"B", "C"}
    assert hg.neighbors("B") == {"A", "C", "D"}


def test_unknown_node():
    hg = Hypergraph({"e1": ["A", "B"]})

    with pytest.raises(KeyError):
        hg.neighbors("X")


def test_empty_hyperedge():
    with pytest.raises(ValueError):
        Hypergraph({"e1": []})


def test_invalid_edges_type():
    with pytest.raises(TypeError):
        Hypergraph(["A", "B"])


def test_invalid_weight():
    with pytest.raises(ValueError):
        Hypergraph({"e1": ["A", "B"]}, {"e1": -1})


def test_unknown_weight_edge():
    with pytest.raises(ValueError):
        Hypergraph({"e1": ["A", "B"]}, {"e2": 2.0})


def test_invalid_weighted_argument():
    hg = Hypergraph({"e1": ["A", "B"]})

    with pytest.raises(TypeError):
        hg.incidence_matrix(weighted="yes")


def test_repr():
    hg = Hypergraph({"e1": ["A", "B"]})

    assert repr(hg) == "Hypergraph(nodes=2, edges=1)"
