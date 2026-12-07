
import json

import pytest

from hyperviz.core.hypergraph import Hypergraph
from hyperviz.io import (
    list_datasets,
    load_dataset,
    load_hypergraph,
    load_hypergraph_from_csv,
    load_hypergraph_from_json,
)


def test_load_csv(tmp_path):
    path = tmp_path / "graph.csv"
    path.write_text(
        "edge_id,node_id,weight\n"
        "e1,A,2\n"
        "e1,B,2\n"
        "e2,B,1\n",
        encoding="utf-8",
    )

    hg = load_hypergraph_from_csv(path)

    assert isinstance(hg, Hypergraph)
    assert set(hg.nodes) == {"A", "B"}
    assert len(hg.edges) == 2
    assert hg.weights["e1"] == 2.0


def test_load_json(tmp_path):
    path = tmp_path / "graph.json"
    data = {
        "edges": {
            "e1": ["A", "B"],
            "e2": ["B", "C"],
        },
        "weights": {"e1": 2.0, "e2": 1.0},
    }
    path.write_text(json.dumps(data), encoding="utf-8")

    hg = load_hypergraph_from_json(path)

    assert isinstance(hg, Hypergraph)
    assert len(hg.nodes) == 3
    assert len(hg.edges) == 2


def test_load_hypergraph_csv(tmp_path):
    path = tmp_path / "graph.csv"
    path.write_text(
        "edge_id,node_id\n"
        "e1,A\n"
        "e1,B\n",
        encoding="utf-8",
    )

    hg = load_hypergraph(path)

    assert isinstance(hg, Hypergraph)
    assert set(hg.nodes) == {"A", "B"}


def test_load_hypergraph_json(tmp_path):
    path = tmp_path / "graph.json"
    path.write_text(
        json.dumps({"edges": {"e1": ["A", "B"]}}),
        encoding="utf-8",
    )

    hg = load_hypergraph(path)

    assert isinstance(hg, Hypergraph)
    assert len(hg.nodes) == 2


def test_unsupported_format(tmp_path):
    path = tmp_path / "graph.txt"
    path.write_text("test", encoding="utf-8")

    with pytest.raises(ValueError):
        load_hypergraph(path)


def test_empty_csv(tmp_path):
    path = tmp_path / "empty.csv"
    path.write_text("edge_id,node_id\n", encoding="utf-8")

    with pytest.raises(ValueError):
        load_hypergraph_from_csv(path)


def test_invalid_json(tmp_path):
    path = tmp_path / "invalid.json"
    path.write_text("{invalid json", encoding="utf-8")

    with pytest.raises(ValueError):
        load_hypergraph_from_json(path)


def test_list_datasets():
    datasets = list_datasets()

    assert isinstance(datasets, (list, tuple))
    assert "toy" in datasets


def test_load_builtin_dataset():
    hg = load_dataset("toy")

    assert isinstance(hg, Hypergraph)
    assert len(hg.nodes) > 0
    assert len(hg.edges) > 0
