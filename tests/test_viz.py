"""Unit tests for the hyperviz.viz module."""

import matplotlib.pyplot as plt
import plotly.graph_objects as go
import pytest
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from hyperviz.analytics import detect_communities, node_degrees
from hyperviz.core.hypergraph import Hypergraph
from hyperviz.viz import (
    bipartite_layout,
    circular_layout,
    compute_layout,
    kamada_kawai_layout,
    plot_hypergraph,
    plot_interactive_hypergraph,
    spring_layout,
)


def test_layouts():
    hg = Hypergraph({"e1": ["A", "B", "C"], "e2": ["B", "D"]})

    for layout_fn in (
        spring_layout,
        circular_layout,
        kamada_kawai_layout,
        bipartite_layout,
    ):
        pos = layout_fn(hg)
        assert set(pos.keys()) == {"A", "B", "C", "D"}
        for x, y in pos.values():
            assert isinstance(x, float)
            assert isinstance(y, float)

    assert set(compute_layout(hg, layout="circular").keys()) == {"A", "B", "C", "D"}

    with pytest.raises(ValueError):
        compute_layout(hg, layout="unknown")


def test_empty_and_single_node_layouts():
    empty_hg = Hypergraph()
    assert spring_layout(empty_hg) == {}
    assert circular_layout(empty_hg) == {}
    assert bipartite_layout(empty_hg) == {}

    single_hg = Hypergraph({"e1": ["A"]})
    assert spring_layout(single_hg) == {"A": (0.0, 0.0)}
    assert circular_layout(single_hg) == {"A": (0.0, 0.0)}


def test_plot_hypergraph_static():
    hg = Hypergraph({"e1": ["A", "B", "C"], "e2": ["B", "D"], "e3": ["E"]})
    communities = detect_communities(hg)
    degrees = node_degrees(hg)

    fig, ax = plot_hypergraph(
        hg,
        layout="circular",
        node_colors=communities,
        node_sizes=degrees,
        title="Test Hypergraph",
    )

    assert isinstance(fig, Figure)
    assert isinstance(ax, Axes)
    plt.close(fig)


def test_plot_hypergraph_collinear_and_empty():
    hg = Hypergraph({"e1": ["A", "B", "C"]})
    collinear_pos = {"A": (0.0, 0.0), "B": (1.0, 0.0), "C": (2.0, 0.0)}
    fig, ax = plot_hypergraph(hg, pos=collinear_pos)
    assert isinstance(fig, Figure)
    plt.close(fig)

    empty_fig, empty_ax = plot_hypergraph(Hypergraph(), title="Empty")
    assert isinstance(empty_fig, Figure)
    assert isinstance(empty_ax, Axes)
    plt.close(empty_fig)


def test_plot_interactive_hypergraph():
    hg = Hypergraph({"e1": ["A", "B", "C"], "e2": ["B", "D"], "e3": ["E"]})
    degrees = node_degrees(hg)

    fig = plot_interactive_hypergraph(
        hg,
        layout="spring",
        node_colors=degrees,
        node_sizes=degrees,
    )
    assert isinstance(fig, go.Figure)
    # 3 hyperedge traces + 1 node trace
    assert len(fig.data) == 4

    empty_fig = plot_interactive_hypergraph(Hypergraph())
    assert isinstance(empty_fig, go.Figure)
