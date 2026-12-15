"""Static Matplotlib visualization for hypergraphs."""

from __future__ import annotations

from collections.abc import Mapping

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.patches import Circle, Patch, Polygon
from scipy.spatial import ConvexHull, QhullError

from hyperviz.core.hypergraph import Hypergraph, NodeId
from hyperviz.viz.layouts import Position, compute_layout


def _draw_capsule(
    ax: Axes,
    points: np.ndarray,
    color: tuple[float, float, float, float],
    alpha: float,
) -> None:
    """Draw a smooth capsule connecting collinear or two-node hyperedges."""
    diffs = points[:, None, :] - points[None, :, :]
    dist_sq = np.sum(diffs**2, axis=-1)
    i, j = np.unravel_index(int(np.argmax(dist_sq)), dist_sq.shape)
    p1, p2 = points[i], points[j]
    ax.plot(
        [p1[0], p2[0]],
        [p1[1], p2[1]],
        color=color,
        alpha=min(1.0, alpha * 1.6),
        linewidth=18.0,
        solid_capstyle="round",
        zorder=1,
    )


def _draw_hyperedge_hull(
    ax: Axes,
    points: np.ndarray,
    color: tuple[float, float, float, float],
    alpha: float,
    pad: float = 0.08,
) -> None:
    """Draw a shaded region enclosing all vertices of a single hyperedge."""
    num_pts = len(points)
    if num_pts == 1:
        circle = Circle(
            (float(points[0, 0]), float(points[0, 1])),
            radius=pad * 1.4,
            facecolor=color,
            edgecolor=color,
            alpha=alpha,
            linewidth=1.5,
            zorder=1,
        )
        ax.add_patch(circle)
        return

    if num_pts == 2:
        _draw_capsule(ax, points, color, alpha)
        return

    try:
        hull = ConvexHull(points)
    except QhullError:
        _draw_capsule(ax, points, color, alpha)
        return

    hull_pts = points[hull.vertices]
    centroid = hull_pts.mean(axis=0)
    vectors = hull_pts - centroid
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    safe_norms = np.where(norms == 0.0, 1.0, norms)
    expanded = hull_pts + (vectors / safe_norms) * pad

    polygon = Polygon(
        expanded,
        closed=True,
        facecolor=color,
        edgecolor=color,
        alpha=alpha,
        linewidth=1.5,
        zorder=1,
    )
    ax.add_patch(polygon)


def _resolve_node_sizes(
    nodes: list[NodeId],
    node_sizes: Mapping[NodeId, int | float] | float,
    min_size: float = 200.0,
    max_size: float = 750.0,
) -> list[float]:
    """Normalize scalar or mapping node sizes into Matplotlib scatter areas."""
    if isinstance(node_sizes, (int, float)):
        return [float(node_sizes)] * len(nodes)

    raw = [float(node_sizes.get(node, 0.0)) for node in nodes]
    low, high = min(raw), max(raw)
    if math_isclose(low, high):
        mid = 0.5 * (min_size + max_size)
        return [mid] * len(nodes)

    return [
        min_size + (val - low) / (high - low) * (max_size - min_size) for val in raw
    ]


def math_isclose(a: float, b: float, tol: float = 1e-12) -> bool:
    """Return True if two floating-point values are equal within tolerance."""
    return abs(a - b) <= tol


def plot_hypergraph(
    hg: Hypergraph,
    pos: Mapping[NodeId, Position] | None = None,
    layout: str = "spring",
    node_colors: Mapping[NodeId, int | float] | None = None,
    node_sizes: Mapping[NodeId, int | float] | float = 320.0,
    with_labels: bool = True,
    edge_alpha: float = 0.24,
    cmap: str = "tab10",
    title: str | None = None,
    ax: Axes | None = None,
) -> tuple[Figure, Axes]:
    """Render a static Matplotlib visualization of a hypergraph.

    Args:
        hg: Input hypergraph.
        pos: Precomputed node coordinates. Computed via `layout` if None.
        layout: Layout algorithm name when `pos` is None.
        node_colors: Optional node-to-value mapping (e.g., communities or centrality).
        node_sizes: Scalar size or node-to-value mapping (e.g., node degrees).
        with_labels: Whether to draw node labels.
        edge_alpha: Transparency of hyperedge hulls in [0.0, 1.0].
        cmap: Matplotlib colormap name for `node_colors`.
        title: Optional plot title.
        ax: Optional existing Matplotlib Axes to draw onto.

    Returns:
        Tuple of (Figure, Axes) containing the rendered plot.
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 6))
    else:
        fig = ax.figure

    nodes = hg.nodes
    if not nodes:
        if title:
            ax.set_title(title)
        ax.axis("off")
        return fig, ax

    coords = dict(pos) if pos is not None else compute_layout(hg, layout=layout)
    edge_cmap = plt.get_cmap("Set2")
    legend_handles: list[Patch] = []

    for idx, (edge_id, edge_nodes) in enumerate(hg.edges.items()):
        edge_pts = np.asarray([coords[node] for node in edge_nodes], dtype=float)
        color = edge_cmap(idx % 8)
        _draw_hyperedge_hull(ax, edge_pts, color=color, alpha=edge_alpha)
        legend_handles.append(
            Patch(facecolor=color, edgecolor=color, alpha=0.5, label=str(edge_id))
        )

    xs = [coords[node][0] for node in nodes]
    ys = [coords[node][1] for node in nodes]
    sizes = _resolve_node_sizes(nodes, node_sizes)

    if node_colors is None:
        colors: str | list[float] = "#1f77b4"
        scatter_cmap: str | None = None
    else:
        colors = [float(node_colors.get(node, 0.0)) for node in nodes]
        scatter_cmap = cmap

    ax.scatter(
        xs,
        ys,
        s=sizes,
        c=colors,
        cmap=scatter_cmap,
        edgecolors="white",
        linewidths=1.5,
        zorder=3,
    )

    if with_labels:
        for node in nodes:
            x, y = coords[node]
            ax.text(
                x,
                y,
                str(node),
                fontsize=9,
                fontweight="bold",
                ha="center",
                va="center",
                color="#111111",
                zorder=4,
            )

    if legend_handles and len(legend_handles) <= 12:
        ax.legend(
            handles=legend_handles,
            title="Hyperedges",
            loc="upper right",
            frameon=True,
        )

    if title:
        ax.set_title(title)

    ax.set_aspect("equal", adjustable="datalim")
    ax.margins(0.15)
    ax.axis("off")
    return fig, ax
