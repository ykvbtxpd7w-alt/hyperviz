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
        alpha=min(1.0, alpha * 1.8),
        linewidth=16.0,
        solid_capstyle="round",
        zorder=1,
    )


def _draw_hyperedge_hull(
    ax: Axes,
    points: np.ndarray,
    color: tuple[float, float, float, float],
    alpha: float,
    pad: float = 0.06,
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
    min_size: float = 220.0,
    max_size: float = 700.0,
) -> list[float]:
    """Normalize scalar or mapping node sizes into Matplotlib scatter areas."""
    if isinstance(node_sizes, (int, float)):
        return [float(node_sizes)] * len(nodes)

    raw = [float(node_sizes.get(node, 0.0)) for node in nodes]
    low, high = min(raw), max(raw)
    if abs(high - low) <= 1e-12:
        mid = 0.5 * (min_size + max_size)
        return [mid] * len(nodes)

    return [
        min_size + (val - low) / (high - low) * (max_size - min_size) for val in raw
    ]


def plot_hypergraph(
    hg: Hypergraph,
    pos: Mapping[NodeId, Position] | None = None,
    layout: str = "spring",
    node_colors: Mapping[NodeId, int | float] | None = None,
    node_sizes: Mapping[NodeId, int | float] | float = 320.0,
    with_labels: bool = True,
    edge_alpha: float = 0.16,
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
        fig, ax = plt.subplots(figsize=(11, 8))
    else:
        fig = ax.figure

    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    nodes = hg.nodes
    if not nodes:
        if title:
            ax.set_title(title, color="#111111", fontsize=13, fontweight="bold")
        ax.axis("off")
        return fig, ax

    coords = dict(pos) if pos is not None else compute_layout(hg, layout=layout)
    edge_cmap = plt.get_cmap("tab20")
    legend_handles: list[Patch] = []

    for idx, (edge_id, edge_nodes) in enumerate(hg.edges.items()):
        edge_pts = np.asarray([coords[node] for node in edge_nodes], dtype=float)
        color = edge_cmap(idx % 20)
        _draw_hyperedge_hull(ax, edge_pts, color=color, alpha=edge_alpha)
        legend_handles.append(
            Patch(facecolor=color, edgecolor=color, alpha=0.45, label=str(edge_id))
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
        edgecolors="#222222",
        linewidths=1.2,
        zorder=3,
    )

    if with_labels:
        y_span = max(ys) - min(ys) if len(ys) > 1 else 1.0
        y_offset = 0.032 * (y_span if y_span > 0 else 1.0)
        label_bbox = {
            "boxstyle": "round,pad=0.2",
            "facecolor": "white",
            "edgecolor": "#dddddd",
            "alpha": 0.88,
        }
        for node in nodes:
            x, y = coords[node]
            ax.text(
                x,
                y + y_offset,
                str(node),
                fontsize=8.5,
                fontweight="bold",
                ha="center",
                va="bottom",
                color="#111111",
                bbox=label_bbox,
                zorder=4,
            )

    if legend_handles and len(legend_handles) <= 18:
        legend = ax.legend(
            handles=legend_handles,
            title="Hyperedges",
            bbox_to_anchor=(1.02, 1.0),
            loc="upper left",
            frameon=True,
            facecolor="white",
            edgecolor="#dddddd",
            labelcolor="#111111",
            fontsize=8.5,
        )
        legend.get_title().set_color("#111111")

    if title:
        ax.set_title(title, color="#111111", fontsize=13, fontweight="bold", pad=14)

    ax.set_aspect("equal", adjustable="datalim")
    ax.margins(0.18)
    ax.axis("off")
    fig.tight_layout()
    return fig, ax
