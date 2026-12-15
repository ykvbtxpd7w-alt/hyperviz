"""Interactive Plotly visualization for hypergraphs."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import plotly.colors as pc
import plotly.graph_objects as go
from scipy.spatial import ConvexHull, QhullError

from hyperviz.core.hypergraph import Hypergraph, NodeId
from hyperviz.viz.layouts import Position, compute_layout


def _to_rgba(color: str, alpha: float) -> str:
    """Convert a hex or rgb(...) color string into an rgba(...) string."""
    if color.startswith("#") and len(color) == 7:
        red = int(color[1:3], 16)
        green = int(color[3:5], 16)
        blue = int(color[5:7], 16)
        return f"rgba({red}, {green}, {blue}, {alpha})"
    if color.startswith("rgb(") and color.endswith(")"):
        inner = color[4:-1]
        return f"rgba({inner}, {alpha})"
    return color


def _hull_polygon(points: np.ndarray, pad: float = 0.06) -> np.ndarray | None:
    """Return expanded convex hull vertices, or None if points are collinear."""
    if len(points) < 3:
        return None
    try:
        hull = ConvexHull(points)
    except QhullError:
        return None

    hull_pts = points[hull.vertices]
    centroid = hull_pts.mean(axis=0)
    vectors = hull_pts - centroid
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    safe_norms = np.where(norms == 0.0, 1.0, norms)
    return hull_pts + (vectors / safe_norms) * pad


def _resolve_marker_sizes(
    nodes: list[NodeId],
    node_sizes: Mapping[NodeId, int | float] | float,
    min_size: float = 14.0,
    max_size: float = 32.0,
) -> list[float]:
    """Normalize scalar or mapping node sizes into Plotly marker diameters."""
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


def plot_interactive_hypergraph(
    hg: Hypergraph,
    pos: Mapping[NodeId, Position] | None = None,
    layout: str = "spring",
    node_colors: Mapping[NodeId, int | float] | None = None,
    node_sizes: Mapping[NodeId, int | float] | float = 20.0,
    with_labels: bool = True,
    edge_opacity: float = 0.16,
    colorscale: str = "Viridis",
    title: str = "Hypergraph Visualization",
) -> go.Figure:
    """Create an interactive Plotly figure for a hypergraph.

    Args:
        hg: Input hypergraph.
        pos: Precomputed node coordinates. Computed via `layout` if None.
        layout: Layout algorithm name when `pos` is None.
        node_colors: Optional node-to-value mapping (e.g., communities or centrality).
        node_sizes: Scalar diameter or node-to-value mapping (e.g., node degrees).
        with_labels: Whether to display node labels directly on vertices.
        edge_opacity: Fill opacity for hyperedge regions in [0.0, 1.0].
        colorscale: Plotly colorscale name when `node_colors` is provided.
        title: Figure title.

    Returns:
        Interactive Plotly Figure object.
    """
    fig = go.Figure()
    nodes = hg.nodes

    if not nodes:
        fig.update_layout(
            title=title,
            paper_bgcolor="white",
            plot_bgcolor="white",
            font={"color": "#111111"},
            xaxis={"visible": False},
            yaxis={"visible": False},
        )
        return fig

    coords = dict(pos) if pos is not None else compute_layout(hg, layout=layout)
    palette = pc.qualitative.Dark24

    for idx, (edge_id, edge_nodes) in enumerate(hg.edges.items()):
        base_color = palette[idx % len(palette)]
        fill_color = _to_rgba(base_color, edge_opacity)
        edge_pts = np.asarray([coords[node] for node in edge_nodes], dtype=float)
        weight = hg.weights.get(edge_id, 1.0)
        hover_label = (
            f"Hyperedge: {edge_id}<br>"
            f"Nodes: {', '.join(str(n) for n in edge_nodes)}<br>"
            f"Weight: {weight}"
        )

        polygon = _hull_polygon(edge_pts)
        if polygon is not None:
            closed = np.vstack([polygon, polygon[0]])
            fig.add_trace(
                go.Scatter(
                    x=closed[:, 0],
                    y=closed[:, 1],
                    mode="lines",
                    fill="toself",
                    fillcolor=fill_color,
                    line={"color": base_color, "width": 1.2},
                    name=str(edge_id),
                    text=hover_label,
                    hoverinfo="text",
                )
            )
        elif len(edge_pts) >= 2:
            diffs = edge_pts[:, None, :] - edge_pts[None, :, :]
            dist_sq = np.sum(diffs**2, axis=-1)
            i, j = np.unravel_index(int(np.argmax(dist_sq)), dist_sq.shape)
            p1, p2 = edge_pts[i], edge_pts[j]
            line_color = _to_rgba(base_color, min(1.0, edge_opacity * 2.5))
            fig.add_trace(
                go.Scatter(
                    x=[float(p1[0]), float(p2[0])],
                    y=[float(p1[1]), float(p2[1])],
                    mode="lines",
                    line={"color": line_color, "width": 8},
                    name=str(edge_id),
                    text=hover_label,
                    hoverinfo="text",
                )
            )
        else:
            fig.add_trace(
                go.Scatter(
                    x=[float(edge_pts[0, 0])],
                    y=[float(edge_pts[0, 1])],
                    mode="markers",
                    marker={
                        "size": 34,
                        "color": fill_color,
                        "line": {"color": base_color, "width": 1.5},
                    },
                    name=str(edge_id),
                    text=hover_label,
                    hoverinfo="text",
                )
            )

    incident_edges: dict[NodeId, list[str]] = {node: [] for node in nodes}
    for edge_id, edge_nodes in hg.edges.items():
        for node in edge_nodes:
            incident_edges[node].append(str(edge_id))

    hover_texts: list[str] = []
    for node in nodes:
        edges_str = ", ".join(incident_edges[node])
        metric_line = (
            f"<br>Metric: {node_colors[node]:.4g}"
            if node_colors is not None and node in node_colors
            else ""
        )
        hover_texts.append(f"Node: {node}<br>Hyperedges: {edges_str}{metric_line}")

    marker_sizes = _resolve_marker_sizes(nodes, node_sizes)
    marker_config: dict[str, object] = {
        "size": marker_sizes,
        "line": {"color": "#222222", "width": 1.5},
    }

    if node_colors is None:
        marker_config["color"] = "#1f77b4"
    else:
        marker_config["color"] = [float(node_colors.get(node, 0.0)) for node in nodes]
        marker_config["colorscale"] = colorscale
        marker_config["showscale"] = True
        marker_config["colorbar"] = {
            "title": {"text": "Metric", "side": "top"},
            "orientation": "h",
            "y": -0.06,
            "x": 0.45,
            "xanchor": "center",
            "len": 0.5,
            "thickness": 14,
        }

    fig.add_trace(
        go.Scatter(
            x=[coords[node][0] for node in nodes],
            y=[coords[node][1] for node in nodes],
            mode="markers+text" if with_labels else "markers",
            text=[str(node) for node in nodes],
            textposition="top center",
            textfont={"color": "#111111", "size": 11},
            hovertext=hover_texts,
            hoverinfo="text",
            marker=marker_config,
            name="Nodes",
        )
    )

    fig.update_layout(
        title={"text": title, "font": {"color": "#111111", "size": 16}},
        paper_bgcolor="white",
        plot_bgcolor="white",
        font={"color": "#111111", "size": 12},
        height=680,
        margin={"l": 20, "r": 20, "t": 55, "b": 60},
        hovermode="closest",
        xaxis={"visible": False, "scaleanchor": "y", "scaleratio": 1},
        yaxis={"visible": False},
        legend={"title": {"text": "Hyperedges"}, "x": 1.02, "y": 1.0},
    )
    return fig
