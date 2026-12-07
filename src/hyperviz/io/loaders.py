
"""Load hypergraphs from CSV and JSON files."""

import csv
import json
from pathlib import Path
from typing import Any

from hyperviz.core.hypergraph import Hypergraph


def load_hypergraph_from_json(path: str | Path) -> Hypergraph:
    """Load a hypergraph from a JSON file.

    Expected JSON structure:
        {
            "edges": {
                "e1": ["A", "B"],
                "e2": ["B", "C"]
            },
            "weights": {
                "e1": 2.0,
                "e2": 1.0
            }
        }

    Args:
        path: Path to the JSON file.

    Returns:
        A Hypergraph instance.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If the JSON structure is invalid.

    Example:
        hg = load_hypergraph_from_json("data.json")
    """
    path = Path(path)

    with path.open("r", encoding="utf-8") as file:
        try:
            data = json.load(file)
        except json.JSONDecodeError as exc:
            raise ValueError("Invalid JSON file.") from exc

    if not isinstance(data, dict):
        raise ValueError("JSON data must be an object.")

    edges = data.get("edges")
    weights = data.get("weights", {})

    if not isinstance(edges, dict):
        raise ValueError("'edges' must be a dictionary.")

    if not isinstance(weights, dict):
        raise ValueError("'weights' must be a dictionary.")

    unknown_weights = set(weights) - set(edges)
    if unknown_weights:
        raise ValueError("Weights reference unknown edges.")

    return Hypergraph(edges=edges, weights=weights)


def load_hypergraph_from_csv(path: str | Path) -> Hypergraph:
    """Load a hypergraph from a CSV file.

    Expected CSV columns:
        edge_id,node_id,weight

    The weight column is optional.
    Each row describes one node belonging to a hyperedge.
    Nodes with the same edge_id belong to the same hyperedge.

    Args:
        path: Path to the CSV file.

    Returns:
        A Hypergraph instance.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If the CSV structure or values are invalid.

    Example:
        hg = load_hypergraph_from_csv("data.csv")
    """
    path = Path(path)

    edges: dict[str, list[str]] = {}
    weights: dict[str, float] = {}

    with path.open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)

        required = {"edge_id", "node_id"}

        if reader.fieldnames is None:
            raise ValueError("CSV file must contain a header.")

        if not required.issubset(reader.fieldnames):
            raise ValueError(
                "CSV must contain edge_id and node_id columns."
            )

        for row_number, row in enumerate(reader, start=2):
            edge_id = row.get("edge_id")
            node_id = row.get("node_id")

            if not edge_id or not node_id:
                raise ValueError(
                    f"Missing edge_id or node_id at row {row_number}."
                )

            edges.setdefault(edge_id, []).append(node_id)

            weight_value = row.get("weight")

            try:
                weight = (
                    float(weight_value)
                    if weight_value and weight_value.strip()
                    else 1.0
                )
            except ValueError as exc:
                raise ValueError(
                    f"Invalid weight at row {row_number}."
                ) from exc

            if edge_id in weights and weights[edge_id] != weight:
                raise ValueError(
                    f"Inconsistent weights for edge '{edge_id}'."
                )

            weights[edge_id] = weight

    if not edges:
        raise ValueError("CSV file contains no hyperedges.")

    return Hypergraph(edges=edges, weights=weights)


def load_hypergraph(
    path: str | Path,
    file_format: str | None = None,
) -> Hypergraph:
    """Load a hypergraph from a CSV or JSON file.

    The file format is detected from the extension if not provided.

    Args:
        path: Path to the input file.
        file_format: Optional format ('csv' or 'json').

    Returns:
        A Hypergraph instance.

    Raises:
        ValueError: If the format is unsupported.

    Example:
        hg = load_hypergraph("data.json")
        hg = load_hypergraph("data.csv", file_format="csv")
    """
    path = Path(path)

    if file_format is None:
        file_format = path.suffix.lstrip(".").lower()
    else:
        file_format = file_format.lower()

    if file_format == "json":
        return load_hypergraph_from_json(path)

    if file_format == "csv":
        return load_hypergraph_from_csv(path)

    raise ValueError(
        f"Unsupported file format: {file_format}. "
        "Supported formats are CSV and JSON."
    )
