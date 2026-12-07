
"""Built-in datasets for hypergraph analysis."""

from hyperviz.core.hypergraph import Hypergraph


_DATASETS = {
    "toy": {
        "edges": {
            "e1": ["A", "B", "C"],
            "e2": ["B", "C", "D"],
            "e3": ["D", "E"],
            "e4": ["A", "E"],
        },
        "weights": {
            "e1": 1.0,
            "e2": 2.0,
            "e3": 1.5,
            "e4": 1.0,
        },
    },
    "collaboration": {
        "edges": {
            "project_1": ["Alice", "Bob", "Charlie"],
            "project_2": ["Bob", "David"],
            "project_3": ["Alice", "Charlie", "David"],
            "project_4": ["Charlie", "Eve"],
        },
        "weights": {
            "project_1": 2.0,
            "project_2": 1.0,
            "project_3": 1.5,
            "project_4": 1.0,
        },
    },
    "research": {
        "edges": {
            "paper_1": ["Researcher_1", "Researcher_2"],
            "paper_2": ["Researcher_2", "Researcher_3"],
            "paper_3": ["Researcher_1", "Researcher_3", "Researcher_4"],
            "paper_4": ["Researcher_3", "Researcher_4"],
        },
        "weights": {
            "paper_1": 1.0,
            "paper_2": 1.0,
            "paper_3": 2.0,
            "paper_4": 1.5,
        },
    },
}


def list_datasets() -> list[str]:
    """Return the names of all available built-in datasets."""
    return sorted(_DATASETS.keys())


def load_dataset(name: str) -> Hypergraph:
    """Load a built-in hypergraph dataset by name.

    Args:
        name: Name of the dataset.

    Returns:
        A Hypergraph instance.

    Raises:
        TypeError: If the dataset name is not a string.
        ValueError: If the requested dataset does not exist.
    """
    if not isinstance(name, str):
        raise TypeError("Dataset name must be a string.")

    if name not in _DATASETS:
        available = ", ".join(list_datasets())
        raise ValueError(
            f"Unknown dataset '{name}'. Available datasets: {available}"
        )

    dataset = _DATASETS[name]

    return Hypergraph(
        edges=dataset["edges"],
        weights=dataset["weights"],
    )


__all__ = ["list_datasets", "load_dataset"]
