"""Dataset registry and loading interfaces.

Imports stay lazy so byte-only protocol validators can use registry path
guards without importing pandas or the dataset parser.
"""

from __future__ import annotations

from typing import Any

__all__ = ["LoadedDataset", "load_dataset", "load_registry"]


def __getattr__(name: str) -> Any:
    if name == "load_dataset":
        from creditrep.datasets.loader import load_dataset

        return load_dataset
    if name == "LoadedDataset":
        from creditrep.datasets.models import LoadedDataset

        return LoadedDataset
    if name == "load_registry":
        from creditrep.datasets.registry import load_registry

        return load_registry
    raise AttributeError(name)
