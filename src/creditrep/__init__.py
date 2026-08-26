"""Python foundation for the credit scoring replication project.

Dataset entry points are lazy so metadata-only protocol tools do not import
the dataframe parser merely by importing :mod:`creditrep`.
"""

from __future__ import annotations

from typing import Any

__all__ = ["LoadedDataset", "load_dataset"]


def __getattr__(name: str) -> Any:
    if name == "load_dataset":
        from creditrep.datasets.loader import load_dataset

        return load_dataset
    if name == "LoadedDataset":
        from creditrep.datasets.models import LoadedDataset

        return LoadedDataset
    raise AttributeError(name)
