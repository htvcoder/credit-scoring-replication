"""Model contracts and factory entry points.

The implementation factory is lazy so protocol metadata validation can inspect
the model registry without importing estimator implementations.
"""

from __future__ import annotations

from typing import Any

__all__ = [
    "MODEL_REGISTRY",
    "ModelArtifactMetadata",
    "ModelCapability",
    "ModelConfig",
    "ModelRegistry",
    "build_model_metadata",
    "create_model",
    "positive_class_probabilities",
]


def __getattr__(name: str) -> Any:
    if name in {
        "ModelArtifactMetadata",
        "ModelCapability",
        "ModelConfig",
        "positive_class_probabilities",
    }:
        from creditrep.models import contract

        return getattr(contract, name)
    if name == "create_model":
        from creditrep.models.factory import create_model

        return create_model
    if name == "build_model_metadata":
        from creditrep.models.metadata import build_model_metadata

        return build_model_metadata
    if name in {"MODEL_REGISTRY", "ModelRegistry"}:
        from creditrep.models import registry

        return getattr(registry, name)
    raise AttributeError(name)
