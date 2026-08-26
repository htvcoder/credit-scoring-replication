"""Synthetic-only single-inner-fit adapter for the frozen P7 task plan.

The module validates one frozen ``INNER_LOGICAL_FIT`` and executes it only
against an explicitly typed in-memory synthetic partition. It contains no real
dataset resolver, batch executor, retry layer, outer refit, or submission path.
"""

from __future__ import annotations

import argparse
import copy
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import platform
import random
import sys
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from creditrep.config.loader import canonical_json, sha256_canonical
from creditrep.metrics import compute_roc_auc
from creditrep.models.neural.network import ConfigurableMLP, architecture_metadata
from creditrep.models.neural.nested_cv import EarlyStoppingSplit, create_early_stopping_split
from creditrep.models.neural.exceptions import NeuralInputError
from creditrep.models.neural.runtime import configure_runtime, require_torch
from creditrep.preprocessing import (
    PreprocessingError,
    ProtocolAPreprocessingPipeline,
    load_protocol_a_config,
)
from creditrep.protocols.p7_canonical_task_plan import (
    INNER_STREAMS,
    INNER_TASKS_FILE,
    build_inner_task,
    frozen_p7c7b2_plan_validation_record,
    frozen_p7c7b2_task_plan_binding,
    load_plan_sources,
    outer_partitions,
    validate_inner_task_record,
    validate_plan,
)


RUNNER_ID = "creditrep-p7-canonical-single-inner-runner"
RUNNER_VERSION = 2
RESULT_SCHEMA_VERSION = 2
TRAINING_POLICY_ID = "P7_CANONICAL_INNER_RMSPROP_V1"
EXECUTION_CLASS = "SYNTHETIC_VALIDATION"
RESULT_KIND = "P7_CANONICAL_INNER_RUNNER_SYNTHETIC_VALIDATION_RESULT"
MEMBERSHIP_SOURCE = "synthetic_validation"
MEMBERSHIP_DIGEST_DOMAIN = "p7c7c3a-synthetic-inner-membership-v1"
SCORING_TARGET_DIGEST_DOMAIN = "p7c7c3a-scoring-target-v1"
SCORING_PROBABILITY_DIGEST_DOMAIN = "p7c7c3a-scoring-probability-v1"
FROZEN_TASK_PLAN_BINDING = frozen_p7c7b2_task_plan_binding()
FROZEN_TASK_PLAN_COMMIT = FROZEN_TASK_PLAN_BINDING["frozen_task_plan_commit"]
FROZEN_PLAN_SCIENTIFIC_CONTENT_DIGEST = FROZEN_TASK_PLAN_BINDING[
    "scientific_content_digest"
]
FROZEN_PLAN_BUNDLE_DIGEST = FROZEN_TASK_PLAN_BINDING["bundle_digest"]
TERMINAL_OUTCOMES = frozenset(
    {"SUCCESS", "DETERMINISTIC_SCIENTIFIC_FAILURE", "INVALID_INPUT", "RUNTIME_FAILURE"}
)
SYNTHETIC_FIXTURE_ID = "p7c7c1-canonical-tiny-mixed-v1"
SYNTHETIC_INNER_TRAIN_INDICES = tuple(range(32))
SYNTHETIC_INNER_VALIDATION_INDICES = tuple(range(32, 40))


class CanonicalInnerRunnerError(RuntimeError):
    terminal_outcome = "RUNTIME_FAILURE"


class InvalidInnerInputError(CanonicalInnerRunnerError):
    terminal_outcome = "INVALID_INPUT"


class DeterministicScientificFailure(CanonicalInnerRunnerError):
    terminal_outcome = "DETERMINISTIC_SCIENTIFIC_FAILURE"


class InnerRuntimeFailure(CanonicalInnerRunnerError):
    terminal_outcome = "RUNTIME_FAILURE"


@dataclass(frozen=True)
class ValidatedInnerTask:
    record: dict[str, Any]
    plan_scientific_content_digest: str
    plan_bundle_digest: str


@dataclass(frozen=True)
class SyntheticPartition:
    execution_class: str
    fixture_id: str
    features: pd.DataFrame
    target: pd.Series
    row_ids: tuple[int, ...]
    numeric_features: tuple[str, ...]
    categorical_features: tuple[str, ...]


@dataclass(frozen=True)
class SyntheticInnerMembership:
    """Role-bound synthetic membership; never canonical M2 evidence."""

    membership_source: str
    split_identity: str
    split_binding_digest: str
    inner_train_indices: tuple[int, ...]
    inner_validation_indices: tuple[int, ...]
    inner_train_count: int
    inner_validation_count: int
    inner_train_digest: str
    inner_validation_digest: str


@dataclass(frozen=True)
class CanonicalArchitectureConfig:
    model_id: str
    hidden_layers: tuple[int, ...]
    input_dimension: int
    activation: str
    output_dimension: int
    dropout: float
    batch_normalization: bool


@dataclass(frozen=True)
class TrainingOutcome:
    model: Any
    runtime: dict[str, Any]
    optimizer: dict[str, Any]
    history: tuple[dict[str, Any], ...]
    best_epoch_number_1_based: int
    best_validation_loss: float
    restored_validation_loss: float
    epochs_executed: int
    early_stopping_triggered: bool
    stop_reason: str
    model_state_digest: str
    architecture: dict[str, Any]


def _fail(message: str) -> None:
    raise InvalidInnerInputError(message)


def _exact_keys(value: Any, expected: set[str], field: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        _fail(f"{field}: must be a mapping")
    actual = set(value)
    if actual != expected:
        _fail(
            f"{field}: closed schema mismatch; missing={sorted(expected - actual)}, "
            f"unknown={sorted(actual - expected)}"
        )
    return value


def _validated_plan_provenance(plan_validation: Mapping[str, Any]) -> dict[str, Any]:
    expected = frozen_p7c7b2_plan_validation_record()
    if dict(plan_validation) != expected:
        _fail("task plan does not match the frozen P7C.7B.2 v2 content/bundle binding")
    return expected


def frozen_plan_validation_record() -> dict[str, Any]:
    return frozen_p7c7b2_plan_validation_record()


def validate_frozen_inner_task(
    task: Any,
    *,
    plan_validation: Mapping[str, Any],
    repo_root: Path | None = None,
) -> ValidatedInnerTask:
    provenance = _validated_plan_provenance(plan_validation)
    if not isinstance(task, dict) or task.get("record_kind") != "INNER_LOGICAL_FIT":
        _fail("runner accepts only an INNER_LOGICAL_FIT record")
    sources = load_plan_sources(repo_root=repo_root)
    required_identity = (
        "outer_partition_ordinal",
        "model_id",
        "candidate_index",
        "inner_fold",
    )
    if any(type(task.get(field)) is not int for field in required_identity if field != "model_id"):
        _fail("task identity contains malformed integer fields")
    if not isinstance(task.get("model_id"), str):
        _fail("task model_id must be a string")
    try:
        partition = outer_partitions(sources)[task["outer_partition_ordinal"]]
        candidates = sources.candidates_by_model[task["model_id"]]
        candidate = candidates[task["candidate_index"]]
    except (IndexError, KeyError, TypeError) as exc:
        raise InvalidInnerInputError("task references an unknown partition/model/candidate") from exc
    expected = build_inner_task(
        sources,
        partition,
        task["model_id"],
        task["candidate_index"],
        candidate,
        task["inner_fold"],
    )
    try:
        validate_inner_task_record(task, expected)
    except Exception as exc:
        raise InvalidInnerInputError(f"task record failed frozen task-plan validation: {exc}") from exc
    seeds = _exact_keys(
        task["scientific_seed_bundle"], {"policy_id", *INNER_STREAMS},
        "scientific_seed_bundle",
    )
    if seeds["policy_id"] != "P7_CANONICAL_COMMON_SEED_V1":
        _fail("scientific_seed_bundle.policy_id drifted")
    if any(type(seeds[stream]) is not int or not 0 <= seeds[stream] <= 2147483646 for stream in INNER_STREAMS):
        _fail("scientific seed is outside the frozen integer range")
    return ValidatedInnerTask(
        copy.deepcopy(task),
        provenance["scientific_content_digest"],
        provenance["bundle_digest"],
    )


def load_validated_inner_task(
    plan_dir: str | Path,
    *,
    logical_fit_id: str | None = None,
    logical_fit_key: str | None = None,
    repo_root: Path | None = None,
) -> ValidatedInnerTask:
    if (logical_fit_id is None) == (logical_fit_key is None):
        _fail("select exactly one of logical_fit_id or logical_fit_key")
    validation = validate_plan(plan_dir, repo_root=repo_root)
    _validated_plan_provenance(validation)
    selected: dict[str, Any] | None = None
    path = Path(plan_dir) / INNER_TASKS_FILE
    try:
        handle = path.open("rb")
    except OSError as exc:
        raise InvalidInnerInputError(f"cannot read frozen inner task file: {exc}") from exc
    with handle:
        for line_number, raw in enumerate(handle, start=1):
            try:
                record = json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise InvalidInnerInputError(f"inner task line {line_number} is invalid") from exc
            matches = (
                record.get("logical_fit_id") == logical_fit_id
                if logical_fit_id is not None
                else record.get("logical_fit_key") == logical_fit_key
            )
            if matches:
                if selected is not None:
                    _fail("inner task selector is not unique")
                selected = record
    if selected is None:
        _fail("inner task selector did not match the frozen plan")
    return validate_frozen_inner_task(
        selected, plan_validation=validation, repo_root=repo_root
    )


def build_synthetic_fixture(
    fixture_id: str = SYNTHETIC_FIXTURE_ID,
) -> SyntheticPartition:
    if fixture_id != SYNTHETIC_FIXTURE_ID:
        _fail("unknown synthetic fixture identity")
    row_ids = tuple(range(40))
    features = pd.DataFrame(
        {
            "numeric_1": [(index % 11) - 5 for index in row_ids],
            "numeric_2": [((index * 7) % 13) - 6 for index in row_ids],
            "category": [("A", "B", "C", "A")[index % 4] for index in row_ids],
        },
        index=row_ids,
    )
    target = pd.Series([index % 2 for index in row_ids], index=row_ids, dtype=int)
    return SyntheticPartition(
        execution_class=EXECUTION_CLASS,
        fixture_id=fixture_id,
        features=features,
        target=target,
        row_ids=row_ids,
        numeric_features=("numeric_1", "numeric_2"),
        categorical_features=("category",),
    )


def _validate_synthetic_partition(partition: SyntheticPartition) -> SyntheticPartition:
    if not isinstance(partition, SyntheticPartition) or partition.execution_class != EXECUTION_CLASS:
        _fail("execution requires an explicitly typed SYNTHETIC_VALIDATION partition")
    if partition.fixture_id != SYNTHETIC_FIXTURE_ID:
        _fail("synthetic fixture identity is not approved for P7C.7C.1 validation")
    if not isinstance(partition.features, pd.DataFrame) or not isinstance(partition.target, pd.Series):
        _fail("synthetic partition must contain in-memory pandas features and target")
    if tuple(partition.features.index) != partition.row_ids or tuple(partition.target.index) != partition.row_ids:
        _fail("synthetic row identity and frame indexes differ")
    if len(partition.row_ids) < 4 or len(set(partition.row_ids)) != len(partition.row_ids):
        _fail("synthetic row identities must be unique and non-empty")
    if list(partition.features.columns) != [*partition.numeric_features, *partition.categorical_features]:
        _fail("synthetic feature schema/order drifted")
    if not set(partition.target.unique()).issubset({0, 1}) or set(partition.target.unique()) != {0, 1}:
        _fail("synthetic target must contain both binary classes")
    numeric = partition.features.loc[:, list(partition.numeric_features)].to_numpy(dtype=float)
    if not np.isfinite(numeric).all() or not np.isfinite(partition.target.to_numpy(dtype=float)).all():
        _fail("synthetic features/target contain non-finite values")
    validated = SyntheticPartition(
        execution_class=partition.execution_class,
        fixture_id=partition.fixture_id,
        features=partition.features.copy(deep=True),
        target=partition.target.copy(deep=True),
        row_ids=tuple(partition.row_ids),
        numeric_features=tuple(partition.numeric_features),
        categorical_features=tuple(partition.categorical_features),
    )
    if synthetic_fixture_digest(validated) != synthetic_fixture_digest(
        build_synthetic_fixture()
    ):
        _fail("synthetic partition differs from the exact approved built-in fixture")
    return validated


def synthetic_fixture_digest(partition: SyntheticPartition) -> str:
    payload = {
        "execution_class": partition.execution_class,
        "fixture_id": partition.fixture_id,
        "row_ids": list(partition.row_ids),
        "columns": list(partition.features.columns),
        "features": partition.features.to_dict(orient="records"),
        "target": [int(value) for value in partition.target],
        "numeric_features": list(partition.numeric_features),
        "categorical_features": list(partition.categorical_features),
    }
    return sha256_canonical(payload)


def synthetic_membership_digest(
    role: str,
    indices: Sequence[int],
    *,
    split_identity: str,
    split_binding_digest: str,
) -> str:
    """Hash one synthetic row role with explicit domain and split binding."""

    allowed_roles = {
        "inner_train",
        "inner_validation",
        "gradient_training",
        "early_stopping_holdout",
        "scoring",
    }
    if role not in allowed_roles:
        _fail("synthetic membership role is not recognized")
    values = list(indices)
    if any(type(index) is not int or index < 0 for index in values):
        _fail("synthetic membership indices must be non-negative integers")
    if len(set(values)) != len(values):
        _fail("synthetic membership indices must be unique")
    return sha256_canonical(
        {
            "domain": MEMBERSHIP_DIGEST_DOMAIN,
            "membership_source": MEMBERSHIP_SOURCE,
            "role": role,
            "split_identity": split_identity,
            "split_binding_digest": split_binding_digest,
            "indices": values,
        }
    )


def build_synthetic_inner_membership(
    task: Mapping[str, Any], partition: SyntheticPartition
) -> SyntheticInnerMembership:
    """Build the sole accepted synthetic split for one logical task coordinate."""

    split_binding = task.get("split_binding")
    if not isinstance(split_binding, dict) or not isinstance(
        split_binding.get("inner_split_key"), str
    ):
        _fail("synthetic membership requires the task's exact inner split binding")
    if tuple(partition.row_ids) != tuple(range(40)):
        _fail("synthetic membership requires the exact approved fixture row identity")
    split_identity = split_binding["inner_split_key"]
    split_binding_digest = sha256_canonical(split_binding)
    inner_train = SYNTHETIC_INNER_TRAIN_INDICES
    inner_validation = SYNTHETIC_INNER_VALIDATION_INDICES
    return SyntheticInnerMembership(
        membership_source=MEMBERSHIP_SOURCE,
        split_identity=split_identity,
        split_binding_digest=split_binding_digest,
        inner_train_indices=inner_train,
        inner_validation_indices=inner_validation,
        inner_train_count=len(inner_train),
        inner_validation_count=len(inner_validation),
        inner_train_digest=synthetic_membership_digest(
            "inner_train",
            inner_train,
            split_identity=split_identity,
            split_binding_digest=split_binding_digest,
        ),
        inner_validation_digest=synthetic_membership_digest(
            "inner_validation",
            inner_validation,
            split_identity=split_identity,
            split_binding_digest=split_binding_digest,
        ),
    )


def _validate_synthetic_inner_membership(
    task: Mapping[str, Any],
    partition: SyntheticPartition,
    membership: SyntheticInnerMembership,
) -> SyntheticInnerMembership:
    """Fail closed on missing, mutated, swapped, overlapping, or stale roles."""

    if not isinstance(membership, SyntheticInnerMembership):
        _fail("execution requires an explicit SyntheticInnerMembership scoring boundary")
    row_ids = set(partition.row_ids)
    train = membership.inner_train_indices
    scoring = membership.inner_validation_indices
    for role, values in (("inner_train", train), ("inner_validation", scoring)):
        if not isinstance(values, tuple) or not values:
            _fail(f"{role}_indices must be a non-empty tuple")
        if any(type(index) is not int or index not in row_ids for index in values):
            _fail(f"{role}_indices contain an out-of-range row identity")
        if len(set(values)) != len(values):
            _fail(f"{role}_indices contain duplicate row identities")
    if set(train) & set(scoring):
        _fail("synthetic inner train and inner validation memberships overlap")
    if set(train) | set(scoring) != row_ids:
        _fail("synthetic inner train and inner validation must cover the fixture exactly")

    expected = build_synthetic_inner_membership(task, partition)
    if membership.membership_source != MEMBERSHIP_SOURCE:
        _fail("synthetic membership source drifted or claims non-synthetic evidence")
    if (
        membership.split_identity != expected.split_identity
        or membership.split_binding_digest != expected.split_binding_digest
    ):
        _fail("synthetic membership is bound to a stale or wrong split coordinate")
    if (
        membership.inner_train_count != len(train)
        or membership.inner_validation_count != len(scoring)
    ):
        _fail("synthetic membership count drifted")
    train_digest = synthetic_membership_digest(
        "inner_train",
        train,
        split_identity=membership.split_identity,
        split_binding_digest=membership.split_binding_digest,
    )
    scoring_digest = synthetic_membership_digest(
        "inner_validation",
        scoring,
        split_identity=membership.split_identity,
        split_binding_digest=membership.split_binding_digest,
    )
    if (
        membership.inner_train_digest != train_digest
        or membership.inner_validation_digest != scoring_digest
    ):
        _fail("synthetic membership digest binding drifted")
    if train != expected.inner_train_indices or scoring != expected.inner_validation_indices:
        _fail("synthetic membership differs from the exact accepted fixture split")
    return membership


def _membership_role(
    membership: SyntheticInnerMembership, role: str, indices: Sequence[int]
) -> dict[str, Any]:
    return {
        "count": len(indices),
        "digest": synthetic_membership_digest(
            role,
            indices,
            split_identity=membership.split_identity,
            split_binding_digest=membership.split_binding_digest,
        ),
    }


def _data_roles(
    membership: SyntheticInnerMembership, split: EarlyStoppingSplit
) -> dict[str, Any]:
    return {
        "membership_source": MEMBERSHIP_SOURCE,
        "split_identity": membership.split_identity,
        "split_binding_digest": membership.split_binding_digest,
        "inner_train": _membership_role(
            membership, "inner_train", membership.inner_train_indices
        ),
        "inner_validation": _membership_role(
            membership, "inner_validation", membership.inner_validation_indices
        ),
        "gradient_training": _membership_role(
            membership, "gradient_training", split.train_indices
        ),
        "early_stopping_holdout": _membership_role(
            membership, "early_stopping_holdout", split.validation_indices
        ),
        "scoring": _membership_role(
            membership, "scoring", membership.inner_validation_indices
        ),
    }


def _validate_candidate_scoring(
    value: Any,
    *,
    fixture: SyntheticPartition,
    membership: SyntheticInnerMembership,
    model_digest: str,
) -> dict[str, Any]:
    scoring = _exact_keys(
        value,
        {
            "purpose",
            "membership_role",
            "metric",
            "prediction_semantics",
            "prediction_records",
            "scoring_target_digest",
            "scoring_probability_digest",
            "restored_model_state_digest",
            "post_scoring_model_state_digest",
        },
        "result.candidate_scoring",
    )
    if (
        scoring["purpose"] != "candidate_selection"
        or scoring["membership_role"] != "inner_validation"
        or scoring["prediction_semantics"]
        != {
            "probability_of_class": 1,
            "class_meaning": "bad/default",
            "transform": "sigmoid",
        }
    ):
        _fail("result candidate-scoring role or prediction semantics drifted")
    records = scoring["prediction_records"]
    if (
        not isinstance(records, list)
        or len(records) != membership.inner_validation_count
    ):
        _fail("result candidate-scoring prediction count drifted")
    targets: list[int] = []
    probabilities: list[float] = []
    for offset, (record, expected_row_id) in enumerate(
        zip(records, membership.inner_validation_indices, strict=True)
    ):
        item = _exact_keys(
            record,
            {"row_id", "y_true", "probability_class_1"},
            f"result.candidate_scoring.prediction_records[{offset}]",
        )
        probability = item["probability_class_1"]
        expected_target = int(fixture.target.loc[expected_row_id])
        if (
            item["row_id"] != expected_row_id
            or type(item["y_true"]) is not int
            or item["y_true"] != expected_target
            or not isinstance(probability, (int, float))
            or isinstance(probability, bool)
            or not math.isfinite(float(probability))
            or not 0.0 <= float(probability) <= 1.0
        ):
            _fail("result candidate-scoring row identity, target, or probability drifted")
        targets.append(item["y_true"])
        probabilities.append(float(probability))
    if (
        scoring["scoring_target_digest"] != _scoring_target_digest(records)
        or scoring["scoring_probability_digest"]
        != _scoring_probability_digest(records)
    ):
        _fail("result candidate-scoring target/probability digest drifted")
    expected_metric = compute_roc_auc(targets, probabilities).to_dict()
    if (
        expected_metric["status"] != "valid"
        or scoring["metric"] != expected_metric
        or expected_metric["metric_id"] != "roc_auc"
        or expected_metric["metric_version"] != "1.0"
        or expected_metric["direction"] != "maximize"
    ):
        _fail("result candidate score is not the typed inner-validation ROC-AUC")
    if (
        scoring["restored_model_state_digest"] != model_digest
        or scoring["post_scoring_model_state_digest"] != model_digest
    ):
        _fail("result candidate scoring did not preserve the restored model state")
    return scoring


def canonical_training_policy(task: Mapping[str, Any]) -> dict[str, Any]:
    parameters = task["candidate_parameters"]
    return {
        "policy_id": TRAINING_POLICY_ID,
        "optimizer": {
            "class": "torch.optim.RMSprop",
            "learning_rate": parameters["learning_rate"],
            "alpha": 0.99,
            "eps": 1.0e-8,
            "momentum": 0.0,
            "centered": False,
            "weight_decay": parameters["l2"],
            "parameter_scope": "all_model_parameters_same_collection_as_model.parameters",
        },
        "scheduler": "none",
        "batch_size": 32,
        "maximum_epochs": 200,
        "early_stopping": {
            "enabled": True,
            "validation_fraction": 0.2,
            "strategy": "stratified_holdout_from_inner_training_only",
            "quantity": "BCEWithLogitsLoss_validation_loss",
            "patience_epochs": 20,
            "minimum_improvement": 0.0001,
            "restore_absolute_minimum_validation_loss_state": True,
        },
        "loss": "BCEWithLogitsLoss",
        "precision": "float32",
        "positive_class": "1=bad/default",
    }


def _architecture_config(task: Mapping[str, Any], input_dimension: int) -> CanonicalArchitectureConfig:
    parameters = task["candidate_parameters"]
    return CanonicalArchitectureConfig(
        model_id=task["model_id"],
        hidden_layers=tuple(parameters["hidden_units"]),
        input_dimension=input_dimension,
        activation="relu",
        output_dimension=1,
        dropout=float(parameters["dropout"]),
        batch_normalization=bool(parameters["batch_normalization"]),
    )


def build_canonical_rmsprop(model: Any, policy: Mapping[str, Any]):
    torch = require_torch()
    optimizer = policy["optimizer"]
    return torch.optim.RMSprop(
        model.parameters(),
        lr=float(optimizer["learning_rate"]),
        alpha=float(optimizer["alpha"]),
        eps=float(optimizer["eps"]),
        weight_decay=float(optimizer["weight_decay"]),
        momentum=float(optimizer["momentum"]),
        centered=bool(optimizer["centered"]),
    )


def build_canonical_initialized_model(
    task: Mapping[str, Any], input_dimension: int
) -> tuple[Any, dict[str, Any], CanonicalArchitectureConfig]:
    seeds = task["scientific_seed_bundle"]
    runtime = configure_runtime(
        seed=seeds["model_initialization"], device_policy="cpu", deterministic=True
    )
    architecture_config = _architecture_config(task, input_dimension)
    model = ConfigurableMLP(input_dimension, architecture_config).to("cpu")
    return model, runtime.to_dict(), architecture_config


def build_dataloader_shuffle_generator(seed: int):
    torch = require_torch()
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    return generator


def model_state_digest(model: Any) -> str:
    digest = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        value = tensor.detach().cpu().contiguous()
        metadata = {
            "name": name,
            "dtype": str(value.dtype),
            "shape": list(value.shape),
            "byte_order": "native_runtime_tensor_bytes",
        }
        digest.update((canonical_json(metadata) + "\n").encode("utf-8"))
        digest.update(value.numpy().tobytes(order="C"))
    return digest.hexdigest()


def _set_stochastic_model_seed(seed: int) -> None:
    torch = require_torch()
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _train_canonical_inner(
    task: Mapping[str, Any],
    train_matrix: pd.DataFrame,
    train_target: pd.Series,
    validation_matrix: pd.DataFrame,
    validation_target: pd.Series,
) -> TrainingOutcome:
    torch = require_torch()
    seeds = task["scientific_seed_bundle"]
    policy = canonical_training_policy(task)
    model, runtime, architecture_config = build_canonical_initialized_model(
        task, train_matrix.shape[1]
    )
    if any(parameter.dtype != torch.float32 for parameter in model.parameters()):
        raise DeterministicScientificFailure("canonical model parameters are not float32")
    optimizer = build_canonical_rmsprop(model, policy)
    shuffle_generator = build_dataloader_shuffle_generator(seeds["dataloader_shuffle"])
    train_X = torch.as_tensor(
        train_matrix.to_numpy(dtype=np.float32, copy=True), dtype=torch.float32
    )
    train_y = torch.as_tensor(train_target.to_numpy(dtype=np.float32), dtype=torch.float32)
    valid_X = torch.as_tensor(
        validation_matrix.to_numpy(dtype=np.float32, copy=True), dtype=torch.float32
    )
    valid_y = torch.as_tensor(validation_target.to_numpy(dtype=np.float32), dtype=torch.float32)
    loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(train_X, train_y),
        batch_size=policy["batch_size"],
        shuffle=True,
        num_workers=0,
        generator=shuffle_generator,
    )
    _set_stochastic_model_seed(seeds["stochastic_model_behavior"])
    criterion = torch.nn.BCEWithLogitsLoss()
    patience = policy["early_stopping"]["patience_epochs"]
    min_delta = policy["early_stopping"]["minimum_improvement"]
    patience_reference: float | None = None
    epochs_without_significant_improvement = 0
    absolute_best_loss: float | None = None
    absolute_best_epoch: int | None = None
    absolute_best_state: dict[str, Any] | None = None
    history: list[dict[str, Any]] = []
    triggered = False
    stop_reason = "MAX_EPOCHS_REACHED"
    for epoch_number in range(1, policy["maximum_epochs"] + 1):
        model.train()
        for batch_X, batch_y in loader:
            optimizer.zero_grad()
            logits = model(batch_X).reshape(-1)
            loss = criterion(logits, batch_y)
            if not bool(torch.isfinite(loss)):
                raise DeterministicScientificFailure("training loss is non-finite")
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            validation_loss = float(criterion(model(valid_X).reshape(-1), valid_y).item())
        if not math.isfinite(validation_loss):
            raise DeterministicScientificFailure("validation loss is non-finite")
        best_state_improved = absolute_best_loss is None or validation_loss < absolute_best_loss
        if best_state_improved:
            absolute_best_loss = validation_loss
            absolute_best_epoch = epoch_number
            absolute_best_state = copy.deepcopy(model.state_dict())
        patience_improved = (
            patience_reference is None or validation_loss < patience_reference - min_delta
        )
        if patience_improved:
            patience_reference = validation_loss
            epochs_without_significant_improvement = 0
        else:
            epochs_without_significant_improvement += 1
        history.append(
            {
                "epoch_number_1_based": epoch_number,
                "validation_loss": validation_loss,
                "patience_improved": patience_improved,
                "best_state_improved": best_state_improved,
            }
        )
        if epochs_without_significant_improvement >= patience:
            triggered = True
            stop_reason = "EARLY_STOPPING_PATIENCE_EXHAUSTED"
            break
    if absolute_best_state is None or absolute_best_epoch is None or absolute_best_loss is None:
        raise DeterministicScientificFailure("training produced no finite best state")
    try:
        model.load_state_dict(absolute_best_state)
    except RuntimeError as exc:
        raise InnerRuntimeFailure("failed to restore the canonical best state") from exc
    model.eval()
    with torch.no_grad():
        restored_loss = float(criterion(model(valid_X).reshape(-1), valid_y).item())
    if restored_loss != absolute_best_loss:
        raise DeterministicScientificFailure(
            "restored model validation loss does not equal the recorded absolute minimum"
        )
    optimizer_provenance = {
        "class": type(optimizer).__module__ + "." + type(optimizer).__name__,
        "learning_rate": float(optimizer.param_groups[0]["lr"]),
        "alpha": float(optimizer.param_groups[0]["alpha"]),
        "eps": float(optimizer.param_groups[0]["eps"]),
        "momentum": float(optimizer.param_groups[0]["momentum"]),
        "centered": bool(optimizer.param_groups[0]["centered"]),
        "weight_decay": float(optimizer.param_groups[0]["weight_decay"]),
        "parameter_scope": policy["optimizer"]["parameter_scope"],
        "scheduler": "none",
    }
    return TrainingOutcome(
        model=model,
        runtime=runtime,
        optimizer=optimizer_provenance,
        history=tuple(history),
        best_epoch_number_1_based=absolute_best_epoch,
        best_validation_loss=absolute_best_loss,
        restored_validation_loss=restored_loss,
        epochs_executed=len(history),
        early_stopping_triggered=triggered,
        stop_reason=stop_reason,
        model_state_digest=model_state_digest(model),
        architecture=architecture_metadata(
            model, input_dimension=train_matrix.shape[1], config=architecture_config
        ),
    )


def _scoring_target_digest(records: Sequence[Mapping[str, Any]]) -> str:
    return sha256_canonical(
        {
            "domain": SCORING_TARGET_DIGEST_DOMAIN,
            "rows": [
                {"row_id": record["row_id"], "y_true": record["y_true"]}
                for record in records
            ],
        }
    )


def _scoring_probability_digest(records: Sequence[Mapping[str, Any]]) -> str:
    return sha256_canonical(
        {
            "domain": SCORING_PROBABILITY_DIGEST_DOMAIN,
            "rows": [
                {
                    "row_id": record["row_id"],
                    "probability_class_1": record["probability_class_1"],
                }
                for record in records
            ],
        }
    )


def _score_restored_model(
    model: Any,
    scoring_matrix: pd.DataFrame,
    scoring_target: pd.Series,
    membership: SyntheticInnerMembership,
) -> dict[str, Any]:
    """Score exact inner validation after restoration without changing model state."""

    torch = require_torch()
    expected_indices = membership.inner_validation_indices
    if (
        tuple(scoring_matrix.index) != expected_indices
        or tuple(scoring_target.index) != expected_indices
    ):
        raise DeterministicScientificFailure(
            "scoring rows do not equal exact persisted synthetic inner validation"
        )
    restored_digest = model_state_digest(model)
    model.eval()
    scoring_X = torch.as_tensor(
        scoring_matrix.to_numpy(dtype=np.float32, copy=True), dtype=torch.float32
    )
    with torch.no_grad():
        probabilities = torch.sigmoid(model(scoring_X).reshape(-1)).cpu().numpy()
    if (
        len(probabilities) != len(expected_indices)
        or not np.isfinite(probabilities).all()
        or ((probabilities < 0.0) | (probabilities > 1.0)).any()
    ):
        raise DeterministicScientificFailure(
            "inner-validation scoring probabilities are invalid"
        )
    post_scoring_digest = model_state_digest(model)
    if post_scoring_digest != restored_digest:
        raise DeterministicScientificFailure("candidate scoring changed restored model state")
    records = [
        {
            "row_id": row_id,
            "y_true": int(scoring_target.loc[row_id]),
            "probability_class_1": float(probability),
        }
        for row_id, probability in zip(expected_indices, probabilities, strict=True)
    ]
    metric = compute_roc_auc(
        [record["y_true"] for record in records],
        [record["probability_class_1"] for record in records],
    )
    if metric.status != "valid" or metric.value is None:
        raise DeterministicScientificFailure(
            "synthetic inner-validation ROC-AUC is not a valid finite candidate score"
        )
    return {
        "purpose": "candidate_selection",
        "membership_role": "inner_validation",
        "metric": metric.to_dict(),
        "prediction_semantics": {
            "probability_of_class": 1,
            "class_meaning": "bad/default",
            "transform": "sigmoid",
        },
        "prediction_records": records,
        "scoring_target_digest": _scoring_target_digest(records),
        "scoring_probability_digest": _scoring_probability_digest(records),
        "restored_model_state_digest": restored_digest,
        "post_scoring_model_state_digest": post_scoring_digest,
    }


def _preprocess_synthetic_partition(
    task: Mapping[str, Any],
    partition: SyntheticPartition,
    membership: SyntheticInnerMembership,
    *,
    repo_root: Path | None,
) -> tuple[
    pd.DataFrame,
    pd.Series,
    pd.DataFrame,
    pd.Series,
    pd.DataFrame,
    pd.Series,
    EarlyStoppingSplit,
    dict[str, Any],
]:
    seed = task["scientific_seed_bundle"]["early_stopping_holdout"]
    split = create_early_stopping_split(
        membership.inner_train_indices,
        partition.target.loc[list(membership.inner_train_indices)],
        seed=seed,
    )
    source = set(membership.inner_train_indices)
    gradient = set(split.train_indices)
    holdout = set(split.validation_indices)
    scoring = set(membership.inner_validation_indices)
    if not holdout or not holdout < source:
        raise DeterministicScientificFailure(
            "early-stopping holdout is not a strict subset of exact inner train"
        )
    if (
        gradient != source - holdout
        or gradient & holdout
        or gradient | holdout != source
    ):
        raise DeterministicScientificFailure(
            "gradient and early-stopping memberships do not partition exact inner train"
        )
    if scoring & (gradient | holdout):
        raise DeterministicScientificFailure(
            "inner-validation scoring membership overlaps a training role"
        )
    protocol_config = load_protocol_a_config(repo_root=repo_root)
    pipeline = ProtocolAPreprocessingPipeline(
        numeric_features=partition.numeric_features,
        categorical_features=partition.categorical_features,
        config=protocol_config,
    )
    gradient_features = partition.features.loc[list(split.train_indices)].copy(deep=True)
    gradient_target = partition.target.loc[list(split.train_indices)].copy(deep=True)
    holdout_features = partition.features.loc[list(split.validation_indices)].copy(deep=True)
    holdout_target = partition.target.loc[list(split.validation_indices)].copy(deep=True)
    scoring_features = partition.features.loc[
        list(membership.inner_validation_indices)
    ].copy(deep=True)
    scoring_target = partition.target.loc[
        list(membership.inner_validation_indices)
    ].copy(deep=True)
    pipeline.fit(gradient_features, gradient_target)
    train_matrix = pipeline.transform(gradient_features)
    validation_matrix = pipeline.transform(holdout_features)
    scoring_matrix = pipeline.transform(scoring_features)
    metadata = pipeline.get_metadata()
    if metadata["fitted_row_count"] != len(split.train_indices):
        raise DeterministicScientificFailure("preprocessing fitted-row boundary drifted")
    return (
        train_matrix,
        gradient_target,
        validation_matrix,
        holdout_target,
        scoring_matrix,
        scoring_target,
        split,
        metadata,
    )


def _result_digest(result: Mapping[str, Any]) -> str:
    payload = copy.deepcopy(dict(result))
    payload.pop("integrity", None)
    return sha256_canonical(payload)


def _execute_synthetic_inner_fit_core(
    task: ValidatedInnerTask,
    partition: SyntheticPartition,
    membership: SyntheticInnerMembership,
    *,
    repo_root: Path | None = None,
    training_overrides: Mapping[str, Any] | None = None,
    architecture_overrides: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    if not isinstance(task, ValidatedInnerTask):
        _fail("execution requires a ValidatedInnerTask")
    task = validate_frozen_inner_task(
        task.record,
        plan_validation=frozen_plan_validation_record(),
        repo_root=repo_root,
    )
    if training_overrides:
        _fail("canonical optimizer/scheduler/batch/training overrides are forbidden")
    if architecture_overrides:
        _fail("canonical architecture/class-convention overrides are forbidden")
    fixture = _validate_synthetic_partition(partition)
    validated_membership = _validate_synthetic_inner_membership(
        task.record, fixture, membership
    )
    try:
        (
            train,
            train_y,
            validation,
            validation_y,
            scoring,
            scoring_y,
            split,
            preprocessing,
        ) = (
            _preprocess_synthetic_partition(
                task.record,
                fixture,
                validated_membership,
                repo_root=repo_root,
            )
        )
        outcome = _train_canonical_inner(
            task.record, train, train_y, validation, validation_y
        )
        candidate_scoring = _score_restored_model(
            outcome.model, scoring, scoring_y, validated_membership
        )
    except CanonicalInnerRunnerError:
        raise
    except (NeuralInputError, PreprocessingError) as exc:
        raise InvalidInnerInputError(f"synthetic partition is not executable: {exc}") from exc
    except Exception as exc:
        raise InnerRuntimeFailure(f"single-inner synthetic execution failed: {exc}") from exc
    history = list(outcome.history)
    losses = [record["validation_loss"] for record in history]
    preprocessing_identity = {
        "protocol_id": "protocol_a",
        "protocol_path": "configs/protocols/protocol_a.yaml",
        "protocol_digest": "cf0dc5e342efe636dff2f0ac9dabcb4bdeca337c0a19f8c9414c7eaeaa499750",
        "pipeline": preprocessing["pipeline"],
        "pipeline_version": preprocessing["version"],
        "metadata_digest": sha256_canonical(preprocessing),
        "fitted_row_count": preprocessing["fitted_row_count"],
        "output_feature_count": len(preprocessing["final_output_feature_order"]),
        "fit_membership_role": "gradient_training",
        "gradient_row_identity_digest": sha256_canonical(list(split.train_indices)),
        "holdout_row_identity_digest": sha256_canonical(list(split.validation_indices)),
    }
    result: dict[str, Any] = {
        "schema_version": RESULT_SCHEMA_VERSION,
        "result_kind": RESULT_KIND,
        "execution_class": EXECUTION_CLASS,
        "publishable": False,
        "terminal_status": "SUCCESS",
        "logical_fit_id": task.record["logical_fit_id"],
        "logical_fit_key": task.record["logical_fit_key"],
        "task_record_digest": sha256_canonical(task.record),
        "task_bindings": {
            "scientific_contract_digest": task.record["scientific_contract_digest"],
            "task_plan_scientific_policy_digest": task.record[
                "task_plan_scientific_policy_digest"
            ],
            "frozen_task_plan_commit": FROZEN_TASK_PLAN_COMMIT,
            "frozen_task_plan_schema_version": FROZEN_TASK_PLAN_BINDING[
                "task_plan_schema_version"
            ],
            "frozen_task_plan_policy_digest": FROZEN_TASK_PLAN_BINDING[
                "task_plan_policy_digest"
            ],
            "frozen_task_plan_scientific_content_digest": task.plan_scientific_content_digest,
            "frozen_task_plan_bundle_digest": task.plan_bundle_digest,
            "frozen_split_authority_id": FROZEN_TASK_PLAN_BINDING["split_authority_id"],
            "frozen_split_authority_digest": FROZEN_TASK_PLAN_BINDING[
                "split_authority_digest"
            ],
        },
        "scientific_identity": {
            "dataset_id": task.record["dataset_id"],
            "model_id": task.record["model_id"],
            "outer_repeat": task.record["outer_repeat"],
            "outer_fold": task.record["outer_fold"],
            "outer_partition_key": task.record["outer_partition_key"],
            "outer_partition_ordinal": task.record["outer_partition_ordinal"],
            "inner_fold": task.record["inner_fold"],
        },
        "candidate": {
            "candidate_id": task.record["candidate_id"],
            "candidate_index": task.record["candidate_index"],
            "candidate_binding_digest": task.record["candidate_binding_digest"],
            "parameters": copy.deepcopy(task.record["candidate_parameters"]),
        },
        "split_binding": copy.deepcopy(task.record["split_binding"]),
        "scientific_seed_bundle": copy.deepcopy(task.record["scientific_seed_bundle"]),
        "training_policy": canonical_training_policy(task.record),
        "runtime_provenance": {
            "runner_id": RUNNER_ID,
            "runner_version": RUNNER_VERSION,
            "python_version": platform.python_version(),
            "pytorch_version": outcome.runtime["framework_version"],
            "device": outcome.runtime["resolved_device"],
            "deterministic_algorithms_requested": True,
            "deterministic_algorithms_enabled": outcome.runtime["deterministic_enabled"],
            "same_runtime_repeatability_scope": True,
            "cross_platform_bitwise_identity_claimed": False,
        },
        "synthetic_fixture": {
            "fixture_id": fixture.fixture_id,
            "fixture_digest": synthetic_fixture_digest(fixture),
            "row_count": len(fixture.row_ids),
            "feature_columns": list(fixture.features.columns),
            "target_semantics": "synthetic_binary_fixture_only_not_scientific_evidence",
        },
        "data_roles": _data_roles(validated_membership, split),
        "preprocessing": preprocessing_identity,
        "early_stopping": {
            "membership_role": "early_stopping_holdout",
            "quantity": "binary_cross_entropy_validation_loss",
            "holdout_seed": split.seed,
            "holdout_split_hash": split.split_hash,
            "source_row_count": len(validated_membership.inner_train_indices),
            "gradient_row_count": len(split.train_indices),
            "holdout_row_count": len(split.validation_indices),
            "overlap_count": len(set(split.train_indices) & set(split.validation_indices)),
            "union_matches_source": set(split.train_indices) | set(split.validation_indices)
            == set(validated_membership.inner_train_indices),
            "best_epoch_number_1_based": outcome.best_epoch_number_1_based,
            "epochs_executed": outcome.epochs_executed,
            "triggered": outcome.early_stopping_triggered,
            "stop_reason": outcome.stop_reason,
            "best_weights_restored": True,
        },
        "validation_history": {
            "records": history,
            "history_digest": sha256_canonical(history),
            "minimum_validation_loss": min(losses),
        },
        "best_validation_loss": outcome.best_validation_loss,
        "restored_validation_loss": outcome.restored_validation_loss,
        "candidate_scoring": candidate_scoring,
        "optimizer_runtime": outcome.optimizer,
        "model_architecture": outcome.architecture,
        "model_state_digest": outcome.model_state_digest,
    }
    return result


def execute_synthetic_inner_logical_fit(
    task: ValidatedInnerTask,
    partition: SyntheticPartition,
    membership: SyntheticInnerMembership,
    *,
    repo_root: Path | None = None,
    training_overrides: Mapping[str, Any] | None = None,
    architecture_overrides: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Execute, seal, and validate one synthetic logical fit.

    The validator independently reconstructs this same core payload from frozen
    inputs.  Keeping construction here prevents result-provided model output
    from becoming an authority and avoids recursive validation.
    """

    result = _execute_synthetic_inner_fit_core(
        task,
        partition,
        membership,
        repo_root=repo_root,
        training_overrides=training_overrides,
        architecture_overrides=architecture_overrides,
    )
    result["integrity"] = {
        "algorithm": "sha256-canonical-json",
        "scope": "all_fields_except_integrity",
        "result_sha256": _result_digest(result),
    }
    return validate_inner_result(result, repo_root=repo_root)


def validate_inner_result(
    result: Any, *, repo_root: Path | None = None
) -> dict[str, Any]:
    root = _exact_keys(
        result,
        {
            "schema_version",
            "result_kind",
            "execution_class",
            "publishable",
            "terminal_status",
            "logical_fit_id",
            "logical_fit_key",
            "task_record_digest",
            "task_bindings",
            "scientific_identity",
            "candidate",
            "split_binding",
            "scientific_seed_bundle",
            "training_policy",
            "runtime_provenance",
            "synthetic_fixture",
            "data_roles",
            "preprocessing",
            "early_stopping",
            "validation_history",
            "best_validation_loss",
            "restored_validation_loss",
            "candidate_scoring",
            "optimizer_runtime",
            "model_architecture",
            "model_state_digest",
            "integrity",
        },
        "result",
    )
    if root["schema_version"] != RESULT_SCHEMA_VERSION or root["result_kind"] != RESULT_KIND:
        _fail("result schema/kind drifted")
    if root["execution_class"] != EXECUTION_CLASS or root["publishable"] is not False:
        _fail("P7C.7C.1 accepts only SYNTHETIC_VALIDATION results")
    if root["terminal_status"] != "SUCCESS" or root["terminal_status"] not in TERMINAL_OUTCOMES:
        _fail("successful result terminal status drifted")
    bindings = _exact_keys(
        root["task_bindings"],
        {
            "scientific_contract_digest",
            "task_plan_scientific_policy_digest",
            "frozen_task_plan_commit",
            "frozen_task_plan_schema_version",
            "frozen_task_plan_policy_digest",
            "frozen_task_plan_scientific_content_digest",
            "frozen_task_plan_bundle_digest",
            "frozen_split_authority_id",
            "frozen_split_authority_digest",
        },
        "result.task_bindings",
    )
    if (
        bindings["scientific_contract_digest"]
        != "dceb064ccc61c21d1d80de8e2a48ccdf292c4c0a4ef1c34b6b40dc24001bbd5c"
        or bindings["frozen_task_plan_commit"] != FROZEN_TASK_PLAN_COMMIT
        or bindings["frozen_task_plan_schema_version"]
        != FROZEN_TASK_PLAN_BINDING["task_plan_schema_version"]
        or bindings["frozen_task_plan_policy_digest"]
        != FROZEN_TASK_PLAN_BINDING["task_plan_policy_digest"]
        or bindings["frozen_task_plan_scientific_content_digest"]
        != FROZEN_PLAN_SCIENTIFIC_CONTENT_DIGEST
        or bindings["frozen_task_plan_bundle_digest"] != FROZEN_PLAN_BUNDLE_DIGEST
        or bindings["frozen_split_authority_id"]
        != FROZEN_TASK_PLAN_BINDING["split_authority_id"]
        or bindings["frozen_split_authority_digest"]
        != FROZEN_TASK_PLAN_BINDING["split_authority_digest"]
    ):
        _fail("result frozen task/contract binding drifted")
    identity = root["scientific_identity"]
    candidate_result = root["candidate"]
    if not isinstance(identity, dict) or not isinstance(candidate_result, dict):
        _fail("result scientific/candidate identity must be mappings")
    sources = load_plan_sources(repo_root=repo_root)
    try:
        partition = outer_partitions(sources)[identity["outer_partition_ordinal"]]
        candidate = sources.candidates_by_model[identity["model_id"]][
            candidate_result["candidate_index"]
        ]
        expected_task = build_inner_task(
            sources,
            partition,
            identity["model_id"],
            candidate_result["candidate_index"],
            candidate,
            identity["inner_fold"],
        )
    except (KeyError, IndexError, TypeError) as exc:
        raise InvalidInnerInputError("result references unknown frozen task identity") from exc
    if identity != {
        "dataset_id": expected_task["dataset_id"],
        "model_id": expected_task["model_id"],
        "outer_repeat": expected_task["outer_repeat"],
        "outer_fold": expected_task["outer_fold"],
        "outer_partition_key": expected_task["outer_partition_key"],
        "outer_partition_ordinal": expected_task["outer_partition_ordinal"],
        "inner_fold": expected_task["inner_fold"],
    }:
        _fail("result scientific identity differs from frozen task")
    if candidate_result != {
        "candidate_id": expected_task["candidate_id"],
        "candidate_index": expected_task["candidate_index"],
        "candidate_binding_digest": expected_task["candidate_binding_digest"],
        "parameters": expected_task["candidate_parameters"],
    }:
        _fail("result candidate identity/parameters differ from frozen task")
    if (
        root["logical_fit_id"] != expected_task["logical_fit_id"]
        or root["logical_fit_key"] != expected_task["logical_fit_key"]
        or root["task_record_digest"] != sha256_canonical(expected_task)
        or root["split_binding"] != expected_task["split_binding"]
        or root["scientific_seed_bundle"] != expected_task["scientific_seed_bundle"]
        or bindings["task_plan_scientific_policy_digest"]
        != expected_task["task_plan_scientific_policy_digest"]
    ):
        _fail("result task binding differs from frozen logical fit")
    seeds = _exact_keys(
        root["scientific_seed_bundle"], {"policy_id", *INNER_STREAMS},
        "result.scientific_seed_bundle",
    )
    if seeds["policy_id"] != "P7_CANONICAL_COMMON_SEED_V1" or any(
        type(seeds[stream]) is not int or not 0 <= seeds[stream] <= 2147483646
        for stream in INNER_STREAMS
    ):
        _fail("result scientific seed bundle drifted")
    policy = root["training_policy"]
    if policy != canonical_training_policy(expected_task):
        _fail("result canonical training policy drifted")
    expected_optimizer = policy["optimizer"]
    runtime_optimizer = root["optimizer_runtime"]
    if runtime_optimizer != {
        "class": "torch.optim.rmsprop.RMSprop",
        "learning_rate": float(expected_optimizer["learning_rate"]),
        "alpha": 0.99,
        "eps": 1.0e-8,
        "momentum": 0.0,
        "centered": False,
        "weight_decay": float(expected_optimizer["weight_decay"]),
        "parameter_scope": "all_model_parameters_same_collection_as_model.parameters",
        "scheduler": "none",
    }:
        _fail("result RMSProp runtime construction drifted")
    early = _exact_keys(
        root["early_stopping"],
        {
            "membership_role",
            "quantity",
            "holdout_seed",
            "holdout_split_hash",
            "source_row_count",
            "gradient_row_count",
            "holdout_row_count",
            "overlap_count",
            "union_matches_source",
            "best_epoch_number_1_based",
            "epochs_executed",
            "triggered",
            "stop_reason",
            "best_weights_restored",
        },
        "result.early_stopping",
    )
    history = _exact_keys(
        root["validation_history"],
        {"records", "history_digest", "minimum_validation_loss"},
        "result.validation_history",
    )
    records = history.get("records") if isinstance(history, dict) else None
    if not isinstance(records, list) or not records:
        _fail("result validation history is empty")
    absolute_best = math.inf
    patience_reference: float | None = None
    epochs_without_significant_improvement = 0
    for index, record in enumerate(records, start=1):
        epoch = _exact_keys(
            record,
            {
                "epoch_number_1_based",
                "validation_loss",
                "patience_improved",
                "best_state_improved",
            },
            f"result.validation_history.records[{index - 1}]",
        )
        loss = epoch["validation_loss"]
        if (
            epoch["epoch_number_1_based"] != index
            or type(epoch["patience_improved"]) is not bool
            or type(epoch["best_state_improved"]) is not bool
            or not isinstance(loss, (int, float))
            or isinstance(loss, bool)
            or not math.isfinite(float(loss))
        ):
            _fail("result validation history epoch ordering/flags drifted")
        expected_best_improved = float(loss) < absolute_best
        expected_patience_improved = (
            patience_reference is None
            or float(loss) < patience_reference - 0.0001
        )
        if (
            epoch["best_state_improved"] is not expected_best_improved
            or epoch["patience_improved"] is not expected_patience_improved
        ):
            _fail("result validation history improvement semantics drifted")
        if expected_best_improved:
            absolute_best = float(loss)
        if expected_patience_improved:
            patience_reference = float(loss)
            epochs_without_significant_improvement = 0
        else:
            epochs_without_significant_improvement += 1
    if history.get("history_digest") != sha256_canonical(records):
        _fail("result validation history digest mismatch")
    losses = [record.get("validation_loss") for record in records]
    if any(not isinstance(loss, (int, float)) or isinstance(loss, bool) or not math.isfinite(float(loss)) for loss in losses):
        _fail("result validation history contains non-finite loss")
    minimum = min(float(loss) for loss in losses)
    minimum_epoch = losses.index(min(losses)) + 1
    expected_triggered = epochs_without_significant_improvement >= 20
    expected_stop_reason = (
        "EARLY_STOPPING_PATIENCE_EXHAUSTED"
        if expected_triggered
        else "MAX_EPOCHS_REACHED"
    )
    if (
        history.get("minimum_validation_loss") != minimum
        or root["best_validation_loss"] != minimum
        or root["restored_validation_loss"] != minimum
        or early.get("best_epoch_number_1_based") != minimum_epoch
        or early.get("epochs_executed") != len(records)
        or not early.get("best_weights_restored")
        or early.get("overlap_count") != 0
        or early.get("union_matches_source") is not True
        or early.get("triggered") is not expected_triggered
        or early.get("stop_reason") != expected_stop_reason
        or (not expected_triggered and len(records) != 200)
        or not 1 <= early["best_epoch_number_1_based"] <= early["epochs_executed"] <= 200
    ):
        _fail("result early-stopping/best-epoch semantics drifted")
    runtime = _exact_keys(
        root["runtime_provenance"],
        {
            "runner_id",
            "runner_version",
            "python_version",
            "pytorch_version",
            "device",
            "deterministic_algorithms_requested",
            "deterministic_algorithms_enabled",
            "same_runtime_repeatability_scope",
            "cross_platform_bitwise_identity_claimed",
        },
        "result.runtime_provenance",
    )
    if (
        runtime.get("runner_id") != RUNNER_ID
        or runtime.get("runner_version") != RUNNER_VERSION
        or runtime.get("device") != "cpu"
        or not isinstance(runtime.get("python_version"), str)
        or not isinstance(runtime.get("pytorch_version"), str)
        or runtime.get("deterministic_algorithms_requested") is not True
        or runtime.get("deterministic_algorithms_enabled") is not True
        or runtime.get("same_runtime_repeatability_scope") is not True
        or runtime.get("cross_platform_bitwise_identity_claimed") is not False
    ):
        _fail("result runtime provenance drifted")
    fixture = _exact_keys(
        root["synthetic_fixture"],
        {"fixture_id", "fixture_digest", "row_count", "feature_columns", "target_semantics"},
        "result.synthetic_fixture",
    )
    expected_fixture = build_synthetic_fixture()
    if fixture != {
        "fixture_id": SYNTHETIC_FIXTURE_ID,
        "fixture_digest": synthetic_fixture_digest(expected_fixture),
        "row_count": len(expected_fixture.row_ids),
        "feature_columns": list(expected_fixture.features.columns),
        "target_semantics": "synthetic_binary_fixture_only_not_scientific_evidence",
    }:
        _fail("result synthetic-only provenance drifted")
    expected_membership = build_synthetic_inner_membership(
        expected_task, expected_fixture
    )
    try:
        (
            _,
            _,
            validation_matrix,
            _,
            _,
            _,
            expected_split,
            expected_preprocessing,
        ) = (
            _preprocess_synthetic_partition(
                expected_task,
                expected_fixture,
                expected_membership,
                repo_root=repo_root,
            )
        )
    except Exception as exc:
        raise InvalidInnerInputError(f"cannot reconstruct synthetic validation provenance: {exc}") from exc
    expected_preprocessing_identity = {
        "protocol_id": "protocol_a",
        "protocol_path": "configs/protocols/protocol_a.yaml",
        "protocol_digest": "cf0dc5e342efe636dff2f0ac9dabcb4bdeca337c0a19f8c9414c7eaeaa499750",
        "pipeline": expected_preprocessing["pipeline"],
        "pipeline_version": expected_preprocessing["version"],
        "metadata_digest": sha256_canonical(expected_preprocessing),
        "fitted_row_count": expected_preprocessing["fitted_row_count"],
        "output_feature_count": len(expected_preprocessing["final_output_feature_order"]),
        "fit_membership_role": "gradient_training",
        "gradient_row_identity_digest": sha256_canonical(list(expected_split.train_indices)),
        "holdout_row_identity_digest": sha256_canonical(list(expected_split.validation_indices)),
    }
    if root["data_roles"] != _data_roles(expected_membership, expected_split):
        _fail("result three-way membership role provenance drifted")
    if root["preprocessing"] != expected_preprocessing_identity:
        _fail("result preprocessing identity/provenance drifted")
    if (
        early["membership_role"] != "early_stopping_holdout"
        or early["quantity"] != "binary_cross_entropy_validation_loss"
        or early["holdout_seed"] != expected_split.seed
        or early["holdout_split_hash"] != expected_split.split_hash
        or early["source_row_count"] != expected_membership.inner_train_count
        or early["gradient_row_count"] != len(expected_split.train_indices)
        or early["holdout_row_count"] != len(expected_split.validation_indices)
    ):
        _fail("result holdout identity differs from the supplied scientific seed")
    architecture = _exact_keys(
        root["model_architecture"],
        {
            "network",
            "input_dimension",
            "hidden_layers",
            "activation",
            "output_dimension",
            "dropout",
            "batch_normalization",
            "outputs",
            "positive_class_semantics",
            "trainable_parameter_count",
        },
        "result.model_architecture",
    )
    parameters = expected_task["candidate_parameters"]
    dimensions = [validation_matrix.shape[1], *parameters["hidden_units"], 1]
    parameter_count = sum(
        dimensions[index] * dimensions[index + 1] + dimensions[index + 1]
        for index in range(len(dimensions) - 1)
    )
    if parameters["batch_normalization"]:
        parameter_count += 2 * sum(parameters["hidden_units"])
    if architecture != {
        "network": "ConfigurableMLP",
        "input_dimension": validation_matrix.shape[1],
        "hidden_layers": parameters["hidden_units"],
        "activation": "relu",
        "output_dimension": 1,
        "dropout": parameters["dropout"],
        "batch_normalization": parameters["batch_normalization"],
        "outputs": "logits",
        "positive_class_semantics": "P(class 1) = P(bad/default) after sigmoid at prediction boundary",
        "trainable_parameter_count": parameter_count,
    }:
        _fail("result model architecture differs from the frozen candidate/contract")
    if (
        not isinstance(root["model_state_digest"], str)
        or len(root["model_state_digest"]) != 64
        or any(character not in "0123456789abcdef" for character in root["model_state_digest"])
    ):
        _fail("result model-state digest is malformed")
    _validate_candidate_scoring(
        root["candidate_scoring"],
        fixture=expected_fixture,
        membership=expected_membership,
        model_digest=root["model_state_digest"],
    )
    try:
        authoritative_task = validate_frozen_inner_task(
            expected_task,
            plan_validation=frozen_plan_validation_record(),
            repo_root=repo_root,
        )
        authoritative_result = _execute_synthetic_inner_fit_core(
            authoritative_task,
            expected_fixture,
            expected_membership,
            repo_root=repo_root,
        )
    except CanonicalInnerRunnerError:
        raise
    except Exception as exc:
        raise InvalidInnerInputError(
            f"cannot reconstruct authoritative synthetic model evidence: {exc}"
        ) from exc
    supplied_payload = copy.deepcopy(root)
    supplied_payload.pop("integrity")
    if supplied_payload != authoritative_result:
        _fail(
            "result differs from authoritative deterministic synthetic reconstruction"
        )
    integrity = _exact_keys(
        root["integrity"], {"algorithm", "scope", "result_sha256"},
        "result.integrity",
    )
    expected_digest = _result_digest(root)
    if integrity != {
        "algorithm": "sha256-canonical-json",
        "scope": "all_fields_except_integrity",
        "result_sha256": expected_digest,
    }:
        _fail("result integrity digest mismatch")
    return copy.deepcopy(root)


def write_inner_result(
    result: Mapping[str, Any], output_file: str | Path, *, repo_root: Path | None = None
) -> Path:
    validated = validate_inner_result(result, repo_root=repo_root)
    target = Path(output_file)
    if target.exists():
        _fail("refusing to overwrite an existing result path")
    target.parent.mkdir(parents=True, exist_ok=True)
    raw = (canonical_json(validated) + "\n").encode("utf-8")
    with target.open("xb") as handle:
        handle.write(raw)
    return target


def load_inner_result(
    path: str | Path, *, repo_root: Path | None = None
) -> dict[str, Any]:
    file_path = Path(path)
    try:
        raw = file_path.read_bytes()
        payload = json.loads(raw.decode("utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise InvalidInnerInputError(f"cannot read inner result: {exc}") from exc
    if raw != (canonical_json(payload) + "\n").encode("utf-8"):
        _fail("result file is not canonical UTF-8 JSON with one LF")
    return validate_inner_result(payload, repo_root=repo_root)


def _add_selector(parser: argparse.ArgumentParser) -> None:
    selector = parser.add_mutually_exclusive_group(required=True)
    selector.add_argument("--logical-fit-id")
    selector.add_argument("--logical-fit-key")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Validate one frozen task or run synthetic-only single-fit validation."
    )
    parser.add_argument("--repo-root", type=Path, default=None)
    commands = parser.add_subparsers(dest="command", required=True)
    validate_task = commands.add_parser("validate-inner-task")
    validate_task.add_argument("--plan-dir", type=Path, required=True)
    _add_selector(validate_task)
    run = commands.add_parser("run-synthetic-inner")
    run.add_argument("--plan-dir", type=Path, required=True)
    _add_selector(run)
    run.add_argument("--fixture-id", choices=(SYNTHETIC_FIXTURE_ID,), required=True)
    run.add_argument("--output-file", type=Path, required=True)
    validate_result = commands.add_parser("validate-inner-result")
    validate_result.add_argument("--result-file", type=Path, required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    try:
        if args.command == "validate-inner-result":
            result = load_inner_result(args.result_file, repo_root=args.repo_root)
            output = {
                "valid": True,
                "execution_class": result["execution_class"],
                "logical_fit_id": result["logical_fit_id"],
                "result_sha256": result["integrity"]["result_sha256"],
            }
        else:
            task = load_validated_inner_task(
                args.plan_dir,
                logical_fit_id=args.logical_fit_id,
                logical_fit_key=args.logical_fit_key,
                repo_root=args.repo_root,
            )
            if args.command == "validate-inner-task":
                output = {
                    "valid": True,
                    "record_kind": task.record["record_kind"],
                    "logical_fit_id": task.record["logical_fit_id"],
                    "execution_performed": False,
                }
            else:
                fixture = build_synthetic_fixture(args.fixture_id)
                membership = build_synthetic_inner_membership(task.record, fixture)
                result = execute_synthetic_inner_logical_fit(
                    task, fixture, membership, repo_root=args.repo_root
                )
                write_inner_result(result, args.output_file, repo_root=args.repo_root)
                output = {
                    "valid": True,
                    "execution_class": EXECUTION_CLASS,
                    "logical_fit_id": result["logical_fit_id"],
                    "result_sha256": result["integrity"]["result_sha256"],
                    "output_file": str(args.output_file),
                }
        print(canonical_json(output))
        return 0
    except CanonicalInnerRunnerError as exc:
        print(
            canonical_json(
                {"valid": False, "terminal_outcome": exc.terminal_outcome, "error": str(exc)}
            ),
            file=sys.stderr,
        )
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
