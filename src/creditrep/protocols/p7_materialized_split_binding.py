"""Materialize P3C membership evidence for the frozen P7 task plan.

This is a provenance-only boundary.  It reads persisted P3C split metadata and
the canonical task plan, validates their exact logical correspondence, and
creates one immutable binding manifest.  It never loads dataset rows or imports
preprocessing, model, optimizer, training, metric, or execution modules.
"""

from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import tempfile
from typing import Any, Mapping, Sequence

import yaml

from creditrep.config.loader import canonical_json, sha256_canonical
from creditrep.config.nested import parse_nested_cv_config
from creditrep.datasets.registry import find_repo_root
from creditrep.protocols.p7_canonical_task_plan import (
    CHECKSUMS_FILE,
    INNER_TASKS_FILE,
    MANIFEST_FILE,
    OUTER_SLOTS_FILE,
    PLAN_FILES,
    frozen_p7c7b2_task_plan_binding,
    load_plan_sources,
    validate_plan,
)
from creditrep.protocols.p7_canonical_split_authority import (
    authority_digest as split_authority_digest,
    derive_split_seed,
)
from creditrep.splitting.hashing import split_hash


class P7MaterializedSplitBindingError(ValueError):
    """Persisted split evidence, task mapping, or manifest is invalid."""


SCHEMA_VERSION = 1
ARTIFACT_KIND = "P7_MATERIALIZED_P3C_SPLIT_BINDING_MANIFEST"
BINDING_STATUS = "IMPLEMENTATION_UNDER_REVIEW"
P3C_ARTIFACT_SCHEMA_VERSION = "0.1.0"
P3C_DEFINITION_SCHEMA_VERSION = "0.1.0"
ROW_IDENTITY_SEMANTICS = "zero_based_positional_indices_consumed_with_pandas_iloc"
MEMBERSHIP_DIGEST_DOMAIN = "p7-materialized-p3c-membership-v1"
MATERIALIZED_SPLIT_DIGEST_DOMAIN = "p7-materialized-p3c-split-v1"
MANIFEST_DIGEST_DOMAIN = "p7-materialized-p3c-split-binding-manifest-v1"

SCIENTIFIC_CONTRACT_COMMIT = "99f907f0a5a8e22daa848396ea7c34799d4d4ecf"
SCIENTIFIC_CONTRACT_DIGEST = "dceb064ccc61c21d1d80de8e2a48ccdf292c4c0a4ef1c34b6b40dc24001bbd5c"
FROZEN_TASK_PLAN_BINDING = frozen_p7c7b2_task_plan_binding()
CANONICAL_TASK_PLAN_COMMIT = FROZEN_TASK_PLAN_BINDING["frozen_task_plan_commit"]
CANONICAL_TASK_PLAN_SCIENTIFIC_CONTENT_DIGEST = FROZEN_TASK_PLAN_BINDING[
    "scientific_content_digest"
]
CANONICAL_TASK_PLAN_BUNDLE_DIGEST = FROZEN_TASK_PLAN_BINDING["bundle_digest"]
DOWNSTREAM_REBIND_COMMIT = "c7c3e9007b82e3c6f50258e1e9afeee3b2360fde"
P3C_SOURCE_FILE = Path("nested_cv/outer_folds.json")

MEMBERSHIP_KINDS = (
    "outer_train",
    "outer_test",
    "inner_train",
    "inner_validation",
)


def _fail(field: str, message: str) -> None:
    raise P7MaterializedSplitBindingError(f"{field}: {message}")


def _exact_keys(value: Any, expected: set[str], field: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        _fail(field, "must be a mapping")
    actual = set(value)
    if actual != expected:
        _fail(
            field,
            f"closed schema mismatch; missing={sorted(expected - actual)}, "
            f"unknown={sorted(actual - expected)}",
        )
    return value


def _integer(value: Any, field: str, *, minimum: int = 0) -> int:
    if type(value) is not int or value < minimum:
        _fail(field, f"must be an integer >= {minimum}")
    return value


def _sha256(value: Any, field: str) -> str:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        _fail(field, "must be a lowercase SHA-256 hex digest")
    return value


def _canonical_bytes(value: Mapping[str, Any]) -> bytes:
    return (canonical_json(value) + "\n").encode("utf-8")


def _read_json(path: Path, field: str) -> dict[str, Any]:
    if path.is_symlink() or not path.is_file():
        _fail(field, "must be a regular non-symlink file")
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise P7MaterializedSplitBindingError(f"{field}: cannot read JSON") from exc
    if not isinstance(value, dict):
        _fail(field, "must contain one JSON object")
    return value


def _read_canonical_json(path: Path, field: str) -> dict[str, Any]:
    value = _read_json(path, field)
    if path.read_bytes() != _canonical_bytes(value):
        _fail(field, "must be canonical UTF-8 JSON with one LF terminator")
    return value


def _validate_indices(value: Any, field: str, *, row_count: int) -> tuple[int, ...]:
    if not isinstance(value, list):
        _fail(field, "must be an array")
    indices: list[int] = []
    for offset, item in enumerate(value):
        if type(item) is not int:
            _fail(f"{field}[{offset}]", "must be an integer position")
        if item < 0 or item >= row_count:
            _fail(f"{field}[{offset}]", f"position must be in 0..{row_count - 1}")
        indices.append(item)
    if len(set(indices)) != len(indices):
        _fail(field, "contains duplicate row positions")
    if indices != sorted(indices):
        _fail(field, "P3C positional membership must be sorted ascending")
    return tuple(indices)


def _validate_class_counts(value: Any, field: str, *, membership_count: int) -> None:
    counts = _exact_keys(value, {"0", "1"}, field)
    for key in ("0", "1"):
        _integer(counts[key], f"{field}.{key}")
    if sum(counts.values()) != membership_count:
        _fail(field, "class-count total does not match membership count")


def membership_digest(membership_kind: str, indices: Sequence[int]) -> str:
    """Hash a canonical positional membership array with domain separation."""

    if membership_kind not in MEMBERSHIP_KINDS:
        _fail("membership_kind", "is not a supported membership domain")
    canonical_indices = list(indices)
    if any(type(item) is not int or item < 0 for item in canonical_indices):
        _fail("indices", "must contain non-negative integer positions")
    if len(set(canonical_indices)) != len(canonical_indices):
        _fail("indices", "contains duplicate positions")
    if canonical_indices != sorted(canonical_indices):
        _fail("indices", "must be sorted ascending")
    return sha256_canonical(
        {
            "domain": MEMBERSHIP_DIGEST_DOMAIN,
            "membership_kind": membership_kind,
            "indices": canonical_indices,
        }
    )


def _validate_p3c_manifest(
    manifest: dict[str, Any], config: dict[str, Any], folds: dict[str, Any], field: str
) -> dict[str, Any]:
    _exact_keys(
        manifest,
        {
            "schema_version",
            "experiment_id",
            "experiment_name",
            "status",
            "result_scope",
            "publishable",
            "dataset",
            "nested_cv",
            "preprocessing",
            "provenance",
            "reserved_artifacts",
        },
        field,
    )
    if manifest["schema_version"] != P3C_ARTIFACT_SCHEMA_VERSION:
        _fail(f"{field}.schema_version", "unexpected P3C artifact schema")
    if manifest["status"] != "completed":
        _fail(f"{field}.status", "must be completed")
    if manifest["result_scope"] != "preprocessing_validation" or manifest["publishable"] is not False:
        _fail(field, "must be non-publishable preprocessing-validation evidence")

    dataset = _exact_keys(
        manifest["dataset"],
        {
            "id",
            "source_file",
            "checksum_sha256",
            "checksum_declared_sha256",
            "checksum_match",
            "row_count",
            "feature_count",
        },
        f"{field}.dataset",
    )
    if dataset["checksum_match"] is not True:
        _fail(f"{field}.dataset.checksum_match", "accepted evidence requires a verified checksum")
    if dataset["id"] != folds["dataset_id"] or config["dataset"]["id"] != folds["dataset_id"]:
        _fail(f"{field}.dataset.id", "must exactly match config and split definition")
    if dataset["checksum_sha256"] != folds["dataset_checksum"]:
        _fail(f"{field}.dataset.checksum_sha256", "does not match split definition")
    if dataset["row_count"] != folds["row_count"]:
        _fail(f"{field}.dataset.row_count", "does not match split definition")
    _integer(dataset["feature_count"], f"{field}.dataset.feature_count", minimum=1)

    nested = _exact_keys(
        manifest["nested_cv"],
        {
            "manifest",
            "outer_folds",
            "outer_folds_csv",
            "nested_cv_hash",
            "outer_fold_count",
            "inner_fold_count",
        },
        f"{field}.nested_cv",
    )
    if nested["manifest"] != "nested_cv/manifest.json":
        _fail(f"{field}.nested_cv.manifest", "unexpected portable artifact location")
    if nested["outer_folds"] != P3C_SOURCE_FILE.as_posix():
        _fail(f"{field}.nested_cv.outer_folds", "unexpected portable artifact location")
    if nested["outer_folds_csv"] != "nested_cv/outer_folds.csv":
        _fail(f"{field}.nested_cv.outer_folds_csv", "unexpected portable artifact location")
    if nested["nested_cv_hash"] != folds["nested_cv_hash"]:
        _fail(f"{field}.nested_cv.nested_cv_hash", "does not match split definition")

    preprocessing = _exact_keys(
        manifest["preprocessing"],
        {"protocol_name", "protocol_version", "protocol_config_hash"},
        f"{field}.preprocessing",
    )
    provenance = _exact_keys(
        manifest["provenance"],
        {
            "git_available",
            "git_commit",
            "git_dirty",
            "config_hash",
            "created_at_utc",
            "package_version",
            "protocol_config_hash",
        },
        f"{field}.provenance",
    )
    _sha256(provenance["config_hash"], f"{field}.provenance.config_hash")
    _sha256(preprocessing["protocol_config_hash"], f"{field}.preprocessing.protocol_config_hash")
    if provenance["protocol_config_hash"] != preprocessing["protocol_config_hash"]:
        _fail(f"{field}.provenance.protocol_config_hash", "does not match preprocessing binding")
    if split_hash(config) != provenance["config_hash"]:
        _fail(f"{field}.provenance.config_hash", "does not seal config.yaml")

    reserved = _exact_keys(
        manifest["reserved_artifacts"],
        {"metrics", "predictions", "trained_model", "plots"},
        f"{field}.reserved_artifacts",
    )
    if any(value is not None for value in reserved.values()):
        _fail(f"{field}.reserved_artifacts", "P3C binding source must contain no model outputs")
    return {
        "artifact_schema_version": manifest["schema_version"],
        "dataset_source_file": dataset["source_file"],
        "config_hash": provenance["config_hash"],
        "protocol_name": preprocessing["protocol_name"],
        "protocol_version": preprocessing["protocol_version"],
        "protocol_config_hash": preprocessing["protocol_config_hash"],
    }


def _validate_p3c_definition(
    folds: dict[str, Any], config: dict[str, Any], field: str
) -> dict[str, Any]:
    _exact_keys(
        folds,
        {
            "schema_version",
            "dataset_id",
            "row_count",
            "outer_strategy",
            "outer_n_repeats",
            "outer_n_splits",
            "inner_strategy",
            "inner_n_splits",
            "shuffle",
            "base_seed",
            "dataset_checksum",
            "outer_folds",
            "nested_cv_hash",
        },
        field,
    )
    if folds["schema_version"] != P3C_DEFINITION_SCHEMA_VERSION:
        _fail(f"{field}.schema_version", "unexpected P3C split-definition schema")
    row_count = _integer(folds["row_count"], f"{field}.row_count", minimum=1)
    repeats = _integer(folds["outer_n_repeats"], f"{field}.outer_n_repeats", minimum=1)
    outer_splits = _integer(folds["outer_n_splits"], f"{field}.outer_n_splits", minimum=2)
    inner_splits = _integer(folds["inner_n_splits"], f"{field}.inner_n_splits", minimum=2)
    _integer(folds["base_seed"], f"{field}.base_seed")
    if folds["shuffle"] is not True:
        _fail(f"{field}.shuffle", "canonical P3C protocol requires true")
    _sha256(folds["nested_cv_hash"], f"{field}.nested_cv_hash")
    if split_hash({key: value for key, value in folds.items() if key != "nested_cv_hash"}) != folds["nested_cv_hash"]:
        _fail(f"{field}.nested_cv_hash", "does not seal the persisted definition")

    cross_validation = _exact_keys(config["cross_validation"], {"inner", "outer"}, "config.cross_validation")
    outer_config = _exact_keys(
        cross_validation["outer"],
        {"n_repeats", "n_splits", "random_seed", "shuffle", "strategy"},
        "config.cross_validation.outer",
    )
    inner_config = _exact_keys(
        cross_validation["inner"],
        {"n_splits", "random_seed_policy", "shuffle", "strategy"},
        "config.cross_validation.inner",
    )
    expected_config_values = (
        outer_config["n_repeats"],
        outer_config["n_splits"],
        outer_config["random_seed"],
        outer_config["shuffle"],
        outer_config["strategy"],
        inner_config["n_splits"],
        inner_config["strategy"],
    )
    actual_values = (
        repeats,
        outer_splits,
        folds["base_seed"],
        folds["shuffle"],
        folds["outer_strategy"],
        inner_splits,
        folds["inner_strategy"],
    )
    if expected_config_values != actual_values or inner_config["shuffle"] is not True:
        _fail(field, "split protocol does not match sealed config.yaml")

    outer_items = folds["outer_folds"]
    if not isinstance(outer_items, list) or len(outer_items) != repeats * outer_splits:
        _fail(f"{field}.outer_folds", "outer fold cardinality drifted")
    all_rows = set(range(row_count))
    outer_by_coordinate: dict[tuple[int, int], dict[str, Any]] = {}
    normalized: dict[tuple[int, int, int], dict[str, Any]] = {}
    test_seen_by_repeat = {repeat: [] for repeat in range(repeats)}

    for outer_offset, outer in enumerate(outer_items):
        outer_field = f"{field}.outer_folds[{outer_offset}]"
        _exact_keys(
            outer,
            {
                "outer_fold_id",
                "repeat_index",
                "fold_index",
                "train_indices",
                "test_indices",
                "train_class_counts",
                "test_class_counts",
                "seed",
                "split_hash",
                "inner_folds",
            },
            outer_field,
        )
        repeat = _integer(outer["repeat_index"], f"{outer_field}.repeat_index")
        fold_index = _integer(outer["fold_index"], f"{outer_field}.fold_index")
        if repeat >= repeats or fold_index >= outer_splits:
            _fail(outer_field, "coordinate is outside declared protocol")
        coordinate = (repeat, fold_index)
        if coordinate in outer_by_coordinate:
            _fail(outer_field, "duplicate outer coordinate")
        expected_outer_id = f"repeat_{repeat:02d}_fold_{fold_index:02d}"
        if outer["outer_fold_id"] != expected_outer_id:
            _fail(f"{outer_field}.outer_fold_id", "does not match exact P3C coordinate encoding")
        train = _validate_indices(outer["train_indices"], f"{outer_field}.train_indices", row_count=row_count)
        test = _validate_indices(outer["test_indices"], f"{outer_field}.test_indices", row_count=row_count)
        if set(train) & set(test) or set(train) | set(test) != all_rows:
            _fail(outer_field, "outer train/test must be disjoint complete complements")
        _validate_class_counts(outer["train_class_counts"], f"{outer_field}.train_class_counts", membership_count=len(train))
        _validate_class_counts(outer["test_class_counts"], f"{outer_field}.test_class_counts", membership_count=len(test))
        _integer(outer["seed"], f"{outer_field}.seed")
        _sha256(outer["split_hash"], f"{outer_field}.split_hash")
        test_seen_by_repeat[repeat].extend(test)

        inner_items = outer["inner_folds"]
        if not isinstance(inner_items, list) or len(inner_items) != inner_splits:
            _fail(f"{outer_field}.inner_folds", "inner fold cardinality drifted")
        validation_seen: list[int] = []
        for inner_index, inner in enumerate(inner_items):
            inner_field = f"{outer_field}.inner_folds[{inner_index}]"
            _exact_keys(
                inner,
                {
                    "parent_outer_fold_id",
                    "inner_fold_id",
                    "train_indices",
                    "validation_indices",
                    "train_class_counts",
                    "validation_class_counts",
                    "seed",
                    "split_hash",
                },
                inner_field,
            )
            expected_inner_id = f"{expected_outer_id}_inner_{inner_index:02d}"
            if inner["parent_outer_fold_id"] != expected_outer_id or inner["inner_fold_id"] != expected_inner_id:
                _fail(inner_field, "parent or inner fold identity mismatch")
            inner_train = _validate_indices(inner["train_indices"], f"{inner_field}.train_indices", row_count=row_count)
            validation = _validate_indices(inner["validation_indices"], f"{inner_field}.validation_indices", row_count=row_count)
            if set(inner_train) & set(validation):
                _fail(inner_field, "inner train/validation overlap")
            if set(inner_train) | set(validation) != set(train):
                _fail(inner_field, "inner train/validation must be complete outer-train complements")
            if set(inner_train) & set(test) or set(validation) & set(test):
                _fail(inner_field, "outer-test membership leaked into inner split")
            _validate_class_counts(inner["train_class_counts"], f"{inner_field}.train_class_counts", membership_count=len(inner_train))
            _validate_class_counts(inner["validation_class_counts"], f"{inner_field}.validation_class_counts", membership_count=len(validation))
            _integer(inner["seed"], f"{inner_field}.seed")
            _sha256(inner["split_hash"], f"{inner_field}.split_hash")
            validation_seen.extend(validation)
            normalized[(repeat, fold_index, inner_index)] = {
                "outer": outer,
                "inner": inner,
                "outer_train_indices": train,
                "outer_test_indices": test,
                "inner_train_indices": inner_train,
                "inner_validation_indices": validation,
            }
        if sorted(validation_seen) != list(train):
            _fail(outer_field, "five inner validation folds must cover outer train exactly once")
        outer_by_coordinate[coordinate] = outer

    expected_outer_coordinates = {
        (repeat, fold_index)
        for repeat in range(repeats)
        for fold_index in range(outer_splits)
    }
    if set(outer_by_coordinate) != expected_outer_coordinates:
        _fail(f"{field}.outer_folds", "complete repeat/fold coverage is missing")
    for repeat, seen in test_seen_by_repeat.items():
        if sorted(seen) != list(range(row_count)):
            _fail(f"{field}.repeat_{repeat:02d}", "outer tests must cover every row exactly once")
    return normalized


def _load_p3c_artifact(artifact_dir: Path) -> dict[str, Any]:
    if artifact_dir.is_symlink() or not artifact_dir.is_dir():
        _fail("p3c_artifact", "must be a regular non-symlink directory")
    manifest_path = artifact_dir / "manifest.json"
    config_path = artifact_dir / "config.yaml"
    folds_path = artifact_dir / P3C_SOURCE_FILE
    for path in (manifest_path, config_path, folds_path):
        if path.is_symlink() or not path.is_file():
            _fail("p3c_artifact", f"missing or unsafe required file {path.name}")
    try:
        config_value = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, yaml.YAMLError) as exc:
        raise P7MaterializedSplitBindingError("p3c_artifact.config: cannot read YAML") from exc
    if not isinstance(config_value, dict):
        _fail("p3c_artifact.config", "must contain a mapping")
    # Reuse the authoritative P3C config parser; retain its canonical payload.
    config = parse_nested_cv_config(config_value).canonical_payload()
    if config != config_value:
        _fail("p3c_artifact.config", "must equal the canonical parsed P3C config payload")
    folds = _read_json(folds_path, "p3c_artifact.outer_folds")
    definition = _validate_p3c_definition(folds, config, "p3c_artifact.outer_folds")
    manifest = _read_json(manifest_path, "p3c_artifact.manifest")
    manifest_binding = _validate_p3c_manifest(
        manifest, config, folds, "p3c_artifact.manifest"
    )
    if manifest["nested_cv"]["outer_fold_count"] != len(folds["outer_folds"]):
        _fail("p3c_artifact.manifest.nested_cv.outer_fold_count", "cardinality drifted")
    if manifest["nested_cv"]["inner_fold_count"] != len(definition):
        _fail("p3c_artifact.manifest.nested_cv.inner_fold_count", "cardinality drifted")
    return {
        "dataset_id": folds["dataset_id"],
        "row_count": folds["row_count"],
        "dataset_checksum": folds["dataset_checksum"],
        "nested_cv_hash": folds["nested_cv_hash"],
        "outer_strategy": folds["outer_strategy"],
        "outer_n_repeats": folds["outer_n_repeats"],
        "outer_n_splits": folds["outer_n_splits"],
        "inner_strategy": folds["inner_strategy"],
        "inner_n_splits": folds["inner_n_splits"],
        "shuffle": folds["shuffle"],
        "base_seed": folds["base_seed"],
        "definition_schema_version": folds["schema_version"],
        "manifest_binding": manifest_binding,
        "splits": definition,
    }


def load_p3c_evidence_root(
    evidence_root: str | Path, *, expected_dataset_ids: Sequence[str]
) -> dict[str, dict[str, Any]]:
    """Discover exactly one accepted P3C artifact per canonical dataset."""

    root = Path(evidence_root)
    if root.is_symlink() or not root.is_dir():
        _fail("p3c_evidence_root", "must be a regular non-symlink directory")
    artifact_dirs = sorted(
        {path.parent.parent for path in root.rglob(P3C_SOURCE_FILE.as_posix())},
        key=lambda path: path.as_posix(),
    )
    if not artifact_dirs:
        _fail("p3c_evidence_root", "contains no P3C nested_cv/outer_folds.json evidence")
    by_dataset: dict[str, dict[str, Any]] = {}
    for artifact_dir in artifact_dirs:
        evidence = _load_p3c_artifact(artifact_dir)
        dataset_id = evidence["dataset_id"]
        if dataset_id in by_dataset:
            _fail("p3c_evidence_root", f"multiple artifacts claim dataset {dataset_id!r}")
        by_dataset[dataset_id] = evidence
    expected = list(expected_dataset_ids)
    if set(by_dataset) != set(expected):
        _fail(
            "p3c_evidence_root",
            f"dataset coverage mismatch; missing={sorted(set(expected) - set(by_dataset))}, "
            f"extra={sorted(set(by_dataset) - set(expected))}",
        )
    return {dataset_id: by_dataset[dataset_id] for dataset_id in expected}


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _task_plan_snapshot(plan_dir: Path) -> dict[str, str]:
    return {name: _file_sha256(plan_dir / name) for name in PLAN_FILES}


def _load_logical_split_bindings(plan_dir: Path) -> tuple[dict[tuple[str, int, int, int], dict[str, Any]], int]:
    bindings: dict[tuple[str, int, int, int], dict[str, Any]] = {}
    task_count = 0
    with (plan_dir / INNER_TASKS_FILE).open("rb") as handle:
        for line_number, raw in enumerate(handle, start=1):
            task = json.loads(raw.decode("utf-8"))
            key = (
                task["dataset_id"],
                task["outer_repeat"],
                task["outer_fold"],
                task["inner_fold"],
            )
            binding = task["split_binding"]
            previous = bindings.setdefault(key, binding)
            if previous != binding:
                _fail(INNER_TASKS_FILE, f"conflicting logical split binding at line {line_number}")
            task_count += 1
    return bindings, task_count


def _materialized_record(
    *,
    dataset_id: str,
    outer_repeat: int,
    outer_fold: int,
    inner_fold: int,
    logical_split_binding: Mapping[str, Any],
    evidence: Mapping[str, Any],
    split: Mapping[str, Any],
) -> dict[str, Any]:
    outer = split["outer"]
    inner = split["inner"]
    arrays = {
        "outer_train": split["outer_train_indices"],
        "outer_test": split["outer_test_indices"],
        "inner_train": split["inner_train_indices"],
        "inner_validation": split["inner_validation_indices"],
    }
    counts = {f"{kind}_count": len(indices) for kind, indices in arrays.items()}
    digests = {
        f"{kind}_membership_digest": membership_digest(kind, indices)
        for kind, indices in arrays.items()
    }
    p3c_evidence = {
        "source_evidence_ref": (
            f"p3c-nested-cv/dataset={dataset_id}/nested-cv-hash={evidence['nested_cv_hash']}"
        ),
        "dataset_checksum": evidence["dataset_checksum"],
        "nested_cv_hash": evidence["nested_cv_hash"],
        "outer_fold_id": outer["outer_fold_id"],
        "outer_split_hash": outer["split_hash"],
        "inner_fold_id": inner["inner_fold_id"],
        "inner_split_hash": inner["split_hash"],
        "p3c_config_hash": evidence["manifest_binding"]["config_hash"],
        "p3c_protocol_config_hash": evidence["manifest_binding"]["protocol_config_hash"],
    }
    digest_payload = {
        "domain": MATERIALIZED_SPLIT_DIGEST_DOMAIN,
        "coordinates": {
            "dataset_id": dataset_id,
            "outer_repeat": outer_repeat,
            "outer_fold": outer_fold,
            "inner_fold": inner_fold,
        },
        "logical_split_binding": deepcopy(dict(logical_split_binding)),
        "membership_evidence_identity": {
            "artifact_schema_version": evidence["manifest_binding"]["artifact_schema_version"],
            "definition_schema_version": evidence["definition_schema_version"],
            "role": "INTEGRITY_PROVENANCE_NOT_SCIENTIFIC_AUTHORITY",
        },
        "persisted_p3c_membership_evidence": p3c_evidence,
        "membership_counts": counts,
        "membership_digests": digests,
    }
    return {
        "dataset_id": dataset_id,
        "outer_repeat": outer_repeat,
        "outer_fold": outer_fold,
        "inner_fold": inner_fold,
        "logical_split_binding": deepcopy(dict(logical_split_binding)),
        "persisted_p3c_membership_evidence": p3c_evidence,
        "membership_counts": counts,
        "membership_digests": digests,
        "materialized_split_digest": sha256_canonical(digest_payload),
    }


def _manifest_digest(manifest: Mapping[str, Any]) -> str:
    payload = deepcopy(dict(manifest))
    payload.pop("manifest_integrity_digest", None)
    return sha256_canonical({"domain": MANIFEST_DIGEST_DOMAIN, "manifest": payload})


def _validate_frozen_plan(plan_dir: Path, repo_root: Path) -> dict[str, Any]:
    if plan_dir.is_symlink() or not plan_dir.is_dir():
        _fail("task_plan", "must be a regular non-symlink directory")
    result = validate_plan(plan_dir, repo_root=repo_root)
    expected = FROZEN_TASK_PLAN_BINDING
    for field in (
        "scientific_content_digest",
        "bundle_digest",
        "inner_logical_fits",
        "outer_refit_slots",
        "executable_outer_refits",
    ):
        if result[field] != expected[field]:
            _fail(f"task_plan.{field}", "does not match frozen P7C.7B.2 task-plan v2")
    return result


def _validate_evidence_against_split_authority(
    evidence: Mapping[str, Any],
    authority: Mapping[str, Any],
    *,
    dataset_id: str,
) -> None:
    """Check persisted membership evidence only against the frozen authority.

    This function does not generate memberships.  It verifies that evidence
    claims the frozen source checksum/protocol and uses the authority-derived
    P3C artifact seeds at every coordinate.
    """

    by_dataset = {record["dataset_id"]: record for record in authority["datasets"]}
    dataset_authority = by_dataset.get(dataset_id)
    if dataset_authority is None:
        _fail(f"p3c_evidence.{dataset_id}", "dataset is absent from split authority")
    if evidence["dataset_checksum"].lower() != dataset_authority["source_sha256"].lower():
        _fail(
            f"p3c_evidence.{dataset_id}.dataset_checksum",
            "does not match frozen split-authority source checksum",
        )
    if evidence["manifest_binding"]["dataset_source_file"] != dataset_authority["source_file"]:
        _fail(
            f"p3c_evidence.{dataset_id}.source_file",
            "does not match frozen split-authority source binding",
        )

    outer = authority["outer_cv_authority"]
    inner = authority["inner_cv_authority"]
    expected_protocol = (
        outer["strategy"],
        outer["repeats"][dataset_id],
        outer["n_splits"],
        inner["strategy"],
        inner["n_splits"],
        outer["shuffle"],
        outer["root_seed"],
    )
    actual_protocol = (
        evidence["outer_strategy"],
        evidence["outer_n_repeats"],
        evidence["outer_n_splits"],
        evidence["inner_strategy"],
        evidence["inner_n_splits"],
        evidence["shuffle"],
        evidence["base_seed"],
    )
    if actual_protocol != expected_protocol:
        _fail(f"p3c_evidence.{dataset_id}", "protocol conflicts with frozen split authority")

    for (repeat, outer_fold, inner_fold), split in evidence["splits"].items():
        expected_outer_seed = derive_split_seed(
            authority,
            dataset_id=dataset_id,
            stage="outer_fold",
            repeat_index=repeat,
            outer_fold_index=outer_fold,
        )
        expected_inner_seed = derive_split_seed(
            authority,
            dataset_id=dataset_id,
            stage="inner_fold",
            repeat_index=repeat,
            outer_fold_index=outer_fold,
            inner_fold_index=inner_fold,
        )
        if split["outer"]["seed"] != expected_outer_seed:
            _fail(
                f"p3c_evidence.{dataset_id}.outer_seed",
                "does not match frozen split-authority derivation",
            )
        if split["inner"]["seed"] != expected_inner_seed:
            _fail(
                f"p3c_evidence.{dataset_id}.inner_seed",
                "does not match frozen split-authority derivation",
            )


def build_split_binding_manifest(
    *,
    task_plan_dir: str | Path,
    p3c_evidence_root: str | Path,
    repo_root: str | Path | None = None,
) -> dict[str, Any]:
    """Build and fully validate the deterministic manifest in memory."""

    root = Path(repo_root).resolve() if repo_root is not None else find_repo_root()
    plan_dir = Path(task_plan_dir)
    before = _task_plan_snapshot(plan_dir)
    plan_validation = _validate_frozen_plan(plan_dir, root)
    sources = load_plan_sources(repo_root=root)
    contract = sources.contract
    if contract["lock"]["contract_sha256"] != SCIENTIFIC_CONTRACT_DIGEST:
        _fail("scientific_contract", "frozen contract digest drifted")
    dataset_ids = list(contract["dataset_scope"])
    p3c = load_p3c_evidence_root(p3c_evidence_root, expected_dataset_ids=dataset_ids)
    expected_authority = FROZEN_TASK_PLAN_BINDING
    actual_authority_digest = split_authority_digest(sources.split_authority)
    if (
        sources.split_authority["authority_id"] != expected_authority["split_authority_id"]
        or actual_authority_digest != expected_authority["split_authority_digest"]
    ):
        _fail("split_authority", "does not match frozen P7C.7B.2 authority")
    for dataset_id in dataset_ids:
        _validate_evidence_against_split_authority(
            p3c[dataset_id], sources.split_authority, dataset_id=dataset_id
        )

    logical_bindings, task_count = _load_logical_split_bindings(plan_dir)
    expected_task_count = sources.policy["task_model"]["inner_logical_fit_count"]
    if task_count != expected_task_count:
        _fail(INNER_TASKS_FILE, "frozen task count drifted")

    split_protocol = contract["split_protocol"]
    records: list[dict[str, Any]] = []
    for dataset_id in dataset_ids:
        evidence = p3c[dataset_id]
        expected_repeats = split_protocol["outer_repeats"][dataset_id]
        for outer_repeat in range(expected_repeats):
            for outer_fold in range(split_protocol["outer_splits"]):
                for inner_fold in range(split_protocol["inner_splits"]):
                    key = (dataset_id, outer_repeat, outer_fold, inner_fold)
                    logical = logical_bindings.get(key)
                    if logical is None:
                        _fail("logical_split_mapping", f"no task-plan binding for {key}")
                    split = evidence["splits"].get((outer_repeat, outer_fold, inner_fold))
                    if split is None:
                        _fail("logical_split_mapping", f"no P3C materialized split for {key}")
                    records.append(
                        _materialized_record(
                            dataset_id=dataset_id,
                            outer_repeat=outer_repeat,
                            outer_fold=outer_fold,
                            inner_fold=inner_fold,
                            logical_split_binding=logical,
                            evidence=evidence,
                            split=split,
                        )
                    )

    record_keys = {
        (item["dataset_id"], item["outer_repeat"], item["outer_fold"], item["inner_fold"])
        for item in records
    }
    if record_keys != set(logical_bindings) or len(record_keys) != len(records):
        _fail("logical_split_mapping", "logical and materialized unique-split coverage differs")
    expected_binding_count = (
        sources.policy["task_model"]["outer_partition_count"]
        * split_protocol["inner_splits"]
    )
    if len(records) != expected_binding_count:
        _fail("records", "derived materialized binding count drifted")

    after = _task_plan_snapshot(plan_dir)
    if before != after:
        _fail("task_plan_non_mutation", "task-plan bytes changed during binding")
    plan_manifest = _read_canonical_json(plan_dir / MANIFEST_FILE, "task_plan.manifest")
    plan_checksums = _read_canonical_json(plan_dir / CHECKSUMS_FILE, "task_plan.checksums")
    manifest: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "artifact_kind": ARTIFACT_KIND,
        "binding_status": BINDING_STATUS,
        "scientific_contract_binding": {
            "commit": SCIENTIFIC_CONTRACT_COMMIT,
            "digest": SCIENTIFIC_CONTRACT_DIGEST,
        },
        "canonical_task_plan_binding": {
            "commit": CANONICAL_TASK_PLAN_COMMIT,
            "schema_version": FROZEN_TASK_PLAN_BINDING["task_plan_schema_version"],
            "policy_digest": FROZEN_TASK_PLAN_BINDING["task_plan_policy_digest"],
            "scientific_policy_digest": FROZEN_TASK_PLAN_BINDING[
                "task_plan_scientific_policy_digest"
            ],
            "scientific_content_digest": plan_validation["scientific_content_digest"],
            "bundle_digest": plan_validation["bundle_digest"],
            "manifest_json_sha256": before[MANIFEST_FILE],
            "inner_tasks_jsonl_sha256": before[INNER_TASKS_FILE],
            "outer_refit_slots_jsonl_sha256": before[OUTER_SLOTS_FILE],
            "manifest_declared_scientific_content_digest": plan_manifest["content_digests"]["scientific_content_digest"],
            "checksums_declared_bundle_digest": plan_checksums["bundle_digest"],
        },
        "split_authority_binding": {
            "frozen_commit": FROZEN_TASK_PLAN_BINDING["frozen_task_plan_commit"],
            "authority_id": sources.split_authority["authority_id"],
            "authority_digest": actual_authority_digest,
            "downstream_rebind_commit": DOWNSTREAM_REBIND_COMMIT,
        },
        "membership_evidence_binding": {
            "artifact_schema_version": P3C_ARTIFACT_SCHEMA_VERSION,
            "definition_schema_version": P3C_DEFINITION_SCHEMA_VERSION,
            "scientific_authority": "P7C.7B.2_SPLIT_AUTHORITY_ONLY",
            "evidence_role": "INTEGRITY_PROVENANCE_NOT_SCIENTIFIC_AUTHORITY",
            "exact_membership_arrays_stored_in_source_evidence_only": True,
            "membership_digest_domain": MEMBERSHIP_DIGEST_DOMAIN,
            "materialized_split_digest_domain": MATERIALIZED_SPLIT_DIGEST_DOMAIN,
        },
        "dataset_coverage": [
            {
                "dataset_id": dataset_id,
                "source_file": p3c[dataset_id]["manifest_binding"]["dataset_source_file"],
                "row_count": p3c[dataset_id]["row_count"],
                "dataset_checksum": p3c[dataset_id]["dataset_checksum"],
                "nested_cv_hash": p3c[dataset_id]["nested_cv_hash"],
                "p3c_config_hash": p3c[dataset_id]["manifest_binding"]["config_hash"],
                "p3c_protocol_config_hash": p3c[dataset_id]["manifest_binding"]["protocol_config_hash"],
                "outer_repeats": p3c[dataset_id]["outer_n_repeats"],
                "outer_partitions": p3c[dataset_id]["outer_n_repeats"] * p3c[dataset_id]["outer_n_splits"],
                "inner_split_bindings": len(p3c[dataset_id]["splits"]),
            }
            for dataset_id in dataset_ids
        ],
        "coverage": {
            "dataset_count": len(dataset_ids),
            "outer_partition_count": sources.policy["task_model"]["outer_partition_count"],
            "inner_split_binding_count": len(records),
            "resolved_inner_logical_fit_count": task_count,
            "outer_refit_slot_count": plan_validation["outer_refit_slots"],
            "executable_outer_refit_count": plan_validation["executable_outer_refits"],
            "every_task_resolves_exactly_once": True,
            "shared_task_variants_use_one_materialized_split": True,
        },
        "task_plan_non_mutation": {
            "verified": True,
            "before": before,
            "after": after,
        },
        "records": records,
    }
    manifest["manifest_integrity_digest"] = _manifest_digest(manifest)
    return manifest


MANIFEST_KEYS = {
    "schema_version",
    "artifact_kind",
    "binding_status",
    "scientific_contract_binding",
    "canonical_task_plan_binding",
    "split_authority_binding",
    "membership_evidence_binding",
    "dataset_coverage",
    "coverage",
    "task_plan_non_mutation",
    "records",
    "manifest_integrity_digest",
}
RECORD_KEYS = {
    "dataset_id",
    "outer_repeat",
    "outer_fold",
    "inner_fold",
    "logical_split_binding",
    "persisted_p3c_membership_evidence",
    "membership_counts",
    "membership_digests",
    "materialized_split_digest",
}
TASK_PLAN_BINDING_KEYS = {
    "commit",
    "schema_version",
    "policy_digest",
    "scientific_policy_digest",
    "scientific_content_digest",
    "bundle_digest",
    "manifest_json_sha256",
    "inner_tasks_jsonl_sha256",
    "outer_refit_slots_jsonl_sha256",
    "manifest_declared_scientific_content_digest",
    "checksums_declared_bundle_digest",
}
SPLIT_AUTHORITY_BINDING_KEYS = {
    "frozen_commit",
    "authority_id",
    "authority_digest",
    "downstream_rebind_commit",
}
MEMBERSHIP_EVIDENCE_BINDING_KEYS = {
    "artifact_schema_version",
    "definition_schema_version",
    "scientific_authority",
    "evidence_role",
    "exact_membership_arrays_stored_in_source_evidence_only",
    "membership_digest_domain",
    "materialized_split_digest_domain",
}
DATASET_COVERAGE_KEYS = {
    "dataset_id",
    "source_file",
    "row_count",
    "dataset_checksum",
    "nested_cv_hash",
    "p3c_config_hash",
    "p3c_protocol_config_hash",
    "outer_repeats",
    "outer_partitions",
    "inner_split_bindings",
}
COVERAGE_KEYS = {
    "dataset_count",
    "outer_partition_count",
    "inner_split_binding_count",
    "resolved_inner_logical_fit_count",
    "outer_refit_slot_count",
    "executable_outer_refit_count",
    "every_task_resolves_exactly_once",
    "shared_task_variants_use_one_materialized_split",
}


def validate_manifest_schema(manifest: Any) -> dict[str, Any]:
    root = _exact_keys(manifest, MANIFEST_KEYS, "manifest")
    if root["schema_version"] != SCHEMA_VERSION or root["artifact_kind"] != ARTIFACT_KIND:
        _fail("manifest", "schema or artifact identity mismatch")
    if root["binding_status"] != BINDING_STATUS:
        _fail("manifest.binding_status", "unexpected state")
    _sha256(root["manifest_integrity_digest"], "manifest.manifest_integrity_digest")
    if _manifest_digest(root) != root["manifest_integrity_digest"]:
        _fail("manifest.manifest_integrity_digest", "does not seal manifest content")
    if root["scientific_contract_binding"] != {
        "commit": SCIENTIFIC_CONTRACT_COMMIT,
        "digest": SCIENTIFIC_CONTRACT_DIGEST,
    }:
        _fail("manifest.scientific_contract_binding", "frozen identity drifted")
    plan_binding = _exact_keys(
        root["canonical_task_plan_binding"],
        TASK_PLAN_BINDING_KEYS,
        "manifest.canonical_task_plan_binding",
    )
    expected_plan_fields = {
        "commit": FROZEN_TASK_PLAN_BINDING["frozen_task_plan_commit"],
        "schema_version": FROZEN_TASK_PLAN_BINDING["task_plan_schema_version"],
        "policy_digest": FROZEN_TASK_PLAN_BINDING["task_plan_policy_digest"],
        "scientific_policy_digest": FROZEN_TASK_PLAN_BINDING[
            "task_plan_scientific_policy_digest"
        ],
        "scientific_content_digest": FROZEN_TASK_PLAN_BINDING[
            "scientific_content_digest"
        ],
        "bundle_digest": FROZEN_TASK_PLAN_BINDING["bundle_digest"],
        "manifest_declared_scientific_content_digest": FROZEN_TASK_PLAN_BINDING[
            "scientific_content_digest"
        ],
        "checksums_declared_bundle_digest": FROZEN_TASK_PLAN_BINDING["bundle_digest"],
    }
    if any(plan_binding[field] != value for field, value in expected_plan_fields.items()):
        _fail(
            "manifest.canonical_task_plan_binding",
            "historical or tampered task-plan v2 identity",
        )
    for field in (
        "manifest_json_sha256",
        "inner_tasks_jsonl_sha256",
        "outer_refit_slots_jsonl_sha256",
    ):
        _sha256(plan_binding[field], f"manifest.canonical_task_plan_binding.{field}")
    authority_binding = _exact_keys(
        root["split_authority_binding"],
        SPLIT_AUTHORITY_BINDING_KEYS,
        "manifest.split_authority_binding",
    )
    if authority_binding != {
        "frozen_commit": FROZEN_TASK_PLAN_BINDING["frozen_task_plan_commit"],
        "authority_id": FROZEN_TASK_PLAN_BINDING["split_authority_id"],
        "authority_digest": FROZEN_TASK_PLAN_BINDING["split_authority_digest"],
        "downstream_rebind_commit": DOWNSTREAM_REBIND_COMMIT,
    }:
        _fail("manifest.split_authority_binding", "frozen authority identity drifted")
    evidence_binding = _exact_keys(
        root["membership_evidence_binding"],
        MEMBERSHIP_EVIDENCE_BINDING_KEYS,
        "manifest.membership_evidence_binding",
    )
    if evidence_binding != {
        "artifact_schema_version": P3C_ARTIFACT_SCHEMA_VERSION,
        "definition_schema_version": P3C_DEFINITION_SCHEMA_VERSION,
        "scientific_authority": "P7C.7B.2_SPLIT_AUTHORITY_ONLY",
        "evidence_role": "INTEGRITY_PROVENANCE_NOT_SCIENTIFIC_AUTHORITY",
        "exact_membership_arrays_stored_in_source_evidence_only": True,
        "membership_digest_domain": MEMBERSHIP_DIGEST_DOMAIN,
        "materialized_split_digest_domain": MATERIALIZED_SPLIT_DIGEST_DOMAIN,
    }:
        _fail("manifest.membership_evidence_binding", "evidence encoding drifted")
    coverage = _exact_keys(root["coverage"], COVERAGE_KEYS, "manifest.coverage")
    if (
        coverage["resolved_inner_logical_fit_count"]
        != FROZEN_TASK_PLAN_BINDING["inner_logical_fits"]
        or coverage["outer_refit_slot_count"]
        != FROZEN_TASK_PLAN_BINDING["outer_refit_slots"]
        or coverage["executable_outer_refit_count"]
        != FROZEN_TASK_PLAN_BINDING["executable_outer_refits"]
        or coverage["every_task_resolves_exactly_once"] is not True
        or coverage["shared_task_variants_use_one_materialized_split"] is not True
    ):
        _fail("manifest.coverage", "frozen resolution invariant drifted")
    if not isinstance(root["dataset_coverage"], list):
        _fail("manifest.dataset_coverage", "must be an array")
    expected_coordinates: set[tuple[str, int, int, int]] = set()
    dataset_ids: list[str] = []
    expected_outer_partitions = 0
    for index, item in enumerate(root["dataset_coverage"]):
        field = f"manifest.dataset_coverage[{index}]"
        dataset = _exact_keys(item, DATASET_COVERAGE_KEYS, field)
        dataset_id = dataset["dataset_id"]
        if not isinstance(dataset_id, str) or not dataset_id or dataset_id in dataset_ids:
            _fail(f"{field}.dataset_id", "must be a unique non-empty string")
        dataset_ids.append(dataset_id)
        repeats = _integer(dataset["outer_repeats"], f"{field}.outer_repeats", minimum=1)
        outer_partitions = _integer(
            dataset["outer_partitions"], f"{field}.outer_partitions", minimum=1
        )
        bindings = _integer(
            dataset["inner_split_bindings"], f"{field}.inner_split_bindings", minimum=1
        )
        if outer_partitions % repeats or bindings % outer_partitions:
            _fail(field, "membership topology is not integral")
        outer_splits = outer_partitions // repeats
        inner_splits = bindings // outer_partitions
        expected_coordinates.update(
            (dataset_id, repeat, outer_fold, inner_fold)
            for repeat in range(repeats)
            for outer_fold in range(outer_splits)
            for inner_fold in range(inner_splits)
        )
        expected_outer_partitions += outer_partitions
    if (
        coverage["dataset_count"] != len(dataset_ids)
        or coverage["outer_partition_count"] != expected_outer_partitions
        or coverage["inner_split_binding_count"] != len(expected_coordinates)
    ):
        _fail("manifest.coverage", "does not match derived dataset topology")
    if not isinstance(root["records"], list):
        _fail("manifest.records", "must be an array")
    seen: set[tuple[str, int, int, int]] = set()
    for index, record in enumerate(root["records"]):
        field = f"manifest.records[{index}]"
        _exact_keys(record, RECORD_KEYS, field)
        key = (
            record["dataset_id"],
            _integer(record["outer_repeat"], f"{field}.outer_repeat"),
            _integer(record["outer_fold"], f"{field}.outer_fold"),
            _integer(record["inner_fold"], f"{field}.inner_fold"),
        )
        if key in seen:
            _fail(field, "duplicate logical split coordinate")
        seen.add(key)
        _sha256(record["materialized_split_digest"], f"{field}.materialized_split_digest")
        _exact_keys(
            record["membership_counts"],
            {f"{kind}_count" for kind in MEMBERSHIP_KINDS},
            f"{field}.membership_counts",
        )
        digest_map = _exact_keys(
            record["membership_digests"],
            {f"{kind}_membership_digest" for kind in MEMBERSHIP_KINDS},
            f"{field}.membership_digests",
        )
        for name, digest in digest_map.items():
            _sha256(digest, f"{field}.membership_digests.{name}")
    if coverage["inner_split_binding_count"] != len(root["records"]):
        _fail("manifest.coverage.inner_split_binding_count", "does not match records")
    missing = expected_coordinates - seen
    unexpected = seen - expected_coordinates
    if missing or unexpected:
        _fail(
            "manifest.records",
            f"membership coverage mismatch; missing={len(missing)}, unexpected={len(unexpected)}",
        )
    return deepcopy(root)


def _reject_existing_symlink_components(path: Path) -> None:
    absolute = path.absolute()
    for component in (absolute, *absolute.parents):
        if component.exists() and component.is_symlink():
            _fail("output", "path contains an existing symlink component")


def _atomic_create_bytes(path: Path, payload: bytes) -> None:
    _reject_existing_symlink_components(path.parent)
    if path.exists() or path.is_symlink():
        _fail("output", "refusing to overwrite an existing target")
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        try:
            os.link(temporary, path)
        except FileExistsError as exc:
            raise P7MaterializedSplitBindingError(
                "output: refusing to overwrite an existing target"
            ) from exc
    finally:
        temporary.unlink(missing_ok=True)


def generate_split_binding_manifest(
    *,
    task_plan_dir: str | Path,
    p3c_evidence_root: str | Path,
    output_path: str | Path,
    repo_root: str | Path | None = None,
) -> dict[str, Any]:
    manifest = build_split_binding_manifest(
        task_plan_dir=task_plan_dir,
        p3c_evidence_root=p3c_evidence_root,
        repo_root=repo_root,
    )
    _atomic_create_bytes(Path(output_path), _canonical_bytes(manifest))
    return manifest


def validate_split_binding_manifest(
    *,
    manifest_path: str | Path,
    task_plan_dir: str | Path,
    p3c_evidence_root: str | Path,
    repo_root: str | Path | None = None,
) -> dict[str, Any]:
    actual = validate_manifest_schema(
        _read_canonical_json(Path(manifest_path), "manifest")
    )
    expected = build_split_binding_manifest(
        task_plan_dir=task_plan_dir,
        p3c_evidence_root=p3c_evidence_root,
        repo_root=repo_root,
    )
    if actual != expected:
        _fail("manifest", "differs from deterministic task-plan/P3C replay")
    return {
        "valid": True,
        "artifact_kind": ARTIFACT_KIND,
        "manifest_integrity_digest": actual["manifest_integrity_digest"],
        **deepcopy(actual["coverage"]),
    }


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    generate = subparsers.add_parser("generate-split-binding-manifest")
    generate.add_argument("--task-plan-dir", required=True)
    generate.add_argument("--p3c-evidence-root", required=True)
    generate.add_argument("--output", required=True)
    validate = subparsers.add_parser("validate-split-binding-manifest")
    validate.add_argument("--manifest", required=True)
    validate.add_argument("--task-plan-dir", required=True)
    validate.add_argument("--p3c-evidence-root", required=True)
    summary = subparsers.add_parser("summary")
    summary.add_argument("--manifest", required=True)
    summary.add_argument("--task-plan-dir", required=True)
    summary.add_argument("--p3c-evidence-root", required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.command == "generate-split-binding-manifest":
        manifest = generate_split_binding_manifest(
            task_plan_dir=args.task_plan_dir,
            p3c_evidence_root=args.p3c_evidence_root,
            output_path=args.output,
        )
        result = {
            "created": True,
            "output": str(Path(args.output)),
            "manifest_integrity_digest": manifest["manifest_integrity_digest"],
            **manifest["coverage"],
        }
    else:
        result = validate_split_binding_manifest(
            manifest_path=args.manifest,
            task_plan_dir=args.task_plan_dir,
            p3c_evidence_root=args.p3c_evidence_root,
        )
        if args.command == "summary":
            result = {
                "artifact_kind": result["artifact_kind"],
                "manifest_integrity_digest": result["manifest_integrity_digest"],
                "dataset_count": result["dataset_count"],
                "outer_partition_count": result["outer_partition_count"],
                "inner_split_binding_count": result["inner_split_binding_count"],
                "resolved_inner_logical_fit_count": result["resolved_inner_logical_fit_count"],
                "outer_refit_slot_count": result["outer_refit_slot_count"],
                "executable_outer_refit_count": result["executable_outer_refit_count"],
            }
    print(canonical_json(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
