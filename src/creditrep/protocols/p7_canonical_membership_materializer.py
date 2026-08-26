"""Create-only P7 canonical membership evidence and read-only validation.

This protocol is intentionally limited to dataset loading and deterministic
P3C outer/inner positional memberships.  It has no preprocessing, estimator,
training, prediction, metric, or scientific-execution authorization surface.
"""

from __future__ import annotations

import argparse
import csv
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import sys
from typing import Any, Mapping, Sequence

import yaml

from creditrep.config.loader import canonical_json, sha256_canonical
from creditrep.datasets.loader import load_dataset
from creditrep.datasets.models import LoadedDataset
from creditrep.datasets.registry import find_repo_root
from creditrep.protocols.p7_canonical_split_authority import (
    authority_digest,
    load_authority,
)
from creditrep.protocols.p7_canonical_task_plan import (
    FROZEN_P7C7B2_TASK_PLAN_BINDING,
)
from creditrep.protocols.p7_materialized_split_binding import (
    P3C_ARTIFACT_SCHEMA_VERSION,
    build_split_binding_manifest,
    load_p3c_evidence_root,
    validate_split_binding_manifest,
)
from creditrep.protocols.p7_membership_prematerialization import (
    ZERO_EXECUTION_STATE,
    derive_future_topology,
    load_receipt,
    observe_environment,
    observe_repository_provenance,
    regenerate_task_plan_identity,
    validate_dataset_bytes,
    validate_environment,
    validate_future_output_target,
    validate_receipt,
)
from creditrep.splitting.hashing import split_hash
from creditrep.splitting.nested import (
    NestedCVDefinition,
    create_nested_cv_definition,
    validate_nested_cv_definition,
)


class P7CanonicalMembershipMaterializerError(ValueError):
    """The materialization request, evidence, or validation is unsafe."""


SCHEMA_VERSION = 1
ARTIFACT_KIND = "P7_CANONICAL_MEMBERSHIP_MATERIALIZATION_BUNDLE"
MATERIALIZATION_STATUS = "MATERIALIZED_PENDING_VALIDATION"
FAILED_MARKER = "FAILED-INCOMPLETE.json"
MANIFEST_FILE = "materialization-manifest.json"
MANIFEST_DIGEST_DOMAIN = "p7-canonical-membership-materialization-manifest-v1"
FILE_SET_DIGEST_DOMAIN = "p7-canonical-membership-materialization-file-set-v1"
P3C_PROTOCOL_NAME = "p7_canonical_membership_only"
P3C_PROTOCOL_VERSION = "p7c-7c-2a-m1"
P3C_PROTOCOL_CONFIG = "configs/protocols/protocol_a.yaml"
P3C_OUTPUT_ROOT = "external/p7-canonical-memberships"
EXPECTED_TOPOLOGY = {
    "outer_partitions": 90,
    "unique_inner_split_membership_bindings": 450,
    "inner_logical_fits": 54_000,
    "deferred_outer_refit_slots": 270,
    "executable_outer_refits": 0,
    "valid": True,
}
SUCCESS_EXECUTION_BOUNDARY = {
    "membership_materialization_performed": True,
    "real_dataset_rows_parsed_for_membership_only": True,
    "preprocessing_performed": False,
    "model_scientific_execution": False,
    "predictions_or_metrics_generated": False,
    "canonical_execution_authorized": False,
    "authorization_effect": "MEMBERSHIP_MATERIALIZATION_ONLY_NOT_MODEL_EXECUTION",
}
LEGACY_P3C_COMPATIBILITY_DECLARATION = {
    "legacy_p3c_artifact_schema_version": P3C_ARTIFACT_SCHEMA_VERSION,
    "envelope_purpose": "COMPATIBILITY_WITH_EXISTING_P7_MATERIALIZED_SPLIT_BINDING",
    "preprocessing_validation_performed": False,
    "preprocessing_performed": False,
    "model_scientific_execution": False,
    "required_legacy_envelope": {
        "status": "completed",
        "result_scope": "preprocessing_validation",
        "publishable": False,
        "preprocessing_block_required": True,
    },
    "legacy_status_result_scope_preprocessing_role": (
        "COMPATIBILITY_FIELDS_NOT_EXECUTION_EVIDENCE"
    ),
    "completed_semantics": "COMPATIBILITY_ARTIFACT_ENVELOPE_COMPLETE_ONLY",
}


def _fail(field: str, message: str) -> None:
    raise P7CanonicalMembershipMaterializerError(f"{field}: {message}")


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


def _canonical_bytes(value: Mapping[str, Any]) -> bytes:
    return (canonical_json(value) + "\n").encode("utf-8")


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _sha256_file(path: Path) -> str:
    return _sha256_bytes(path.read_bytes())


def _write_create_only(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with path.open("xb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
    except FileExistsError as exc:
        raise P7CanonicalMembershipMaterializerError(
            f"output: refusing to overwrite {path}"
        ) from exc


def _write_json_create_only(path: Path, payload: Mapping[str, Any]) -> None:
    _write_create_only(path, _canonical_bytes(payload))


def _normalise_loaded_dataset(
    loaded: LoadedDataset, dataset_id: str, source_file: str
) -> LoadedDataset:
    metadata = dict(loaded.metadata)
    metadata["dataset_id"] = dataset_id
    metadata["source_file"] = source_file
    return LoadedDataset(
        dataset_id=dataset_id,
        features=loaded.features,
        target=loaded.target,
        metadata=metadata,
        source_path=loaded.source_path,
    )


def _load_canonical_dataset(
    dataset_id: str, *, repo_root: Path, expected_source_sha256: str
) -> LoadedDataset:
    """The one production parse path; kept narrow for synthetic monkeypatching."""

    return load_dataset(
        dataset_id,
        repo_root=repo_root,
        expected_source_sha256=expected_source_sha256,
    )


def _p3c_config(dataset_id: str, authority: Mapping[str, Any]) -> dict[str, Any]:
    outer = authority["outer_cv_authority"]
    inner = authority["inner_cv_authority"]
    return {
        "cross_validation": {
            "inner": {
                "n_splits": inner["n_splits"],
                "random_seed_policy": "derived_from_outer",
                "shuffle": inner["shuffle"],
                "strategy": inner["strategy"],
            },
            "outer": {
                "n_repeats": outer["repeats"][dataset_id],
                "n_splits": outer["n_splits"],
                "random_seed": outer["root_seed"],
                "shuffle": outer["shuffle"],
                "strategy": outer["strategy"],
            },
        },
        "dataset": {"id": dataset_id},
        "experiment": {
            "name": f"p7_membership_only_{dataset_id.lower()}",
            "publishable": False,
            "result_scope": "preprocessing_validation",
        },
        "output": {"root_dir": P3C_OUTPUT_ROOT},
        "preprocessing": {"protocol_config": P3C_PROTOCOL_CONFIG},
        "tuning": {
            "candidates": [{"name": "membership_only_no_model"}],
            "purpose": "infrastructure_validation",
        },
    }


def _class_count_dict(target: Any) -> dict[str, int]:
    return {
        str(int(key)): int(value)
        for key, value in target.value_counts().sort_index().items()
    }


def _p3c_manifest(
    *,
    dataset: LoadedDataset,
    dataset_record: Mapping[str, Any],
    definition: NestedCVDefinition,
    config: Mapping[str, Any],
    repository_provenance: Mapping[str, Any],
) -> dict[str, Any]:
    protocol_hash = sha256_canonical(
        {
            "protocol_name": P3C_PROTOCOL_NAME,
            "protocol_version": P3C_PROTOCOL_VERSION,
            "split_authority_id": "P7_CANONICAL_SPLIT_AUTHORITY_V1",
            "preprocessing_performed": False,
        }
    )
    return {
        "schema_version": P3C_ARTIFACT_SCHEMA_VERSION,
        "experiment_id": f"p7-membership-only-{dataset.dataset_id.lower()}",
        "experiment_name": f"p7_membership_only_{dataset.dataset_id.lower()}",
        "status": "completed",
        "result_scope": "preprocessing_validation",
        "publishable": False,
        "dataset": {
            "id": dataset.dataset_id,
            "source_file": dataset_record["source_file"],
            "checksum_sha256": dataset_record["source_sha256"],
            "checksum_declared_sha256": dataset_record["source_sha256"],
            "checksum_match": True,
            "row_count": len(dataset.target),
            "feature_count": int(dataset.features.shape[1]),
        },
        "nested_cv": {
            "manifest": "nested_cv/manifest.json",
            "outer_folds": "nested_cv/outer_folds.json",
            "outer_folds_csv": "nested_cv/outer_folds.csv",
            "nested_cv_hash": definition.nested_cv_hash,
            "outer_fold_count": len(definition.outer_folds),
            "inner_fold_count": sum(
                len(outer.inner_folds) for outer in definition.outer_folds
            ),
        },
        "preprocessing": {
            "protocol_name": P3C_PROTOCOL_NAME,
            "protocol_version": P3C_PROTOCOL_VERSION,
            "protocol_config_hash": protocol_hash,
        },
        "provenance": {
            "git_available": repository_provenance["git_available"],
            "git_commit": repository_provenance["observed_head"],
            "git_dirty": repository_provenance["git_dirty"],
            "config_hash": split_hash(dict(config)),
            "created_at_utc": "NOT_RECORDED_DETERMINISTIC_MEMBERSHIP_ONLY",
            "package_version": P3C_PROTOCOL_VERSION,
            "protocol_config_hash": protocol_hash,
        },
        "reserved_artifacts": {
            "metrics": None,
            "predictions": None,
            "trained_model": None,
            "plots": None,
        },
    }


def _outer_csv_bytes(definition: NestedCVDefinition) -> bytes:
    from io import StringIO

    output = StringIO(newline="")
    writer = csv.DictWriter(
        output,
        fieldnames=["outer_fold_id", "row_position", "partition"],
        lineterminator="\n",
    )
    writer.writeheader()
    for outer in definition.outer_folds:
        for row in outer.train_indices:
            writer.writerow(
                {"outer_fold_id": outer.outer_fold_id, "row_position": row, "partition": "train"}
            )
        for row in outer.test_indices:
            writer.writerow(
                {"outer_fold_id": outer.outer_fold_id, "row_position": row, "partition": "test"}
            )
    return output.getvalue().encode("utf-8")


def _outer_csv_bytes_from_mapping(folds: Mapping[str, Any]) -> bytes:
    from io import StringIO

    output = StringIO(newline="")
    writer = csv.DictWriter(
        output,
        fieldnames=["outer_fold_id", "row_position", "partition"],
        lineterminator="\n",
    )
    writer.writeheader()
    for outer in folds["outer_folds"]:
        for row in outer["train_indices"]:
            writer.writerow(
                {"outer_fold_id": outer["outer_fold_id"], "row_position": row, "partition": "train"}
            )
        for row in outer["test_indices"]:
            writer.writerow(
                {"outer_fold_id": outer["outer_fold_id"], "row_position": row, "partition": "test"}
            )
    return output.getvalue().encode("utf-8")


def _write_dataset_evidence(
    *,
    target: Path,
    dataset: LoadedDataset,
    dataset_record: Mapping[str, Any],
    authority: Mapping[str, Any],
    repository_provenance: Mapping[str, Any],
) -> dict[str, Any]:
    outer = authority["outer_cv_authority"]
    inner = authority["inner_cv_authority"]
    definition = create_nested_cv_definition(
        dataset,
        dataset_checksum=dataset_record["source_sha256"],
        outer_strategy=outer["strategy"],
        outer_n_repeats=outer["repeats"][dataset.dataset_id],
        outer_n_splits=outer["n_splits"],
        inner_strategy=inner["strategy"],
        inner_n_splits=inner["n_splits"],
        shuffle=outer["shuffle"],
        random_seed=outer["root_seed"],
    )
    validate_nested_cv_definition(definition, dataset.target)
    config = _p3c_config(dataset.dataset_id, authority)
    manifest = _p3c_manifest(
        dataset=dataset,
        dataset_record=dataset_record,
        definition=definition,
        config=config,
        repository_provenance=repository_provenance,
    )
    artifact = target / "datasets" / dataset.dataset_id / "p3c-membership-evidence"
    nested = artifact / "nested_cv"
    nested.mkdir(parents=True, exist_ok=False)
    config_bytes = yaml.safe_dump(
        config, allow_unicode=True, sort_keys=True
    ).encode("utf-8")
    _write_create_only(artifact / "config.yaml", config_bytes)
    _write_json_create_only(artifact / "manifest.json", manifest)
    _write_json_create_only(
        nested / "manifest.json",
        {"schema_version": P3C_ARTIFACT_SCHEMA_VERSION, **manifest["nested_cv"]},
    )
    _write_json_create_only(nested / "outer_folds.json", definition.to_dict())
    _write_create_only(nested / "outer_folds.csv", _outer_csv_bytes(definition))
    return {
        "dataset_id": dataset.dataset_id,
        "source_file": dataset_record["source_file"],
        "source_sha256": dataset_record["source_sha256"],
        "row_count": len(dataset.target),
        "class_counts": _class_count_dict(dataset.target),
        "outer_partitions": len(definition.outer_folds),
        "inner_split_bindings": sum(
            len(item.inner_folds) for item in definition.outer_folds
        ),
        "nested_cv_hash": definition.nested_cv_hash,
        "evidence_root": artifact.relative_to(target).as_posix(),
    }


def _inventory(target: Path) -> list[dict[str, Any]]:
    records = []
    for path in sorted(target.rglob("*"), key=lambda item: item.as_posix()):
        if path.is_symlink():
            _fail("output", f"symlink substitution detected at {path}")
        if path.is_file() and path.name not in {MANIFEST_FILE, FAILED_MARKER}:
            records.append(
                {
                    "path": path.relative_to(target).as_posix(),
                    "sha256": _sha256_file(path),
                    "bytes": path.stat().st_size,
                }
            )
    return records


def _manifest_digest(manifest: Mapping[str, Any]) -> str:
    payload = deepcopy(dict(manifest))
    payload.pop("manifest_integrity_digest", None)
    return sha256_canonical(
        {"domain": MANIFEST_DIGEST_DOMAIN, "manifest": payload}
    )


def _file_set_digest(files: Sequence[Mapping[str, Any]]) -> str:
    return sha256_canonical(
        {"domain": FILE_SET_DIGEST_DOMAIN, "files": list(files)}
    )


def _validate_gate(
    *,
    receipt_path: Path,
    approved_output_root: Path,
    output: Path,
    repo_root: Path,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    receipt = load_receipt(receipt_path)
    validated_receipt = validate_receipt(receipt)
    if receipt["status"] != "READY":
        _fail("preflight_receipt.status", "must be READY")
    if receipt["zero_execution_state"] != ZERO_EXECUTION_STATE:
        _fail("preflight_receipt.zero_execution_state", "must remain all false")
    if receipt["authorization_effect"] != "NONE_PREMATERIALIZATION_ONLY":
        _fail("preflight_receipt.authorization_effect", "is not a materialization authorization")

    requested_output = output.absolute()
    requested_root = approved_output_root.absolute()
    if receipt["future_output"].get("future_output") != str(requested_output):
        _fail("preflight_receipt.future_output", "does not exactly match requested output")
    if receipt["future_output"].get("approved_output_root") != str(requested_root):
        _fail("preflight_receipt.approved_output_root", "does not exactly match requested root")
    if receipt["future_topology"] != EXPECTED_TOPOLOGY:
        _fail("preflight_receipt.future_topology", "does not match 90/450/54000/270/0")

    authority = load_authority(repo_root=repo_root)
    frozen = FROZEN_P7C7B2_TASK_PLAN_BINDING
    if (
        authority["authority_id"] != frozen["split_authority_id"]
        or authority_digest(authority) != frozen["split_authority_digest"]
    ):
        _fail("split_authority", "current authority does not match frozen P7C.7B.2")
    receipt_authority = receipt["split_authority"]
    if (
        receipt_authority.get("valid") is not True
        or receipt_authority.get("authority_id") != authority["authority_id"]
        or receipt_authority.get("authority_digest") != authority_digest(authority)
    ):
        _fail("preflight_receipt.split_authority", "does not bind current frozen authority")

    repository = observe_repository_provenance(repo_root)
    if repository.get("valid") is not True:
        _fail("repository_provenance", "frozen repository assumptions no longer pass")
    if (
        repository.get("git_available") is not True
        or type(repository.get("git_dirty")) is not bool
        or not isinstance(repository.get("observed_head"), str)
        or not repository["observed_head"]
    ):
        _fail("repository_provenance", "Git clean/dirty provenance is unavailable")
    environment = validate_environment(authority, observe_environment())
    if environment.get("valid") is not True:
        _fail("designated_environment", "current environment no longer passes")
    task_plan = regenerate_task_plan_identity(repo_root)
    if task_plan.get("valid") is not True:
        _fail("task_plan", "current in-memory P7C.7B.2 regeneration failed")
    for field in (
        "split_authority_id",
        "split_authority_digest",
        "task_plan_policy_digest",
        "task_plan_scientific_policy_digest",
        "scientific_content_digest",
        "bundle_digest",
        "inner_logical_fits",
        "outer_refit_slots",
        "executable_outer_refits",
    ):
        if task_plan["observed"].get(field) != frozen[field]:
            _fail(f"task_plan.{field}", "current identity differs from frozen binding")
    topology = derive_future_topology(authority, task_plan)
    if topology != EXPECTED_TOPOLOGY:
        _fail("future_topology", "current topology does not match 90/450/54000/270/0")

    datasets = validate_dataset_bytes(authority, repo_root)
    if len(datasets) != len(authority["datasets"]) or any(
        item.get("valid") is not True for item in datasets
    ):
        _fail("canonical_datasets", "source checksum/provenance gate failed before parsing")
    receipt_datasets = {item.get("dataset_id"): item for item in receipt["datasets"]}
    for item in datasets:
        accepted = receipt_datasets.get(item["dataset_id"])
        if accepted is None or any(
            accepted.get(field) != item.get(field)
            for field in ("source_file", "expected_sha256", "observed_sha256", "valid")
        ):
            _fail(
                f"preflight_receipt.datasets.{item['dataset_id']}",
                "source provenance differs from accepted receipt",
            )

    output_check = validate_future_output_target(
        requested_output, requested_root, repo_root
    )
    if output_check.get("valid") is not True:
        _fail("output", f"create-only target revalidation failed: {output_check.get('errors')}")
    return receipt, authority, {
        "receipt_sha256": validated_receipt["receipt_sha256"],
        "repository": repository,
        "environment": environment,
        "task_plan": task_plan,
        "datasets": datasets,
        "topology": topology,
    }


def _write_failed_marker(target: Path, exc: BaseException) -> None:
    marker = {
        "schema_version": 1,
        "artifact_kind": "P7_CANONICAL_MEMBERSHIP_MATERIALIZATION_FAILURE",
        "status": "FAILED_INCOMPLETE_PRESERVED_NO_RESUME",
        "error_type": type(exc).__name__,
        "error": str(exc),
        "retry_policy": "fresh_M0_receipt_and_fresh_nonexistent_target_only",
        "canonical_execution_authorized": False,
    }
    try:
        _write_json_create_only(target / FAILED_MARKER, marker)
    except Exception:
        pass


def materialize_memberships(
    *,
    repo_root: str | Path,
    approved_output_root: str | Path,
    output: str | Path,
    preflight_receipt: str | Path,
) -> dict[str, Any]:
    """Create one new membership-only bundle after revalidating an M0 receipt."""

    root = Path(repo_root).resolve()
    target = Path(output).absolute()
    approved = Path(approved_output_root).absolute()
    receipt, authority, gate = _validate_gate(
        receipt_path=Path(preflight_receipt),
        approved_output_root=approved,
        output=target,
        repo_root=root,
    )
    try:
        target.mkdir(parents=False, exist_ok=False)
    except FileExistsError as exc:
        raise P7CanonicalMembershipMaterializerError(
            "output: target already exists; overwrite and retry-in-place are forbidden"
        ) from exc

    try:
        dataset_evidence = []
        for record in authority["datasets"]:
            loaded = _load_canonical_dataset(
                record["registry_key"],
                repo_root=root,
                expected_source_sha256=record["source_sha256"],
            )
            if loaded.metadata.get("source_file") != record["source_file"]:
                _fail(f"dataset.{record['dataset_id']}", "loader source binding drifted")
            dataset = _normalise_loaded_dataset(
                loaded, record["dataset_id"], record["source_file"]
            )
            dataset_evidence.append(
                _write_dataset_evidence(
                    target=target,
                    dataset=dataset,
                    dataset_record=record,
                    authority=authority,
                    repository_provenance=gate["repository"],
                )
            )

        files = _inventory(target)
        manifest: dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "artifact_kind": ARTIFACT_KIND,
            "status": MATERIALIZATION_STATUS,
            "receipt_binding": {
                "receipt_kind": receipt["receipt_kind"],
                "receipt_status": receipt["status"],
                "receipt_sha256": gate["receipt_sha256"],
                "authorization_effect": receipt["authorization_effect"],
                "future_output": receipt["future_output"]["future_output"],
            },
            "split_authority_binding": {
                "frozen_commit": frozen_commit(),
                "authority_id": authority["authority_id"],
                "authority_digest": authority_digest(authority),
            },
            "task_plan_binding": {
                key: FROZEN_P7C7B2_TASK_PLAN_BINDING[key]
                for key in (
                    "task_plan_schema_version",
                    "task_plan_policy_digest",
                    "task_plan_scientific_policy_digest",
                    "scientific_content_digest",
                    "bundle_digest",
                )
            },
            "topology": deepcopy(gate["topology"]),
            "dataset_evidence": dataset_evidence,
            "files": files,
            "file_set_digest": _file_set_digest(files),
            "publication": {
                "create_only": True,
                "overwrite": False,
                "resume": False,
                "repair_in_place": False,
                "partial_failure_preserved": True,
                "acceptance_state": "PENDING_INDEPENDENT_VALIDATION_AND_BINDING_ACCEPTANCE",
            },
            "legacy_p3c_compatibility": deepcopy(
                LEGACY_P3C_COMPATIBILITY_DECLARATION
            ),
            "execution_boundary": deepcopy(SUCCESS_EXECUTION_BOUNDARY),
        }
        manifest["manifest_integrity_digest"] = _manifest_digest(manifest)
        _write_json_create_only(target / MANIFEST_FILE, manifest)
        return deepcopy(manifest)
    except BaseException as exc:
        _write_failed_marker(target, exc)
        raise


def frozen_commit() -> str:
    return FROZEN_P7C7B2_TASK_PLAN_BINDING["frozen_task_plan_commit"]


MANIFEST_KEYS = {
    "schema_version",
    "artifact_kind",
    "status",
    "receipt_binding",
    "split_authority_binding",
    "task_plan_binding",
    "topology",
    "dataset_evidence",
    "files",
    "file_set_digest",
    "publication",
    "legacy_p3c_compatibility",
    "execution_boundary",
    "manifest_integrity_digest",
}
RECEIPT_BINDING_KEYS = {
    "receipt_kind",
    "receipt_status",
    "receipt_sha256",
    "authorization_effect",
    "future_output",
}
AUTHORITY_BINDING_KEYS = {"frozen_commit", "authority_id", "authority_digest"}
TASK_PLAN_BINDING_KEYS = {
    "task_plan_schema_version",
    "task_plan_policy_digest",
    "task_plan_scientific_policy_digest",
    "scientific_content_digest",
    "bundle_digest",
}
DATASET_EVIDENCE_KEYS = {
    "dataset_id",
    "source_file",
    "source_sha256",
    "row_count",
    "class_counts",
    "outer_partitions",
    "inner_split_bindings",
    "nested_cv_hash",
    "evidence_root",
}
FILE_KEYS = {"path", "sha256", "bytes"}
PUBLICATION_KEYS = {
    "create_only",
    "overwrite",
    "resume",
    "repair_in_place",
    "partial_failure_preserved",
    "acceptance_state",
}
LEGACY_P3C_COMPATIBILITY_KEYS = {
    "legacy_p3c_artifact_schema_version",
    "envelope_purpose",
    "preprocessing_validation_performed",
    "preprocessing_performed",
    "model_scientific_execution",
    "required_legacy_envelope",
    "legacy_status_result_scope_preprocessing_role",
    "completed_semantics",
}
REQUIRED_LEGACY_ENVELOPE_KEYS = {
    "status",
    "result_scope",
    "publishable",
    "preprocessing_block_required",
}


def _read_canonical_json(path: Path, field: str) -> dict[str, Any]:
    if path.is_symlink() or not path.is_file():
        _fail(field, "must be a regular non-symlink file")
    raw = path.read_bytes()
    try:
        value = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise P7CanonicalMembershipMaterializerError(
            f"{field}: cannot read JSON"
        ) from exc
    if raw != _canonical_bytes(value):
        _fail(field, "must be canonical UTF-8 JSON with one LF terminator")
    return value


def _reject_symlinks(root: Path) -> None:
    absolute = root.absolute()
    for component in (absolute, *absolute.parents):
        if component.exists() and component.is_symlink():
            _fail("output", f"path contains symlink component {component}")
    if root.is_symlink() or not root.is_dir():
        _fail("output", "must be a regular non-symlink directory")
    for path in root.rglob("*"):
        if path.is_symlink():
            _fail("output", f"symlink substitution detected at {path}")


def validate_materialization_bundle(
    *,
    output: str | Path,
    task_plan_dir: str | Path,
    repo_root: str | Path | None = None,
    binding_manifest: str | Path | None = None,
) -> dict[str, Any]:
    """Read-only validation plus deterministic P7 binding compatibility proof."""

    root = Path(repo_root).resolve() if repo_root is not None else find_repo_root()
    target = Path(output)
    _reject_symlinks(target)
    if (target / FAILED_MARKER).exists():
        _fail("output", "is explicitly FAILED/INCOMPLETE and cannot be accepted")
    manifest = _read_canonical_json(target / MANIFEST_FILE, "manifest")
    _exact_keys(manifest, MANIFEST_KEYS, "manifest")
    if (
        manifest["schema_version"] != SCHEMA_VERSION
        or manifest["artifact_kind"] != ARTIFACT_KIND
        or manifest["status"] != MATERIALIZATION_STATUS
    ):
        _fail("manifest", "identity or pending-validation status drifted")
    if manifest["manifest_integrity_digest"] != _manifest_digest(manifest):
        _fail("manifest.manifest_integrity_digest", "does not seal manifest")
    receipt_binding = _exact_keys(
        manifest["receipt_binding"], RECEIPT_BINDING_KEYS, "manifest.receipt_binding"
    )
    if (
        receipt_binding["receipt_kind"]
        != "P7_CANONICAL_MEMBERSHIP_PREMATERIALIZATION_PREFLIGHT"
        or receipt_binding["receipt_status"] != "READY"
        or receipt_binding["authorization_effect"] != "NONE_PREMATERIALIZATION_ONLY"
        or receipt_binding["future_output"] != str(target.absolute())
    ):
        _fail("manifest.receipt_binding", "receipt scope or target drifted")
    _exact_keys(
        manifest["split_authority_binding"],
        AUTHORITY_BINDING_KEYS,
        "manifest.split_authority_binding",
    )
    _exact_keys(
        manifest["task_plan_binding"],
        TASK_PLAN_BINDING_KEYS,
        "manifest.task_plan_binding",
    )
    publication = _exact_keys(
        manifest["publication"], PUBLICATION_KEYS, "manifest.publication"
    )
    if publication != {
        "create_only": True,
        "overwrite": False,
        "resume": False,
        "repair_in_place": False,
        "partial_failure_preserved": True,
        "acceptance_state": "PENDING_INDEPENDENT_VALIDATION_AND_BINDING_ACCEPTANCE",
    }:
        _fail("manifest.publication", "create-only acceptance boundary drifted")
    compatibility = _exact_keys(
        manifest["legacy_p3c_compatibility"],
        LEGACY_P3C_COMPATIBILITY_KEYS,
        "manifest.legacy_p3c_compatibility",
    )
    _exact_keys(
        compatibility["required_legacy_envelope"],
        REQUIRED_LEGACY_ENVELOPE_KEYS,
        "manifest.legacy_p3c_compatibility.required_legacy_envelope",
    )
    if compatibility != LEGACY_P3C_COMPATIBILITY_DECLARATION:
        _fail(
            "manifest.legacy_p3c_compatibility",
            "legacy compatibility semantics drifted",
        )
    if manifest["topology"] != EXPECTED_TOPOLOGY:
        _fail("manifest.topology", "does not match 90/450/54000/270/0")
    if manifest["execution_boundary"] != SUCCESS_EXECUTION_BOUNDARY:
        _fail("manifest.execution_boundary", "zero-model boundary drifted")
    expected_authority = load_authority(repo_root=root)
    if manifest["split_authority_binding"] != {
        "frozen_commit": frozen_commit(),
        "authority_id": expected_authority["authority_id"],
        "authority_digest": authority_digest(expected_authority),
    }:
        _fail("manifest.split_authority_binding", "frozen authority drifted")
    expected_task_binding = {
        key: FROZEN_P7C7B2_TASK_PLAN_BINDING[key]
        for key in (
            "task_plan_schema_version",
            "task_plan_policy_digest",
            "task_plan_scientific_policy_digest",
            "scientific_content_digest",
            "bundle_digest",
        )
    }
    if manifest["task_plan_binding"] != expected_task_binding:
        _fail("manifest.task_plan_binding", "frozen task-plan identity drifted")

    actual_files = _inventory(target)
    if not isinstance(manifest["files"], list):
        _fail("manifest.files", "must be an array")
    for index, item in enumerate(manifest["files"]):
        _exact_keys(item, FILE_KEYS, f"manifest.files[{index}]")
    if manifest["files"] != actual_files:
        _fail("manifest.files", "missing, unexpected, or mutated file")
    if manifest["file_set_digest"] != _file_set_digest(actual_files):
        _fail("manifest.file_set_digest", "does not seal the exact file set")
    all_files = {
        path.relative_to(target).as_posix()
        for path in target.rglob("*")
        if path.is_file()
    }
    expected_files = {MANIFEST_FILE, *(item["path"] for item in actual_files)}
    if all_files != expected_files:
        _fail("output", "closed file set contains missing or unexpected paths")

    dataset_ids = [item["dataset_id"] for item in expected_authority["datasets"]]
    evidence = load_p3c_evidence_root(target, expected_dataset_ids=dataset_ids)
    dataset_records = manifest["dataset_evidence"]
    if not isinstance(dataset_records, list):
        _fail("manifest.dataset_evidence", "must be an array")
    for index, item in enumerate(dataset_records):
        _exact_keys(
            item, DATASET_EVIDENCE_KEYS, f"manifest.dataset_evidence[{index}]"
        )
        counts = _exact_keys(
            item["class_counts"], {"0", "1"},
            f"manifest.dataset_evidence[{index}].class_counts",
        )
        if sum(counts.values()) != item["row_count"]:
            _fail(
                f"manifest.dataset_evidence[{index}].class_counts",
                "does not total row_count",
            )
    if [item.get("dataset_id") for item in dataset_records] != dataset_ids:
        _fail("manifest.dataset_evidence", "dataset order/coverage drifted")
    outer_count = sum(
        item["outer_n_repeats"] * item["outer_n_splits"]
        for item in evidence.values()
    )
    inner_count = sum(len(item["splits"]) for item in evidence.values())
    if outer_count != 90 or inner_count != 450:
        _fail("evidence.topology", "membership evidence is not exactly 90/450")
    for record in dataset_records:
        item = evidence[record["dataset_id"]]
        expected_evidence_root = (
            f"datasets/{record['dataset_id']}/p3c-membership-evidence"
        )
        if (
            record["row_count"] != item["row_count"]
            or record["source_sha256"] != item["dataset_checksum"]
            or record["nested_cv_hash"] != item["nested_cv_hash"]
            or record["source_file"]
            != item["manifest_binding"]["dataset_source_file"]
            or record["evidence_root"] != expected_evidence_root
            or record["outer_partitions"]
            != item["outer_n_repeats"] * item["outer_n_splits"]
            or record["inner_split_bindings"] != len(item["splits"])
        ):
            _fail(
                f"manifest.dataset_evidence.{record['dataset_id']}",
                "does not match persisted evidence",
            )
        first_split = next(iter(item["splits"].values()))
        outer = first_split["outer"]
        persisted_class_counts = {
            key: outer["train_class_counts"][key] + outer["test_class_counts"][key]
            for key in ("0", "1")
        }
        if record["class_counts"] != persisted_class_counts:
            _fail(
                f"manifest.dataset_evidence.{record['dataset_id']}.class_counts",
                "does not match persisted outer membership counts",
            )

        artifact = target / expected_evidence_root
        p3c_manifest = _read_canonical_json(
            artifact / "manifest.json",
            f"p3c.{record['dataset_id']}.manifest",
        )
        folds = _read_canonical_json(
            artifact / "nested_cv" / "outer_folds.json",
            f"p3c.{record['dataset_id']}.outer_folds",
        )
        nested_manifest = _read_canonical_json(
            artifact / "nested_cv" / "manifest.json",
            f"p3c.{record['dataset_id']}.nested_manifest",
        )
        if nested_manifest != {
            "schema_version": P3C_ARTIFACT_SCHEMA_VERSION,
            **p3c_manifest["nested_cv"],
        }:
            _fail(
                f"p3c.{record['dataset_id']}.nested_manifest",
                "does not match the P3C manifest",
            )
        config_path = artifact / "config.yaml"
        if config_path.is_symlink() or not config_path.is_file():
            _fail(f"p3c.{record['dataset_id']}.config", "is missing or unsafe")
        try:
            config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, yaml.YAMLError) as exc:
            raise P7CanonicalMembershipMaterializerError(
                f"p3c.{record['dataset_id']}.config: cannot read YAML"
            ) from exc
        expected_config_bytes = yaml.safe_dump(
            config, allow_unicode=True, sort_keys=True
        ).encode("utf-8")
        if config_path.read_bytes() != expected_config_bytes:
            _fail(
                f"p3c.{record['dataset_id']}.config",
                "must use deterministic canonical YAML encoding",
            )
        csv_path = artifact / "nested_cv" / "outer_folds.csv"
        if csv_path.is_symlink() or not csv_path.is_file():
            _fail(f"p3c.{record['dataset_id']}.outer_folds_csv", "is missing or unsafe")
        if csv_path.read_bytes() != _outer_csv_bytes_from_mapping(folds):
            _fail(
                f"p3c.{record['dataset_id']}.outer_folds_csv",
                "does not exactly encode the persisted outer memberships",
            )

    binding = build_split_binding_manifest(
        task_plan_dir=task_plan_dir,
        p3c_evidence_root=target,
        repo_root=root,
    )
    if binding_manifest is not None:
        validate_split_binding_manifest(
            manifest_path=binding_manifest,
            task_plan_dir=task_plan_dir,
            p3c_evidence_root=target,
            repo_root=root,
        )
    return {
        "valid": True,
        "status": "POST_MATERIALIZATION_VALIDATION_PASSED_BINDING_NOT_ACCEPTED",
        "dataset_count": len(dataset_ids),
        "outer_partition_count": outer_count,
        "inner_split_binding_count": inner_count,
        "materialization_manifest_digest": manifest["manifest_integrity_digest"],
        "binding_compatibility_digest": binding["manifest_integrity_digest"],
        "binding_manifest_supplied_and_accepted": binding_manifest is not None,
        "canonical_execution_authorized": False,
    }


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=None)
    commands = parser.add_subparsers(dest="command", required=True)
    materialize = commands.add_parser("materialize")
    materialize.add_argument("--approved-output-root", type=Path, required=True)
    materialize.add_argument("--output", type=Path, required=True)
    materialize.add_argument("--preflight-receipt", type=Path, required=True)
    validate = commands.add_parser("validate")
    validate.add_argument("--output", type=Path, required=True)
    validate.add_argument("--task-plan-dir", type=Path, required=True)
    validate.add_argument("--binding-manifest", type=Path, default=None)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    root = (
        Path(args.repo_root).resolve()
        if args.repo_root is not None
        else find_repo_root()
    )
    try:
        if args.command == "materialize":
            manifest = materialize_memberships(
                repo_root=root,
                approved_output_root=args.approved_output_root,
                output=args.output,
                preflight_receipt=args.preflight_receipt,
            )
            result = {
                "created": True,
                "status": manifest["status"],
                "output": str(Path(args.output).absolute()),
                "manifest_integrity_digest": manifest["manifest_integrity_digest"],
                "canonical_execution_authorized": False,
            }
        else:
            result = validate_materialization_bundle(
                output=args.output,
                task_plan_dir=args.task_plan_dir,
                repo_root=root,
                binding_manifest=args.binding_manifest,
            )
        print(canonical_json(result))
        return 0
    except Exception as exc:
        print(canonical_json({"valid": False, "error": str(exc)}), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
