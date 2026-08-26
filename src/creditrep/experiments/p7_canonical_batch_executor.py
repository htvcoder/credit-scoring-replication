"""Synthetic-only static-shard batch layer for the frozen P7 inner runner.

This module is an operational validation boundary.  It does not resolve real
data, execute outer refits, run tasks concurrently, resume training state, or
expose production execution commands.
"""

from __future__ import annotations

import argparse
from copy import deepcopy
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
from typing import Any, Iterable, Mapping, Sequence

from creditrep.config.loader import canonical_json, sha256_canonical
from creditrep.experiments.p7_canonical_inner_runner import (
    CanonicalInnerRunnerError,
    EXECUTION_CLASS,
    RESULT_SCHEMA_VERSION,
    RUNNER_ID,
    RUNNER_VERSION,
    SYNTHETIC_FIXTURE_ID,
    build_synthetic_inner_membership,
    build_synthetic_fixture,
    execute_synthetic_inner_logical_fit,
    frozen_plan_validation_record,
    load_inner_result,
    validate_frozen_inner_task,
    write_inner_result,
)
from creditrep.protocols.p7_canonical_task_plan import (
    INNER_TASKS_FILE,
    frozen_p7c7b2_task_plan_binding,
    validate_plan,
)


BATCH_EXECUTOR_ID = "creditrep-p7-canonical-synthetic-batch-executor"
BATCH_EXECUTOR_VERSION = 2
SINGLE_INNER_RUNNER_BASELINE_COMMIT = "d0dea52b96f88c720b1d54fb8230d9b3d15320b0"
SCIENTIFIC_CONTRACT_DIGEST = (
    "dceb064ccc61c21d1d80de8e2a48ccdf292c4c0a4ef1c34b6b40dc24001bbd5c"
)
FROZEN_TASK_PLAN_BINDING = frozen_p7c7b2_task_plan_binding()
SHARD_PLAN_KIND = "P7_CANONICAL_INNER_STATIC_SHARD_PLAN"
BATCH_MANIFEST_KIND = "P7_SYNTHETIC_BOUNDED_BATCH_MANIFEST"
ATTEMPT_KIND = "P7_SYNTHETIC_INNER_ATTEMPT"
ERROR_KIND = "P7_SYNTHETIC_INNER_ATTEMPT_ERROR"
BATCH_RECEIPT_KIND = "P7_SYNTHETIC_BOUNDED_BATCH_RECEIPT"
CHECKSUMS_KIND = "P7_SYNTHETIC_BOUNDED_BATCH_CHECKSUMS"
SELECTION_RULE = "outer_partition_ordinal_mod_total_shards_equals_shard_index"
RETRY_POLICY = "FRESH_RETRY_FROM_LOGICAL_FIT_BOUNDARY"
RESUME_POLICY = "CANONICAL_RESUME_NOT_YET_PROVEN"
MAX_SYNTHETIC_TASKS = 6
MAX_SYNTHETIC_ATTEMPTS = 2
BATCH_STATES = frozenset({"PREPARED", "RUNNING", "COMPLETED"})
ATTEMPT_OUTCOMES = frozenset(
    {
        "SUCCESS",
        "INVALID_INPUT",
        "DETERMINISTIC_SCIENTIFIC_FAILURE",
        "RUNTIME_FAILURE",
        "SYNTHETIC_INTERRUPTED",
    }
)
RETRYABLE_SYNTHETIC_OUTCOMES = frozenset(
    {"RUNTIME_FAILURE", "SYNTHETIC_INTERRUPTED"}
)


class CanonicalBatchError(RuntimeError):
    """Fail-closed batch/shard validation error."""


@dataclass(frozen=True)
class SyntheticFailureInjection:
    """Library-only deterministic failure hook for synthetic acceptance tests."""

    logical_fit_id: str
    attempt_number: int = 1
    terminal_status: str = "RUNTIME_FAILURE"


def _fail(message: str) -> None:
    raise CanonicalBatchError(message)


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


def _canonical_bytes(value: Mapping[str, Any]) -> bytes:
    return (canonical_json(value) + "\n").encode("utf-8")


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _record_digest(value: Mapping[str, Any], lock_field: str) -> str:
    payload = deepcopy(dict(value))
    payload.pop(lock_field, None)
    return sha256_canonical(payload)


def _reject_existing_symlink_components(path: Path) -> None:
    absolute = path.absolute()
    for component in (absolute, *absolute.parents):
        if component.exists() and component.is_symlink():
            _fail("output path contains an existing symlink component")


def _atomic_create_bytes(path: Path, payload: bytes) -> None:
    _reject_existing_symlink_components(path.parent)
    if path.exists() or path.is_symlink():
        _fail(f"artifact collision: {path.name}")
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
            raise CanonicalBatchError(f"artifact collision: {path.name}") from exc
    finally:
        temporary.unlink(missing_ok=True)


def _atomic_create_json(path: Path, value: Mapping[str, Any]) -> None:
    _atomic_create_bytes(path, _canonical_bytes(value))


def _load_canonical_json(path: Path, field: str) -> dict[str, Any]:
    try:
        raw = path.read_bytes()
        value = json.loads(raw.decode("utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise CanonicalBatchError(f"{field}: cannot read canonical JSON") from exc
    if not isinstance(value, dict) or raw != _canonical_bytes(value):
        _fail(f"{field}: must be canonical UTF-8 JSON with one LF")
    return value


def _validate_frozen_plan(plan_dir: str | Path, *, repo_root: Path | None) -> dict[str, Any]:
    try:
        validation = validate_plan(plan_dir, repo_root=repo_root)
    except Exception as exc:
        raise CanonicalBatchError(f"frozen task plan validation failed: {exc}") from exc
    if validation != frozen_plan_validation_record():
        _fail("task plan differs from the frozen P7C.7B.2 v2 bundle")
    return validation


def _iter_plan_tasks(plan_dir: str | Path) -> Iterable[dict[str, Any]]:
    path = Path(plan_dir) / INNER_TASKS_FILE
    try:
        handle = path.open("rb")
    except OSError as exc:
        raise CanonicalBatchError("cannot read frozen inner task records") from exc
    with handle:
        for line_number, raw in enumerate(handle, start=1):
            try:
                value = json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise CanonicalBatchError(
                    f"inner task line {line_number} is invalid"
                ) from exc
            if not isinstance(value, dict):
                _fail(f"inner task line {line_number} is not a mapping")
            yield value


def selected_outer_partition_ordinals(total_shards: int, shard_index: int) -> list[int]:
    if (
        type(total_shards) is not int
        or not 1 <= total_shards <= 10
        or type(shard_index) is not int
        or not 0 <= shard_index < total_shards
    ):
        _fail("static shard parameters require 1 <= total_shards <= 10 and 0 <= shard_index < total_shards")
    return [ordinal for ordinal in range(90) if ordinal % total_shards == shard_index]


def audit_static_shard_coverage(
    plan_dir: str | Path, *, repo_root: Path | None = None
) -> dict[str, Any]:
    """Prove N=1..10 coverage in one zero-compute scan of the frozen plan."""
    validation = _validate_frozen_plan(plan_dir, repo_root=repo_root)
    task_ids: list[str] = []
    task_ordinals: list[int] = []
    task_identity_digest = hashlib.sha256()
    for task in _iter_plan_tasks(plan_dir):
        ordinal = task.get("outer_partition_ordinal")
        logical_fit_id = task.get("logical_fit_id")
        if type(ordinal) is not int or not isinstance(logical_fit_id, str):
            _fail("frozen task contains malformed shard identity fields")
        task_ids.append(logical_fit_id)
        task_ordinals.append(ordinal)
        task_identity_digest.update(
            _canonical_bytes(
                {
                    "logical_fit_id": logical_fit_id,
                    "scientific_seed_bundle": task["scientific_seed_bundle"],
                }
            )
        )
    if (
        len(task_ids) != 54000
        or len(set(task_ids)) != 54000
        or set(task_ordinals) != set(range(90))
        or validation["outer_refit_slots"] != 270
        or validation["executable_outer_refits"] != 0
    ):
        _fail("frozen plan count/identity invariants failed coverage audit")
    audits: list[dict[str, Any]] = []
    for total_shards in range(1, 11):
        task_memberships: dict[str, int] = {}
        partition_memberships: dict[int, int] = {}
        shards: list[dict[str, Any]] = []
        for shard_index in range(total_shards):
            ordinals = selected_outer_partition_ordinals(total_shards, shard_index)
            ids = [
                logical_fit_id
                for logical_fit_id, ordinal in zip(task_ids, task_ordinals)
                if ordinal % total_shards == shard_index
            ]
            for ordinal in ordinals:
                partition_memberships[ordinal] = partition_memberships.get(ordinal, 0) + 1
            for logical_fit_id in ids:
                task_memberships[logical_fit_id] = task_memberships.get(logical_fit_id, 0) + 1
            shards.append(
                {
                    "shard_index": shard_index,
                    "outer_partition_ordinals": ordinals,
                    "outer_partition_count": len(ordinals),
                    "logical_fit_count": len(ids),
                    "ordered_logical_fit_ids_digest": sha256_canonical(ids),
                }
            )
        if (
            set(partition_memberships) != set(range(90))
            or set(partition_memberships.values()) != {1}
            or set(task_memberships) != set(task_ids)
            or set(task_memberships.values()) != {1}
        ):
            _fail(f"static shard coverage failed for total_shards={total_shards}")
        audits.append(
            {
                "total_shards": total_shards,
                "outer_partition_union_count": len(partition_memberships),
                "logical_fit_union_count": len(task_memberships),
                "duplicate_outer_partition_count": 0,
                "duplicate_logical_fit_count": 0,
                "shards": shards,
            }
        )
    return {
        "valid": True,
        "execution_class": EXECUTION_CLASS,
        "total_outer_partitions": 90,
        "total_inner_logical_fits": 54000,
        "outer_refit_slots": 270,
        "executable_outer_refits": 0,
        "logical_fit_and_seed_identity_digest": task_identity_digest.hexdigest(),
        "audits": audits,
    }


def _runner_binding() -> dict[str, Any]:
    return {
        "runner_id": RUNNER_ID,
        "runner_version": RUNNER_VERSION,
        "result_schema_version": RESULT_SCHEMA_VERSION,
        "runner_baseline_commit": SINGLE_INNER_RUNNER_BASELINE_COMMIT,
        "implementation_status": "P7C.7C.3A_IMPLEMENTATION_UNDER_REVIEW",
    }


def build_shard_plan(
    plan_dir: str | Path,
    *,
    total_shards: int,
    shard_index: int,
    repo_root: Path | None = None,
) -> dict[str, Any]:
    validation = _validate_frozen_plan(plan_dir, repo_root=repo_root)
    ordinals = selected_outer_partition_ordinals(total_shards, shard_index)
    ordinal_set = set(ordinals)
    logical_ids: list[str] = []
    selected_task_records: list[dict[str, Any]] = []
    prior_ordinal = -1
    all_count = 0
    for task in _iter_plan_tasks(plan_dir):
        all_count += 1
        ordinal = task.get("outer_partition_ordinal")
        if type(ordinal) is not int or ordinal < prior_ordinal:
            _fail("frozen task ordering by outer_partition_ordinal drifted")
        prior_ordinal = ordinal
        if ordinal in ordinal_set:
            logical_ids.append(task["logical_fit_id"])
            selected_task_records.append(task)
    if all_count != 54000 or validation["outer_refit_slots"] != 270:
        _fail("frozen task count invariants drifted")
    plan: dict[str, Any] = {
        "schema_version": 1,
        "artifact_kind": SHARD_PLAN_KIND,
        "execution_class": EXECUTION_CLASS,
        "scientific_contract_digest": SCIENTIFIC_CONTRACT_DIGEST,
        "task_plan_binding": deepcopy(FROZEN_TASK_PLAN_BINDING),
        "single_inner_runner": _runner_binding(),
        "selection_rule": SELECTION_RULE,
        "total_shards": total_shards,
        "shard_index": shard_index,
        "selected_outer_partition_ordinals": ordinals,
        "selected_outer_partition_count": len(ordinals),
        "selected_logical_fit_count": len(logical_ids),
        "ordered_logical_fit_ids_digest": sha256_canonical(logical_ids),
        "selected_task_records_digest": sha256_canonical(selected_task_records),
        "task_count_invariants": {
            "total_inner_logical_fits": all_count,
            "total_outer_partitions": 90,
            "outer_refit_slots": validation["outer_refit_slots"],
            "executable_outer_refits": validation["executable_outer_refits"],
        },
    }
    plan["shard_plan_digest"] = _record_digest(plan, "shard_plan_digest")
    return plan


def validate_shard_plan(
    shard_plan: Any,
    plan_dir: str | Path,
    *,
    repo_root: Path | None = None,
) -> dict[str, Any]:
    root = _exact_keys(
        shard_plan,
        {
            "schema_version",
            "artifact_kind",
            "execution_class",
            "scientific_contract_digest",
            "task_plan_binding",
            "single_inner_runner",
            "selection_rule",
            "total_shards",
            "shard_index",
            "selected_outer_partition_ordinals",
            "selected_outer_partition_count",
            "selected_logical_fit_count",
            "ordered_logical_fit_ids_digest",
            "selected_task_records_digest",
            "task_count_invariants",
            "shard_plan_digest",
        },
        "shard_plan",
    )
    try:
        expected = build_shard_plan(
            plan_dir,
            total_shards=root["total_shards"],
            shard_index=root["shard_index"],
            repo_root=repo_root,
        )
    except (KeyError, TypeError) as exc:
        raise CanonicalBatchError("shard plan parameters are malformed") from exc
    if root != expected:
        _fail("shard plan differs from deterministic frozen-plan selection")
    return deepcopy(root)


def write_shard_plan(shard_plan: Mapping[str, Any], output_file: str | Path) -> Path:
    target = Path(output_file)
    _reject_existing_symlink_components(target.parent)
    _atomic_create_json(target, shard_plan)
    return target


def load_shard_plan(
    path: str | Path, plan_dir: str | Path, *, repo_root: Path | None = None
) -> dict[str, Any]:
    return validate_shard_plan(
        _load_canonical_json(Path(path), "shard_plan"),
        plan_dir,
        repo_root=repo_root,
    )


def _bounded_tasks(
    plan_dir: str | Path, shard_plan: Mapping[str, Any], maximum: int
) -> list[dict[str, Any]]:
    selected: list[dict[str, Any]] = []
    for task in _iter_plan_tasks(plan_dir):
        if task["outer_partition_ordinal"] % shard_plan["total_shards"] == shard_plan["shard_index"]:
            selected.append(task)
            if len(selected) == maximum:
                break
    if len(selected) != maximum:
        _fail("bounded task selection does not match shard-plan count")
    return selected


def build_batch_manifest(
    shard_plan: Mapping[str, Any],
    ordered_tasks: Sequence[Mapping[str, Any]],
    *,
    max_synthetic_tasks: int,
    max_attempts_per_logical_fit: int,
) -> dict[str, Any]:
    if type(max_synthetic_tasks) is not int or not 1 <= max_synthetic_tasks <= MAX_SYNTHETIC_TASKS:
        _fail("max_synthetic_tasks must be between 1 and 6")
    if type(max_attempts_per_logical_fit) is not int or not 1 <= max_attempts_per_logical_fit <= MAX_SYNTHETIC_ATTEMPTS:
        _fail("max_attempts_per_logical_fit must be 1 or 2")
    if len(ordered_tasks) != max_synthetic_tasks:
        _fail("bounded ordered task set has the wrong size")
    ids = [task["logical_fit_id"] for task in ordered_tasks]
    manifest: dict[str, Any] = {
        "schema_version": 1,
        "artifact_kind": BATCH_MANIFEST_KIND,
        "execution_class": EXECUTION_CLASS,
        "batch_state": "PREPARED",
        "shard_plan_digest": shard_plan["shard_plan_digest"],
        "static_shard_identity": {
            "total_shards": shard_plan["total_shards"],
            "shard_index": shard_plan["shard_index"],
            "selection_rule": SELECTION_RULE,
        },
        "task_plan_binding": {
            **deepcopy(FROZEN_TASK_PLAN_BINDING),
        },
        "single_inner_runner": _runner_binding(),
        "batch_executor": {
            "executor_id": BATCH_EXECUTOR_ID,
            "executor_version": BATCH_EXECUTOR_VERSION,
        },
        "fixture_id": SYNTHETIC_FIXTURE_ID,
        "max_synthetic_tasks": max_synthetic_tasks,
        "max_attempts_per_logical_fit": max_attempts_per_logical_fit,
        "retry_policy": RETRY_POLICY,
        "resume_policy": RESUME_POLICY,
        "in_flight": 1,
        "shard_selected_logical_fit_count": shard_plan["selected_logical_fit_count"],
        "ordered_attempted_logical_fit_ids": ids,
        "not_attempted_due_to_synthetic_cap": shard_plan["selected_logical_fit_count"] - len(ids),
        "scientifically_accepted": False,
    }
    manifest["manifest_digest"] = _record_digest(manifest, "manifest_digest")
    return manifest


def _attempt_id(manifest_digest: str, logical_fit_id: str, attempt_number: int) -> str:
    return sha256_canonical(
        {
            "manifest_digest": manifest_digest,
            "logical_fit_id": logical_fit_id,
            "attempt_number": attempt_number,
            "execution_class": EXECUTION_CLASS,
            "single_inner_runner_binding": _runner_binding(),
        }
    )


def _error_evidence(
    *,
    attempt_id: str,
    logical_fit_id: str,
    terminal_status: str,
    error_type: str,
    message: str,
    injected: bool,
) -> dict[str, Any]:
    value: dict[str, Any] = {
        "schema_version": 1,
        "artifact_kind": ERROR_KIND,
        "execution_class": EXECUTION_CLASS,
        "attempt_id": attempt_id,
        "logical_fit_id": logical_fit_id,
        "terminal_status": terminal_status,
        "error_type": error_type[:100],
        "message": " ".join(message.split())[:300],
        "synthetic_failure_injection": injected,
    }
    value["error_digest"] = _record_digest(value, "error_digest")
    return value


def _attempt_record(
    *,
    manifest: Mapping[str, Any],
    shard_plan: Mapping[str, Any],
    task: Mapping[str, Any],
    attempt_number: int,
    terminal_status: str,
    evidence_file: str,
    evidence_file_sha256: str,
    result_digest: str | None,
    error_digest: str | None,
) -> dict[str, Any]:
    attempt_id = _attempt_id(
        manifest["manifest_digest"], task["logical_fit_id"], attempt_number
    )
    value: dict[str, Any] = {
        "schema_version": 1,
        "artifact_kind": ATTEMPT_KIND,
        "execution_class": EXECUTION_CLASS,
        "manifest_digest": manifest["manifest_digest"],
        "shard_plan_digest": shard_plan["shard_plan_digest"],
        "logical_fit_id": task["logical_fit_id"],
        "logical_fit_key": task["logical_fit_key"],
        "task_record_digest": sha256_canonical(task),
        "scientific_seed_bundle": deepcopy(task["scientific_seed_bundle"]),
        "attempt_number": attempt_number,
        "attempt_id": attempt_id,
        "single_inner_runner": _runner_binding(),
        "retry_policy": RETRY_POLICY,
        "resume_state_restored": False,
        "terminal_status": terminal_status,
        "evidence": {
            "relative_file": evidence_file,
            "file_sha256": evidence_file_sha256,
            "single_inner_result_digest": result_digest,
            "error_digest": error_digest,
        },
        "scientifically_accepted": False,
    }
    value["attempt_digest"] = _record_digest(value, "attempt_digest")
    return value


def _validate_failure_injection(
    injection: SyntheticFailureInjection | None, ordered_ids: Sequence[str]
) -> None:
    if injection is None:
        return
    if (
        not isinstance(injection, SyntheticFailureInjection)
        or injection.logical_fit_id not in ordered_ids
        or injection.attempt_number not in (1, 2)
        or injection.terminal_status not in RETRYABLE_SYNTHETIC_OUTCOMES
    ):
        _fail("invalid synthetic-only failure injection")


def _build_receipt(
    manifest: Mapping[str, Any],
    shard_plan: Mapping[str, Any],
    logical_summaries: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    attempt_count = sum(len(item["attempts"]) for item in logical_summaries)
    successful_attempts = sum(
        attempt["terminal_status"] == "SUCCESS"
        for item in logical_summaries
        for attempt in item["attempts"]
    )
    failed_attempts = attempt_count - successful_attempts
    successful_logical = sum(item["terminal_status"] == "SUCCESS" for item in logical_summaries)
    failed_logical = len(logical_summaries) - successful_logical
    retried = sum(len(item["attempts"]) > 1 for item in logical_summaries)
    receipt: dict[str, Any] = {
        "schema_version": 1,
        "artifact_kind": BATCH_RECEIPT_KIND,
        "execution_class": EXECUTION_CLASS,
        "batch_state": "COMPLETED",
        "terminal_batch_classification": (
            "COMPLETED_SYNTHETIC_BOUNDED_SUCCESS"
            if failed_logical == 0
            else "COMPLETED_SYNTHETIC_BOUNDED_WITH_FAILURES"
        ),
        "manifest_digest": manifest["manifest_digest"],
        "shard_plan_digest": shard_plan["shard_plan_digest"],
        "counts": {
            "shard_selected": shard_plan["selected_logical_fit_count"],
            "bounded_selected": len(logical_summaries),
            "logical_fits_attempted": len(logical_summaries),
            "logical_fits_succeeded": successful_logical,
            "logical_fits_failed": failed_logical,
            "logical_fits_retried": retried,
            "attempts_total": attempt_count,
            "attempts_succeeded": successful_attempts,
            "attempts_failed": failed_attempts,
            "not_attempted_due_to_synthetic_cap": manifest[
                "not_attempted_due_to_synthetic_cap"
            ],
        },
        "logical_fit_summaries": deepcopy(list(logical_summaries)),
        "scientifically_accepted": False,
    }
    receipt["receipt_digest"] = _record_digest(receipt, "receipt_digest")
    return receipt


def _build_checksums(batch_dir: Path, relative_files: Sequence[str]) -> dict[str, Any]:
    files = {name: _file_sha256(batch_dir / name) for name in sorted(relative_files)}
    value: dict[str, Any] = {
        "schema_version": 1,
        "artifact_kind": CHECKSUMS_KIND,
        "algorithm": "sha256",
        "files": files,
        "bundle_digest": sha256_canonical(files),
    }
    return value


def run_synthetic_batch(
    plan_dir: str | Path,
    shard_plan: Mapping[str, Any],
    output_dir: str | Path,
    *,
    fixture_id: str,
    max_synthetic_tasks: int,
    max_attempts_per_logical_fit: int = 1,
    repo_root: Path | None = None,
    failure_injection: SyntheticFailureInjection | None = None,
) -> dict[str, Any]:
    validated_shard = validate_shard_plan(shard_plan, plan_dir, repo_root=repo_root)
    if fixture_id != SYNTHETIC_FIXTURE_ID:
        _fail("batch execution requires the exact approved synthetic fixture")
    if type(max_synthetic_tasks) is not int or not 1 <= max_synthetic_tasks <= MAX_SYNTHETIC_TASKS:
        _fail("max_synthetic_tasks must be between 1 and 6")
    tasks = _bounded_tasks(plan_dir, validated_shard, max_synthetic_tasks)
    manifest = build_batch_manifest(
        validated_shard,
        tasks,
        max_synthetic_tasks=max_synthetic_tasks,
        max_attempts_per_logical_fit=max_attempts_per_logical_fit,
    )
    _validate_failure_injection(
        failure_injection, manifest["ordered_attempted_logical_fit_ids"]
    )
    target = Path(output_dir)
    _reject_existing_symlink_components(target.parent)
    if target.exists() or target.is_symlink():
        _fail("refusing to reuse an existing batch output directory")
    target.mkdir(parents=True, exist_ok=False)
    _atomic_create_json(target / "shard-plan.json", validated_shard)
    _atomic_create_json(target / "batch-manifest.json", manifest)
    plan_validation = _validate_frozen_plan(plan_dir, repo_root=repo_root)
    fixture = build_synthetic_fixture(fixture_id)
    logical_summaries: list[dict[str, Any]] = []
    relative_files = ["shard-plan.json", "batch-manifest.json"]
    for task_record in tasks:
        validated_task = validate_frozen_inner_task(
            task_record, plan_validation=plan_validation, repo_root=repo_root
        )
        attempts: list[dict[str, Any]] = []
        for attempt_number in range(1, max_attempts_per_logical_fit + 1):
            attempt_id = _attempt_id(
                manifest["manifest_digest"], task_record["logical_fit_id"], attempt_number
            )
            attempt_relative_dir = (
                f"attempts/{task_record['logical_fit_id']}/attempt-{attempt_number:04d}"
            )
            attempt_dir = target / attempt_relative_dir
            if attempt_dir.exists() or attempt_dir.is_symlink():
                _fail("attempt directory collision")
            attempt_dir.mkdir(parents=True, exist_ok=False)
            injected = (
                failure_injection is not None
                and failure_injection.logical_fit_id == task_record["logical_fit_id"]
                and failure_injection.attempt_number == attempt_number
            )
            result_digest: str | None = None
            error_digest: str | None = None
            if injected:
                terminal_status = failure_injection.terminal_status
                error = _error_evidence(
                    attempt_id=attempt_id,
                    logical_fit_id=task_record["logical_fit_id"],
                    terminal_status=terminal_status,
                    error_type="InjectedSyntheticAttemptFailure",
                    message="deterministic synthetic-only failure injection before single-inner execution",
                    injected=True,
                )
                evidence_name = "error.json"
                _atomic_create_json(attempt_dir / evidence_name, error)
                error_digest = error["error_digest"]
            else:
                try:
                    membership = build_synthetic_inner_membership(
                        validated_task.record, fixture
                    )
                    result = execute_synthetic_inner_logical_fit(
                        validated_task, fixture, membership, repo_root=repo_root
                    )
                    evidence_name = "result.json"
                    write_inner_result(result, attempt_dir / evidence_name, repo_root=repo_root)
                    terminal_status = "SUCCESS"
                    result_digest = result["integrity"]["result_sha256"]
                except CanonicalInnerRunnerError as exc:
                    terminal_status = exc.terminal_outcome
                    error = _error_evidence(
                        attempt_id=attempt_id,
                        logical_fit_id=task_record["logical_fit_id"],
                        terminal_status=terminal_status,
                        error_type=type(exc).__name__,
                        message=str(exc),
                        injected=False,
                    )
                    evidence_name = "error.json"
                    _atomic_create_json(attempt_dir / evidence_name, error)
                    error_digest = error["error_digest"]
                except Exception as exc:
                    terminal_status = "RUNTIME_FAILURE"
                    error = _error_evidence(
                        attempt_id=attempt_id,
                        logical_fit_id=task_record["logical_fit_id"],
                        terminal_status=terminal_status,
                        error_type=type(exc).__name__,
                        message="unexpected synthetic batch attempt runtime failure",
                        injected=False,
                    )
                    evidence_name = "error.json"
                    _atomic_create_json(attempt_dir / evidence_name, error)
                    error_digest = error["error_digest"]
            evidence_relative = f"{attempt_relative_dir}/{evidence_name}"
            evidence_file_sha256 = _file_sha256(target / evidence_relative)
            attempt = _attempt_record(
                manifest=manifest,
                shard_plan=validated_shard,
                task=task_record,
                attempt_number=attempt_number,
                terminal_status=terminal_status,
                evidence_file=evidence_relative,
                evidence_file_sha256=evidence_file_sha256,
                result_digest=result_digest,
                error_digest=error_digest,
            )
            attempt_relative = f"{attempt_relative_dir}/attempt.json"
            _atomic_create_json(target / attempt_relative, attempt)
            relative_files.extend([evidence_relative, attempt_relative])
            attempts.append(
                {
                    "attempt_number": attempt_number,
                    "attempt_id": attempt["attempt_id"],
                    "terminal_status": terminal_status,
                    "attempt_digest": attempt["attempt_digest"],
                    "evidence_file_sha256": evidence_file_sha256,
                    "single_inner_result_digest": result_digest,
                    "error_digest": error_digest,
                }
            )
            if terminal_status == "SUCCESS" or terminal_status not in RETRYABLE_SYNTHETIC_OUTCOMES:
                break
        logical_summaries.append(
            {
                "logical_fit_id": task_record["logical_fit_id"],
                "terminal_status": attempts[-1]["terminal_status"],
                "attempt_count": len(attempts),
                "attempts": attempts,
                "scientifically_accepted": False,
            }
        )
    receipt = _build_receipt(manifest, validated_shard, logical_summaries)
    _atomic_create_json(target / "batch-receipt.json", receipt)
    relative_files.append("batch-receipt.json")
    checksums = _build_checksums(target, relative_files)
    _atomic_create_json(target / "checksums.json", checksums)
    return validate_batch(target, plan_dir, repo_root=repo_root)


def _validate_error(value: Any, expected_attempt: Mapping[str, Any]) -> dict[str, Any]:
    root = _exact_keys(
        value,
        {
            "schema_version",
            "artifact_kind",
            "execution_class",
            "attempt_id",
            "logical_fit_id",
            "terminal_status",
            "error_type",
            "message",
            "synthetic_failure_injection",
            "error_digest",
        },
        "attempt_error",
    )
    if (
        root["schema_version"] != 1
        or root["artifact_kind"] != ERROR_KIND
        or root["execution_class"] != EXECUTION_CLASS
        or root["attempt_id"] != expected_attempt["attempt_id"]
        or root["logical_fit_id"] != expected_attempt["logical_fit_id"]
        or root["terminal_status"] != expected_attempt["terminal_status"]
        or root["terminal_status"] not in ATTEMPT_OUTCOMES - {"SUCCESS"}
        or root["error_digest"] != _record_digest(root, "error_digest")
        or not isinstance(root["message"], str)
        or len(root["message"]) > 300
        or type(root["synthetic_failure_injection"]) is not bool
    ):
        _fail("attempt error evidence drifted")
    return root


def _validate_attempt(
    batch_dir: Path,
    value: Any,
    *,
    manifest: Mapping[str, Any],
    shard_plan: Mapping[str, Any],
    task: Mapping[str, Any],
    attempt_number: int,
    repo_root: Path | None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    root = _exact_keys(
        value,
        {
            "schema_version",
            "artifact_kind",
            "execution_class",
            "manifest_digest",
            "shard_plan_digest",
            "logical_fit_id",
            "logical_fit_key",
            "task_record_digest",
            "scientific_seed_bundle",
            "attempt_number",
            "attempt_id",
            "single_inner_runner",
            "retry_policy",
            "resume_state_restored",
            "terminal_status",
            "evidence",
            "scientifically_accepted",
            "attempt_digest",
        },
        "attempt",
    )
    expected_id = _attempt_id(
        manifest["manifest_digest"], task["logical_fit_id"], attempt_number
    )
    expected_relative_dir = f"attempts/{task['logical_fit_id']}/attempt-{attempt_number:04d}"
    evidence = _exact_keys(
        root["evidence"],
        {
            "relative_file",
            "file_sha256",
            "single_inner_result_digest",
            "error_digest",
        },
        "attempt.evidence",
    )
    if (
        root["schema_version"] != 1
        or root["artifact_kind"] != ATTEMPT_KIND
        or root["execution_class"] != EXECUTION_CLASS
        or root["manifest_digest"] != manifest["manifest_digest"]
        or root["shard_plan_digest"] != shard_plan["shard_plan_digest"]
        or root["logical_fit_id"] != task["logical_fit_id"]
        or root["logical_fit_key"] != task["logical_fit_key"]
        or root["task_record_digest"] != sha256_canonical(task)
        or root["scientific_seed_bundle"] != task["scientific_seed_bundle"]
        or root["attempt_number"] != attempt_number
        or root["attempt_id"] != expected_id
        or root["single_inner_runner"] != _runner_binding()
        or root["retry_policy"] != RETRY_POLICY
        or root["resume_state_restored"] is not False
        or root["terminal_status"] not in ATTEMPT_OUTCOMES
        or root["scientifically_accepted"] is not False
        or root["attempt_digest"] != _record_digest(root, "attempt_digest")
    ):
        _fail("attempt identity or terminal semantics drifted")
    evidence_path = batch_dir / evidence["relative_file"]
    if evidence_path.parent != batch_dir / expected_relative_dir or not evidence_path.is_file():
        _fail("attempt evidence path escaped deterministic layout")
    if evidence["file_sha256"] != _file_sha256(evidence_path):
        _fail("attempt evidence file digest mismatch")
    if root["terminal_status"] == "SUCCESS":
        if evidence_path.name != "result.json" or evidence["error_digest"] is not None:
            _fail("successful attempt evidence type drifted")
        result = load_inner_result(evidence_path, repo_root=repo_root)
        if (
            result["logical_fit_id"] != task["logical_fit_id"]
            or evidence["single_inner_result_digest"]
            != result["integrity"]["result_sha256"]
        ):
            _fail("successful attempt result binding drifted")
    else:
        if evidence_path.name != "error.json" or evidence["single_inner_result_digest"] is not None:
            _fail("failed attempt evidence type drifted")
        error = _validate_error(_load_canonical_json(evidence_path, "attempt_error"), root)
        if evidence["error_digest"] != error["error_digest"]:
            _fail("failed attempt error digest drifted")
    summary = {
        "attempt_number": attempt_number,
        "attempt_id": root["attempt_id"],
        "terminal_status": root["terminal_status"],
        "attempt_digest": root["attempt_digest"],
        "evidence_file_sha256": evidence["file_sha256"],
        "single_inner_result_digest": evidence["single_inner_result_digest"],
        "error_digest": evidence["error_digest"],
    }
    return root, summary


def validate_batch(
    batch_dir: str | Path,
    plan_dir: str | Path,
    *,
    repo_root: Path | None = None,
) -> dict[str, Any]:
    target = Path(batch_dir)
    if not target.is_dir() or target.is_symlink():
        _fail("batch directory is missing or unsafe")
    shard_plan = validate_shard_plan(
        _load_canonical_json(target / "shard-plan.json", "shard_plan"),
        plan_dir,
        repo_root=repo_root,
    )
    manifest = _load_canonical_json(target / "batch-manifest.json", "batch_manifest")
    manifest_root = _exact_keys(
        manifest,
        {
            "schema_version",
            "artifact_kind",
            "execution_class",
            "batch_state",
            "shard_plan_digest",
            "static_shard_identity",
            "task_plan_binding",
            "single_inner_runner",
            "batch_executor",
            "fixture_id",
            "max_synthetic_tasks",
            "max_attempts_per_logical_fit",
            "retry_policy",
            "resume_policy",
            "in_flight",
            "shard_selected_logical_fit_count",
            "ordered_attempted_logical_fit_ids",
            "not_attempted_due_to_synthetic_cap",
            "scientifically_accepted",
            "manifest_digest",
        },
        "batch_manifest",
    )
    tasks = _bounded_tasks(
        plan_dir, shard_plan, manifest_root.get("max_synthetic_tasks", 0)
    )
    expected_manifest = build_batch_manifest(
        shard_plan,
        tasks,
        max_synthetic_tasks=manifest_root["max_synthetic_tasks"],
        max_attempts_per_logical_fit=manifest_root["max_attempts_per_logical_fit"],
    )
    if manifest_root != expected_manifest:
        _fail("batch manifest differs from deterministic bounded intent")
    logical_summaries: list[dict[str, Any]] = []
    relative_files = ["shard-plan.json", "batch-manifest.json"]
    for task in tasks:
        attempts: list[dict[str, Any]] = []
        for attempt_number in range(1, manifest["max_attempts_per_logical_fit"] + 1):
            relative_dir = f"attempts/{task['logical_fit_id']}/attempt-{attempt_number:04d}"
            attempt_path = target / relative_dir / "attempt.json"
            if not attempt_path.exists():
                break
            attempt, summary = _validate_attempt(
                target,
                _load_canonical_json(attempt_path, "attempt"),
                manifest=manifest,
                shard_plan=shard_plan,
                task=task,
                attempt_number=attempt_number,
                repo_root=repo_root,
            )
            evidence_relative = attempt["evidence"]["relative_file"]
            relative_files.extend([evidence_relative, f"{relative_dir}/attempt.json"])
            attempts.append(summary)
        if not attempts:
            _fail("bounded logical fit has no immutable attempt")
        if len(attempts) > 1 and attempts[0]["terminal_status"] not in RETRYABLE_SYNTHETIC_OUTCOMES:
            _fail("fresh retry followed a non-retryable outcome")
        if attempts[-1]["terminal_status"] in RETRYABLE_SYNTHETIC_OUTCOMES and len(attempts) < manifest["max_attempts_per_logical_fit"]:
            _fail("retryable attempt stopped before requested synthetic retry limit")
        if any(item["terminal_status"] == "SUCCESS" for item in attempts[:-1]):
            _fail("attempt exists after successful terminal result")
        logical_summaries.append(
            {
                "logical_fit_id": task["logical_fit_id"],
                "terminal_status": attempts[-1]["terminal_status"],
                "attempt_count": len(attempts),
                "attempts": attempts,
                "scientifically_accepted": False,
            }
        )
    receipt = _load_canonical_json(target / "batch-receipt.json", "batch_receipt")
    expected_receipt = _build_receipt(manifest, shard_plan, logical_summaries)
    if receipt != expected_receipt:
        _fail("batch receipt integrity or terminal summary drifted")
    relative_files.append("batch-receipt.json")
    checksums = _load_canonical_json(target / "checksums.json", "checksums")
    expected_checksums = _build_checksums(target, relative_files)
    if checksums != expected_checksums:
        _fail("batch checksum bundle drifted")
    actual_files = {
        path.relative_to(target).as_posix()
        for path in target.rglob("*")
        if path.is_file() and not path.is_symlink()
    }
    expected_files = set(relative_files) | {"checksums.json"}
    if actual_files != expected_files or any(path.is_symlink() for path in target.rglob("*")):
        _fail("batch directory contains missing, unknown, or unsafe artifacts")
    return {
        "valid": True,
        "execution_class": EXECUTION_CLASS,
        "shard_plan": deepcopy(shard_plan),
        "manifest": deepcopy(manifest),
        "receipt": deepcopy(receipt),
        "checksums": deepcopy(checksums),
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Static-shard planning and bounded synthetic-only batch validation."
    )
    parser.add_argument("--repo-root", type=Path, default=None)
    commands = parser.add_subparsers(dest="command", required=True)
    generate = commands.add_parser("generate-shard-plan")
    generate.add_argument("--plan-dir", type=Path, required=True)
    generate.add_argument("--total-shards", type=int, required=True)
    generate.add_argument("--shard-index", type=int, required=True)
    generate.add_argument("--output-file", type=Path, required=True)
    validate_shard = commands.add_parser("validate-shard-plan")
    validate_shard.add_argument("--plan-dir", type=Path, required=True)
    validate_shard.add_argument("--shard-plan", type=Path, required=True)
    run = commands.add_parser("run-synthetic-batch")
    run.add_argument("--plan-dir", type=Path, required=True)
    run.add_argument("--shard-plan", type=Path, required=True)
    run.add_argument("--fixture-id", choices=(SYNTHETIC_FIXTURE_ID,), required=True)
    run.add_argument("--max-synthetic-tasks", type=int, choices=range(1, 7), required=True)
    run.add_argument("--max-attempts-per-logical-fit", type=int, choices=(1, 2), default=1)
    run.add_argument("--output-dir", type=Path, required=True)
    validate = commands.add_parser("validate-batch")
    validate.add_argument("--plan-dir", type=Path, required=True)
    validate.add_argument("--batch-dir", type=Path, required=True)
    summary = commands.add_parser("summary")
    summary.add_argument("--plan-dir", type=Path, required=True)
    summary.add_argument("--batch-dir", type=Path, required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    try:
        if args.command == "generate-shard-plan":
            plan = build_shard_plan(
                args.plan_dir,
                total_shards=args.total_shards,
                shard_index=args.shard_index,
                repo_root=args.repo_root,
            )
            write_shard_plan(plan, args.output_file)
            output = {
                "valid": True,
                "execution_class": EXECUTION_CLASS,
                "shard_plan_digest": plan["shard_plan_digest"],
                "selected_logical_fit_count": plan["selected_logical_fit_count"],
            }
        elif args.command == "validate-shard-plan":
            plan = load_shard_plan(
                args.shard_plan, args.plan_dir, repo_root=args.repo_root
            )
            output = {
                "valid": True,
                "execution_class": EXECUTION_CLASS,
                "shard_plan_digest": plan["shard_plan_digest"],
            }
        elif args.command == "run-synthetic-batch":
            plan = load_shard_plan(
                args.shard_plan, args.plan_dir, repo_root=args.repo_root
            )
            validated = run_synthetic_batch(
                args.plan_dir,
                plan,
                args.output_dir,
                fixture_id=args.fixture_id,
                max_synthetic_tasks=args.max_synthetic_tasks,
                max_attempts_per_logical_fit=args.max_attempts_per_logical_fit,
                repo_root=args.repo_root,
            )
            output = {
                "valid": True,
                "execution_class": EXECUTION_CLASS,
                "manifest_digest": validated["manifest"]["manifest_digest"],
                "receipt_digest": validated["receipt"]["receipt_digest"],
                "terminal_batch_classification": validated["receipt"][
                    "terminal_batch_classification"
                ],
            }
        else:
            validated = validate_batch(
                args.batch_dir, args.plan_dir, repo_root=args.repo_root
            )
            if args.command == "validate-batch":
                output = {
                    "valid": True,
                    "execution_class": EXECUTION_CLASS,
                    "manifest_digest": validated["manifest"]["manifest_digest"],
                    "receipt_digest": validated["receipt"]["receipt_digest"],
                }
            else:
                output = {
                    "valid": True,
                    "execution_class": EXECUTION_CLASS,
                    "terminal_batch_classification": validated["receipt"][
                        "terminal_batch_classification"
                    ],
                    "counts": validated["receipt"]["counts"],
                    "scientifically_accepted": False,
                }
        print(canonical_json(output))
        return 0
    except CanonicalBatchError as exc:
        print(canonical_json({"valid": False, "error": str(exc)}), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
