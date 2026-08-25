"""Generate and validate the zero-compute P7 canonical MLP task plan.

This module materializes scientific identities and seed values only. It does
not load dataset contents or import preprocessing, models, runners, or
submission machinery.
"""

from __future__ import annotations

import argparse
from copy import deepcopy
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping, Sequence

import yaml

from creditrep.config.loader import canonical_json, sha256_canonical
from creditrep.datasets.registry import find_repo_root
from creditrep.protocols.p7a import (
    load_manifest as load_p7a_manifest,
    manifest_hash as p7a_manifest_hash,
)
from creditrep.protocols.p7c4b2a import (
    load_manifest as load_p7c4b2a_manifest,
    manifest_digest as p7c4b2a_manifest_digest,
)
from creditrep.protocols.p7_canonical_mlp_contract import (
    load_contract as load_scientific_contract,
)
from creditrep.protocols.p7_canonical_split_authority import (
    authority_digest as split_authority_digest,
    load_authority as load_split_authority,
)


class P7CanonicalTaskPlanError(ValueError):
    """The task-plan policy, generated plan, or output boundary is invalid."""


POLICY_PATH = Path("configs/protocols/p7c/p7_canonical_task_plan_policy.yaml")
MANIFEST_FILE = "manifest.json"
INNER_TASKS_FILE = "inner_tasks.jsonl"
OUTER_SLOTS_FILE = "outer_refit_slots.jsonl"
CHECKSUMS_FILE = "checksums.json"
PLAN_FILES = (MANIFEST_FILE, INNER_TASKS_FILE, OUTER_SLOTS_FILE, CHECKSUMS_FILE)
INNER_STREAMS = (
    "model_initialization",
    "early_stopping_holdout",
    "dataloader_shuffle",
    "stochastic_model_behavior",
)
OUTER_STREAMS = (
    "model_initialization",
    "dataloader_shuffle",
    "stochastic_model_behavior",
)
DEFERRED_OUTER_FIELDS = (
    "selected_candidate_id",
    "selected_candidate_parameters",
    "selection_evidence_digest",
    "inner_best_epochs",
    "outer_epoch_budget",
    "final_outer_seed_bundle",
    "final_outer_logical_fit_id",
)
DEFERRED_STATUS = "DEFERRED_PENDING_INNER_SELECTION"
FROZEN_P7C7B2_TASK_PLAN_BINDING = {
    "frozen_task_plan_commit": "c4b1579c513152895cfea1b7fc67a0b871c816e9",
    "task_plan_schema_version": 2,
    "split_authority_id": "P7_CANONICAL_SPLIT_AUTHORITY_V1",
    "split_authority_digest": "2be47069bbca75b3cb87c2cc5069479e317c1e72e3971c941b9af74cb004a87a",
    "task_plan_policy_digest": "6f209b9dfa6271f0b364221c86b2e39c960ba261e135d93d1bf1033ff9d43464",
    "task_plan_scientific_policy_digest": "7efd4eea4cd1094ee5b480658f572177598c959026ce61c1c6fea0b2504c48e6",
    "scientific_content_digest": "9cd45ae8873d643835186ddca05e8ca978e2de174a44bb82098c579f6a53bbf8",
    "bundle_digest": "8abff2c2947569372190e5dc673e70c8e6e5619ca7be095d0bb41b61d51a5599",
    "inner_logical_fits": 54000,
    "outer_refit_slots": 270,
    "executable_outer_refits": 0,
}
FORBIDDEN_SCIENTIFIC_IDENTITY_FIELDS = frozenset(
    {
        "vm",
        "vm_id",
        "host",
        "hostname",
        "pid",
        "process_id",
        "worker",
        "worker_id",
        "thread_id",
        "queue_position",
        "attempt_id",
        "retry_attempt_id",
        "timestamp",
        "created_at",
        "cost",
        "systemd_unit",
        "output_path",
        "artifact_path",
        "num_vms",
        "num_shards",
        "shard_id",
    }
)


@dataclass(frozen=True)
class PlanSources:
    repo_root: Path
    policy: dict[str, Any]
    policy_digest: str
    scientific_policy_digest: str
    contract: dict[str, Any]
    p7a: dict[str, Any]
    p7c4b2a: dict[str, Any]
    split_authority: dict[str, Any]
    candidates_by_model: dict[str, tuple[dict[str, Any], ...]]


def _fail(field: str, message: str) -> None:
    raise P7CanonicalTaskPlanError(f"{field}: {message}")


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


def task_plan_policy_digest(policy: Mapping[str, Any]) -> str:
    payload = deepcopy(dict(policy))
    payload.pop("lock", None)
    return sha256_canonical(payload)


def task_plan_scientific_policy_digest(policy: Mapping[str, Any]) -> str:
    """Hash scientific realization content without implementation provenance."""
    payload = deepcopy(dict(policy))
    payload.pop("lock", None)
    payload.pop("generator", None)
    payload.pop("policy_status", None)
    return sha256_canonical(payload)


def frozen_p7c7b2_task_plan_binding() -> dict[str, Any]:
    """Return the sole downstream authority binding for frozen P7C.7B.2."""
    return deepcopy(FROZEN_P7C7B2_TASK_PLAN_BINDING)


def frozen_p7c7b2_plan_validation_record() -> dict[str, Any]:
    binding = frozen_p7c7b2_task_plan_binding()
    return {
        "valid": True,
        "inner_logical_fits": binding["inner_logical_fits"],
        "outer_refit_slots": binding["outer_refit_slots"],
        "executable_outer_refits": binding["executable_outer_refits"],
        "scientific_content_digest": binding["scientific_content_digest"],
        "bundle_digest": binding["bundle_digest"],
    }


def validate_task_plan_policy(policy: Any) -> dict[str, Any]:
    root = _exact_keys(
        policy,
        {
            "schema_version",
            "policy_id",
            "policy_status",
            "scientific_contract_binding",
            "source_bindings",
            "seed_realization",
            "task_model",
            "ordering_policy",
            "generator",
            "lock",
        },
        "policy",
    )
    if root["schema_version"] != 2:
        _fail("policy.schema_version", "must be 2")
    if root["policy_id"] != "p7-canonical-task-plan-v2":
        _fail("policy.policy_id", "unexpected policy identity")
    if root["policy_status"] != "split_authority_refreeze_under_review_not_repository_frozen":
        _fail("policy.policy_status", "must remain under review")

    contract = _exact_keys(
        root["scientific_contract_binding"], {"path", "commit", "digest"},
        "policy.scientific_contract_binding",
    )
    if contract != {
        "path": "configs/protocols/p7c/p7_canonical_mlp_scientific_contract.yaml",
        "commit": "99f907f0a5a8e22daa848396ea7c34799d4d4ecf",
        "digest": "dceb064ccc61c21d1d80de8e2a48ccdf292c4c0a4ef1c34b6b40dc24001bbd5c",
    }:
        _fail("policy.scientific_contract_binding", "authoritative binding drifted")

    bindings = _exact_keys(
        root["source_bindings"], {"p7a", "p7c4b2a", "split_authority"},
        "policy.source_bindings",
    )
    _exact_keys(bindings["p7a"], {"path", "digest"}, "policy.source_bindings.p7a")
    _exact_keys(bindings["p7c4b2a"], {"path", "digest"}, "policy.source_bindings.p7c4b2a")
    _exact_keys(
        bindings["split_authority"], {"path", "digest"},
        "policy.source_bindings.split_authority",
    )
    if bindings != {
        "p7a": {
            "path": "configs/protocols/p7a/p7a_candidate_manifest.yaml",
            "digest": "62b5bddc29017cf152607dab029d790e7c6f822bcf840a814b81a90228025f4e",
        },
        "p7c4b2a": {
            "path": "configs/protocols/p7c/p7c4b2a_mlp_scientific_manifest.yaml",
            "digest": "4d8636c3606e07e243efd2bc7be12806e7adf4fc1b19dbe0dc113a35adc57f75",
        },
        "split_authority": {
            "path": "configs/protocols/p7c/p7_canonical_split_authority.yaml",
            "digest": "2be47069bbca75b3cb87c2cc5069479e317c1e72e3971c941b9af74cb004a87a",
        },
    }:
        _fail("policy.source_bindings", "authoritative source binding drifted")

    seed = _exact_keys(
        root["seed_realization"],
        {
            "policy_id",
            "policy_status",
            "domain",
            "root_seed",
            "canonical_payload_fields",
            "inner_fit_scope",
            "outer_refit_fit_scope",
            "outer_inner_fold_representation",
            "canonicalization",
            "digest_algorithm",
            "integer_algorithm",
            "first_digest_bytes",
            "byte_order",
            "modulus",
            "allowed_seed_minimum",
            "allowed_seed_maximum",
            "candidate_id_in_seed_payload",
            "inner_streams",
            "outer_refit_streams",
            "contract_stream_mapping",
            "common_seed_semantics",
        },
        "policy.seed_realization",
    )
    expected_payload_fields = [
        "domain", "root_seed", "dataset_id", "model_id", "outer_repeat",
        "outer_fold", "fit_scope", "inner_fold", "stream_id",
    ]
    expected_stream_mapping = {
        "model_initialization": "model_initialization",
        "early_stopping_holdout": "inner_early_stopping_holdout",
        "dataloader_shuffle": "dataloader_shuffle",
        "stochastic_model_behavior": "stochastic_model_behavior",
    }
    if (
        seed["policy_id"] != "P7_CANONICAL_COMMON_SEED_V1"
        or seed["policy_status"] != "approved_project_specific_task_manifest_realization"
        or seed["domain"] != "p7-canonical-mlp-scientific-seed-v1"
        or seed["root_seed"] != 42
        or seed["canonical_payload_fields"] != expected_payload_fields
        or seed["inner_fit_scope"] != "inner"
        or seed["outer_refit_fit_scope"] != "outer_refit"
        or seed["outer_inner_fold_representation"] != "omitted"
        or seed["canonicalization"] != "utf8_json_sorted_keys_compact_separators_nan_forbidden"
        or seed["digest_algorithm"] != "sha256"
        or seed["integer_algorithm"] != "first_8_digest_bytes_unsigned_big_endian_modulo_2147483647"
        or seed["first_digest_bytes"] != 8
        or seed["byte_order"] != "big"
        or seed["modulus"] != 2147483647
        or seed["allowed_seed_minimum"] != 0
        or seed["allowed_seed_maximum"] != 2147483646
        or seed["candidate_id_in_seed_payload"] is not False
        or seed["inner_streams"] != list(INNER_STREAMS)
        or seed["outer_refit_streams"] != list(OUTER_STREAMS)
        or seed["contract_stream_mapping"] != expected_stream_mapping
        or seed["common_seed_semantics"] != "COMMON_SEED_BASIS_NOT_IDENTICAL_RNG_TRAJECTORY"
    ):
        _fail("policy.seed_realization", "approved V1 realization drifted")

    task_model = _exact_keys(
        root["task_model"],
        {
            "inner_record_kind",
            "outer_record_kind",
            "outer_execution_status",
            "deferred_outer_fields",
            "dataset_count",
            "outer_partition_count",
            "inner_fold_count",
            "candidate_count_total_per_outer_partition",
            "inner_logical_fit_count",
            "outer_refit_slot_count",
            "executable_outer_refit_count",
            "eventual_complete_workload_count",
        },
        "policy.task_model",
    )
    expected_task_model = {
        "inner_record_kind": "INNER_LOGICAL_FIT",
        "outer_record_kind": "OUTER_REFIT_SLOT",
        "outer_execution_status": DEFERRED_STATUS,
        "deferred_outer_fields": list(DEFERRED_OUTER_FIELDS),
        "dataset_count": 6,
        "outer_partition_count": 90,
        "inner_fold_count": 5,
        "candidate_count_total_per_outer_partition": 120,
        "inner_logical_fit_count": 54000,
        "outer_refit_slot_count": 270,
        "executable_outer_refit_count": 0,
        "eventual_complete_workload_count": 54270,
    }
    if task_model != expected_task_model:
        _fail("policy.task_model", "two-stage task model drifted")

    ordering = _exact_keys(
        root["ordering_policy"],
        {"outer_partitions", "inner_tasks", "outer_refit_slots", "json_objects", "line_endings"},
        "policy.ordering_policy",
    )
    if ordering != {
        "outer_partitions": "dataset_scope_order_then_outer_repeat_ascending_then_outer_fold_ascending",
        "inner_tasks": "outer_partition_ordinal_then_model_scope_order_then_candidate_index_then_inner_fold_ascending",
        "outer_refit_slots": "outer_partition_ordinal_then_model_scope_order",
        "json_objects": "utf8_canonical_json_sorted_keys_compact_separators_nan_forbidden",
        "line_endings": "lf",
    }:
        _fail("policy.ordering_policy", "canonical ordering drifted")

    generator = _exact_keys(root["generator"], {"identity", "version", "source_commit"}, "policy.generator")
    if generator != {
        "identity": "creditrep-p7-canonical-task-plan-generator",
        "version": 2,
        "source_commit": "5e174665d7a766708e1531ac170b4b8338d84f7d",
    }:
        _fail("policy.generator", "generator provenance drifted")

    lock = _exact_keys(root["lock"], {"algorithm", "scope", "policy_sha256"}, "policy.lock")
    actual_digest = task_plan_policy_digest(root)
    if lock != {
        "algorithm": "sha256-canonical-json",
        "scope": "all_fields_except_lock",
        "policy_sha256": actual_digest,
    }:
        _fail("policy.lock", f"policy digest mismatch; expected {actual_digest}")
    return deepcopy(root)


def load_task_plan_policy(
    path: str | Path = POLICY_PATH, *, repo_root: Path | None = None
) -> dict[str, Any]:
    root = (repo_root or find_repo_root()).resolve()
    file_path = Path(path)
    if not file_path.is_absolute():
        file_path = root / file_path
    try:
        payload = yaml.safe_load(file_path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise P7CanonicalTaskPlanError(f"policy: cannot read {file_path}: {exc}") from exc
    return validate_task_plan_policy(payload)


def load_plan_sources(*, repo_root: Path | None = None) -> PlanSources:
    root = (repo_root or find_repo_root()).resolve()
    policy = load_task_plan_policy(repo_root=root)
    policy_digest = task_plan_policy_digest(policy)
    scientific_policy_digest = task_plan_scientific_policy_digest(policy)
    contract_binding = policy["scientific_contract_binding"]
    contract = load_scientific_contract(
        contract_binding["path"], repo_root=root, verify_lock=True
    )
    if contract["lock"]["contract_sha256"] != contract_binding["digest"]:
        _fail("sources.scientific_contract", "digest does not match task-plan policy")

    p7a_binding = policy["source_bindings"]["p7a"]
    p7a = load_p7a_manifest(p7a_binding["path"], repo_root=root, verify_lock=True)
    if p7a_manifest_hash(p7a) != p7a_binding["digest"]:
        _fail("sources.p7a", "digest does not match task-plan policy")

    b2a_binding = policy["source_bindings"]["p7c4b2a"]
    b2a = load_p7c4b2a_manifest(root / b2a_binding["path"], repo_root=root)
    if p7c4b2a_manifest_digest(b2a) != b2a_binding["digest"]:
        _fail("sources.p7c4b2a", "digest does not match task-plan policy")

    split_binding = policy["source_bindings"]["split_authority"]
    split_authority = load_split_authority(
        split_binding["path"], repo_root=root, verify_lock=True
    )
    if split_authority_digest(split_authority) != split_binding["digest"]:
        _fail("sources.split_authority", "digest does not match task-plan policy")

    if contract["source_protocol_binding"] != {
        "path": p7a_binding["path"], "sha256": p7a_binding["digest"]
    }:
        _fail("sources.scientific_contract", "P7A binding drifted")
    if contract["candidate_manifest_binding"]["path"] != b2a_binding["path"] or contract["candidate_manifest_binding"]["sha256"] != b2a_binding["digest"]:
        _fail("sources.scientific_contract", "B2a binding drifted")
    authority_outer = split_authority["outer_cv_authority"]
    authority_inner = split_authority["inner_cv_authority"]
    contract_split = contract["split_protocol"]
    if (
        split_authority["historical_authority"]["p7a_protocol_digest"]
        != p7a_binding["digest"]
        or [item["dataset_id"] for item in split_authority["datasets"]]
        != contract["dataset_scope"]
        or authority_outer["strategy"] != contract_split["outer_strategy"]
        or authority_outer["n_splits"] != contract_split["outer_splits"]
        or authority_outer["repeats"] != contract_split["outer_repeats"]
        or authority_outer["root_seed"] != contract_split["root_seed"]
        or authority_inner["strategy"] != contract_split["inner_strategy"]
        or authority_inner["n_splits"] != contract_split["inner_splits"]
    ):
        _fail("sources.split_authority", "does not preserve the locked MLP split scope")

    models = contract["model_scope"]["models"]
    materialized_by_id = {item["id"]: item for item in b2a["models"]}
    if list(materialized_by_id) != models:
        _fail("sources.p7c4b2a.models", "model order does not match the contract")
    candidates_by_model: dict[str, tuple[dict[str, Any], ...]] = {}
    for model_id in models:
        candidates = tuple(deepcopy(materialized_by_id[model_id]["candidates"]))
        expected_count = contract["candidate_manifest_binding"]["candidate_counts"][model_id]
        if len(candidates) != expected_count:
            _fail(f"sources.p7c4b2a.models.{model_id}", "candidate count drifted")
        candidates_by_model[model_id] = candidates

    return PlanSources(
        repo_root=root,
        policy=policy,
        policy_digest=policy_digest,
        scientific_policy_digest=scientific_policy_digest,
        contract=contract,
        p7a=p7a,
        p7c4b2a=b2a,
        split_authority=split_authority,
        candidates_by_model=candidates_by_model,
    )


def outer_partitions(sources: PlanSources) -> list[dict[str, Any]]:
    contract = sources.contract
    partitions: list[dict[str, Any]] = []
    ordinal = 0
    for dataset_id in contract["dataset_scope"]:
        repetitions = contract["split_protocol"]["outer_repeats"][dataset_id]
        for outer_repeat in range(repetitions):
            for outer_fold in range(contract["split_protocol"]["outer_splits"]):
                partitions.append(
                    {
                        "dataset_id": dataset_id,
                        "outer_repeat": outer_repeat,
                        "outer_fold": outer_fold,
                        "outer_partition_key": (
                            f"dataset={dataset_id}/outer-repeat={outer_repeat:02d}/"
                            f"outer-fold={outer_fold:02d}"
                        ),
                        "outer_partition_ordinal": ordinal,
                    }
                )
                ordinal += 1
    if len(partitions) != sources.policy["task_model"]["outer_partition_count"]:
        _fail("outer_partitions", "authoritative partition count drifted")
    return partitions


def seed_payload(
    sources: PlanSources,
    *,
    dataset_id: str,
    model_id: str,
    outer_repeat: int,
    outer_fold: int,
    fit_scope: str,
    stream_id: str,
    inner_fold: int | None = None,
) -> dict[str, Any]:
    seed = sources.policy["seed_realization"]
    payload: dict[str, Any] = {
        "domain": seed["domain"],
        "root_seed": seed["root_seed"],
        "dataset_id": dataset_id,
        "model_id": model_id,
        "outer_repeat": outer_repeat,
        "outer_fold": outer_fold,
        "fit_scope": fit_scope,
        "stream_id": stream_id,
    }
    if fit_scope == seed["inner_fit_scope"]:
        if type(inner_fold) is not int or not 0 <= inner_fold < sources.contract["split_protocol"]["inner_splits"]:
            _fail("seed_payload.inner_fold", "inner scope requires a valid inner fold")
        if stream_id not in INNER_STREAMS:
            _fail("seed_payload.stream_id", "unknown inner scientific stream")
        payload["inner_fold"] = inner_fold
    elif fit_scope == seed["outer_refit_fit_scope"]:
        if inner_fold is not None:
            _fail("seed_payload.inner_fold", "outer refit seed payload omits inner_fold")
        if stream_id not in OUTER_STREAMS:
            _fail("seed_payload.stream_id", "unknown outer-refit scientific stream")
    else:
        _fail("seed_payload.fit_scope", "unknown fit scope")
    return payload


def realize_seed(payload: Mapping[str, Any]) -> int:
    digest = hashlib.sha256(canonical_json(payload).encode("utf-8")).digest()
    return int.from_bytes(digest[:8], byteorder="big", signed=False) % 2147483647


def realize_inner_seed_bundle(
    sources: PlanSources,
    *,
    dataset_id: str,
    model_id: str,
    outer_repeat: int,
    outer_fold: int,
    inner_fold: int,
) -> dict[str, Any]:
    values = {
        stream_id: realize_seed(
            seed_payload(
                sources,
                dataset_id=dataset_id,
                model_id=model_id,
                outer_repeat=outer_repeat,
                outer_fold=outer_fold,
                fit_scope="inner",
                inner_fold=inner_fold,
                stream_id=stream_id,
            )
        )
        for stream_id in INNER_STREAMS
    }
    return {"policy_id": sources.policy["seed_realization"]["policy_id"], **values}


def _outer_split_binding(sources: PlanSources, partition: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "p7a_protocol_digest": sources.policy["source_bindings"]["p7a"]["digest"],
        "split_identity_policy": sources.contract["split_protocol"]["split_identity_policy"],
        "split_authority_id": sources.split_authority["authority_id"],
        "split_authority_digest": sources.split_authority["lock"]["authority_sha256"],
        "outer_split_key": partition["outer_partition_key"],
    }


def _inner_split_binding(
    sources: PlanSources, partition: Mapping[str, Any], inner_fold: int
) -> dict[str, Any]:
    outer = _outer_split_binding(sources, partition)
    return {
        **outer,
        "inner_split_key": f"{partition['outer_partition_key']}/inner-fold={inner_fold:02d}",
    }


def _candidate_parameters(candidate: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "hidden_units": deepcopy(candidate["hidden_units"]),
        "dropout": candidate["dropout"],
        "l2": candidate["l2"],
        "learning_rate": candidate["learning_rate"],
        "batch_normalization": candidate["batch_normalization"],
    }


def _inner_identity_payload(record: Mapping[str, Any]) -> dict[str, Any]:
    fields = (
        "scientific_contract_digest",
        "task_plan_scientific_policy_digest",
        "dataset_id",
        "model_id",
        "outer_repeat",
        "outer_fold",
        "outer_partition_key",
        "outer_partition_ordinal",
        "inner_fold",
        "candidate_index",
        "candidate_id",
        "candidate_binding_digest",
        "candidate_parameters",
        "split_binding",
        "scientific_seed_bundle",
        "logical_fit_key",
    )
    return {field: deepcopy(record[field]) for field in fields}


def build_inner_task(
    sources: PlanSources,
    partition: Mapping[str, Any],
    model_id: str,
    candidate_index: int,
    candidate: Mapping[str, Any],
    inner_fold: int,
) -> dict[str, Any]:
    logical_fit_key = (
        f"inner/{partition['outer_partition_key']}/model={model_id}/"
        f"candidate={candidate['candidate_id']}/inner-fold={inner_fold:02d}"
    )
    record: dict[str, Any] = {
        "schema_version": 2,
        "record_kind": "INNER_LOGICAL_FIT",
        "scientific_contract_digest": sources.contract["lock"]["contract_sha256"],
        "task_plan_scientific_policy_digest": sources.scientific_policy_digest,
        **deepcopy(dict(partition)),
        "model_id": model_id,
        "inner_fold": inner_fold,
        "candidate_index": candidate_index,
        "candidate_id": candidate["candidate_id"],
        "candidate_binding_digest": sha256_canonical(candidate),
        "candidate_parameters": _candidate_parameters(candidate),
        "split_binding": _inner_split_binding(sources, partition, inner_fold),
        "scientific_seed_bundle": realize_inner_seed_bundle(
            sources,
            dataset_id=partition["dataset_id"],
            model_id=model_id,
            outer_repeat=partition["outer_repeat"],
            outer_fold=partition["outer_fold"],
            inner_fold=inner_fold,
        ),
        "logical_fit_key": logical_fit_key,
    }
    record["logical_fit_id"] = sha256_canonical(_inner_identity_payload(record))
    return record


def iter_inner_tasks(sources: PlanSources) -> Iterator[dict[str, Any]]:
    inner_folds = sources.contract["split_protocol"]["inner_splits"]
    for partition in outer_partitions(sources):
        for model_id in sources.contract["model_scope"]["models"]:
            for candidate_index, candidate in enumerate(sources.candidates_by_model[model_id]):
                for inner_fold in range(inner_folds):
                    yield build_inner_task(
                        sources, partition, model_id, candidate_index, candidate, inner_fold
                    )


def _outer_slot_identity_payload(record: Mapping[str, Any]) -> dict[str, Any]:
    fields = (
        "scientific_contract_digest",
        "task_plan_scientific_policy_digest",
        "dataset_id",
        "model_id",
        "outer_repeat",
        "outer_fold",
        "outer_partition_key",
        "outer_partition_ordinal",
        "split_binding",
        "slot_key",
    )
    return {field: deepcopy(record[field]) for field in fields}


def build_outer_refit_slot(
    sources: PlanSources, partition: Mapping[str, Any], model_id: str
) -> dict[str, Any]:
    slot_key = f"outer-refit-slot/{partition['outer_partition_key']}/model={model_id}"
    record: dict[str, Any] = {
        "schema_version": 2,
        "record_kind": "OUTER_REFIT_SLOT",
        "scientific_contract_digest": sources.contract["lock"]["contract_sha256"],
        "task_plan_scientific_policy_digest": sources.scientific_policy_digest,
        **deepcopy(dict(partition)),
        "model_id": model_id,
        "split_binding": _outer_split_binding(sources, partition),
        "slot_key": slot_key,
        "execution_status": DEFERRED_STATUS,
        "deferred_scientific_fields": {
            field: {"state": DEFERRED_STATUS} for field in DEFERRED_OUTER_FIELDS
        },
    }
    record["slot_id"] = sha256_canonical(_outer_slot_identity_payload(record))
    return record


def iter_outer_refit_slots(sources: PlanSources) -> Iterator[dict[str, Any]]:
    for partition in outer_partitions(sources):
        for model_id in sources.contract["model_scope"]["models"]:
            yield build_outer_refit_slot(sources, partition, model_id)


def _write_jsonl(path: Path, records: Iterable[dict[str, Any]]) -> dict[str, Any]:
    digest = hashlib.sha256()
    count = 0
    size = 0
    with path.open("xb") as handle:
        for record in records:
            raw = (canonical_json(record) + "\n").encode("utf-8")
            handle.write(raw)
            digest.update(raw)
            count += 1
            size += len(raw)
    return {"sha256": digest.hexdigest(), "records": count, "bytes": size}


def _write_canonical_json(path: Path, payload: Mapping[str, Any]) -> dict[str, Any]:
    raw = (canonical_json(payload) + "\n").encode("utf-8")
    with path.open("xb") as handle:
        handle.write(raw)
    return {"sha256": hashlib.sha256(raw).hexdigest(), "bytes": len(raw)}


def _scientific_content_digest(
    sources: PlanSources, inner_digest: str, outer_digest: str
) -> str:
    return sha256_canonical(
        {
            "scientific_contract_digest": sources.contract["lock"]["contract_sha256"],
            "task_plan_scientific_policy_digest": sources.scientific_policy_digest,
            "inner_tasks_jsonl_sha256": inner_digest,
            "outer_refit_slots_jsonl_sha256": outer_digest,
        }
    )


def build_manifest(
    sources: PlanSources, *, inner_stats: Mapping[str, Any], outer_stats: Mapping[str, Any]
) -> dict[str, Any]:
    policy = sources.policy
    counts = policy["task_model"]
    seed = policy["seed_realization"]
    return {
        "schema_version": 2,
        "manifest_kind": "P7_CANONICAL_MLP_TASK_PLAN",
        "manifest_status": "SPLIT_AUTHORITY_REFREEZE_UNDER_REVIEW_NOT_REPOSITORY_FROZEN",
        "scientific_contract_binding": deepcopy(policy["scientific_contract_binding"]),
        "task_plan_policy_binding": {
            "path": POLICY_PATH.as_posix(),
            "policy_digest": sources.policy_digest,
            "scientific_policy_digest": sources.scientific_policy_digest,
        },
        "source_bindings": deepcopy(policy["source_bindings"]),
        "task_model": {
            "inner_record_kind": counts["inner_record_kind"],
            "outer_record_kind": counts["outer_record_kind"],
            "outer_execution_status": counts["outer_execution_status"],
            "currently_executable_logical_fits": counts["inner_logical_fit_count"],
            "currently_deferred_outer_slots": counts["outer_refit_slot_count"],
            "executable_outer_refits": counts["executable_outer_refit_count"],
            "eventual_complete_workload_logical_fits": counts["eventual_complete_workload_count"],
        },
        "seed_realization": {
            "policy_id": seed["policy_id"],
            "domain": seed["domain"],
            "canonical_payload_fields": deepcopy(seed["canonical_payload_fields"]),
            "canonicalization": seed["canonicalization"],
            "digest_algorithm": seed["digest_algorithm"],
            "integer_algorithm": seed["integer_algorithm"],
            "allowed_seed_range": [seed["allowed_seed_minimum"], seed["allowed_seed_maximum"]],
            "candidate_id_in_seed_payload": seed["candidate_id_in_seed_payload"],
            "inner_streams": deepcopy(seed["inner_streams"]),
            "common_seed_semantics": seed["common_seed_semantics"],
        },
        "record_counts": {
            "datasets": counts["dataset_count"],
            "outer_partitions": counts["outer_partition_count"],
            "inner_folds": counts["inner_fold_count"],
            "candidate_identities_per_outer_partition": counts["candidate_count_total_per_outer_partition"],
            "inner_logical_fits": inner_stats["records"],
            "outer_refit_slots": outer_stats["records"],
            "executable_outer_refits": counts["executable_outer_refit_count"],
        },
        "ordering_policy": deepcopy(policy["ordering_policy"]),
        "content_files": {
            "inner_tasks": INNER_TASKS_FILE,
            "outer_refit_slots": OUTER_SLOTS_FILE,
            "checksums": CHECKSUMS_FILE,
        },
        "content_digests": {
            "inner_tasks_jsonl_sha256": inner_stats["sha256"],
            "outer_refit_slots_jsonl_sha256": outer_stats["sha256"],
            "scientific_content_digest": _scientific_content_digest(
                sources, inner_stats["sha256"], outer_stats["sha256"]
            ),
        },
        "generator_provenance": deepcopy(policy["generator"]),
    }


def build_checksums(
    manifest_stats: Mapping[str, Any],
    inner_stats: Mapping[str, Any],
    outer_stats: Mapping[str, Any],
) -> dict[str, Any]:
    files = {
        MANIFEST_FILE: deepcopy(dict(manifest_stats)),
        INNER_TASKS_FILE: deepcopy(dict(inner_stats)),
        OUTER_SLOTS_FILE: deepcopy(dict(outer_stats)),
    }
    return {
        "schema_version": 2,
        "checksum_algorithm": "sha256",
        "files": files,
        "bundle_digest": sha256_canonical(
            {name: values["sha256"] for name, values in files.items()}
        ),
    }


def _prepare_output_directory(output_dir: Path) -> None:
    if output_dir.exists():
        if not output_dir.is_dir():
            _fail("output_dir", "existing target is not a directory")
        if any(output_dir.iterdir()):
            _fail("output_dir", "refusing to overwrite a non-empty directory")
        return
    output_dir.mkdir(parents=True, exist_ok=False)


def generate_plan(
    output_dir: str | Path, *, repo_root: Path | None = None
) -> dict[str, Any]:
    sources = load_plan_sources(repo_root=repo_root)
    target = Path(output_dir)
    _prepare_output_directory(target)
    inner_stats = _write_jsonl(target / INNER_TASKS_FILE, iter_inner_tasks(sources))
    outer_stats = _write_jsonl(target / OUTER_SLOTS_FILE, iter_outer_refit_slots(sources))
    if inner_stats["records"] != sources.policy["task_model"]["inner_logical_fit_count"]:
        _fail("inner_tasks", "generated record count drifted")
    if outer_stats["records"] != sources.policy["task_model"]["outer_refit_slot_count"]:
        _fail("outer_refit_slots", "generated record count drifted")
    manifest = build_manifest(sources, inner_stats=inner_stats, outer_stats=outer_stats)
    manifest_stats = _write_canonical_json(target / MANIFEST_FILE, manifest)
    checksums = build_checksums(manifest_stats, inner_stats, outer_stats)
    _write_canonical_json(target / CHECKSUMS_FILE, checksums)
    return {
        "valid": True,
        "plan_dir": str(target),
        "inner_logical_fits": inner_stats["records"],
        "outer_refit_slots": outer_stats["records"],
        "scientific_content_digest": manifest["content_digests"]["scientific_content_digest"],
    }


def _read_canonical_json(path: Path, field: str) -> tuple[dict[str, Any], bytes]:
    try:
        raw = path.read_bytes()
        payload = json.loads(raw.decode("utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise P7CanonicalTaskPlanError(f"{field}: cannot read canonical JSON: {exc}") from exc
    if not isinstance(payload, dict):
        _fail(field, "must contain one JSON object")
    if raw != (canonical_json(payload) + "\n").encode("utf-8"):
        _fail(field, "bytes are not canonical UTF-8 JSON with one LF terminator")
    return payload, raw


def _record_has_forbidden_contamination(value: Any) -> bool:
    if isinstance(value, dict):
        if set(value) & FORBIDDEN_SCIENTIFIC_IDENTITY_FIELDS:
            return True
        return any(_record_has_forbidden_contamination(item) for item in value.values())
    if isinstance(value, list):
        return any(_record_has_forbidden_contamination(item) for item in value)
    return False


def validate_inner_task_record(actual: Any, expected: Mapping[str, Any], *, line_number: int = 1) -> None:
    if not isinstance(actual, dict):
        _fail(INNER_TASKS_FILE, f"line {line_number} is not a mapping")
    if _record_has_forbidden_contamination(actual):
        _fail(INNER_TASKS_FILE, f"line {line_number} contains operational contamination")
    if actual != expected:
        _fail(INNER_TASKS_FILE, f"line {line_number} differs from authoritative deterministic record")


def validate_outer_refit_slot_record(actual: Any, expected: Mapping[str, Any], *, line_number: int = 1) -> None:
    if not isinstance(actual, dict):
        _fail(OUTER_SLOTS_FILE, f"line {line_number} is not a mapping")
    if _record_has_forbidden_contamination(actual):
        _fail(OUTER_SLOTS_FILE, f"line {line_number} contains operational contamination")
    if actual != expected:
        _fail(OUTER_SLOTS_FILE, f"line {line_number} differs from authoritative deferred slot")


def _validate_jsonl(
    path: Path,
    expected_records: Iterable[dict[str, Any]],
    validator: Any,
    field: str,
) -> dict[str, Any]:
    digest = hashlib.sha256()
    count = 0
    size = 0
    try:
        handle = path.open("rb")
    except OSError as exc:
        raise P7CanonicalTaskPlanError(f"{field}: cannot open file: {exc}") from exc
    with handle:
        for line_number, expected in enumerate(expected_records, start=1):
            raw = handle.readline()
            if raw == b"":
                _fail(field, f"missing record at line {line_number}")
            digest.update(raw)
            size += len(raw)
            count += 1
            try:
                actual = json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise P7CanonicalTaskPlanError(f"{field}: invalid JSON at line {line_number}: {exc}") from exc
            if raw != (canonical_json(actual) + "\n").encode("utf-8"):
                _fail(field, f"line {line_number} is not canonical LF-only JSON")
            validator(actual, expected, line_number=line_number)
        extra = handle.readline()
        if extra != b"":
            _fail(field, "contains records after the authoritative deterministic sequence")
    return {"sha256": digest.hexdigest(), "records": count, "bytes": size}


def validate_plan(
    plan_dir: str | Path, *, repo_root: Path | None = None
) -> dict[str, Any]:
    target = Path(plan_dir)
    if not target.is_dir():
        _fail("plan_dir", "must be an existing directory")
    actual_names = {item.name for item in target.iterdir()}
    if actual_names != set(PLAN_FILES):
        _fail(
            "plan_dir",
            f"closed file set mismatch; missing={sorted(set(PLAN_FILES) - actual_names)}, "
            f"unknown={sorted(actual_names - set(PLAN_FILES))}",
        )

    sources = load_plan_sources(repo_root=repo_root)
    manifest, manifest_raw = _read_canonical_json(target / MANIFEST_FILE, MANIFEST_FILE)
    checksums, checksums_raw = _read_canonical_json(target / CHECKSUMS_FILE, CHECKSUMS_FILE)
    inner_stats = _validate_jsonl(
        target / INNER_TASKS_FILE,
        iter_inner_tasks(sources),
        validate_inner_task_record,
        INNER_TASKS_FILE,
    )
    outer_stats = _validate_jsonl(
        target / OUTER_SLOTS_FILE,
        iter_outer_refit_slots(sources),
        validate_outer_refit_slot_record,
        OUTER_SLOTS_FILE,
    )
    expected_manifest = build_manifest(sources, inner_stats=inner_stats, outer_stats=outer_stats)
    if manifest != expected_manifest:
        _fail(MANIFEST_FILE, "manifest differs from authoritative deterministic plan metadata")
    manifest_stats = {
        "sha256": hashlib.sha256(manifest_raw).hexdigest(),
        "bytes": len(manifest_raw),
    }
    expected_checksums = build_checksums(manifest_stats, inner_stats, outer_stats)
    if checksums != expected_checksums:
        _fail(CHECKSUMS_FILE, "checksum or bundle digest mismatch")
    if checksums_raw != (canonical_json(expected_checksums) + "\n").encode("utf-8"):
        _fail(CHECKSUMS_FILE, "checksum bytes drifted")
    return {
        "valid": True,
        "inner_logical_fits": inner_stats["records"],
        "outer_refit_slots": outer_stats["records"],
        "executable_outer_refits": 0,
        "scientific_content_digest": manifest["content_digests"]["scientific_content_digest"],
        "bundle_digest": checksums["bundle_digest"],
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate or validate the zero-compute P7 canonical task plan."
    )
    parser.add_argument("--repo-root", type=Path, default=None)
    subparsers = parser.add_subparsers(dest="command", required=True)
    generate = subparsers.add_parser("generate-plan")
    generate.add_argument("--output-dir", type=Path, required=True)
    validate = subparsers.add_parser("validate-plan")
    validate.add_argument("--plan-dir", type=Path, required=True)
    summary = subparsers.add_parser("summary")
    summary.add_argument("--plan-dir", type=Path, required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    if args.command == "generate-plan":
        result = generate_plan(args.output_dir, repo_root=args.repo_root)
    else:
        result = validate_plan(args.plan_dir, repo_root=args.repo_root)
    print(canonical_json(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
