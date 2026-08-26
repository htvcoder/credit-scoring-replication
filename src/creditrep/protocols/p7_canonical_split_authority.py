"""Closed validator for the Phase-7 canonical split authority.

This module validates authority metadata and realizes split seeds only.  It
does not read dataset rows, construct split memberships, import model code, or
write artifacts.
"""

from __future__ import annotations

from copy import deepcopy
import hashlib
from importlib.metadata import version as package_version
import json
from pathlib import Path
import platform
import random
import sys
from typing import Any, Mapping

import yaml

from creditrep.checksums import load_checksum_registry
from creditrep.config.loader import canonical_json, sha256_canonical
from creditrep.datasets.registry import find_repo_root, load_registry


class P7CanonicalSplitAuthorityError(ValueError):
    """The canonical split authority is malformed or has drifted."""


AUTHORITY_PATH = Path(
    "configs/protocols/p7c/p7_canonical_split_authority.yaml"
)
DATASETS = ("AC", "GC", "HMEQ", "TH02", "TC", "GMC")
REPEATS = {"AC": 10, "GC": 10, "HMEQ": 5, "TH02": 10, "TC": 5, "GMC": 5}
STAGES = ("outer", "outer_fold", "inner", "inner_fold")
EXPECTED_SOURCE_IDS = {
    "AC": "uci-australian-credit-approval-active-v1",
    "GC": "uci-german-credit-symbolic-active-v1",
    "HMEQ": "hmeq-full-github-mirror-active-v1",
    "TH02": "thomas-2002-processed-csv-active-v1",
    "TC": "uci-default-credit-card-clients-xls-active-v1",
    "GMC": "kaggle-give-me-some-credit-training-active-v1",
}
EXPECTED_SOURCE_SHA256 = {
    "AC": "3ABE5AF151AFA50B999A9BA21CBC884E80D80A4050B716CF88B34A2E6ECB731C",
    "GC": "B21F3D81DB8071257D5FF1DEAEBA1FD4303B62712E6FCC9715C7A86202CB5871",
    "HMEQ": "DFDBC2B7CDF728A15B53E323CDE6127995715DFA6B178BD3C1E3D9916D0367AA",
    "TH02": "C9CB96394DDE17CF82C3ABC5D8FFE465DC1F68CE442D680E868A7B9224AD59B7",
    "TC": "30C6BE3ABD8DCFD3E6096C828BAD8C2F011238620F5369220BD60CFC82700933",
    "GMC": "1BD46DA486A5708C58C7B01A034FAE2A13B327F6F7B62EA7BA4FE3B5824B24AC",
}


def _fail(field: str, message: str) -> None:
    raise P7CanonicalSplitAuthorityError(f"{field}: {message}")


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


def canonical_authority_payload(authority: Mapping[str, Any]) -> dict[str, Any]:
    """Return scientific membership authority, excluding environment provenance."""
    payload = deepcopy(dict(authority))
    payload.pop("lock", None)
    payload.pop("designated_materialization_environment", None)
    return payload


def authority_digest(authority: Mapping[str, Any]) -> str:
    return sha256_canonical(canonical_authority_payload(authority))


def designated_environment_payload(authority: Mapping[str, Any]) -> dict[str, Any]:
    payload = deepcopy(dict(authority["designated_materialization_environment"]))
    payload.pop("lock", None)
    return payload


def designated_environment_digest(authority: Mapping[str, Any]) -> str:
    return sha256_canonical(designated_environment_payload(authority))


def dataset_semantic_payload(record: Mapping[str, Any]) -> dict[str, Any]:
    payload = deepcopy(dict(record))
    payload.pop("registry_semantic_sha256", None)
    return payload


def dataset_semantic_digest(record: Mapping[str, Any]) -> str:
    return sha256_canonical(dataset_semantic_payload(record))


def split_seed_payload(
    authority: Mapping[str, Any],
    *,
    dataset_id: str,
    stage: str,
    repeat_index: int,
    outer_fold_index: int,
    inner_fold_index: int | None = None,
) -> dict[str, Any]:
    """Return the exact legacy-compatible P3C seed payload.

    ``dataset_id`` validates coordinates but is intentionally excluded from
    the hash payload to preserve the accepted P3C/P7 common coordinate basis.
    """

    if dataset_id not in DATASETS:
        _fail("seed.dataset_id", "unknown canonical dataset")
    if stage not in STAGES:
        _fail("seed.stage", "unknown seed stage")
    if type(repeat_index) is not int or not 0 <= repeat_index < REPEATS[dataset_id]:
        _fail("seed.repeat_index", "outside the dataset repeat range")
    if type(outer_fold_index) is not int or outer_fold_index not in (0, 1):
        _fail("seed.outer_fold_index", "must be 0 or 1")
    if stage == "outer" and outer_fold_index != 0:
        _fail("seed.outer_fold_index", "outer membership seed fixes outer_fold_index=0")
    if stage == "inner_fold":
        if type(inner_fold_index) is not int or not 0 <= inner_fold_index < 5:
            _fail("seed.inner_fold_index", "inner_fold stage requires 0..4")
    elif inner_fold_index is not None:
        _fail("seed.inner_fold_index", "must be null outside inner_fold stage")
    return {
        "base_seed": authority["outer_cv_authority"]["root_seed"],
        "inner_fold_index": inner_fold_index,
        "outer_fold_index": outer_fold_index,
        "repeat_index": repeat_index,
        "stage": stage,
    }


def derive_split_seed_from_payload(payload: Mapping[str, Any]) -> int:
    digest = sha256_canonical(payload)
    return int(digest[:16], 16) % (2**31 - 1)


def derive_split_seed(
    authority: Mapping[str, Any],
    *,
    dataset_id: str,
    stage: str,
    repeat_index: int,
    outer_fold_index: int,
    inner_fold_index: int | None = None,
) -> int:
    return derive_split_seed_from_payload(
        split_seed_payload(
            authority,
            dataset_id=dataset_id,
            stage=stage,
            repeat_index=repeat_index,
            outer_fold_index=outer_fold_index,
            inner_fold_index=inner_fold_index,
        )
    )


def _validate_schema(authority: dict[str, Any]) -> None:
    _exact_keys(
        authority,
        {
            "schema_version",
            "authority_id",
            "authority_status",
            "purpose",
            "historical_authority",
            "dataset_registry_authority",
            "datasets",
            "loader_and_row_order_authority",
            "outer_cv_authority",
            "inner_cv_authority",
            "split_seed_authority",
            "split_algorithm_authority",
            "runtime_semantic_authority",
            "designated_materialization_environment",
            "materialization_boundary",
            "lock",
        },
        "authority",
    )
    _exact_keys(
        authority["historical_authority"],
        {
            "p3c_implementation_commit",
            "p7a_protocol_digest",
            "pre_refreeze_task_plan_commit",
            "pre_refreeze_task_plan_classification",
            "pre_refreeze_scientific_content_digest",
            "pre_refreeze_bundle_digest",
        },
        "historical_authority",
    )
    _exact_keys(
        authority["dataset_registry_authority"],
        {
            "dataset_registry_path",
            "checksum_registry_path",
            "semantic_projection_id",
            "semantic_projection_fields",
            "checksum_verification_required_before_materialization",
        },
        "dataset_registry_authority",
    )
    if not isinstance(authority["datasets"], list):
        _fail("datasets", "must be a list")
    dataset_keys = {
        "dataset_id",
        "registry_key",
        "source_id",
        "source_file",
        "source_sha256",
        "target_column",
        "target_mapping",
        "identifier_columns",
        "ignored_columns",
        "missing_values",
        "reader",
        "registry_semantic_sha256",
    }
    for index, record in enumerate(authority["datasets"]):
        _exact_keys(record, dataset_keys, f"datasets[{index}]")
        if not isinstance(record["reader"], dict):
            _fail(f"datasets[{index}].reader", "must be a mapping")
    _exact_keys(
        authority["loader_and_row_order_authority"],
        {
            "loader_contract_id",
            "implementation_path",
            "implementation_sha256",
            "source_bytes_policy",
            "parser_policy",
            "target_key_policy",
            "target_mapping_policy",
            "feature_removal_policy",
            "row_order_policy",
            "positional_index_policy",
        },
        "loader_and_row_order_authority",
    )
    _exact_keys(
        authority["loader_and_row_order_authority"]["positional_index_policy"],
        {
            "representation",
            "source",
            "consumer",
            "labels_forbidden",
            "sorting_forbidden",
            "filtering_forbidden",
            "deduplication_forbidden",
        },
        "loader_and_row_order_authority.positional_index_policy",
    )
    _exact_keys(
        authority["outer_cv_authority"],
        {"strategy", "n_splits", "repeats", "root_seed", "shuffle"},
        "outer_cv_authority",
    )
    _exact_keys(
        authority["inner_cv_authority"],
        {"strategy", "n_splits", "shuffle", "source_partition"},
        "inner_cv_authority",
    )
    seed = _exact_keys(
        authority["split_seed_authority"],
        {
            "policy_id",
            "legacy_compatibility",
            "payload_fields",
            "canonicalization",
            "stage_domains",
            "dataset_id_in_payload",
            "digest_algorithm",
            "integer_algorithm",
            "modulus",
            "allowed_seed_minimum",
            "allowed_seed_maximum",
            "membership_seed_usage",
            "artifact_seed_usage",
            "golden_vectors",
        },
        "split_seed_authority",
    )
    _exact_keys(seed["membership_seed_usage"], {"outer", "inner"}, "split_seed_authority.membership_seed_usage")
    _exact_keys(seed["artifact_seed_usage"], {"outer_fold", "inner_fold"}, "split_seed_authority.artifact_seed_usage")
    vector_keys = {
        "dataset_id",
        "stage",
        "repeat_index",
        "outer_fold_index",
        "inner_fold_index",
        "payload_sha256",
        "seed",
    }
    if not isinstance(seed["golden_vectors"], list):
        _fail("split_seed_authority.golden_vectors", "must be a list")
    for index, vector in enumerate(seed["golden_vectors"]):
        _exact_keys(vector, vector_keys, f"split_seed_authority.golden_vectors[{index}]")
    _exact_keys(
        authority["split_algorithm_authority"],
        {
            "algorithm_id",
            "implementation_path",
            "implementation_sha256",
            "input_position_order",
            "class_order",
            "rng_lifecycle",
            "class_shuffle",
            "allocation",
            "output_member_order",
            "outer_train_rule",
            "inner_train_rule",
            "outer_coverage_rule",
            "inner_coverage_rule",
            "runtime_conformance_vectors",
        },
        "split_algorithm_authority",
    )
    _exact_keys(
        authority["runtime_semantic_authority"],
        {
            "contract_id",
            "python_implementation",
            "python_version_family",
            "python_random_contract",
            "runtime_conformance_required_before_materialization",
        },
        "runtime_semantic_authority",
    )
    environment = authority["designated_materialization_environment"]
    _exact_keys(
        environment,
        {
            "environment_id",
            "role",
            "interpreter",
            "parsing_packages",
            "validation_tooling",
            "os_identity_in_scientific_digest",
            "absolute_path_in_scientific_digest",
            "cross_platform_acceptance",
            "lock",
        },
        "designated_materialization_environment",
    )
    _exact_keys(environment["interpreter"], {"implementation", "version"}, "designated_materialization_environment.interpreter")
    _exact_keys(environment["parsing_packages"], {"pandas", "xlrd"}, "designated_materialization_environment.parsing_packages")
    _exact_keys(environment["validation_tooling"], {"pyyaml"}, "designated_materialization_environment.validation_tooling")
    _exact_keys(environment["lock"], {"algorithm", "scope", "environment_sha256"}, "designated_materialization_environment.lock")
    _exact_keys(
        authority["materialization_boundary"],
        {
            "canonical_membership_generated_by_this_authority_milestone",
            "real_dataset_loading_required_for_authority_validation",
            "future_materializer_must_verify_source_sha256_before_loading",
            "future_materializer_must_emit_immutable_p3c_evidence",
        },
        "materialization_boundary",
    )
    _exact_keys(authority["lock"], {"algorithm", "scope", "authority_sha256"}, "lock")


def _registry_projection(record: Mapping[str, Any], spec: Any, checksum: str) -> dict[str, Any]:
    return {
        "dataset_id": record["dataset_id"],
        "registry_key": spec.dataset_id,
        "source_id": record["source_id"],
        "source_file": spec.active_file,
        "source_sha256": checksum,
        "target_column": spec.target_column,
        "target_mapping": dict(spec.target_mapping),
        "identifier_columns": list(spec.identifier_columns),
        "ignored_columns": list(spec.ignored_columns),
        "missing_values": list(spec.missing_values),
        "reader": deepcopy(spec.reader),
    }


def _validate_dataset_authority(authority: dict[str, Any], root: Path) -> None:
    registry_binding = authority["dataset_registry_authority"]
    if registry_binding != {
        "dataset_registry_path": "data/datasets.yaml",
        "checksum_registry_path": "data/checksums-sha256.csv",
        "semantic_projection_id": "P7_CANONICAL_DATASET_REGISTRY_PROJECTION_V1",
        "semantic_projection_fields": [
            "dataset_id", "registry_key", "source_id", "source_file", "source_sha256",
            "target_column", "target_mapping", "identifier_columns", "ignored_columns",
            "missing_values", "reader",
        ],
        "checksum_verification_required_before_materialization": True,
    }:
        _fail("dataset_registry_authority", "registry projection contract drifted")
    registry = load_registry(registry_binding["dataset_registry_path"], repo_root=root)
    checksums = load_checksum_registry(
        registry_binding["checksum_registry_path"], repo_root=root
    )
    records = authority["datasets"]
    if [item["dataset_id"] for item in records] != list(DATASETS):
        _fail("datasets", "must preserve the exact ordered six-dataset scope")
    for index, record in enumerate(records):
        dataset_id = record["dataset_id"]
        registry_key = dataset_id.lower()
        if record["registry_key"] != registry_key:
            _fail(f"datasets[{index}].registry_key", "must equal the canonical lowercase ID")
        if record["source_id"] != EXPECTED_SOURCE_IDS[dataset_id]:
            _fail(f"datasets[{index}].source_id", "source identity drifted")
        spec = registry.get(registry_key)
        if spec is None:
            _fail(f"datasets[{index}]", "dataset is absent from the registry")
        checksum = checksums.get(spec.active_file)
        if checksum != EXPECTED_SOURCE_SHA256[dataset_id]:
            _fail(f"datasets[{index}].source_sha256", "checksum registry binding drifted")
        projected = _registry_projection(record, spec, checksum)
        if dataset_semantic_payload(record) != projected:
            _fail(f"datasets[{index}]", "does not match the canonical registry projection")
        actual_digest = dataset_semantic_digest(record)
        if record["registry_semantic_sha256"] != actual_digest:
            _fail(
                f"datasets[{index}].registry_semantic_sha256",
                f"digest mismatch; expected {actual_digest}",
            )


def _sha256_path(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest().upper()


def _validate_scientific_authority(authority: dict[str, Any], root: Path) -> None:
    if authority["schema_version"] != 1:
        _fail("schema_version", "must be 1")
    if authority["authority_id"] != "P7_CANONICAL_SPLIT_AUTHORITY_V1":
        _fail("authority_id", "unexpected authority identity")
    if authority["authority_status"] != "under_review_not_repository_frozen":
        _fail("authority_status", "must remain under review")
    if authority["purpose"] != "freeze_all_inputs_required_for_future_canonical_p3c_membership_materialization":
        _fail("purpose", "unexpected authority scope")
    history = authority["historical_authority"]
    if history != {
        "p3c_implementation_commit": "4a0ec11",
        "p7a_protocol_digest": "62b5bddc29017cf152607dab029d790e7c6f822bcf840a814b81a90228025f4e",
        "pre_refreeze_task_plan_commit": "9dfd7249b5e937564d38f9511ed89048ea833fae",
        "pre_refreeze_task_plan_classification": "VALIDATED_PRE_SPLIT_AUTHORITY_TASK_PLAN",
        "pre_refreeze_scientific_content_digest": "c9cce396fc9ad391be36bd94f0ecacfeb3569ac4b65f8676f94d6a20e61a6c40",
        "pre_refreeze_bundle_digest": "5e2d5c91bad2f5380bdce516ac7c50db5d076489131c9f9f0b92266119dcd546",
    }:
        _fail("historical_authority", "historical task-plan classification drifted")

    loader = authority["loader_and_row_order_authority"]
    expected_loader = {
        "loader_contract_id": "P7_CANONICAL_DATASET_LOADER_V1",
        "implementation_path": "src/creditrep/datasets/loader.py",
        "implementation_sha256": "D6D11924444F5A4494BFC39286334985BF6E9C6F7AF5BF42378C1F5D367E2E2C",
        "source_bytes_policy": "read_exact_verified_regular_file_bytes_without_symlink_following",
        "parser_policy": "apply_exact_per_dataset_reader_mapping_without_row_sort_filter_or_deduplication",
        "target_key_policy": "null_to_literal_na_else_integral_float_to_integer_string_else_string",
        "target_mapping_policy": "exact_dataset_mapping_then_cast_int8",
        "feature_removal_policy": "remove_target_then_identifier_and_ignored_columns_preserving_remaining_column_order",
        "row_order_policy": "preserve_parser_emission_order_identical_to_source_record_order",
        "positional_index_policy": {
            "representation": "zero_based_non_negative_integer",
            "source": "ordered_loaded_row_position",
            "consumer": "pandas_iloc",
            "labels_forbidden": True,
            "sorting_forbidden": True,
            "filtering_forbidden": True,
            "deduplication_forbidden": True,
        },
    }
    if loader != expected_loader:
        _fail("loader_and_row_order_authority", "loader/row-order contract drifted")
    loader_path = root / loader["implementation_path"]
    if loader["implementation_path"] != "src/creditrep/datasets/loader.py" or _sha256_path(loader_path) != loader["implementation_sha256"]:
        _fail("loader_and_row_order_authority.implementation_sha256", "loader implementation drifted")

    if authority["outer_cv_authority"] != {
        "strategy": "repeated_stratified_2fold",
        "n_splits": 2,
        "repeats": REPEATS,
        "root_seed": 42,
        "shuffle": True,
    }:
        _fail("outer_cv_authority", "canonical outer protocol drifted")
    if authority["inner_cv_authority"] != {
        "strategy": "stratified_kfold",
        "n_splits": 5,
        "shuffle": True,
        "source_partition": "corresponding_outer_training_positions_only",
    }:
        _fail("inner_cv_authority", "canonical inner protocol drifted")

    seed = authority["split_seed_authority"]
    if (
        seed["policy_id"] != "P7_CANONICAL_SPLIT_SEED_V1"
        or seed["legacy_compatibility"] != "exact_p3c_derive_seed_behavior"
        or seed["payload_fields"] != ["base_seed", "inner_fold_index", "outer_fold_index", "repeat_index", "stage"]
        or seed["canonicalization"] != "utf8_json_sorted_keys_compact_separators_nan_forbidden"
        or seed["stage_domains"] != list(STAGES)
        or seed["dataset_id_in_payload"] is not False
        or seed["digest_algorithm"] != "sha256"
        or seed["integer_algorithm"] != "first_16_hex_digits_base16_modulo_2147483647"
        or seed["modulus"] != 2147483647
        or seed["allowed_seed_minimum"] != 0
        or seed["allowed_seed_maximum"] != 2147483646
        or seed["membership_seed_usage"] != {
            "outer": {"stage": "outer", "outer_fold_index": 0, "inner_fold_index": None},
            "inner": {"stage": "inner", "inner_fold_index": None},
        }
        or seed["artifact_seed_usage"] != {
            "outer_fold": {"stage": "outer_fold", "inner_fold_index": None},
            "inner_fold": {"stage": "inner_fold"},
        }
    ):
        _fail("split_seed_authority", "canonical V1 seed policy drifted")
    expected_vectors = [
        {"dataset_id": "AC", "stage": "outer", "repeat_index": 0, "outer_fold_index": 0, "inner_fold_index": None, "payload_sha256": "68717c96783d6540053b7e2a91398226f3dc9e13dc65105ae5e007d3925acef3", "seed": 1226858094},
        {"dataset_id": "GC", "stage": "outer", "repeat_index": 3, "outer_fold_index": 0, "inner_fold_index": None, "payload_sha256": "b5c031c11badd871adefe32ee4f2c16ff9eae3c41ebc96684716f1148f872a5d", "seed": 120470518},
        {"dataset_id": "HMEQ", "stage": "inner", "repeat_index": 2, "outer_fold_index": 1, "inner_fold_index": None, "payload_sha256": "0a3eaf496e41633ac002e4846ca1083be81d8475a13c13780e4b398c2bcc0a9d", "seed": 46055885},
        {"dataset_id": "TH02", "stage": "outer_fold", "repeat_index": 9, "outer_fold_index": 1, "inner_fold_index": None, "payload_sha256": "3446eb171bf0a1b923b7986887b3a3fdd70fb8b5c6aff486fde79b79f5955ba2", "seed": 75397096},
        {"dataset_id": "TC", "stage": "inner_fold", "repeat_index": 4, "outer_fold_index": 0, "inner_fold_index": 3, "payload_sha256": "4f3ffacfa169eceb16b0c0bddcac1a4c36235d29c122ff590ef31fede6897b0b", "seed": 1072292491},
        {"dataset_id": "GMC", "stage": "inner_fold", "repeat_index": 1, "outer_fold_index": 1, "inner_fold_index": 4, "payload_sha256": "11b508b96f31e67791b72f6ef040969d1a041c3799f7f7e3d52873009d202d77", "seed": 312211434},
    ]
    if seed["golden_vectors"] != expected_vectors:
        _fail("split_seed_authority.golden_vectors", "canonical vectors drifted")
    for index, vector in enumerate(seed["golden_vectors"]):
        payload = split_seed_payload(
            authority,
            dataset_id=vector["dataset_id"],
            stage=vector["stage"],
            repeat_index=vector["repeat_index"],
            outer_fold_index=vector["outer_fold_index"],
            inner_fold_index=vector["inner_fold_index"],
        )
        digest = hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()
        realized = derive_split_seed_from_payload(payload)
        if digest != vector["payload_sha256"] or realized != vector["seed"]:
            _fail(f"split_seed_authority.golden_vectors[{index}]", "golden vector drifted")

    algorithm = authority["split_algorithm_authority"]
    implementation = root / algorithm["implementation_path"]
    expected_algorithm = {
        "algorithm_id": "P7_CANONICAL_STRATIFIED_ROUND_ROBIN_V1",
        "implementation_path": "src/creditrep/splitting/nested.py",
        "implementation_sha256": "E4DEAEF46135022C47161CA5E13ECBFAEF6651864FFD2EB94759BEB69A359039",
        "input_position_order": "ascending_zero_based",
        "class_order": [0, 1],
        "rng_lifecycle": "one_random_instance_per_partition_call_shared_across_classes",
        "class_shuffle": "python_random_random_seed_then_shuffle",
        "allocation": "class_local_shuffled_offset_modulo_n_splits",
        "output_member_order": "ascending_zero_based_position",
        "outer_train_rule": "ascending_complete_complement_of_outer_test",
        "inner_train_rule": "ascending_complete_complement_of_inner_validation_within_outer_train",
        "outer_coverage_rule": "every_position_exactly_once_in_test_per_repeat",
        "inner_coverage_rule": "every_outer_train_position_exactly_once_in_validation",
        "runtime_conformance_vectors": [
            {"seed": 1226858094, "input_positions": [0, 1, 2, 3, 4, 5, 6, 7], "shuffled_positions": [7, 1, 3, 5, 4, 0, 2, 6]},
            {"seed": 120470518, "input_positions": [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10], "shuffled_positions": [1, 0, 8, 9, 4, 10, 2, 3, 6, 7, 5]},
            {"seed": 46055885, "input_positions": [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16], "shuffled_positions": [12, 1, 13, 11, 16, 0, 3, 6, 5, 4, 2, 7, 9, 14, 10, 15, 8]},
        ],
    }
    if algorithm != expected_algorithm:
        _fail("split_algorithm_authority", "split algorithm contract drifted")
    if algorithm["implementation_path"] != "src/creditrep/splitting/nested.py" or _sha256_path(implementation) != algorithm["implementation_sha256"]:
        _fail("split_algorithm_authority.implementation_sha256", "P3C split implementation drifted")

    runtime = authority["runtime_semantic_authority"]
    if runtime != {
        "contract_id": "P7_CANONICAL_CPYTHON_RANDOM_CONTRACT_V1",
        "python_implementation": "cpython",
        "python_version_family": "3.11",
        "python_random_contract": "cpython_3_11_random_seed_version_2_mt19937_and_shuffle",
        "runtime_conformance_required_before_materialization": True,
    }:
        _fail("runtime_semantic_authority", "canonical CPython random contract drifted")

    environment = authority["designated_materialization_environment"]
    expected_environment = {
        "environment_id": "P7_CANONICAL_SPLIT_LINUX_MATERIALIZATION_V1",
        "role": "designated_materialization_provenance_not_scientific_identity",
        "interpreter": {"implementation": "cpython", "version": "3.11.15"},
        "parsing_packages": {"pandas": "3.0.3", "xlrd": "2.0.2"},
        "validation_tooling": {"pyyaml": "6.0.3"},
        "os_identity_in_scientific_digest": False,
        "absolute_path_in_scientific_digest": False,
        "cross_platform_acceptance": "compare_exact_membership_and_authority_digests_before_acceptance",
        "lock": environment["lock"],
    }
    if environment != expected_environment:
        _fail("designated_materialization_environment", "designated provenance drifted")
    if authority["materialization_boundary"] != {
        "canonical_membership_generated_by_this_authority_milestone": False,
        "real_dataset_loading_required_for_authority_validation": False,
        "future_materializer_must_verify_source_sha256_before_loading": True,
        "future_materializer_must_emit_immutable_p3c_evidence": True,
    }:
        _fail("materialization_boundary", "zero-compute boundary drifted")


def verify_authority_lock(authority: Mapping[str, Any]) -> None:
    lock = authority.get("lock")
    if not isinstance(lock, dict):
        _fail("lock", "must be a mapping")
    if lock.get("algorithm") != "sha256-canonical-json" or lock.get("scope") != "all_scientific_authority_fields_except_lock_and_designated_materialization_environment":
        _fail("lock", "unexpected integrity policy")
    actual = authority_digest(authority)
    if lock.get("authority_sha256") != actual:
        _fail("lock.authority_sha256", f"digest mismatch; expected {actual}")

    environment_lock = authority["designated_materialization_environment"].get("lock")
    if not isinstance(environment_lock, dict):
        _fail("designated_materialization_environment.lock", "must be a mapping")
    if environment_lock.get("algorithm") != "sha256-canonical-json" or environment_lock.get("scope") != "all_fields_except_lock":
        _fail("designated_materialization_environment.lock", "unexpected integrity policy")
    environment_actual = designated_environment_digest(authority)
    if environment_lock.get("environment_sha256") != environment_actual:
        _fail("designated_materialization_environment.lock.environment_sha256", f"digest mismatch; expected {environment_actual}")


def validate_authority(
    authority: Any, *, repo_root: Path | None = None, verify_lock: bool = True
) -> dict[str, Any]:
    if not isinstance(authority, dict):
        _fail("authority", "must be a mapping")
    root = (repo_root or find_repo_root()).resolve()
    _validate_schema(authority)
    _validate_dataset_authority(authority, root)
    _validate_scientific_authority(authority, root)
    if verify_lock:
        verify_authority_lock(authority)
    return deepcopy(authority)


def load_authority(
    path: str | Path = AUTHORITY_PATH,
    *,
    repo_root: Path | None = None,
    verify_lock: bool = True,
) -> dict[str, Any]:
    root = (repo_root or find_repo_root()).resolve()
    authority_path = Path(path)
    if not authority_path.is_absolute():
        authority_path = root / authority_path
    try:
        payload = yaml.safe_load(authority_path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise P7CanonicalSplitAuthorityError(
            f"authority: cannot read {authority_path}: {exc}"
        ) from exc
    return validate_authority(payload, repo_root=root, verify_lock=verify_lock)


def validate_split_runtime_semantics(authority: Mapping[str, Any]) -> dict[str, Any]:
    """Validate the scientific CPython/RNG semantics without loading data."""
    expected = authority["runtime_semantic_authority"]
    actual = {
        "python_implementation": sys.implementation.name,
        "python_version_family": ".".join(platform.python_version().split(".")[:2]),
    }
    for field, value in actual.items():
        if value != expected[field]:
            _fail(f"runtime_semantic_authority.{field}", f"requires {expected[field]}, found {value}")
    for index, vector in enumerate(authority["split_algorithm_authority"]["runtime_conformance_vectors"]):
        positions = list(vector["input_positions"])
        random.Random(vector["seed"]).shuffle(positions)
        if positions != vector["shuffled_positions"]:
            _fail(f"split_algorithm_authority.runtime_conformance_vectors[{index}]", "CPython random shuffle contract mismatch")
    return {"valid": True, **actual}


def validate_designated_materialization_environment(
    authority: Mapping[str, Any], *, observed: Mapping[str, str] | None = None
) -> dict[str, Any]:
    """Check exact designated provenance separately from scientific identity."""
    expected = authority["designated_materialization_environment"]
    actual = dict(observed or {
        "python_implementation": sys.implementation.name,
        "python_version": platform.python_version(),
        "pandas_version": package_version("pandas"),
        "xlrd_version": package_version("xlrd"),
        "pyyaml_version": package_version("PyYAML"),
    })
    required = {
        "python_implementation": expected["interpreter"]["implementation"],
        "python_version": expected["interpreter"]["version"],
        "pandas_version": expected["parsing_packages"]["pandas"],
        "xlrd_version": expected["parsing_packages"]["xlrd"],
        "pyyaml_version": expected["validation_tooling"]["pyyaml"],
    }
    for field, value in required.items():
        if actual.get(field) != value:
            _fail("designated_materialization_environment." + field, f"requires {value}, found {actual.get(field)}")
    return {"valid": True, **actual}


def validate_reproduction_environment(authority: Mapping[str, Any]) -> dict[str, Any]:
    """Backward-compatible alias for scientific runtime semantics validation."""
    return validate_split_runtime_semantics(authority)


def main() -> int:
    authority = load_authority()
    print(
        json.dumps(
            {
                "authority_id": authority["authority_id"],
                "authority_sha256": authority["lock"]["authority_sha256"],
                "dataset_count": len(authority["datasets"]),
                "canonical_membership_generated": False,
                "valid": True,
            },
            sort_keys=True,
            separators=(",", ":"),
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
