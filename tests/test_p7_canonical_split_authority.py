from __future__ import annotations

from copy import deepcopy
import hashlib
import inspect
from pathlib import Path

import pytest
import yaml

from creditrep.config.loader import canonical_json
from creditrep.protocols.p7_canonical_split_authority import (
    AUTHORITY_PATH,
    DATASETS,
    EXPECTED_SOURCE_SHA256,
    P7CanonicalSplitAuthorityError,
    REPEATS,
    authority_digest,
    designated_environment_digest,
    dataset_semantic_digest,
    derive_split_seed,
    load_authority,
    split_seed_payload,
    validate_authority,
    validate_designated_materialization_environment,
    validate_reproduction_environment,
    verify_authority_lock,
)
from creditrep.splitting.nested import derive_seed as p3c_derive_seed


def raw_authority() -> dict:
    return yaml.safe_load(AUTHORITY_PATH.read_text(encoding="utf-8"))


def test_authority_is_locked_closed_and_has_six_dataset_scope():
    authority = load_authority()
    assert authority["authority_id"] == "P7_CANONICAL_SPLIT_AUTHORITY_V1"
    assert authority_digest(authority) == "2be47069bbca75b3cb87c2cc5069479e317c1e72e3971c941b9af74cb004a87a"
    assert designated_environment_digest(authority) == "9d25414af6c6be21a621bd7a5c85d3b4bba687009e9009aa5e8f8beb2988006b"
    assert [item["dataset_id"] for item in authority["datasets"]] == list(DATASETS)
    assert authority["materialization_boundary"]["canonical_membership_generated_by_this_authority_milestone"] is False
    assert authority["materialization_boundary"]["real_dataset_loading_required_for_authority_validation"] is False


def test_dataset_source_checksum_target_and_registry_semantics_are_exact():
    authority = load_authority()
    for record in authority["datasets"]:
        dataset_id = record["dataset_id"]
        assert record["source_sha256"] == EXPECTED_SOURCE_SHA256[dataset_id]
        assert record["registry_semantic_sha256"] == dataset_semantic_digest(record)
        assert set(record["target_mapping"].values()) == {0, 1}
        assert record["source_file"].startswith("data/")
        assert "\\" not in record["source_file"]
        assert not Path(record["source_file"]).is_absolute()
    tc = next(item for item in authority["datasets"] if item["dataset_id"] == "TC")
    assert tc["identifier_columns"] == tc["ignored_columns"] == ["ID"]
    gmc = next(item for item in authority["datasets"] if item["dataset_id"] == "GMC")
    assert gmc["identifier_columns"] == gmc["ignored_columns"] == ["Unnamed: 0"]


def test_loader_row_order_and_positional_contract_are_explicit():
    loader = load_authority()["loader_and_row_order_authority"]
    assert loader["loader_contract_id"] == "P7_CANONICAL_DATASET_LOADER_V1"
    assert loader["row_order_policy"] == "preserve_parser_emission_order_identical_to_source_record_order"
    assert loader["parser_policy"].endswith("without_row_sort_filter_or_deduplication")
    assert loader["positional_index_policy"] == {
        "representation": "zero_based_non_negative_integer",
        "source": "ordered_loaded_row_position",
        "consumer": "pandas_iloc",
        "labels_forbidden": True,
        "sorting_forbidden": True,
        "filtering_forbidden": True,
        "deduplication_forbidden": True,
    }


def test_outer_inner_and_shuffle_authority_are_exact():
    authority = load_authority()
    assert authority["outer_cv_authority"] == {
        "strategy": "repeated_stratified_2fold",
        "n_splits": 2,
        "repeats": REPEATS,
        "root_seed": 42,
        "shuffle": True,
    }
    assert authority["inner_cv_authority"] == {
        "strategy": "stratified_kfold",
        "n_splits": 5,
        "shuffle": True,
        "source_partition": "corresponding_outer_training_positions_only",
    }


def test_seed_golden_vectors_match_frozen_v1_and_p3c_legacy_behavior():
    authority = load_authority()
    vectors = authority["split_seed_authority"]["golden_vectors"]
    assert {item["dataset_id"] for item in vectors} == set(DATASETS)
    for vector in vectors:
        payload = split_seed_payload(
            authority,
            dataset_id=vector["dataset_id"],
            stage=vector["stage"],
            repeat_index=vector["repeat_index"],
            outer_fold_index=vector["outer_fold_index"],
            inner_fold_index=vector["inner_fold_index"],
        )
        assert "dataset_id" not in payload
        assert hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest() == vector["payload_sha256"]
        actual = derive_split_seed(
            authority,
            dataset_id=vector["dataset_id"],
            stage=vector["stage"],
            repeat_index=vector["repeat_index"],
            outer_fold_index=vector["outer_fold_index"],
            inner_fold_index=vector["inner_fold_index"],
        )
        assert actual == vector["seed"]
        assert actual == p3c_derive_seed(
            42,
            stage=vector["stage"],
            repeat_index=vector["repeat_index"],
            outer_fold_index=vector["outer_fold_index"],
            inner_fold_index=vector["inner_fold_index"],
        )


def test_runtime_semantics_and_designated_environment_are_separate():
    authority = load_authority()
    policy = authority["runtime_semantic_authority"]
    environment = authority["designated_materialization_environment"]
    assert policy["python_version_family"] == "3.11"
    assert environment["interpreter"] == {"implementation": "cpython", "version": "3.11.15"}
    assert environment["role"] == "designated_materialization_provenance_not_scientific_identity"
    assert environment["os_identity_in_scientific_digest"] is False
    assert environment["absolute_path_in_scientific_digest"] is False
    assert validate_reproduction_environment(authority)["valid"] is True
    assert validate_designated_materialization_environment(
        authority,
        observed={
            "python_implementation": "cpython",
            "python_version": "3.11.15",
            "pandas_version": "3.0.3",
            "xlrd_version": "2.0.2",
            "pyyaml_version": "6.0.3",
        },
    )["valid"] is True


def test_designated_version_provenance_is_locked_but_not_scientific_identity():
    authority = raw_authority()
    scientific_before = authority_digest(authority)
    environment_before = designated_environment_digest(authority)
    authority["designated_materialization_environment"]["interpreter"]["version"] = "3.11.16"
    assert authority_digest(authority) == scientific_before
    assert designated_environment_digest(authority) != environment_before
    with pytest.raises(P7CanonicalSplitAuthorityError, match="environment_sha256"):
        verify_authority_lock(authority)


def test_digest_is_order_independent_and_tampering_fails_closed():
    authority = raw_authority()
    reordered = dict(reversed(list(authority.items())))
    assert authority_digest(authority) == authority_digest(reordered)
    verify_authority_lock(reordered)
    changed = deepcopy(authority)
    changed["outer_cv_authority"]["shuffle"] = False
    with pytest.raises(P7CanonicalSplitAuthorityError, match="digest mismatch"):
        verify_authority_lock(changed)


@pytest.mark.parametrize(
    "mutator,match",
    [
        (lambda value: value.__setitem__("hostname", "forbidden"), "unknown=.*hostname"),
        (lambda value: value["datasets"][0].__setitem__("source_sha256", "0" * 64), "canonical registry projection"),
        (lambda value: value["datasets"][0].__setitem__("target_column", "changed"), "canonical registry projection"),
        (lambda value: value["outer_cv_authority"].__setitem__("n_splits", 3), "canonical outer protocol"),
        (lambda value: value["inner_cv_authority"].__setitem__("shuffle", False), "canonical inner protocol"),
        (lambda value: value["split_seed_authority"].__setitem__("modulus", 2), "canonical V1 seed policy"),
        (lambda value: value["split_seed_authority"]["membership_seed_usage"]["outer"].__setitem__("stage", "inner"), "canonical V1 seed policy"),
        (lambda value: value["split_seed_authority"]["golden_vectors"][0].__setitem__("repeat_index", 1), "canonical vectors"),
        (lambda value: value["split_algorithm_authority"].__setitem__("algorithm_id", "changed"), "split algorithm contract"),
        (lambda value: value["split_algorithm_authority"].__setitem__("allocation", "changed"), "split algorithm contract"),
        (lambda value: value["loader_and_row_order_authority"].__setitem__("row_order_policy", "sort"), "loader/row-order contract"),
        (lambda value: value["loader_and_row_order_authority"]["positional_index_policy"].__setitem__("consumer", "labels"), "loader/row-order contract"),
    ],
)
def test_unknown_and_membership_affecting_tampering_fails_closed(mutator, match):
    authority = raw_authority()
    mutator(authority)
    with pytest.raises(P7CanonicalSplitAuthorityError, match=match):
        validate_authority(authority, verify_lock=False)


def _leaf_paths(value, prefix=""):
    if isinstance(value, dict):
        for key, child in value.items():
            yield from _leaf_paths(child, f"{prefix}.{key}" if prefix else key)
    elif isinstance(value, list):
        for child in value:
            yield from _leaf_paths(child, f"{prefix}[]")
    else:
        yield prefix


def _authority_class(path: str) -> str | None:
    if path.startswith(("historical_authority", "outer_cv_authority", "inner_cv_authority")):
        return "A"
    if path.startswith(("dataset_registry_authority", "datasets[]")):
        return "B"
    if path.startswith(("loader_and_row_order_authority", "split_seed_authority", "split_algorithm_authority", "runtime_semantic_authority")):
        return "C"
    if path.startswith(("schema_version", "authority_id", "purpose", "lock")):
        return "D"
    if path.startswith(("authority_status", "designated_materialization_environment", "materialization_boundary")):
        return "E"
    return None


def test_recursive_authority_audit_has_zero_unapproved_or_operational_gaps():
    classifications = [_authority_class(path) for path in set(_leaf_paths(raw_authority()))]
    assert None not in classifications
    counts = {letter: classifications.count(letter) for letter in "ABCDEFGH"}
    assert counts["F"] == counts["G"] == counts["H"] == 0
    assert all(counts[letter] > 0 for letter in "ABCDE")


def test_module_is_metadata_only_and_has_no_split_or_model_execution_imports():
    source = inspect.getsource(__import__(
        "creditrep.protocols.p7_canonical_split_authority", fromlist=["*"]
    ))
    forbidden = (
        "load_dataset(",
        "create_nested_cv_definition(",
        "import torch",
        "creditrep.models",
        "p7_canonical_inner_runner",
        "p7_canonical_batch_executor",
    )
    assert not [item for item in forbidden if item in source]
