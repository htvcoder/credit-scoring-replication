from __future__ import annotations

from copy import deepcopy
import inspect
import math
from pathlib import Path

import pytest
import yaml

from creditrep.experiments import model_validation
from creditrep.config.loader import canonical_json
from creditrep.protocols.p7_canonical_mlp_contract import (
    CONTRACT_PATH,
    DATASETS,
    MODEL_COUNTS,
    P7CanonicalMLPContractError,
    contract_digest,
    load_contract,
    validate_contract,
    verify_contract_lock,
)
from creditrep.protocols.p7c4b2a import load_manifest as load_candidate_manifest


# Audit metadata only: these rules classify contract leaves by their cited
# authority; they do not define scientific values. Exact recursive coverage
# prevents a newly added field from bypassing the authority review.
FIELD_AUTHORITY_RULES = {
    "A": (
        "candidate_manifest_binding.candidate_counts",
        "candidate_manifest_binding.batch_normalization_binding",
        "model_scope",
        "training_policy",
        "architecture_policy",
        "randomness_policy.policy_id",
        "randomness_policy.scientific_streams",
        "randomness_policy.candidate_identity_in_common_seed_basis",
        "randomness_policy.common_within_inner_comparison_fold",
        "randomness_policy.schedule_invariant",
        "randomness_policy.retry_seed_policy",
        "outer_refit_policy",
        "prediction_policy.outer_prediction_retention",
        "prediction_policy.default_dataset_pooling",
        "aggregation_policy.outer_partition_record",
        "aggregation_policy.repetition_metric",
        "aggregation_policy.dataset_metric",
        "aggregation_policy.repetition_standard_deviation.quantity",
        "aggregation_policy.default_prediction_pooling",
    ),
    "B": (
        "dataset_scope",
        "split_protocol",
        "preprocessing_policy.protocol_id",
        "preprocessing_policy.fit_scope",
        "randomness_policy.root_seed",
        "randomness_policy.split_seed_policy",
        "candidate_selection_policy.selector",
        "candidate_selection_policy.fold_aggregation",
        "candidate_selection_policy.direction",
        "candidate_selection_policy.selected_per",
        "candidate_selection_policy.tie_break",
        "prediction_policy.score",
        "prediction_policy.class_mapping",
        "prediction_policy.diagnostic_threshold",
        "metric_policy",
        "failure_retry_policy",
        "aggregation_policy.downstream_only",
        "completion_policy",
        "publication_policy",
        "expected_workload_counts",
    ),
    "C": (
        "schema_version",
        "contract_id",
        "contract_status",
        "decision_record_ids",
        "decision_record",
        "source_protocol_binding",
        "source_scientific_manifest_binding",
        "preprocessing_policy.path",
        "preprocessing_policy.sha256",
        "candidate_manifest_binding.authority",
        "candidate_manifest_binding.path",
        "candidate_manifest_binding.sha256",
        "randomness_policy.seed_derivation",
        "randomness_policy.common_seed_semantics",
        "aggregation_policy.repetition_standard_deviation.estimator_convention_status",
        "aggregation_policy.repetition_standard_deviation.runner_blocking",
        "aggregation_policy.repetition_standard_deviation.scientific_acceptance_blocking",
        "known_pending_postprocessing_items",
        "known_pending_task_manifest_items",
        "lock",
    ),
    "D": ("scientific_deviation_disclosures",),
    "E": (),
    "F": (),
}


def _leaf_paths(value, prefix=""):
    if isinstance(value, dict):
        for key, child in value.items():
            child_prefix = f"{prefix}.{key}" if prefix else str(key)
            yield from _leaf_paths(child, child_prefix)
    elif isinstance(value, list):
        for index, child in enumerate(value):
            yield from _leaf_paths(child, f"{prefix}[{index}]")
    else:
        yield prefix


def _rule_matches(path: str, rule: str) -> bool:
    return path == rule or path.startswith(f"{rule}.") or path.startswith(f"{rule}[")


def raw_contract() -> dict:
    return yaml.safe_load(CONTRACT_PATH.read_text(encoding="utf-8"))


def test_contract_locks_exact_dataset_candidate_and_workload_shape():
    contract = load_contract()
    assert tuple(contract["dataset_scope"]) == DATASETS
    assert contract["preprocessing_policy"] == {
        "path": "configs/protocols/protocol_a.yaml",
        "sha256": "cf0dc5e342efe636dff2f0ac9dabcb4bdeca337c0a19f8c9414c7eaeaa499750",
        "protocol_id": "protocol_a",
        "fit_scope": "corresponding_training_partition_only",
    }
    assert contract["candidate_manifest_binding"]["candidate_counts"] == MODEL_COUNTS
    assert contract["model_scope"] == {
        "models": ["mlp_1", "mlp_3", "mlp_5"],
        "candidate_count_total": 120,
    }
    assert contract["expected_workload_counts"] == {
        "outer_partitions": 90,
        "inner_folds_per_outer_partition": 5,
        "inner_logical_fits": 54000,
        "outer_refits": 270,
        "total_logical_fits": 54270,
    }


def test_training_architecture_and_outer_refit_are_explicit():
    contract = load_contract()
    training = contract["training_policy"]
    assert training["optimizer"] == {
        "id": "rmsprop",
        "alpha": 0.99,
        "eps": 1e-8,
        "momentum": 0.0,
        "centered": False,
        "weight_decay": "candidate.l2",
    }
    assert training["batch_size"] == 32
    assert training["maximum_epochs"] == 200
    assert training["learning_rate_scheduler"] == "none"
    assert training["inner_candidate_evaluation"] == {
        "early_stopping": True,
        "validation_strategy": "stratified_holdout",
        "validation_fraction": 0.2,
        "validation_source": "inner_training_partition_only",
        "stopping_quantity": "binary_cross_entropy_validation_loss",
        "patience_epochs": 20,
        "minimum_improvement": 0.0001,
        "best_state_behavior": "restore_best_validation_loss_epoch_parameters",
    }
    output = contract["architecture_policy"]["binary_output"]
    assert output["output_dimension"] == 1
    assert output["loss"] == "BCEWithLogitsLoss"
    assert output["probability_transform"] == "sigmoid"
    assert contract["architecture_policy"]["initialization"] == {
        "policy_id": "preserve_existing_pytorch_module_reset_parameters_semantics",
        "framework": "pytorch",
        "implementation_reference": [
            "torch.nn.Linear.reset_parameters",
            "torch.nn.BatchNorm1d.reset_parameters",
        ],
        "initializer_override": "forbidden",
        "runtime_version_policy": "exact_pytorch_version_must_be_digest_bound_by_future_task_manifest",
    }
    outer = contract["outer_refit_policy"]
    assert outer["inner_best_epoch_count"] == 5
    assert outer["outer_epoch_budget"] == "sorted_five_inner_best_epochs_index_2"
    assert outer["training_scope"] == "complete_outer_training_partition"
    assert outer["early_stopping"] is False


def test_common_random_number_policy_excludes_candidate_and_is_schedule_invariant():
    randomness = load_contract()["randomness_policy"]
    assert randomness["policy_id"] == "COMMON_RANDOM_NUMBER_POLICY"
    assert randomness["candidate_identity_in_common_seed_basis"] is False
    assert randomness["seed_derivation"] == {
        "concrete_realization_status": "PENDING_SEPARATE_REVIEW_AND_CANONICAL_TASK_MANIFEST_FREEZE",
        "permitted_task_manifest_mechanisms": [
            "materialize_exact_integer_seed_per_scientific_stream_and_task",
            "bind_separately_reviewed_deterministic_derivation_algorithm_version_and_identity",
        ],
        "task_manifest_freeze_requirements": [
            "reviewed",
            "frozen",
            "digest_bound",
            "schedule_invariant",
            "candidate_independent_where_common_seed_basis_required",
            "all_scientific_rng_streams_explicit_no_hidden_framework_randomness",
        ],
        "runner_responsibility": "CONSUME_FROZEN_TASK_MANIFEST_SEED_REALIZATION_ONLY",
        "runner_seed_choice_or_derivation_authority": "forbidden",
    }
    assert randomness["common_within_inner_comparison_fold"] is True
    assert randomness["common_seed_semantics"] == "COMMON_SEED_BASIS_NOT_IDENTICAL_RNG_TRAJECTORY"
    assert randomness["schedule_invariant"] is True
    assert randomness["scientific_streams"] == [
        "model_initialization",
        "inner_early_stopping_holdout",
        "dataloader_shuffle",
        "stochastic_model_behavior",
    ]


def test_single_roc_auc_selector_and_aggregation_are_locked():
    contract = load_contract()
    selection = contract["candidate_selection_policy"]
    assert selection["selector"] == "roc_auc"
    assert selection["selected_per"] == "model_family_and_outer_partition"
    assert selection["tie_break"] == {
        "score_equality": "exact_no_tolerance",
        "non_finite_candidate_treatment": "exclude_candidate_if_any_valid_candidate_remains_fail_if_none",
        "canonical_parameter_serialization": "json_sort_keys_true_compact_separators_utf8_no_nan",
        "parameter_order": "canonical_parameter_json_ascending",
        "final_fallback": "candidate_index_ascending",
    }
    aggregation = contract["aggregation_policy"]
    assert aggregation["repetition_metric"] == "arithmetic_mean_of_two_outer_fold_metric_values"
    assert aggregation["dataset_metric"] == "arithmetic_mean_of_repetition_metric_values"
    assert aggregation["repetition_standard_deviation"] == {
        "quantity": "standard_deviation_across_repetition_level_metric_estimates",
        "estimator_convention_status": "DEFERRED_DOWNSTREAM_REPORTING_DECISION",
        "runner_blocking": False,
        "scientific_acceptance_blocking": True,
    }
    assert aggregation["default_prediction_pooling"] is False


def test_locked_bn_assignments_are_bound_without_changing_candidates():
    contract = load_contract()
    resolved = load_candidate_manifest(contract["candidate_manifest_binding"]["path"])
    assert resolved["lock"]["manifest_sha256"] == contract["candidate_manifest_binding"]["sha256"]
    for model in resolved["models"]:
        assert len(model["candidates"]) == MODEL_COUNTS[model["id"]]
        assert [item["batch_normalization"] for item in model["candidates"]] == [
            bool(index % 2) for index in range(MODEL_COUNTS[model["id"]])
        ]


def test_metric_pending_and_unsupported_states_are_not_numeric_results():
    metrics = load_contract()["metric_policy"]
    assert metrics["paper_core"] == ["roc_auc", "brier_score", "partial_gini", "emp"]
    assert metrics["emp"]["status"] == "unsupported"
    assert metrics["emp"]["value"] is None
    assert metrics["emp"]["missing_input_identifiers"]
    assert metrics["partial_gini"]["paper_context_b"] == 0.4
    assert metrics["partial_gini"]["formula_status"] == "PENDING_POSTPROCESSING_FORMULA_LOCK"
    assert metrics["partial_gini"]["runner_blocking"] is False
    assert metrics["partial_gini"]["scientific_acceptance_blocking"] is True


def test_fresh_retry_is_not_resume_and_lifecycle_separates_human_acceptance():
    contract = load_contract()
    failure = contract["failure_retry_policy"]
    assert failure["retry_semantics"] == "FRESH_RETRY_FROM_LOGICAL_FIT_BOUNDARY"
    assert failure["resume_status"] == "CANONICAL_RESUME_NOT_YET_PROVEN"
    assert failure["retry_invariants"]["new_attempt_identity"] is True
    assert failure["retry_invariants"]["same_scientific_seed_bundle"] is True
    assert failure["retry_invariants"]["checkpoint_continuation"] is False
    completion = contract["completion_policy"]
    assert completion["machine_verifiable_stages"][-1] == "SCIENTIFIC_COVERAGE_VALIDATED"
    assert completion["human_review_stages"] == ["SCIENTIFICALLY_ACCEPTED", "PUBLISHABLE"]
    assert completion["completion_marker_semantics"] == "operational_completion_never_implies_scientific_acceptance"


def test_digest_is_stable_across_mapping_order_and_yaml_round_trip():
    contract = raw_contract()
    reordered = dict(reversed(list(contract.items())))
    round_trip = yaml.safe_load(yaml.safe_dump(contract, allow_unicode=True, sort_keys=False))
    assert contract_digest(contract) == contract_digest(reordered) == contract_digest(round_trip)
    verify_contract_lock(round_trip)


def test_tampered_scientific_field_breaks_digest_validation():
    contract = raw_contract()
    contract["training_policy"]["batch_size"] = 64
    with pytest.raises(P7CanonicalMLPContractError, match="digest mismatch"):
        verify_contract_lock(contract)


@pytest.mark.parametrize(
    "mutator,match",
    [
        (lambda value: value.__setitem__("machine_id", "forbidden"), "unknown=.*machine_id"),
        (lambda value: value["training_policy"].__setitem__("worker_count", 10), "unknown=.*worker_count"),
        (lambda value: value["randomness_policy"]["seed_derivation"].__setitem__("algorithm", "unapproved"), "unknown=.*algorithm"),
        (lambda value: value["aggregation_policy"]["repetition_standard_deviation"].__setitem__("ddof", 0), "unknown=.*ddof"),
        (lambda value: value["candidate_selection_policy"].__setitem__("tie_break_status", "unapproved"), "unknown=.*tie_break_status"),
        (lambda value: value["architecture_policy"]["initialization"].__setitem__("linear_weight", "copied_framework_internal"), "unknown=.*linear_weight"),
    ],
)
def test_unknown_and_operational_schema_fields_fail_closed(mutator, match):
    contract = raw_contract()
    mutator(contract)
    with pytest.raises(P7CanonicalMLPContractError, match=match):
        validate_contract(contract, verify_lock=False)


def test_scientific_contract_contains_no_operational_execution_binding():
    contract = load_contract()
    serialized = yaml.safe_dump(contract, sort_keys=True).lower()
    forbidden = (
        "machine_id",
        "vm_price",
        "worker_count",
        "systemd",
        "approval_phrase",
        "target_execution_authorization",
        "canonical_launch",
    )
    assert all(name not in serialized for name in forbidden)
    invented_scientific_details = (
        "first_8_hex",
        "2147483647",
        "ddof",
        "kaiming_uniform",
        "conditionally_retryable_categories",
    )
    assert all(name not in serialized for name in invented_scientific_details)
    decision_text = Path("docs/P7_CANONICAL_SCIENTIFIC_CONTRACT_DECISIONS.md").read_text(encoding="utf-8")
    assert "approximately 4 vCPU and 16" in decision_text
    assert "operational context only" in decision_text


def test_tampering_or_missing_schema_values_fails_before_runner_use():
    contract = raw_contract()
    contract["candidate_selection_policy"]["selector"] = "brier_score"
    with pytest.raises(P7CanonicalMLPContractError, match="single ROC-AUC selector"):
        validate_contract(contract, verify_lock=False)
    contract = deepcopy(raw_contract())
    del contract["outer_refit_policy"]["outer_epoch_budget"]
    with pytest.raises(P7CanonicalMLPContractError, match="closed schema mismatch"):
        validate_contract(contract, verify_lock=False)


def test_locked_p5c_tie_break_is_exact_deterministic_and_excludes_non_finite_scores():
    rows = [
        {"mean_score": 0.5, "parameters": {"z": 1}, "index": 0},
        {"mean_score": 0.5, "parameters": {"a": 1}, "index": 1},
        {"mean_score": float("nan"), "parameters": {"a": 0}, "index": 2},
    ]
    valid = [row for row in rows if math.isfinite(row["mean_score"])]
    winner = sorted(
        valid,
        key=lambda row: (
            -row["mean_score"],
            canonical_json(row["parameters"]),
            row["index"],
        ),
    )[0]
    assert winner["parameters"] == {"a": 1}

    exact_scores = [
        {"mean_score": 0.5, "parameters": {"a": 0}, "index": 0},
        {"mean_score": 0.5000000000000001, "parameters": {"z": 1}, "index": 1},
    ]
    assert sorted(
        exact_scores,
        key=lambda row: (-row["mean_score"], canonical_json(row["parameters"]), row["index"]),
    )[0]["index"] == 1

    duplicate_parameters = [
        {"mean_score": 0.5, "parameters": {"a": 1}, "index": 4},
        {"mean_score": 0.5, "parameters": {"a": 1}, "index": 3},
    ]
    assert sorted(
        duplicate_parameters,
        key=lambda row: (-row["mean_score"], canonical_json(row["parameters"]), row["index"]),
    )[0]["index"] == 3


def test_p5c_runtime_implements_the_locked_tie_break_without_tolerance():
    source = inspect.getsource(model_validation._run_fold)
    assert "mean_score = sum(scores) / len(scores)" in source
    assert "not pd.notna(mean_score)" in source
    assert 'mean_score in (float("inf"), float("-inf"))' in source
    assert '-item["mean_score"]' in source
    assert 'canonical_json(item["parameters"])' in source
    assert 'item["index"]' in source
    assert "isclose" not in source
    assert "tolerance" not in source


def test_every_materialized_contract_leaf_has_exactly_one_authority_classification():
    classifications = {key: 0 for key in FIELD_AUTHORITY_RULES}
    for path in _leaf_paths(raw_contract()):
        matches = [
            authority
            for authority, rules in FIELD_AUTHORITY_RULES.items()
            if any(_rule_matches(path, rule) for rule in rules)
        ]
        assert len(matches) == 1, (path, matches)
        classifications[matches[0]] += 1
    assert classifications == {"A": 71, "B": 95, "C": 40, "D": 14, "E": 0, "F": 0}
