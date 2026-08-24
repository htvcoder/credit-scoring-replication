"""Fail-closed validator for the locked Phase-7 canonical MLP contract.

This module validates configuration only.  It does not build task manifests,
train models, dispatch work, or create execution authorization.
"""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any, Mapping

import yaml

from creditrep.config.loader import sha256_canonical
from creditrep.datasets.registry import find_repo_root
from creditrep.protocols.p7a import load_manifest as load_p7a_manifest
from creditrep.protocols.p7a import manifest_hash as p7a_manifest_hash
from creditrep.protocols.p7c4b2a import load_manifest as load_candidate_manifest


class P7CanonicalMLPContractError(ValueError):
    """The canonical MLP scientific contract is malformed or has drifted."""


CONTRACT_PATH = Path(
    "configs/protocols/p7c/p7_canonical_mlp_scientific_contract.yaml"
)
P7A_PATH = "configs/protocols/p7a/p7a_candidate_manifest.yaml"
CANDIDATE_MANIFEST_PATH = (
    "configs/protocols/p7c/p7c4b2a_mlp_scientific_manifest.yaml"
)
PREPROCESSING_PATH = "configs/protocols/protocol_a.yaml"
DECISION_RECORD_PATH = "docs/P7_CANONICAL_SCIENTIFIC_CONTRACT_DECISIONS.md"
DATASETS = ("AC", "GC", "HMEQ", "TH02", "TC", "GMC")
MODEL_COUNTS = {"mlp_1": 24, "mlp_3": 48, "mlp_5": 48}
DECISION_IDS = tuple(f"P7-MLP-P0-{index:02d}" for index in range(1, 7))
STREAMS = (
    "model_initialization",
    "inner_early_stopping_holdout",
    "dataloader_shuffle",
    "stochastic_model_behavior",
)


def _fail(field: str, message: str) -> None:
    raise P7CanonicalMLPContractError(f"{field}: {message}")


def _mapping(value: Any, field: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        _fail(field, "must be a mapping")
    return value


def _exact_keys(value: Any, expected: set[str], field: str) -> dict[str, Any]:
    result = _mapping(value, field)
    unknown = sorted(set(result) - expected)
    missing = sorted(expected - set(result))
    if unknown or missing:
        _fail(field, f"closed schema mismatch; missing={missing}, unknown={unknown}")
    return result


def canonical_contract_payload(contract: Mapping[str, Any]) -> dict[str, Any]:
    """Return the scientific payload; self-referential lock metadata is excluded."""
    payload = deepcopy(dict(contract))
    payload.pop("lock", None)
    return payload


def contract_digest(contract: Mapping[str, Any]) -> str:
    return sha256_canonical(canonical_contract_payload(contract))


def _validate_schema(contract: dict[str, Any]) -> None:
    _exact_keys(
        contract,
        {
            "schema_version",
            "contract_id",
            "contract_status",
            "decision_record_ids",
            "decision_record",
            "source_protocol_binding",
            "source_scientific_manifest_binding",
            "dataset_scope",
            "split_protocol",
            "preprocessing_policy",
            "candidate_manifest_binding",
            "model_scope",
            "training_policy",
            "architecture_policy",
            "randomness_policy",
            "candidate_selection_policy",
            "outer_refit_policy",
            "prediction_policy",
            "metric_policy",
            "failure_retry_policy",
            "aggregation_policy",
            "completion_policy",
            "publication_policy",
            "expected_workload_counts",
            "known_pending_postprocessing_items",
            "known_pending_task_manifest_items",
            "scientific_deviation_disclosures",
            "lock",
        },
        "contract",
    )
    for name in ("source_protocol_binding", "source_scientific_manifest_binding"):
        _exact_keys(contract[name], {"path", "sha256"}, name)
    _exact_keys(
        contract["split_protocol"],
        {
            "outer_strategy",
            "outer_splits",
            "outer_repeats",
            "inner_strategy",
            "inner_splits",
            "root_seed",
            "split_identity_policy",
        },
        "split_protocol",
    )
    _exact_keys(
        contract["preprocessing_policy"],
        {"path", "sha256", "protocol_id", "fit_scope"},
        "preprocessing_policy",
    )
    _exact_keys(
        contract["candidate_manifest_binding"],
        {
            "authority",
            "path",
            "sha256",
            "candidate_counts",
            "batch_normalization_binding",
        },
        "candidate_manifest_binding",
    )
    _exact_keys(
        contract["model_scope"], {"models", "candidate_count_total"}, "model_scope"
    )
    training = _exact_keys(
        contract["training_policy"],
        {
            "optimizer",
            "candidate_learning_rate",
            "learning_rate_scheduler",
            "batch_size",
            "maximum_epochs",
            "inner_candidate_evaluation",
            "outer_test_isolation",
        },
        "training_policy",
    )
    _exact_keys(
        training["optimizer"],
        {"id", "alpha", "eps", "momentum", "centered", "weight_decay"},
        "training_policy.optimizer",
    )
    _exact_keys(
        training["inner_candidate_evaluation"],
        {
            "early_stopping",
            "validation_strategy",
            "validation_fraction",
            "validation_source",
            "stopping_quantity",
            "patience_epochs",
            "minimum_improvement",
            "best_state_behavior",
        },
        "training_policy.inner_candidate_evaluation",
    )
    architecture = _exact_keys(
        contract["architecture_policy"],
        {
            "binary_output",
            "hidden_activation",
            "hidden_block_order",
            "linear_bias",
            "initialization",
            "float_precision",
            "l2_parameter_collection",
        },
        "architecture_policy",
    )
    _exact_keys(
        architecture["binary_output"],
        {"output_dimension", "raw_output", "loss", "probability_transform", "probability_semantics"},
        "architecture_policy.binary_output",
    )
    _exact_keys(
        architecture["initialization"],
        {
            "policy_id",
            "framework",
            "implementation_reference",
            "initializer_override",
            "runtime_version_policy",
        },
        "architecture_policy.initialization",
    )
    randomness = _exact_keys(
        contract["randomness_policy"],
        {
            "policy_id",
            "root_seed",
            "split_seed_policy",
            "scientific_streams",
            "seed_derivation",
            "candidate_identity_in_common_seed_basis",
            "common_within_inner_comparison_fold",
            "common_seed_semantics",
            "schedule_invariant",
            "retry_seed_policy",
        },
        "randomness_policy",
    )
    _exact_keys(
        randomness["seed_derivation"],
        {
            "concrete_realization_status",
            "permitted_task_manifest_mechanisms",
            "task_manifest_freeze_requirements",
            "runner_responsibility",
            "runner_seed_choice_or_derivation_authority",
        },
        "randomness_policy.seed_derivation",
    )
    selection = _exact_keys(
        contract["candidate_selection_policy"],
        {"selector", "fold_aggregation", "direction", "selected_per", "tie_break"},
        "candidate_selection_policy",
    )
    _exact_keys(
        selection["tie_break"],
        {
            "score_equality",
            "non_finite_candidate_treatment",
            "canonical_parameter_serialization",
            "parameter_order",
            "final_fallback",
        },
        "candidate_selection_policy.tie_break",
    )
    _exact_keys(
        contract["outer_refit_policy"],
        {
            "policy_id",
            "inner_best_epoch_count",
            "outer_epoch_budget",
            "model_initialization",
            "preprocessing_fit_scope",
            "training_scope",
            "early_stopping",
            "outer_test_use",
            "evaluation_order",
        },
        "outer_refit_policy",
    )
    _exact_keys(
        contract["prediction_policy"],
        {"score", "class_mapping", "diagnostic_threshold", "outer_prediction_retention", "default_dataset_pooling"},
        "prediction_policy",
    )
    metric = _exact_keys(
        contract["metric_policy"],
        {"paper_core", "project_additional", "emp", "partial_gini"},
        "metric_policy",
    )
    _exact_keys(
        metric["emp"],
        {"status", "value", "reason", "missing_input_identifiers"},
        "metric_policy.emp",
    )
    _exact_keys(
        metric["partial_gini"],
        {"paper_context_b", "formula_status", "runner_blocking", "scientific_acceptance_blocking", "prediction_requirement"},
        "metric_policy.partial_gini",
    )
    failure = _exact_keys(
        contract["failure_retry_policy"],
        {
            "state_model",
            "retry_semantics",
            "retry_invariants",
            "resume_status",
        },
        "failure_retry_policy",
    )
    _exact_keys(
        failure["retry_invariants"],
        {
            "partial_attempt_accepted",
            "new_attempt_identity",
            "same_logical_fit_identity",
            "same_scientific_seed_bundle",
            "restart_boundary",
            "checkpoint_continuation",
            "optimizer_state_continuation",
            "epoch_continuation",
        },
        "failure_retry_policy.retry_invariants",
    )
    aggregation = _exact_keys(
        contract["aggregation_policy"],
        {
            "outer_partition_record",
            "repetition_metric",
            "dataset_metric",
            "repetition_standard_deviation",
            "default_prediction_pooling",
            "downstream_only",
        },
        "aggregation_policy",
    )
    _exact_keys(
        aggregation["repetition_standard_deviation"],
        {
            "quantity",
            "estimator_convention_status",
            "runner_blocking",
            "scientific_acceptance_blocking",
        },
        "aggregation_policy.repetition_standard_deviation",
    )
    completion = _exact_keys(
        contract["completion_policy"],
        {"lifecycle", "machine_verifiable_stages", "human_review_stages", "completion_marker_semantics"},
        "completion_policy",
    )
    _exact_keys(
        contract["publication_policy"],
        {"scientific_acceptance_required", "publication_approval_required", "non_scientific_artifact_promotion"},
        "publication_policy",
    )
    _exact_keys(
        contract["expected_workload_counts"],
        {"outer_partitions", "inner_folds_per_outer_partition", "inner_logical_fits", "outer_refits", "total_logical_fits"},
        "expected_workload_counts",
    )
    _exact_keys(contract["lock"], {"algorithm", "scope", "contract_sha256"}, "lock")


def _validate_bindings(contract: dict[str, Any], root: Path) -> None:
    protocol = contract["source_protocol_binding"]
    if protocol["path"] != P7A_PATH:
        _fail("source_protocol_binding.path", "must bind the locked P7A manifest")
    p7a = load_p7a_manifest(protocol["path"], repo_root=root)
    if protocol["sha256"] != p7a_manifest_hash(p7a):
        _fail("source_protocol_binding.sha256", "P7A digest mismatch")
    preprocessing = contract["preprocessing_policy"]
    if preprocessing["path"] != PREPROCESSING_PATH or p7a.get("preprocessing", {}).get("protocol_config") != PREPROCESSING_PATH:
        _fail("preprocessing_policy.path", "must bind the P7A Protocol A path")
    try:
        protocol_a = yaml.safe_load((root / PREPROCESSING_PATH).read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise P7CanonicalMLPContractError(
            f"preprocessing_policy: cannot read Protocol A: {exc}"
        ) from exc
    if preprocessing["sha256"] != sha256_canonical(protocol_a):
        _fail("preprocessing_policy.sha256", "Protocol A digest mismatch")

    source = contract["source_scientific_manifest_binding"]
    candidate = contract["candidate_manifest_binding"]
    if source["path"] != CANDIDATE_MANIFEST_PATH or candidate["path"] != CANDIDATE_MANIFEST_PATH:
        _fail("candidate_manifest_binding.path", "must bind the locked B2a MLP manifest")
    resolved = load_candidate_manifest(root / CANDIDATE_MANIFEST_PATH, repo_root=root)
    accepted_digest = resolved["lock"]["manifest_sha256"]
    if source["sha256"] != accepted_digest or candidate["sha256"] != accepted_digest:
        _fail("candidate_manifest_binding.sha256", "B2a digest mismatch")
    counts = {item["id"]: item["candidate_count"] for item in resolved["models"]}
    if counts != MODEL_COUNTS or candidate["candidate_counts"] != MODEL_COUNTS:
        _fail("candidate_manifest_binding.candidate_counts", "must preserve exact 24/48/48 counts")
    if any(
        entry["batch_normalization"] != bool(index % 2)
        for model in resolved["models"]
        for index, entry in enumerate(model["candidates"])
    ):
        _fail("candidate_manifest_binding.batch_normalization_binding", "locked BN assignments drifted")


def _validate_scientific_invariants(contract: dict[str, Any], root: Path) -> None:
    if contract["schema_version"] != 1 or contract["contract_status"] != "content_locked_by_human_decision_patch_under_review":
        _fail("contract_status", "contract content must be locked while the patch remains under review")
    if contract["contract_id"] != "p7-canonical-mlp-scientific-contract-v1":
        _fail("contract_id", "unexpected contract identity")
    if tuple(contract["decision_record_ids"]) != DECISION_IDS:
        _fail("decision_record_ids", "must bind the six approved P0 decisions")
    if contract["decision_record"] != DECISION_RECORD_PATH or not (root / DECISION_RECORD_PATH).is_file():
        _fail("decision_record", "canonical decision record is missing")
    if tuple(contract["dataset_scope"]) != DATASETS:
        _fail("dataset_scope", "must contain the exact ordered six-dataset scope")

    split = contract["split_protocol"]
    expected_repeats = {"AC": 10, "GC": 10, "TH02": 10, "HMEQ": 5, "TC": 5, "GMC": 5}
    if split != {
        "outer_strategy": "repeated_stratified_2fold",
        "outer_splits": 2,
        "outer_repeats": expected_repeats,
        "inner_strategy": "stratified_kfold",
        "inner_splits": 5,
        "root_seed": 42,
        "split_identity_policy": "locked_p7a_derivation_unchanged",
    }:
        _fail("split_protocol", "must preserve the locked P7A split contract")
    if contract["preprocessing_policy"] != {
        "path": PREPROCESSING_PATH,
        "sha256": "cf0dc5e342efe636dff2f0ac9dabcb4bdeca337c0a19f8c9414c7eaeaa499750",
        "protocol_id": "protocol_a",
        "fit_scope": "corresponding_training_partition_only",
    }:
        _fail("preprocessing_policy", "Protocol A binding drifted")

    candidate = contract["candidate_manifest_binding"]
    if candidate["authority"] != "EXACT_CANDIDATE_LIST_IS_AUTHORITATIVE" or candidate["batch_normalization_binding"] != "preserve_exact_locked_assignments":
        _fail("candidate_manifest_binding", "candidate or BN authority drifted")
    if contract["model_scope"] != {"models": ["mlp_1", "mlp_3", "mlp_5"], "candidate_count_total": 120}:
        _fail("model_scope", "must contain only the approved MLP scope")

    training = contract["training_policy"]
    if training["optimizer"] != {
        "id": "rmsprop",
        "alpha": 0.99,
        "eps": 1e-8,
        "momentum": 0.0,
        "centered": False,
        "weight_decay": "candidate.l2",
    }:
        _fail("training_policy.optimizer", "RMSProp parameters must be explicit")
    if any((
        training["candidate_learning_rate"] != "candidate.learning_rate",
        training["learning_rate_scheduler"] != "none",
        training["batch_size"] != 32,
        training["maximum_epochs"] != 200,
        training["outer_test_isolation"] != "forbidden_for_training_stopping_epoch_selection_and_model_selection",
    )):
        _fail("training_policy", "canonical training regime drifted")
    early = training["inner_candidate_evaluation"]
    if early != {
        "early_stopping": True,
        "validation_strategy": "stratified_holdout",
        "validation_fraction": 0.2,
        "validation_source": "inner_training_partition_only",
        "stopping_quantity": "binary_cross_entropy_validation_loss",
        "patience_epochs": 20,
        "minimum_improvement": 0.0001,
        "best_state_behavior": "restore_best_validation_loss_epoch_parameters",
    }:
        _fail("training_policy.inner_candidate_evaluation", "early-stopping policy drifted")

    architecture = contract["architecture_policy"]
    if architecture["binary_output"] != {
        "output_dimension": 1,
        "raw_output": "logit",
        "loss": "BCEWithLogitsLoss",
        "probability_transform": "sigmoid",
        "probability_semantics": "P(class_1=bad/default)",
    }:
        _fail("architecture_policy.binary_output", "one-logit BCE contract drifted")
    if architecture["hidden_activation"] != "relu" or architecture["hidden_block_order"] != ["linear", "optional_batch_norm", "relu", "dropout"]:
        _fail("architecture_policy", "hidden-block semantics drifted")
    if architecture["linear_bias"] != "enabled_preserve_existing_implementation" or architecture["float_precision"] != "float32":
        _fail("architecture_policy", "bias or precision drifted")
    if architecture["l2_parameter_collection"] != "rmsprop_weight_decay_over_model_parameters_same_collection_as_existing_optimizer_construction":
        _fail("architecture_policy.l2_parameter_collection", "L2 parameter collection drifted")
    initialization = architecture["initialization"]
    if initialization != {
        "policy_id": "preserve_existing_pytorch_module_reset_parameters_semantics",
        "framework": "pytorch",
        "implementation_reference": [
            "torch.nn.Linear.reset_parameters",
            "torch.nn.BatchNorm1d.reset_parameters",
        ],
        "initializer_override": "forbidden",
        "runtime_version_policy": "exact_pytorch_version_must_be_digest_bound_by_future_task_manifest",
    }:
        _fail("architecture_policy.initialization", "initialization policy drifted")

    randomness = contract["randomness_policy"]
    if randomness["policy_id"] != "COMMON_RANDOM_NUMBER_POLICY" or randomness["root_seed"] != 42:
        _fail("randomness_policy", "common-random-number policy is required")
    if tuple(randomness["scientific_streams"]) != STREAMS:
        _fail("randomness_policy.scientific_streams", "scientific streams drifted")
    if randomness["candidate_identity_in_common_seed_basis"] is not False or randomness["common_within_inner_comparison_fold"] is not True or randomness["schedule_invariant"] is not True:
        _fail("randomness_policy", "candidate exclusion and schedule invariance are required")
    if randomness["common_seed_semantics"] != "COMMON_SEED_BASIS_NOT_IDENTICAL_RNG_TRAJECTORY":
        _fail("randomness_policy.common_seed_semantics", "common seed basis must not promise identical RNG trajectories")
    if randomness["split_seed_policy"] != "preserve_locked_p7a_split_identities" or randomness["retry_seed_policy"] != "same_logical_fit_same_scientific_seed_bundle_new_attempt_identity":
        _fail("randomness_policy", "split or retry seed policy drifted")
    if randomness["seed_derivation"] != {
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
    }:
        _fail("randomness_policy.seed_derivation", "seed realization must be frozen by the task manifest and consumed only by the runner")

    if contract["candidate_selection_policy"] != {
        "selector": "roc_auc",
        "fold_aggregation": "arithmetic_mean_over_five_inner_fold_scores",
        "direction": "maximize",
        "selected_per": "model_family_and_outer_partition",
        "tie_break": {
            "score_equality": "exact_no_tolerance",
            "non_finite_candidate_treatment": "exclude_candidate_if_any_valid_candidate_remains_fail_if_none",
            "canonical_parameter_serialization": "json_sort_keys_true_compact_separators_utf8_no_nan",
            "parameter_order": "canonical_parameter_json_ascending",
            "final_fallback": "candidate_index_ascending",
        },
    }:
        _fail("candidate_selection_policy", "single ROC-AUC selector drifted")

    outer = contract["outer_refit_policy"]
    if outer != {
        "policy_id": "PROJECT_SPECIFIC_CANONICAL_REFIT_POLICY",
        "inner_best_epoch_count": 5,
        "outer_epoch_budget": "sorted_five_inner_best_epochs_index_2",
        "model_initialization": "fresh",
        "preprocessing_fit_scope": "complete_outer_training_partition",
        "training_scope": "complete_outer_training_partition",
        "early_stopping": False,
        "outer_test_use": "evaluation_only_after_refit",
        "evaluation_order": "fit_preprocessing_then_train_exact_epoch_budget_then_predict",
    }:
        _fail("outer_refit_policy", "complete outer-refit contract drifted")

    prediction = contract["prediction_policy"]
    if prediction != {
        "score": "sigmoid_probability_class_1_bad_default",
        "class_mapping": {"0": "good/non-default", "1": "bad/default"},
        "diagnostic_threshold": 0.5,
        "outer_prediction_retention": "immutable_per_outer_partition",
        "default_dataset_pooling": False,
    }:
        _fail("prediction_policy", "prediction semantics drifted")

    metric = contract["metric_policy"]
    if metric["paper_core"] != ["roc_auc", "brier_score", "partial_gini", "emp"] or metric["project_additional"] != ["log_loss", "accuracy", "precision", "recall", "f1", "confusion_matrix"]:
        _fail("metric_policy", "metric classification drifted")
    if metric["emp"]["status"] != "unsupported" or metric["emp"]["value"] is not None or not metric["emp"]["missing_input_identifiers"]:
        _fail("metric_policy.emp", "EMP must be unsupported/null with missing inputs")
    if metric["partial_gini"] != {
        "paper_context_b": 0.4,
        "formula_status": "PENDING_POSTPROCESSING_FORMULA_LOCK",
        "runner_blocking": False,
        "scientific_acceptance_blocking": True,
        "prediction_requirement": "immutable_outer_predictions_required",
    }:
        _fail("metric_policy.partial_gini", "partial-Gini pending status drifted")

    failure = contract["failure_retry_policy"]
    if failure["state_model"] != "LOGICAL_FIT_TO_ONE_OR_MORE_ATTEMPTS_TO_EXACTLY_ONE_TERMINAL_LOGICAL_OUTCOME" or failure["retry_semantics"] != "FRESH_RETRY_FROM_LOGICAL_FIT_BOUNDARY" or failure["resume_status"] != "CANONICAL_RESUME_NOT_YET_PROVEN":
        _fail("failure_retry_policy", "fresh retry must remain distinct from resume")
    expected_retry = {
        "partial_attempt_accepted": False,
        "new_attempt_identity": True,
        "same_logical_fit_identity": True,
        "same_scientific_seed_bundle": True,
        "restart_boundary": "logical_fit_start",
        "checkpoint_continuation": False,
        "optimizer_state_continuation": False,
        "epoch_continuation": False,
    }
    if failure["retry_invariants"] != expected_retry:
        _fail("failure_retry_policy", "retry invariants drifted")

    aggregation = contract["aggregation_policy"]
    if aggregation["outer_partition_record"] != "retain_predictions_and_metric_record" or aggregation["repetition_metric"] != "arithmetic_mean_of_two_outer_fold_metric_values" or aggregation["dataset_metric"] != "arithmetic_mean_of_repetition_metric_values" or aggregation["default_prediction_pooling"] is not False:
        _fail("aggregation_policy", "dataset aggregation drifted")
    if aggregation["repetition_standard_deviation"] != {
        "quantity": "standard_deviation_across_repetition_level_metric_estimates",
        "estimator_convention_status": "DEFERRED_DOWNSTREAM_REPORTING_DECISION",
        "runner_blocking": False,
        "scientific_acceptance_blocking": True,
    }:
        _fail("aggregation_policy.repetition_standard_deviation", "SD estimator convention must remain deferred")
    if aggregation["downstream_only"] != ["average_ranks", "friedman_rom_tests", "bayesian_comparisons", "confidence_intervals", "other_cross_model_statistical_analyses"]:
        _fail("aggregation_policy.downstream_only", "downstream boundary drifted")

    completion = contract["completion_policy"]
    lifecycle = ["EXECUTION_STARTED", "LOGICAL_WORK_COMPLETED", "ARTIFACT_INTEGRITY_VALIDATED", "SCIENTIFIC_COVERAGE_VALIDATED", "SCIENTIFICALLY_ACCEPTED", "PUBLISHABLE"]
    if completion["lifecycle"] != lifecycle or completion["machine_verifiable_stages"] != lifecycle[:4] or completion["human_review_stages"] != lifecycle[4:] or completion["completion_marker_semantics"] != "operational_completion_never_implies_scientific_acceptance":
        _fail("completion_policy", "completion/acceptance lifecycle drifted")
    if contract["publication_policy"] != {
        "scientific_acceptance_required": True,
        "publication_approval_required": True,
        "non_scientific_artifact_promotion": "forbidden",
    }:
        _fail("publication_policy", "publication boundary drifted")

    expected_workload = {
        "outer_partitions": 90,
        "inner_folds_per_outer_partition": 5,
        "inner_logical_fits": 54000,
        "outer_refits": 270,
        "total_logical_fits": 54270,
    }
    if contract["expected_workload_counts"] != expected_workload:
        _fail("expected_workload_counts", "canonical workload shape drifted")
    if contract["known_pending_postprocessing_items"] != ["partial_gini_formula", "repetition_sd_estimator_convention"]:
        _fail("known_pending_postprocessing_items", "postprocessing pending-item set drifted")
    if contract["known_pending_task_manifest_items"] != ["scientific_seed_realization_freeze"]:
        _fail("known_pending_task_manifest_items", "task-manifest pending-item set drifted")
    if not isinstance(contract["scientific_deviation_disclosures"], list) or set(contract["scientific_deviation_disclosures"]) != {
        "six_public_dataset_partial_replication",
        "project_seed_and_split_realization",
        "project_specific_training_controls",
        "project_specific_outer_refit",
        "single_logit_bce_parameterization",
        "pytorch_initialization_and_float32_dependency",
        "l2_weight_decay_over_existing_model_parameter_collection",
        "locked_reduced_candidate_subset_24_48_48",
        "locked_bn_assignment_resolution_of_paper_count_inconsistency",
        "single_roc_auc_selector",
        "project_specific_dataset_aggregation",
        "repetition_sd_estimator_convention_deferred",
        "numeric_emp_unsupported",
        "partial_gini_formula_pending",
    }:
        _fail("scientific_deviation_disclosures", "deviation disclosure set drifted")


def verify_contract_lock(contract: Mapping[str, Any]) -> None:
    lock = contract.get("lock")
    if not isinstance(lock, dict) or lock.get("algorithm") != "sha256-canonical-json" or lock.get("scope") != "all_fields_except_lock":
        _fail("lock", "must use sha256-canonical-json over all fields except lock")
    actual = contract_digest(contract)
    if lock.get("contract_sha256") != actual:
        _fail("lock.contract_sha256", f"digest mismatch; expected {actual}")


def validate_contract(
    contract: Any, *, repo_root: Path | None = None, verify_lock: bool = True
) -> dict[str, Any]:
    if not isinstance(contract, dict):
        _fail("contract", "must be a YAML mapping")
    root = (repo_root or find_repo_root()).resolve()
    _validate_schema(contract)
    _validate_bindings(contract, root)
    _validate_scientific_invariants(contract, root)
    if verify_lock:
        verify_contract_lock(contract)
    return deepcopy(contract)


def load_contract(
    path: str | Path = CONTRACT_PATH,
    *,
    repo_root: Path | None = None,
    verify_lock: bool = True,
) -> dict[str, Any]:
    root = (repo_root or find_repo_root()).resolve()
    contract_path = Path(path)
    if not contract_path.is_absolute():
        contract_path = root / contract_path
    try:
        payload = yaml.safe_load(contract_path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise P7CanonicalMLPContractError(
            f"contract: cannot read {contract_path}: {exc}"
        ) from exc
    return validate_contract(payload, repo_root=root, verify_lock=verify_lock)


def main() -> int:
    contract = load_contract()
    print(
        f"Canonical MLP scientific contract valid: "
        f"{contract['lock']['contract_sha256']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
