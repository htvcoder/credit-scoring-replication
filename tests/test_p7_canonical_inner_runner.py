from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path

import pandas as pd
import pytest

from creditrep.config.loader import sha256_canonical
from creditrep.experiments import p7_canonical_inner_runner as runner
from creditrep.models.neural.nested_cv import create_early_stopping_split
from creditrep.models.neural.runtime import require_torch
from creditrep.protocols.p7_canonical_task_plan import (
    build_inner_task,
    frozen_p7c7b2_plan_validation_record,
    frozen_p7c7b2_task_plan_binding,
    load_plan_sources,
    outer_partitions,
)


@pytest.fixture(scope="module")
def frozen_sources():
    return load_plan_sources()


@pytest.fixture(scope="module")
def frozen_task_record(frozen_sources):
    partition = outer_partitions(frozen_sources)[0]
    candidate_index = 23
    candidate = frozen_sources.candidates_by_model["mlp_1"][candidate_index]
    assert candidate["dropout"] > 0
    assert candidate["batch_normalization"] is True
    return build_inner_task(
        frozen_sources, partition, "mlp_1", candidate_index, candidate, 0
    )


@pytest.fixture(scope="module")
def validated_task(frozen_task_record):
    return runner.validate_frozen_inner_task(
        frozen_task_record,
        plan_validation=runner.frozen_plan_validation_record(),
    )


@pytest.fixture(scope="module")
def synthetic_membership(validated_task):
    fixture = runner.build_synthetic_fixture()
    return runner.build_synthetic_inner_membership(validated_task.record, fixture)


@pytest.fixture(scope="module")
def synthetic_result(validated_task, synthetic_membership):
    return runner.execute_synthetic_inner_logical_fit(
        validated_task, runner.build_synthetic_fixture(), synthetic_membership
    )


def _resign(result: dict) -> dict:
    changed = deepcopy(result)
    changed["integrity"]["result_sha256"] = runner._result_digest(changed)
    return changed


def _tamper_history_flag(result: dict) -> None:
    result["validation_history"]["records"][0]["patience_improved"] = False
    result["validation_history"]["history_digest"] = sha256_canonical(
        result["validation_history"]["records"]
    )


def _refresh_scoring_evidence(result: dict) -> None:
    scoring = result["candidate_scoring"]
    records = scoring["prediction_records"]
    scoring["metric"] = runner.compute_roc_auc(
        [record["y_true"] for record in records],
        [record["probability_class_1"] for record in records],
    ).to_dict()
    scoring["scoring_target_digest"] = runner._scoring_target_digest(records)
    scoring["scoring_probability_digest"] = runner._scoring_probability_digest(records)


def _forge_history_consistently(result: dict) -> None:
    history = result["validation_history"]["records"]
    for record in history:
        record["validation_loss"] += 1.0
    result["validation_history"]["history_digest"] = sha256_canonical(history)
    minimum = min(record["validation_loss"] for record in history)
    result["validation_history"]["minimum_validation_loss"] = minimum
    result["best_validation_loss"] = minimum
    result["restored_validation_loss"] = minimum


def test_task_validation_consumes_exact_frozen_identity_and_four_seeds(
    validated_task, frozen_task_record
):
    assert validated_task.record == frozen_task_record
    assert validated_task.plan_scientific_content_digest == (
        runner.FROZEN_PLAN_SCIENTIFIC_CONTENT_DIGEST
    )
    assert set(validated_task.record["scientific_seed_bundle"]) == {
        "policy_id",
        "model_initialization",
        "early_stopping_holdout",
        "dataloader_shuffle",
        "stochastic_model_behavior",
    }


def test_p7c7b2_v2_provenance_is_the_only_accepted_plan_binding(frozen_task_record):
    binding = frozen_p7c7b2_task_plan_binding()
    assert binding == runner.FROZEN_TASK_PLAN_BINDING
    assert binding["frozen_task_plan_commit"] == "c4b1579c513152895cfea1b7fc67a0b871c816e9"
    assert binding["task_plan_schema_version"] == 2
    assert binding["split_authority_id"] == "P7_CANONICAL_SPLIT_AUTHORITY_V1"
    assert runner.validate_frozen_inner_task(
        frozen_task_record,
        plan_validation=frozen_p7c7b2_plan_validation_record(),
    ).record == frozen_task_record


def test_pre_refreeze_plan_provenance_is_rejected(frozen_task_record):
    pre_refreeze = runner.frozen_plan_validation_record()
    pre_refreeze["scientific_content_digest"] = (
        "c9cce396fc9ad391be36bd94f0ecacfeb3569ac4b65f8676f94d6a20e61a6c40"
    )
    pre_refreeze["bundle_digest"] = (
        "5e2d5c91bad2f5380bdce516ac7c50db5d076489131c9f9f0b92266119dcd546"
    )
    with pytest.raises(runner.InvalidInnerInputError, match="P7C.7B.2 v2"):
        runner.validate_frozen_inner_task(
            frozen_task_record, plan_validation=pre_refreeze
        )


@pytest.mark.parametrize(
    "mutation",
    [
        lambda task: task.update(record_kind="OUTER_REFIT_SLOT"),
        lambda task: task.update(logical_fit_id="0" * 64),
        lambda task: task["candidate_parameters"].update(dropout=0.125),
        lambda task: task.update(candidate_binding_digest="0" * 64),
        lambda task: task.update(scientific_contract_digest="0" * 64),
        lambda task: task.update(task_plan_scientific_policy_digest="0" * 64),
        lambda task: task["scientific_seed_bundle"].pop("dataloader_shuffle"),
        lambda task: task["scientific_seed_bundle"].update(unknown_stream=7),
        lambda task: task["scientific_seed_bundle"].update(model_initialization=-1),
        lambda task: task.update(unknown_field=True),
    ],
)
def test_task_validation_fails_closed(frozen_task_record, mutation):
    changed = deepcopy(frozen_task_record)
    mutation(changed)
    with pytest.raises(runner.InvalidInnerInputError):
        runner.validate_frozen_inner_task(
            changed, plan_validation=runner.frozen_plan_validation_record()
        )


def test_plan_provenance_is_exact_not_advisory(frozen_task_record):
    changed = runner.frozen_plan_validation_record()
    changed["inner_logical_fits"] -= 1
    with pytest.raises(runner.InvalidInnerInputError, match="frozen P7C.7B.2 v2"):
        runner.validate_frozen_inner_task(frozen_task_record, plan_validation=changed)


def test_canonical_training_policy_and_rmsprop_are_exact(validated_task):
    torch = require_torch()
    task = validated_task.record
    policy = runner.canonical_training_policy(task)
    model, runtime, _ = runner.build_canonical_initialized_model(task, 5)
    optimizer = runner.build_canonical_rmsprop(model, policy)
    group = optimizer.param_groups[0]
    assert isinstance(optimizer, torch.optim.RMSprop)
    assert group["lr"] == task["candidate_parameters"]["learning_rate"]
    assert group["alpha"] == 0.99
    assert group["eps"] == 1e-8
    assert group["momentum"] == 0.0
    assert group["centered"] is False
    assert group["weight_decay"] == task["candidate_parameters"]["l2"]
    assert policy["scheduler"] == "none"
    assert policy["batch_size"] == 32
    assert policy["maximum_epochs"] == 200
    assert runtime["resolved_device"] == "cpu"
    assert sum(len(group["params"]) for group in optimizer.param_groups) == len(
        list(model.parameters())
    )


def test_model_initialization_stream_is_reproducible_and_isolated(validated_task):
    task = validated_task.record
    first, _, _ = runner.build_canonical_initialized_model(task, 5)
    second, _, _ = runner.build_canonical_initialized_model(task, 5)
    assert runner.model_state_digest(first) == runner.model_state_digest(second)
    changed = deepcopy(task)
    changed["scientific_seed_bundle"]["model_initialization"] += 1
    third, _, _ = runner.build_canonical_initialized_model(changed, 5)
    assert runner.model_state_digest(first) != runner.model_state_digest(third)


def test_dataloader_shuffle_stream_uses_explicit_generator(validated_task):
    torch = require_torch()
    seed = validated_task.record["scientific_seed_bundle"]["dataloader_shuffle"]
    first = torch.randperm(40, generator=runner.build_dataloader_shuffle_generator(seed))
    second = torch.randperm(40, generator=runner.build_dataloader_shuffle_generator(seed))
    changed = torch.randperm(40, generator=runner.build_dataloader_shuffle_generator(seed + 1))
    assert torch.equal(first, second)
    assert not torch.equal(first, changed)


def test_holdout_stream_is_common_across_candidates_and_never_uses_outer_data(
    frozen_sources, frozen_task_record
):
    partition = runner.build_synthetic_fixture()
    source_partition = outer_partitions(frozen_sources)[0]
    other_candidate = frozen_sources.candidates_by_model["mlp_1"][0]
    other = build_inner_task(frozen_sources, source_partition, "mlp_1", 0, other_candidate, 0)
    assert (
        other["scientific_seed_bundle"]["early_stopping_holdout"]
        == frozen_task_record["scientific_seed_bundle"]["early_stopping_holdout"]
    )
    seed = frozen_task_record["scientific_seed_bundle"]["early_stopping_holdout"]
    membership = runner.build_synthetic_inner_membership(frozen_task_record, partition)
    source = membership.inner_train_indices
    first = create_early_stopping_split(
        source, partition.target.loc[list(source)], seed=seed
    )
    second = create_early_stopping_split(
        source, partition.target.loc[list(source)], seed=seed
    )
    assert first == second
    assert set(first.train_indices).isdisjoint(first.validation_indices)
    assert set(first.train_indices) | set(first.validation_indices) == set(source)
    assert not hasattr(partition, "outer_validation")


def test_preprocessing_fits_only_gradient_subset(validated_task):
    fixture = runner.build_synthetic_fixture()
    membership = runner.build_synthetic_inner_membership(validated_task.record, fixture)
    train, train_y, valid, valid_y, scoring, scoring_y, split, metadata = (
        runner._preprocess_synthetic_partition(
            validated_task.record, fixture, membership, repo_root=None
        )
    )
    assert metadata["fitted_row_count"] == len(split.train_indices) == len(train_y)
    assert len(valid_y) == len(split.validation_indices)
    assert tuple(scoring_y.index) == membership.inner_validation_indices
    assert train.shape[1] == valid.shape[1] == scoring.shape[1]
    assert len(split.train_indices) + len(split.validation_indices) == len(
        membership.inner_train_indices
    )


def test_early_stopping_source_equals_exact_inner_train_membership(
    validated_task, monkeypatch
):
    fixture = runner.build_synthetic_fixture()
    membership = runner.build_synthetic_inner_membership(validated_task.record, fixture)
    observed = {}
    original = runner.create_early_stopping_split

    def spy(indices, y, *, seed, validation_fraction=0.2):
        observed["indices"] = tuple(indices)
        observed["target_indices"] = tuple(y.index)
        return original(
            indices, y, seed=seed, validation_fraction=validation_fraction
        )

    monkeypatch.setattr(runner, "create_early_stopping_split", spy)
    runner._preprocess_synthetic_partition(
        validated_task.record, fixture, membership, repo_root=None
    )
    assert observed == {
        "indices": membership.inner_train_indices,
        "target_indices": membership.inner_train_indices,
    }


def test_scoring_membership_equals_exact_persisted_inner_validation(
    synthetic_membership, synthetic_result
):
    records = synthetic_result["candidate_scoring"]["prediction_records"]
    assert tuple(record["row_id"] for record in records) == (
        synthetic_membership.inner_validation_indices
    )
    assert synthetic_result["data_roles"]["inner_validation"] == {
        "count": synthetic_membership.inner_validation_count,
        "digest": synthetic_membership.inner_validation_digest,
    }


def test_scoring_rows_never_enter_gradient_training(validated_task):
    fixture = runner.build_synthetic_fixture()
    membership = runner.build_synthetic_inner_membership(validated_task.record, fixture)
    *_, split, _ = runner._preprocess_synthetic_partition(
        validated_task.record, fixture, membership, repo_root=None
    )
    assert set(membership.inner_validation_indices).isdisjoint(split.train_indices)


def test_scoring_rows_never_enter_early_stopping_holdout(validated_task):
    fixture = runner.build_synthetic_fixture()
    membership = runner.build_synthetic_inner_membership(validated_task.record, fixture)
    *_, split, _ = runner._preprocess_synthetic_partition(
        validated_task.record, fixture, membership, repo_root=None
    )
    assert set(membership.inner_validation_indices).isdisjoint(
        split.validation_indices
    )


def test_preprocessing_fits_gradient_and_only_transforms_scoring_rows(
    validated_task, monkeypatch
):
    fixture = runner.build_synthetic_fixture()
    membership = runner.build_synthetic_inner_membership(validated_task.record, fixture)
    original = runner.ProtocolAPreprocessingPipeline
    events = []

    class SpyPipeline:
        def __init__(self, *args, **kwargs):
            self.pipeline = original(*args, **kwargs)

        def fit(self, features, target):
            events.append(("fit", tuple(features.index), tuple(target.index)))
            self.pipeline.fit(features, target)
            return self

        def transform(self, features):
            events.append(("transform", tuple(features.index)))
            return self.pipeline.transform(features)

        def get_metadata(self):
            return self.pipeline.get_metadata()

    monkeypatch.setattr(runner, "ProtocolAPreprocessingPipeline", SpyPipeline)
    *_, split, _ = runner._preprocess_synthetic_partition(
        validated_task.record, fixture, membership, repo_root=None
    )
    assert events == [
        ("fit", split.train_indices, split.train_indices),
        ("transform", split.train_indices),
        ("transform", split.validation_indices),
        ("transform", membership.inner_validation_indices),
    ]


def test_candidate_scoring_uses_restored_model_and_inner_validation_targets(
    synthetic_membership, synthetic_result
):
    fixture = runner.build_synthetic_fixture()
    scoring = synthetic_result["candidate_scoring"]
    assert [record["y_true"] for record in scoring["prediction_records"]] == [
        int(fixture.target.loc[index])
        for index in synthetic_membership.inner_validation_indices
    ]
    assert scoring["restored_model_state_digest"] == synthetic_result[
        "model_state_digest"
    ]


def test_candidate_score_is_typed_roc_auc_not_early_stopping_bce(synthetic_result):
    scoring = synthetic_result["candidate_scoring"]
    metric = scoring["metric"]
    assert scoring["purpose"] == "candidate_selection"
    assert metric["metric_id"] == "roc_auc"
    assert metric["metric_version"] == "1.0"
    assert metric["direction"] == "maximize"
    assert synthetic_result["early_stopping"]["quantity"] == (
        "binary_cross_entropy_validation_loss"
    )
    assert "validation_loss" not in scoring


def test_scoring_does_not_change_model_state_digest(synthetic_result):
    scoring = synthetic_result["candidate_scoring"]
    assert scoring["restored_model_state_digest"] == scoring[
        "post_scoring_model_state_digest"
    ] == synthetic_result["model_state_digest"]


def test_missing_scoring_membership_fails_before_model_construction(
    validated_task, monkeypatch
):
    fixture = runner.build_synthetic_fixture()
    monkeypatch.setattr(
        runner,
        "ProtocolAPreprocessingPipeline",
        lambda *args, **kwargs: pytest.fail("preprocessing must not be constructed"),
    )
    monkeypatch.setattr(
        runner,
        "build_canonical_initialized_model",
        lambda *args, **kwargs: pytest.fail("model must not be constructed"),
    )
    with pytest.raises(runner.InvalidInnerInputError, match="SyntheticInnerMembership"):
        runner.execute_synthetic_inner_logical_fit(validated_task, fixture, None)


@pytest.mark.parametrize(
    ("field", "indices", "message"),
    [
        ("inner_train_indices", (0, 0, *range(1, 32)), "duplicate"),
        ("inner_validation_indices", (32, 32, *range(33, 40)), "duplicate"),
        ("inner_train_indices", (-1, *range(1, 32)), "out-of-range"),
        ("inner_validation_indices", (32, 33, 34, 35, 36, 37, 38, 40), "out-of-range"),
    ],
)
def test_duplicate_or_out_of_range_membership_fails_before_model_construction(
    validated_task, synthetic_membership, monkeypatch, field, indices, message
):
    fixture = runner.build_synthetic_fixture()
    changed = replace(synthetic_membership, **{field: indices})
    monkeypatch.setattr(
        runner,
        "ProtocolAPreprocessingPipeline",
        lambda *args, **kwargs: pytest.fail("preprocessing must not be constructed"),
    )
    monkeypatch.setattr(
        runner,
        "build_canonical_initialized_model",
        lambda *args, **kwargs: pytest.fail("model must not be constructed"),
    )
    with pytest.raises(runner.InvalidInnerInputError, match=message):
        runner.execute_synthetic_inner_logical_fit(validated_task, fixture, changed)


def test_mutated_validation_membership_fails_digest_binding(
    validated_task, synthetic_membership
):
    fixture = runner.build_synthetic_fixture()
    changed = replace(
        synthetic_membership,
        inner_validation_indices=(33, 32, *synthetic_membership.inner_validation_indices[2:]),
    )
    with pytest.raises(runner.InvalidInnerInputError, match="digest"):
        runner.execute_synthetic_inner_logical_fit(validated_task, fixture, changed)


def test_swapped_train_validation_roles_fail(validated_task, synthetic_membership):
    fixture = runner.build_synthetic_fixture()
    changed = replace(
        synthetic_membership,
        inner_train_indices=synthetic_membership.inner_validation_indices,
        inner_validation_indices=synthetic_membership.inner_train_indices,
        inner_train_count=synthetic_membership.inner_validation_count,
        inner_validation_count=synthetic_membership.inner_train_count,
        inner_train_digest=synthetic_membership.inner_validation_digest,
        inner_validation_digest=synthetic_membership.inner_train_digest,
    )
    with pytest.raises(runner.InvalidInnerInputError):
        runner.execute_synthetic_inner_logical_fit(validated_task, fixture, changed)


def test_overlapping_train_validation_memberships_fail(
    validated_task, synthetic_membership
):
    fixture = runner.build_synthetic_fixture()
    changed = replace(
        synthetic_membership,
        inner_validation_indices=(
            synthetic_membership.inner_train_indices[0],
            *synthetic_membership.inner_validation_indices[1:],
        ),
    )
    with pytest.raises(runner.InvalidInnerInputError, match="overlap"):
        runner.execute_synthetic_inner_logical_fit(validated_task, fixture, changed)


def test_stale_wrong_coordinate_membership_fails(
    validated_task, synthetic_membership
):
    fixture = runner.build_synthetic_fixture()
    changed = replace(
        synthetic_membership,
        split_identity="stale-or-wrong-inner-split",
    )
    with pytest.raises(runner.InvalidInnerInputError, match="stale or wrong"):
        runner.execute_synthetic_inner_logical_fit(validated_task, fixture, changed)


def test_incomplete_gradient_holdout_partition_fails(validated_task, monkeypatch):
    fixture = runner.build_synthetic_fixture()
    membership = runner.build_synthetic_inner_membership(validated_task.record, fixture)
    seed = validated_task.record["scientific_seed_bundle"]["early_stopping_holdout"]

    def incomplete(*args, **kwargs):
        return runner.EarlyStoppingSplit(
            train_indices=membership.inner_train_indices[2:],
            validation_indices=(membership.inner_train_indices[0],),
            seed=seed,
            split_hash="0" * 64,
        )

    monkeypatch.setattr(runner, "create_early_stopping_split", incomplete)
    with pytest.raises(
        runner.DeterministicScientificFailure, match="do not partition"
    ):
        runner._preprocess_synthetic_partition(
            validated_task.record, fixture, membership, repo_root=None
        )


def test_synthetic_result_proves_early_stopping_best_epoch_and_restoration(
    synthetic_result,
):
    assert synthetic_result["schema_version"] == runner.RESULT_SCHEMA_VERSION == 2
    assert synthetic_result["publishable"] is False
    binding = synthetic_result["task_bindings"]
    assert binding["frozen_task_plan_commit"] == runner.FROZEN_TASK_PLAN_COMMIT
    assert binding["frozen_task_plan_schema_version"] == 2
    assert binding["frozen_task_plan_policy_digest"] == runner.FROZEN_TASK_PLAN_BINDING[
        "task_plan_policy_digest"
    ]
    assert binding["frozen_split_authority_id"] == "P7_CANONICAL_SPLIT_AUTHORITY_V1"
    assert binding["frozen_split_authority_digest"] == runner.FROZEN_TASK_PLAN_BINDING[
        "split_authority_digest"
    ]
    early = synthetic_result["early_stopping"]
    history = synthetic_result["validation_history"]["records"]
    losses = [record["validation_loss"] for record in history]
    assert early["best_epoch_number_1_based"] == losses.index(min(losses)) + 1
    assert early["epochs_executed"] == len(history) <= 200
    assert early["triggered"] is True
    assert early["best_weights_restored"] is True
    assert synthetic_result["best_validation_loss"] == min(losses)
    assert synthetic_result["restored_validation_loss"] == min(losses)
    assert early["overlap_count"] == 0
    assert early["union_matches_source"] is True


def test_same_runtime_repeat_is_byte_identical(
    validated_task, synthetic_membership, synthetic_result
):
    repeated = runner.execute_synthetic_inner_logical_fit(
        validated_task, runner.build_synthetic_fixture(), synthetic_membership
    )
    assert repeated == synthetic_result
    assert repeated["integrity"] == synthetic_result["integrity"]
    assert repeated["model_state_digest"] == synthetic_result["model_state_digest"]
    assert repeated["best_validation_loss"] == synthetic_result["best_validation_loss"]
    assert repeated["early_stopping"]["best_epoch_number_1_based"] == (
        synthetic_result["early_stopping"]["best_epoch_number_1_based"]
    )
    assert repeated["data_roles"] == synthetic_result["data_roles"]
    assert repeated["candidate_scoring"] == synthetic_result["candidate_scoring"]


def test_stochastic_model_stream_changes_dropout_training_outcome(
    validated_task,
):
    fixture = runner.build_synthetic_fixture()
    membership = runner.build_synthetic_inner_membership(validated_task.record, fixture)
    train, train_y, valid, valid_y, _, _, _, _ = runner._preprocess_synthetic_partition(
        validated_task.record, fixture, membership, repo_root=None
    )
    baseline = runner._train_canonical_inner(
        validated_task.record, train, train_y, valid, valid_y
    )
    changed = deepcopy(validated_task.record)
    changed["scientific_seed_bundle"]["stochastic_model_behavior"] += 1
    altered = runner._train_canonical_inner(changed, train, train_y, valid, valid_y)
    assert altered.model_state_digest != baseline.model_state_digest
    assert sha256_canonical(altered.history) != sha256_canonical(baseline.history)


def test_execution_requires_typed_synthetic_context_and_rejects_overrides(
    validated_task,
):
    fixture = runner.build_synthetic_fixture()
    membership = runner.build_synthetic_inner_membership(validated_task.record, fixture)
    with pytest.raises(runner.InvalidInnerInputError, match="ValidatedInnerTask"):
        runner.execute_synthetic_inner_logical_fit(
            validated_task.record, fixture, membership
        )
    with pytest.raises(runner.InvalidInnerInputError, match="training overrides"):
        runner.execute_synthetic_inner_logical_fit(
            validated_task,
            fixture,
            membership,
            training_overrides={"optimizer": "Adam"},
        )
    with pytest.raises(runner.InvalidInnerInputError, match="architecture"):
        runner.execute_synthetic_inner_logical_fit(
            validated_task,
            fixture,
            membership,
            architecture_overrides={"outputs": 2},
        )


def test_malformed_synthetic_partitions_fail_closed(validated_task):
    fixture = runner.build_synthetic_fixture()
    membership = runner.build_synthetic_inner_membership(validated_task.record, fixture)
    one_class = runner.SyntheticPartition(
        execution_class=fixture.execution_class,
        fixture_id=fixture.fixture_id,
        features=fixture.features,
        target=pd.Series(0, index=fixture.target.index),
        row_ids=fixture.row_ids,
        numeric_features=fixture.numeric_features,
        categorical_features=fixture.categorical_features,
    )
    with pytest.raises(runner.InvalidInnerInputError, match="both binary classes"):
        runner.execute_synthetic_inner_logical_fit(
            validated_task, one_class, membership
        )
    nonfinite = deepcopy(fixture)
    nonfinite.features.loc[0, "numeric_1"] = float("nan")
    with pytest.raises(runner.InvalidInnerInputError, match="non-finite"):
        runner.execute_synthetic_inner_logical_fit(
            validated_task, nonfinite, membership
        )
    relabeled = deepcopy(fixture)
    relabeled.features.loc[0, "numeric_1"] += 1
    with pytest.raises(runner.InvalidInnerInputError, match="exact approved"):
        runner.execute_synthetic_inner_logical_fit(
            validated_task, relabeled, membership
        )


@pytest.mark.parametrize(
    "mutation",
    [
        lambda result: result.update(execution_class="CANONICAL_SCIENTIFIC_RESULT"),
        lambda result: result["candidate"]["parameters"].update(dropout=0.0),
        lambda result: result["training_policy"].update(batch_size=64),
        lambda result: result["optimizer_runtime"].update(scheduler="cosine"),
        lambda result: result["model_architecture"].update(output_dimension=2),
        lambda result: result["data_roles"]["scoring"].update(digest="0" * 64),
        lambda result: result["early_stopping"].update(quantity="roc_auc"),
        lambda result: result["candidate_scoring"].update(
            membership_role="early_stopping_holdout"
        ),
        _tamper_history_flag,
        lambda result: result.update(unknown_field=True),
    ],
)
def test_result_validator_rejects_resigned_semantic_tampering(synthetic_result, mutation):
    changed = deepcopy(synthetic_result)
    mutation(changed)
    with pytest.raises(runner.InvalidInnerInputError):
        runner.validate_inner_result(_resign(changed))


def test_result_integrity_lock_rejects_unresigned_tampering(synthetic_result):
    changed = deepcopy(synthetic_result)
    changed["best_validation_loss"] += 0.01
    with pytest.raises(runner.InvalidInnerInputError):
        runner.validate_inner_result(changed)


def test_scoring_result_semantic_tampering_fails_even_when_resigned(
    synthetic_result,
):
    changed = deepcopy(synthetic_result)
    changed["candidate_scoring"]["metric"]["value"] += 0.01
    with pytest.raises(runner.InvalidInnerInputError, match="ROC-AUC"):
        runner.validate_inner_result(_resign(changed))


def test_resigned_scoring_probability_forgery_fails_authoritative_reconstruction(
    synthetic_result,
):
    changed = deepcopy(synthetic_result)
    for record in changed["candidate_scoring"]["prediction_records"]:
        record["probability_class_1"] = 0.5
    _refresh_scoring_evidence(changed)
    with pytest.raises(runner.InvalidInnerInputError, match="authoritative"):
        runner.validate_inner_result(_resign(changed))


def test_resigned_validation_history_forgery_fails_authoritative_reconstruction(
    synthetic_result,
):
    changed = deepcopy(synthetic_result)
    _forge_history_consistently(changed)
    with pytest.raises(runner.InvalidInnerInputError, match="authoritative"):
        runner.validate_inner_result(_resign(changed))


def test_resigned_model_digest_forgery_fails_authoritative_reconstruction(
    synthetic_result,
):
    changed = deepcopy(synthetic_result)
    forged_digest = "0" * 64
    changed["model_state_digest"] = forged_digest
    changed["candidate_scoring"]["restored_model_state_digest"] = forged_digest
    changed["candidate_scoring"]["post_scoring_model_state_digest"] = forged_digest
    with pytest.raises(runner.InvalidInnerInputError, match="authoritative"):
        runner.validate_inner_result(_resign(changed))


def test_resigned_scoring_target_or_order_forgery_fails(synthetic_result):
    changed = deepcopy(synthetic_result)
    records = changed["candidate_scoring"]["prediction_records"]
    records.reverse()
    _refresh_scoring_evidence(changed)
    with pytest.raises(runner.InvalidInnerInputError):
        runner.validate_inner_result(_resign(changed))


def test_result_files_are_canonical_immutable_and_cwd_independent(
    tmp_path, monkeypatch, synthetic_result
):
    empty_cwd = tmp_path / "isolated-cwd"
    empty_cwd.mkdir()
    monkeypatch.chdir(empty_cwd)
    output = tmp_path / "nested" / "result.json"
    assert runner.write_inner_result(synthetic_result, output) == output
    assert runner.load_inner_result(output) == synthetic_result
    raw = output.read_bytes()
    assert raw.endswith(b"\n") and raw.count(b"\n") == 1
    with pytest.raises(runner.InvalidInnerInputError, match="overwrite"):
        runner.write_inner_result(synthetic_result, output)
    assert not (empty_cwd / "artifacts").exists()


def test_synthetic_only_cli_has_no_real_data_or_batch_execution_surface(tmp_path):
    parser = runner._build_parser()
    commands = parser._subparsers._group_actions[0].choices
    assert set(commands) == {
        "validate-inner-task",
        "run-synthetic-inner",
        "validate-inner-result",
    }
    with pytest.raises(SystemExit):
        parser.parse_args(
            [
                "run-synthetic-inner",
                "--plan-dir",
                str(tmp_path),
                "--logical-fit-id",
                "0" * 64,
                "--fixture-id",
                runner.SYNTHETIC_FIXTURE_ID,
                "--output-file",
                str(tmp_path / "result.json"),
                "--dataset-path",
                str(tmp_path / "real.csv"),
            ]
        )
    with pytest.raises(SystemExit):
        parser.parse_args(["run-canonical-inner"])


def test_cli_validates_result_without_execution(tmp_path, synthetic_result, capsys):
    output = tmp_path / "result.json"
    runner.write_inner_result(synthetic_result, output)
    assert runner.main(["validate-inner-result", "--result-file", str(output)]) == 0
    response = json.loads(capsys.readouterr().out)
    assert response == {
        "execution_class": runner.EXECUTION_CLASS,
        "logical_fit_id": synthetic_result["logical_fit_id"],
        "result_sha256": synthetic_result["integrity"]["result_sha256"],
        "valid": True,
    }


def test_terminal_outcome_vocabulary_is_narrow_and_retry_free():
    assert runner.TERMINAL_OUTCOMES == {
        "SUCCESS",
        "DETERMINISTIC_SCIENTIFIC_FAILURE",
        "INVALID_INPUT",
        "RUNTIME_FAILURE",
    }
    assert runner.InvalidInnerInputError.terminal_outcome == "INVALID_INPUT"
    assert runner.DeterministicScientificFailure.terminal_outcome == (
        "DETERMINISTIC_SCIENTIFIC_FAILURE"
    )
    assert not hasattr(runner, "retry")
