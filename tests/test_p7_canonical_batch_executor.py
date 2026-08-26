from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import shutil

import pytest

from creditrep.config.loader import canonical_json
from creditrep.experiments import p7_canonical_batch_executor as batch
from creditrep.experiments.p7_canonical_inner_runner import load_inner_result
from creditrep.protocols.p7_canonical_task_plan import (
    INNER_TASKS_FILE,
    frozen_p7c7b2_task_plan_binding,
    generate_plan,
)


@pytest.fixture(scope="module")
def frozen_plan_dir(tmp_path_factory) -> Path:
    path = tmp_path_factory.mktemp("p7c7c2-frozen-plan") / "nested" / "plan"
    generated = generate_plan(path)
    assert generated["inner_logical_fits"] == 54000
    assert generated["outer_refit_slots"] == 270
    return path


@pytest.fixture(scope="module")
def shard_plan(frozen_plan_dir):
    return batch.build_shard_plan(
        frozen_plan_dir, total_shards=10, shard_index=0
    )


@pytest.fixture(scope="module")
def batch_outputs(tmp_path_factory, frozen_plan_dir, shard_plan):
    root = tmp_path_factory.mktemp("p7c7c2-batches")
    first_dir = root / "first"
    second_dir = root / "second"
    failed_retry_dir = root / "failed-retry"
    first = batch.run_synthetic_batch(
        frozen_plan_dir,
        shard_plan,
        first_dir,
        fixture_id=batch.SYNTHETIC_FIXTURE_ID,
        max_synthetic_tasks=2,
    )
    second = batch.run_synthetic_batch(
        frozen_plan_dir,
        shard_plan,
        second_dir,
        fixture_id=batch.SYNTHETIC_FIXTURE_ID,
        max_synthetic_tasks=2,
    )
    first_logical_fit = first["manifest"]["ordered_attempted_logical_fit_ids"][0]
    failed_retry = batch.run_synthetic_batch(
        frozen_plan_dir,
        shard_plan,
        failed_retry_dir,
        fixture_id=batch.SYNTHETIC_FIXTURE_ID,
        max_synthetic_tasks=1,
        max_attempts_per_logical_fit=2,
        failure_injection=batch.SyntheticFailureInjection(first_logical_fit),
    )
    return {
        "root": root,
        "first_dir": first_dir,
        "second_dir": second_dir,
        "failed_retry_dir": failed_retry_dir,
        "first": first,
        "second": second,
        "failed_retry": failed_retry,
    }


def _read_tasks(path: Path):
    with (path / INNER_TASKS_FILE).open("r", encoding="utf-8") as handle:
        for line in handle:
            yield json.loads(line)


def _relative_file_bytes(root: Path) -> dict[str, bytes]:
    return {
        path.relative_to(root).as_posix(): path.read_bytes()
        for path in root.rglob("*")
        if path.is_file()
    }


def test_static_shard_parameter_bounds_and_exact_modulo_rule():
    assert batch.selected_outer_partition_ordinals(1, 0) == list(range(90))
    assert batch.selected_outer_partition_ordinals(10, 3) == list(range(3, 90, 10))
    for values in ((0, 0), (11, 0), (2, -1), (2, 2), (True, 0), (2, True)):
        with pytest.raises(batch.CanonicalBatchError):
            batch.selected_outer_partition_ordinals(*values)


def test_n1_through_n10_coverage_is_complete_disjoint_and_zero_compute(
    frozen_plan_dir,
):
    audit = batch.audit_static_shard_coverage(frozen_plan_dir)
    assert audit["total_outer_partitions"] == 90
    assert audit["total_inner_logical_fits"] == 54000
    assert audit["outer_refit_slots"] == 270
    assert audit["executable_outer_refits"] == 0
    assert [item["total_shards"] for item in audit["audits"]] == list(range(1, 11))
    for item in audit["audits"]:
        assert item["outer_partition_union_count"] == 90
        assert item["logical_fit_union_count"] == 54000
        assert item["duplicate_outer_partition_count"] == 0
        assert item["duplicate_logical_fit_count"] == 0
        assert sum(shard["outer_partition_count"] for shard in item["shards"]) == 90
        assert sum(shard["logical_fit_count"] for shard in item["shards"]) == 54000
        for shard in item["shards"]:
            assert all(
                ordinal % item["total_shards"] == shard["shard_index"]
                for ordinal in shard["outer_partition_ordinals"]
            )
    n1, n2, *_, n10 = audit["audits"]
    assert [(item["outer_partition_count"], item["logical_fit_count"]) for item in n1["shards"]] == [
        (90, 54000)
    ]
    assert [(item["outer_partition_count"], item["logical_fit_count"]) for item in n2["shards"]] == [
        (45, 27000),
        (45, 27000),
    ]
    assert [(item["outer_partition_count"], item["logical_fit_count"]) for item in n10["shards"]] == [
        (9, 5400)
    ] * 10


@pytest.mark.parametrize(("total_shards", "shard_index"), [(1, 0), (2, 1), (10, 0)])
def test_shard_plan_regeneration_is_byte_identical(
    frozen_plan_dir, total_shards, shard_index
):
    first = batch.build_shard_plan(
        frozen_plan_dir, total_shards=total_shards, shard_index=shard_index
    )
    second = batch.build_shard_plan(
        frozen_plan_dir, total_shards=total_shards, shard_index=shard_index
    )
    assert first == second
    assert batch._canonical_bytes(first) == batch._canonical_bytes(second)
    assert batch.validate_shard_plan(first, frozen_plan_dir) == first
    assert first["selected_logical_fit_count"] == sum(
        1
        for task in _read_tasks(frozen_plan_dir)
        if task["outer_partition_ordinal"] % total_shards == shard_index
    )


def test_shard_plan_schema_bindings_and_no_operational_contamination(shard_plan):
    assert shard_plan["execution_class"] == "SYNTHETIC_VALIDATION"
    assert shard_plan["selection_rule"] == batch.SELECTION_RULE
    assert shard_plan["selected_outer_partition_count"] == 9
    assert shard_plan["selected_logical_fit_count"] == 5400
    assert shard_plan["task_count_invariants"] == {
        "total_inner_logical_fits": 54000,
        "total_outer_partitions": 90,
        "outer_refit_slots": 270,
        "executable_outer_refits": 0,
    }
    assert shard_plan["task_plan_binding"] == frozen_p7c7b2_task_plan_binding()
    assert shard_plan["single_inner_runner"] == {
        "runner_id": "creditrep-p7-canonical-single-inner-runner",
        "runner_version": 2,
        "result_schema_version": 2,
        "runner_baseline_commit": batch.SINGLE_INNER_RUNNER_BASELINE_COMMIT,
        "implementation_status": "P7C.7C.3A_IMPLEMENTATION_UNDER_REVIEW",
    }
    serialized = canonical_json(shard_plan)
    assert all(
        forbidden not in serialized
        for forbidden in ("hostname", "worker_id", "vm_id", "pid", "timestamp", "dataset_path")
    )


def test_shard_selection_does_not_mutate_task_identity_or_seeds(
    frozen_plan_dir, shard_plan
):
    original = next(_read_tasks(frozen_plan_dir))
    before = deepcopy(original)
    batch.validate_shard_plan(shard_plan, frozen_plan_dir)
    after = next(_read_tasks(frozen_plan_dir))
    assert original == before == after
    assert original["logical_fit_id"] == after["logical_fit_id"]
    assert original["scientific_seed_bundle"] == after["scientific_seed_bundle"]


def test_shard_plan_tampering_and_create_only_output_fail_closed(
    tmp_path, frozen_plan_dir, shard_plan
):
    path = tmp_path / "nested" / "shard.json"
    assert batch.write_shard_plan(shard_plan, path) == path
    assert batch.load_shard_plan(path, frozen_plan_dir) == shard_plan
    with pytest.raises(batch.CanonicalBatchError, match="collision"):
        batch.write_shard_plan(shard_plan, path)
    changed = deepcopy(shard_plan)
    changed["selected_logical_fit_count"] -= 1
    changed["shard_plan_digest"] = batch._record_digest(changed, "shard_plan_digest")
    with pytest.raises(batch.CanonicalBatchError):
        batch.validate_shard_plan(changed, frozen_plan_dir)


def test_old_and_tampered_task_plans_fail_closed(tmp_path, frozen_plan_dir, monkeypatch):
    old_validation = batch.frozen_plan_validation_record()
    old_validation["scientific_content_digest"] = (
        "c9cce396fc9ad391be36bd94f0ecacfeb3569ac4b65f8676f94d6a20e61a6c40"
    )
    old_validation["bundle_digest"] = (
        "5e2d5c91bad2f5380bdce516ac7c50db5d076489131c9f9f0b92266119dcd546"
    )
    monkeypatch.setattr(batch, "validate_plan", lambda *args, **kwargs: old_validation)
    with pytest.raises(batch.CanonicalBatchError, match="P7C.7B.2 v2"):
        batch._validate_frozen_plan(frozen_plan_dir, repo_root=None)

    monkeypatch.undo()
    tampered = tmp_path / "tampered-plan"
    shutil.copytree(frozen_plan_dir, tampered)
    inner_tasks = tampered / INNER_TASKS_FILE
    inner_tasks.write_bytes(inner_tasks.read_bytes().replace(b'"mlp_1"', b'"mlp_X"', 1))
    with pytest.raises(batch.CanonicalBatchError, match="frozen task plan validation failed"):
        batch.build_shard_plan(tampered, total_shards=1, shard_index=0)


def test_output_path_rejects_existing_symlink_component(tmp_path, shard_plan):
    real = tmp_path / "real"
    real.mkdir()
    link = tmp_path / "link"
    try:
        link.symlink_to(real, target_is_directory=True)
    except OSError:
        pytest.skip("symlink creation is unavailable on this platform")
    with pytest.raises(batch.CanonicalBatchError, match="symlink"):
        batch.write_shard_plan(shard_plan, link / "shard.json")


def test_batch_manifest_is_deterministic_bounded_and_non_scientific(
    batch_outputs,
):
    manifest = batch_outputs["first"]["manifest"]
    assert manifest["batch_state"] == "PREPARED"
    assert manifest["execution_class"] == "SYNTHETIC_VALIDATION"
    assert manifest["max_synthetic_tasks"] == 2
    assert manifest["max_attempts_per_logical_fit"] == 1
    assert manifest["in_flight"] == 1
    assert manifest["retry_policy"] == batch.RETRY_POLICY
    assert manifest["resume_policy"] == batch.RESUME_POLICY
    assert manifest["scientifically_accepted"] is False
    assert manifest["not_attempted_due_to_synthetic_cap"] == 5398


def test_attempt_identity_and_layout_are_deterministic(batch_outputs):
    output = batch_outputs["first_dir"]
    validated = batch_outputs["first"]
    for logical_fit_id in validated["manifest"]["ordered_attempted_logical_fit_ids"]:
        attempt_dir = output / "attempts" / logical_fit_id / "attempt-0001"
        assert set(path.name for path in attempt_dir.iterdir()) == {
            "attempt.json",
            "result.json",
        }
        attempt = json.loads((attempt_dir / "attempt.json").read_text(encoding="utf-8"))
        assert attempt["attempt_number"] == 1
        assert attempt["logical_fit_id"] == logical_fit_id
        assert attempt["resume_state_restored"] is False
        assert attempt["terminal_status"] == "SUCCESS"
        assert attempt["scientifically_accepted"] is False


def test_receipt_counts_success_without_claiming_acceptance(batch_outputs):
    receipt = batch_outputs["first"]["receipt"]
    assert receipt["batch_state"] == "COMPLETED"
    assert receipt["terminal_batch_classification"] == (
        "COMPLETED_SYNTHETIC_BOUNDED_SUCCESS"
    )
    assert receipt["counts"] == {
        "shard_selected": 5400,
        "bounded_selected": 2,
        "logical_fits_attempted": 2,
        "logical_fits_succeeded": 2,
        "logical_fits_failed": 0,
        "logical_fits_retried": 0,
        "attempts_total": 2,
        "attempts_succeeded": 2,
        "attempts_failed": 0,
        "not_attempted_due_to_synthetic_cap": 5398,
    }
    assert receipt["scientifically_accepted"] is False


def test_independent_same_runtime_batch_replay_is_byte_identical(batch_outputs):
    assert batch_outputs["first"] == batch_outputs["second"]
    assert _relative_file_bytes(batch_outputs["first_dir"]) == _relative_file_bytes(
        batch_outputs["second_dir"]
    )


def test_failure_is_preserved_and_attempt_two_is_fresh(batch_outputs):
    validated = batch_outputs["failed_retry"]
    output = batch_outputs["failed_retry_dir"]
    summary = validated["receipt"]["logical_fit_summaries"][0]
    assert summary["attempt_count"] == 2
    assert [item["terminal_status"] for item in summary["attempts"]] == [
        "RUNTIME_FAILURE",
        "SUCCESS",
    ]
    first_dir = output / "attempts" / summary["logical_fit_id"] / "attempt-0001"
    second_dir = output / "attempts" / summary["logical_fit_id"] / "attempt-0002"
    first_before = _relative_file_bytes(first_dir)
    assert set(first_before) == {"attempt.json", "error.json"}
    assert set(path.name for path in second_dir.iterdir()) == {"attempt.json", "result.json"}
    first_attempt = json.loads((first_dir / "attempt.json").read_text(encoding="utf-8"))
    second_attempt = json.loads((second_dir / "attempt.json").read_text(encoding="utf-8"))
    assert first_attempt["logical_fit_id"] == second_attempt["logical_fit_id"]
    assert first_attempt["scientific_seed_bundle"] == second_attempt["scientific_seed_bundle"]
    assert first_attempt["attempt_id"] != second_attempt["attempt_id"]
    assert first_attempt["resume_state_restored"] is False
    assert second_attempt["resume_state_restored"] is False
    assert _relative_file_bytes(first_dir) == first_before


def test_fresh_retry_result_matches_independent_fresh_single_inner_result(batch_outputs):
    normal_summary = batch_outputs["first"]["receipt"]["logical_fit_summaries"][0]
    retry_summary = batch_outputs["failed_retry"]["receipt"]["logical_fit_summaries"][0]
    assert normal_summary["logical_fit_id"] == retry_summary["logical_fit_id"]
    assert normal_summary["attempts"][0]["single_inner_result_digest"] == (
        retry_summary["attempts"][1]["single_inner_result_digest"]
    )
    retry_result = load_inner_result(
        batch_outputs["failed_retry_dir"]
        / "attempts"
        / retry_summary["logical_fit_id"]
        / "attempt-0002"
        / "result.json"
    )
    assert retry_result["execution_class"] == "SYNTHETIC_VALIDATION"
    assert retry_result["schema_version"] == 2
    assert retry_result["publishable"] is False
    assert retry_result["data_roles"]["membership_source"] == "synthetic_validation"
    assert retry_result["candidate_scoring"]["metric"]["metric_id"] == "roc_auc"


def test_batch_reentry_and_attempt_reuse_are_rejected(
    frozen_plan_dir, shard_plan, batch_outputs
):
    with pytest.raises(batch.CanonicalBatchError, match="reuse"):
        batch.run_synthetic_batch(
            frozen_plan_dir,
            shard_plan,
            batch_outputs["first_dir"],
            fixture_id=batch.SYNTHETIC_FIXTURE_ID,
            max_synthetic_tasks=1,
        )


@pytest.mark.parametrize(
    "change",
    [
        lambda root: (root / "batch-manifest.json").write_bytes(b"{}\n"),
        lambda root: (root / "batch-receipt.json").write_bytes(b"{}\n"),
        lambda root: (root / "checksums.json").write_bytes(b"{}\n"),
        lambda root: (root / "unknown.json").write_bytes(b"{}\n"),
    ],
)
def test_manifest_receipt_checksum_and_unknown_file_tampering_fail_closed(
    tmp_path, frozen_plan_dir, batch_outputs, change
):
    copied = tmp_path / "copied"
    shutil.copytree(batch_outputs["first_dir"], copied)
    change(copied)
    with pytest.raises(batch.CanonicalBatchError):
        batch.validate_batch(copied, frozen_plan_dir)


def test_result_tampering_is_detected_by_inner_and_batch_integrity(
    tmp_path, frozen_plan_dir, batch_outputs
):
    copied = tmp_path / "copied"
    shutil.copytree(batch_outputs["first_dir"], copied)
    result = next(copied.glob("attempts/*/attempt-0001/result.json"))
    raw = bytearray(result.read_bytes())
    raw[len(raw) // 2] ^= 1
    result.write_bytes(raw)
    with pytest.raises(batch.CanonicalBatchError):
        batch.validate_batch(copied, frozen_plan_dir)


def test_synthetic_task_and_attempt_guards_fail_closed(frozen_plan_dir, shard_plan, tmp_path):
    for maximum in (0, 7, True):
        with pytest.raises(batch.CanonicalBatchError):
            batch.run_synthetic_batch(
                frozen_plan_dir,
                shard_plan,
                tmp_path / f"invalid-{maximum}",
                fixture_id=batch.SYNTHETIC_FIXTURE_ID,
                max_synthetic_tasks=maximum,
            )
    with pytest.raises(batch.CanonicalBatchError, match="fixture"):
        batch.run_synthetic_batch(
            frozen_plan_dir,
            shard_plan,
            tmp_path / "wrong-fixture",
            fixture_id="real-dataset",
            max_synthetic_tasks=1,
        )
    with pytest.raises(batch.CanonicalBatchError, match="attempts"):
        batch.run_synthetic_batch(
            frozen_plan_dir,
            shard_plan,
            tmp_path / "attempts-three",
            fixture_id=batch.SYNTHETIC_FIXTURE_ID,
            max_synthetic_tasks=1,
            max_attempts_per_logical_fit=3,
        )


def test_failure_injection_is_typed_library_only_and_synthetic(frozen_plan_dir, shard_plan):
    task_id = next(_read_tasks(frozen_plan_dir))["logical_fit_id"]
    with pytest.raises(batch.CanonicalBatchError, match="failure injection"):
        batch._validate_failure_injection(
            batch.SyntheticFailureInjection(task_id, terminal_status="SUCCESS"),
            [task_id],
        )
    parser = batch._build_parser()
    run_parser = parser._subparsers._group_actions[0].choices["run-synthetic-batch"]
    assert all("inject" not in action.dest for action in run_parser._actions)


def test_cli_has_no_real_data_production_parallel_or_resume_surface(tmp_path):
    parser = batch._build_parser()
    commands = parser._subparsers._group_actions[0].choices
    assert set(commands) == {
        "generate-shard-plan",
        "validate-shard-plan",
        "run-synthetic-batch",
        "validate-batch",
        "summary",
    }
    for forbidden in ("run-canonical-batch", "run-real-shard", "run-plan", "submit", "resume"):
        with pytest.raises(SystemExit):
            parser.parse_args([forbidden])
    with pytest.raises(SystemExit):
        parser.parse_args(
            [
                "run-synthetic-batch",
                "--plan-dir",
                str(tmp_path),
                "--shard-plan",
                str(tmp_path / "shard.json"),
                "--fixture-id",
                batch.SYNTHETIC_FIXTURE_ID,
                "--max-synthetic-tasks",
                "1",
                "--output-dir",
                str(tmp_path / "batch"),
                "--dataset-path",
                str(tmp_path / "real.csv"),
            ]
        )


def test_no_artifacts_or_cwd_dependency(
    tmp_path, monkeypatch, frozen_plan_dir, batch_outputs
):
    isolated = tmp_path / "isolated"
    isolated.mkdir()
    monkeypatch.chdir(isolated)
    validated = batch.validate_batch(batch_outputs["first_dir"], frozen_plan_dir)
    assert validated["valid"] is True
    assert not (isolated / "artifacts").exists()
    assert not (isolated / "secure").exists()


def test_closed_state_outcome_retry_and_concurrency_vocabulary():
    assert batch.BATCH_STATES == {"PREPARED", "RUNNING", "COMPLETED"}
    assert batch.ATTEMPT_OUTCOMES == {
        "SUCCESS",
        "INVALID_INPUT",
        "DETERMINISTIC_SCIENTIFIC_FAILURE",
        "RUNTIME_FAILURE",
        "SYNTHETIC_INTERRUPTED",
    }
    assert batch.RETRY_POLICY == "FRESH_RETRY_FROM_LOGICAL_FIT_BOUNDARY"
    assert batch.RESUME_POLICY == "CANONICAL_RESUME_NOT_YET_PROVEN"
    assert not hasattr(batch, "resume_batch")
    assert not hasattr(batch, "ThreadPoolExecutor")
    assert not hasattr(batch, "ProcessPoolExecutor")
