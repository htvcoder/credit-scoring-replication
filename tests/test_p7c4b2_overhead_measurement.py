from copy import deepcopy
from datetime import UTC, datetime, timedelta
import json
import subprocess

import pytest
from creditrep.datasets.registry import find_repo_root
from creditrep.protocols import p7c4b2d
from pathlib import Path

_REAL_NORMALIZE_TARGET_OUTPUT = p7c4b2d.normalize_target_output


@pytest.fixture(autouse=True)
def _isolated_output_namespace(monkeypatch):
    monkeypatch.setattr(
        p7c4b2d, "normalize_target_output",
        lambda namespace, _root: str(Path(namespace).resolve()),
    )

from creditrep.protocols.p7c4b2_overhead_measurement import (
    APPROVAL, EVENT_KINDS, RESOURCE_POLICY, MeasurementError, build_plan,
    digest, validate_plan,
)
from creditrep.experiments.p7c4b2_overhead_measurement import (
    create_authorization, create_environment, create_proposal, resume, run,
    validate_run,
)
from creditrep.experiments import p7c4b2_overhead_measurement as measurement_runner
from creditrep.experiments.p7c4b2c_cli import main as b2c_main
from creditrep.experiments import p7c4b2b_preflight, p7c4b2c_preflight


def _controls(tmp_path, mode="cpu_parallel_2"):
    root = find_repo_root()
    head = subprocess.run(["git", "-c", f"safe.directory={root.as_posix()}", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, check=True).stdout.strip()
    plan = build_plan(source_git_commit=head, scientific_plan_digest="b" * 64, selected_mode=mode)
    output = tmp_path / "overhead-run"
    machine = {"provider": "test-provider", "region": "test-region", "instance_type": "test-small", "machine_id": "target", "hourly_price": 1.0, "currency": "USD", "platform_digest": "c" * 64}
    environment = create_environment(plan, output_directory=output, machine_identity=machine)
    proposal = create_proposal(plan, environment)
    now = datetime.now(UTC)
    authorization = create_authorization(plan, environment, proposal, approval=APPROVAL, created_utc=now.isoformat(), expires_utc=(now + timedelta(hours=1)).isoformat())
    return plan, environment, proposal, authorization, output


def test_plan_is_deterministic_closed_and_bounded():
    first = build_plan(source_git_commit="a" * 40, scientific_plan_digest="b" * 64, selected_mode="cpu_parallel_1")
    assert first == build_plan(source_git_commit="a" * 40, scientific_plan_digest="b" * 64, selected_mode="cpu_parallel_1")
    assert len(first["tasks"]) == RESOURCE_POLICY["maximum_task_count"] == 6
    assert {x["event_kind"] for x in first["tasks"]} == set(EVENT_KINDS)
    assert sum(x["classification"] == "warmup" for x in first["tasks"]) == 2
    assert len({x["task_id"] for x in first["tasks"]}) == 6
    changed = deepcopy(first); changed["tasks"].append(changed["tasks"][0])
    with pytest.raises(MeasurementError): validate_plan(changed)


def test_production_replays_are_distinct_and_never_select_fit_primitives(monkeypatch):
    monkeypatch.setattr(p7c4b2b_preflight, "actual_fit_adapter", lambda *_: (_ for _ in ()).throw(AssertionError("fit invoked")))
    monkeypatch.setattr(p7c4b2c_preflight, "canonical_outer_refit", lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("refit invoked")))
    inner = p7c4b2b_preflight.replay_inner_orchestration_without_fit({"event_kind": "inner_fit_overhead"})
    outer = p7c4b2c_preflight.replay_outer_orchestration_without_refit({"event_kind": "outer_refit_overhead", "task_id": "a" * 64})
    assert inner["replacement_method"] != outer["replacement_method"]
    for value in (inner, outer):
        assert value["orchestration_started_monotonic"] <= value["primitive_started_monotonic"]
        assert value["primitive_started_monotonic"] == value["primitive_completed_monotonic"]
        assert value["primitive_completed_monotonic"] <= value["orchestration_completed_monotonic"]


def test_normal_scientific_workload_mapping_cannot_select_overhead_replay():
    assert p7c4b2c_preflight._workload_for_execution_class("target_preflight") is p7c4b2c_preflight.canonical_outer_refit
    with pytest.raises(Exception, match="unsupported_execution_class"):
        p7c4b2c_preflight._workload_for_execution_class("target_overhead_measurement")


@pytest.mark.parametrize(
    "field,value,reason",
    [("per_task_timeout_seconds", 0, "task_timeout"), ("aggregate_rss_limit_bytes", 1, "rss_limit")],
)
def test_supervisor_enforces_timeout_and_process_tree_rss(monkeypatch, field, value, reason):
    task = build_plan(source_git_commit="a" * 40, scientific_plan_digest="b" * 64, selected_mode="cpu_parallel_1")["tasks"][0]
    manifest = {"run_id": "bounded", "implementation_git_commit": "a" * 40, "plan_digest": "b" * 64, "environment_digest": "c" * 64, "authorization_digest": "d" * 64}
    monkeypatch.setitem(measurement_runner.RESOURCE_POLICY, field, value)
    with pytest.raises(MeasurementError, match=reason):
        measurement_runner._supervised_measure(task, manifest)


def test_runtime_exhaustion_and_failed_task_prevent_acceptance(tmp_path, monkeypatch):
    plan, environment, proposal, authorization, output = _controls(tmp_path)
    ticks = iter((0.0, 181.0))
    real_perf_counter = measurement_runner.time.perf_counter
    monkeypatch.setattr(measurement_runner.time, "perf_counter", lambda: next(ticks))
    with pytest.raises(MeasurementError, match="runtime_budget"):
        run(plan, environment, proposal, authorization, output)
    assert not (output / "COMPLETED.json").exists()

    monkeypatch.setattr(measurement_runner.time, "perf_counter", real_perf_counter)
    plan, environment, proposal, authorization, second = _controls(tmp_path / "failed")
    monkeypatch.setattr(measurement_runner, "_supervised_measure", lambda *_: (_ for _ in ()).throw(MeasurementError("forced_failure")))
    with pytest.raises(MeasurementError, match="forced_failure"):
        run(plan, environment, proposal, authorization, second)
    assert len(list((second / "failures").glob("*.json"))) == 1
    assert not (second / "COMPLETED.json").exists()


def test_valid_run_is_validator_derived_and_resume_forbidden(tmp_path):
    controls = _controls(tmp_path)
    report = run(*controls[:4], controls[4])
    assert report["valid"] is True
    assert report["coverage"]["measured_event_counts"] == {kind: 2 for kind in EVENT_KINDS}
    assert validate_run(controls[4]) == report
    with pytest.raises(MeasurementError, match="resume_forbidden"): resume(controls[4])
    with pytest.raises(MeasurementError, match="output_collision"): run(*controls[:4], controls[4])


@pytest.mark.parametrize("case", ["missing", "identity", "timing", "marker", "digest", "unexpected"])
def test_validator_fails_closed_on_run_evidence_mutation(tmp_path, case):
    plan, environment, proposal, authorization, output = _controls(tmp_path)
    run(plan, environment, proposal, authorization, output)
    task = plan["tasks"][1]; sample = output / "samples" / task["task_id"]
    if case == "missing":
        (sample / "result.json").unlink()
    elif case == "unexpected":
        extra = output / "samples" / ("f" * 64); extra.mkdir(); (extra / "result.json").write_text("{}")
    elif case == "marker":
        (sample / "COMPLETED.json").write_text("{}")
    else:
        record = json.loads((sample / "result.json").read_text())
        if case == "identity": record["selected_mode"] = "cpu_parallel_1"
        elif case == "timing": record["clean_overhead_seconds"] = -1.0
        else: record["record_digest"] = "0" * 64
        (sample / "result.json").write_text(json.dumps(record))
    with pytest.raises((MeasurementError, FileNotFoundError)):
        validate_run(output)


def test_wrong_approval_and_control_tampering_fail_before_output(tmp_path):
    plan, environment, proposal, authorization, output = _controls(tmp_path)
    bad = deepcopy(authorization); bad["operator_approval"] = "WRONG"; bad["authorization_digest"] = digest(bad, "authorization_digest")
    with pytest.raises(MeasurementError): run(plan, environment, proposal, bad, output)
    assert not output.exists()


def test_b2d_namespace_and_control_validation_fail_closed(tmp_path):
    root = tmp_path / "repo"; (root / "artifacts").mkdir(parents=True)
    accepted = _REAL_NORMALIZE_TARGET_OUTPUT(root / "artifacts" / "overhead-run", root)
    assert accepted == str((root / "artifacts" / "overhead-run").resolve())
    with pytest.raises(Exception, match="unsafe_output_namespace"):
        _REAL_NORMALIZE_TARGET_OUTPUT(root / "outside", root)

    plan, environment, proposal, authorization, _output = _controls(tmp_path / "controls")
    changed = deepcopy(authorization); changed["selected_mode"] = "cpu_parallel_1"
    changed["authorization_digest"] = digest(changed, "authorization_digest")
    report = p7c4b2d.validate_overhead_measurement_controls(
        environment, proposal, changed, plan, require_live_git=False
    )
    assert report["valid"] is False
    assert "measurement_control_identity_mismatch" in report["reason_codes"]

    expired = deepcopy(authorization)
    now = datetime.now(UTC)
    expired["created_utc"] = (now - timedelta(hours=2)).isoformat()
    expired["expires_utc"] = (now - timedelta(hours=1)).isoformat()
    expired["authorization_digest"] = digest(expired, "authorization_digest")
    assert p7c4b2d.validate_overhead_measurement_controls(
        environment, proposal, expired, plan, require_live_git=False,
        require_current=True,
    )["valid"] is False


def test_cli_plan_controls_run_validate_atomic_and_collision(tmp_path):
    controls = tmp_path / "controls"; run_dir = tmp_path / "target-overhead-run"
    plan = controls / "plan.json"; environment = controls / "environment.json"
    proposal = controls / "proposal.json"; authorization = controls / "authorization.json"
    assert b2c_main(["create-overhead-measurement-plan", "--selected-mode", "cpu_parallel_2", "--output", str(plan)]) == 0
    assert b2c_main(["create-overhead-target-environment", "--measurement-plan", str(plan), "--run-dir", str(run_dir), "--provider", "test-provider", "--region", "test-region", "--instance-type", "test-small", "--machine-id", "target", "--hourly-price", "1.0", "--currency", "USD", "--output", str(environment)]) == 0
    assert b2c_main(["create-overhead-authorization-proposal", "--measurement-plan", str(plan), "--target-environment", str(environment), "--output", str(proposal)]) == 0
    now = datetime.now(UTC)
    args = ["create-overhead-effective-authorization", "--measurement-plan", str(plan), "--target-environment", str(environment), "--authorization-proposal", str(proposal), "--operator-approval", APPROVAL, "--created-utc", now.isoformat(), "--expires-utc", (now + timedelta(hours=1)).isoformat(), "--output", str(authorization)]
    assert b2c_main(args) == 0
    assert b2c_main(["run-overhead-measurement", "--measurement-plan", str(plan), "--target-environment", str(environment), "--authorization-proposal", str(proposal), "--effective-authorization", str(authorization), "--output", str(run_dir)]) == 0
    assert b2c_main(["validate-overhead-measurement", "--overhead-measurement-run", str(run_dir)]) == 0
    assert b2c_main(["create-overhead-measurement-plan", "--selected-mode", "cpu_parallel_2", "--output", str(plan)]) != 0
