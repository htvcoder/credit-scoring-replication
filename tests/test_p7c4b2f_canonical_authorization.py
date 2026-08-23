"""Zero-compute tests for the canonical execution approval boundary."""
from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import subprocess

import pytest

from creditrep.protocols.p7c4b2b import DATASET_FINGERPRINTS, SCIENTIFIC_DIGEST, machine_profile_digest, proposed_execution_plan
from creditrep.protocols.p7c4b2f_canonical_authorization import APPROVAL_PHRASE
from creditrep.experiments.p7c4b2f_canonical_authorization_cli import main


ROOT = Path(__file__).resolve().parents[1]
CONTROL_PLANE_COMMIT = subprocess.check_output(
    ["git", "-c", f"safe.directory={ROOT.as_posix()}", "rev-parse", "HEAD"],
    cwd=ROOT,
    text=True,
).strip()
RC = "a" * 40


def _write(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value), encoding="utf-8")


def _read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _profile() -> dict:
    value = {
        "schema_version": 1, "machine_role": "intended_single_vm_target", "machine_id": "fixture-machine",
        "cloud_provider": "fixture-provider", "instance_type": "fixture-type", "os": "fixture",
        "cpu_model": "fixture", "physical_cores": 2, "logical_cores": 2,
        "ram_total_bytes": 32 * 1024**3, "disk_free_bytes": 32 * 1024**3,
        "python_executable": "python", "python_version": "3.11", "dependency_fingerprint": "b" * 64,
        "git_commit": RC, "scientific_manifest_digest": SCIENTIFIC_DIGEST, "dataset_fingerprints": DATASET_FINGERPRINTS,
        "worker_limit": 2, "threads_per_worker": 2, "utc_captured": "2026-08-20T00:00:00Z",
    }
    value["profile_digest"] = machine_profile_digest(value)
    return value


def _plan() -> dict:
    runtime = {"status": "complete_total_elapsed_supported", "point": 3600.0, "lower": 3500.0, "upper": 3700.0}
    cost = {"currency": "USD", "point": 1.0, "lower": 0.9, "upper": 1.1, "price_per_hour": 1.0, "vm_count": 1, "billing_unit": "hour", "pricing_timestamp": "2026-08-20T00:00:00Z", "source": "fixture"}
    binding = {
        "combined_projection_digest": "c" * 64, "locked_plan_digest": "d" * 64,
        "scientific_manifest_digest": SCIENTIFIC_DIGEST, "source_evidence_digest": "e" * 64,
        "source_artifact_hashes": ["f" * 64], "inner_projection_source_evidence_digest": "1" * 64,
        "overhead_mapping_digest": "2" * 64, "overhead_measurement_digest": "3" * 64,
        "price_input_digest": "4" * 64, "source_git_commits": [RC], "selected_mode": "cpu_parallel_2",
        "runtime_range": runtime, "cost_range": cost,
    }
    return proposed_execution_plan(git_commit="", preflight_plan_digest=binding["locked_plan_digest"], evidence_digest=binding["source_evidence_digest"], mode="cpu_parallel_2", runtime_range=runtime, ram={"status": "machine_profile_required_for_execution_authorization"}, cost=cost, execution_projection_binding=binding)


def _args(command: str, plan: Path, profile: Path, proposal: Path | None = None, authorization: Path | None = None) -> list[str]:
    args = [command, "--execution-plan", str(plan), "--machine-profile", str(profile), "--approved-execution-rc", RC]
    if proposal is not None:
        args += ["--proposal", str(proposal)]
    if authorization is not None:
        args += ["--authorization", str(authorization)]
    return args


def test_zero_compute_cli_approval_and_launch_path(tmp_path):
    assert RC != CONTROL_PLANE_COMMIT
    plan_path, profile_path = tmp_path / "plan.json", tmp_path / "profile.json"
    proposal, authorization, launch = tmp_path / "proposal.json", tmp_path / "authorization.json", tmp_path / "launch.json"
    _write(plan_path, _plan()); _write(profile_path, _profile())
    assert main(_args("render-approval-proposal", plan_path, profile_path) + ["--created-at", "2026-08-21T00:00:00Z", "--output", str(proposal)]) == 0
    assert main(_args("validate-approval-proposal", plan_path, profile_path, proposal)) == 0
    assert main(_args("create-effective-authorization", plan_path, profile_path, proposal) + ["--approver", "TEST_OPERATOR", "--operator-approval", APPROVAL_PHRASE, "--approved-at", "2026-08-21T00:00:00Z", "--created-at", "2026-08-21T00:01:00Z", "--expires-at", "2099-08-21T00:00:00Z", "--output", str(authorization)]) == 0
    output = tmp_path / "fresh-output"
    assert main(_args("validate-effective-authorization", plan_path, profile_path, proposal, authorization)) == 0
    assert main(_args("inspect-execution-guard", plan_path, profile_path, proposal, authorization) + ["--mode", "cpu_parallel_2", "--output-directory", str(output)]) == 0
    launch_args = _args("prepare-launch-record", plan_path, profile_path, proposal, authorization) + ["--mode", "cpu_parallel_2", "--argv-json", '["canonical-dispatcher-not-implemented"]', "--python-executable", str(tmp_path / "python"), "--working-directory", str(tmp_path), "--output-directory", str(output), "--log-path", str(tmp_path / "log.txt"), "--unit-identity", "p7-canonical-fixture", "--operator-identity", "TEST_OPERATOR", "--created-at", "2026-08-21T00:02:00Z", "--output", str(launch)]
    assert main(launch_args) == 0
    assert main(_args("validate-launch-record", plan_path, profile_path, proposal, authorization) + ["--output", str(launch)]) == 0
    assert not output.exists()


def test_negative_matrix_fails_closed(tmp_path):
    plan_path, profile_path = tmp_path / "plan.json", tmp_path / "profile.json"
    proposal, authorization = tmp_path / "proposal.json", tmp_path / "authorization.json"
    plan, profile = _plan(), _profile(); _write(plan_path, plan); _write(profile_path, profile)
    assert main(_args("render-approval-proposal", plan_path, profile_path) + ["--created-at", "2026-08-21T00:00:00Z", "--output", str(proposal)]) == 0
    common = _args("create-effective-authorization", plan_path, profile_path, proposal) + ["--approver", "TEST_OPERATOR", "--operator-approval", APPROVAL_PHRASE, "--approved-at", "2026-08-21T00:00:00Z", "--created-at", "2026-08-21T00:01:00Z", "--expires-at", "2099-08-21T00:00:00Z", "--output", str(authorization)]
    assert main(common[:-2] + ["--operator-approval", "wrong"] + common[-2:]) != 0
    assert main(common) == 0
    tampered = deepcopy(plan); tampered["runtime_range"]["point"] += 1; _write(plan_path, tampered)
    assert main(_args("validate-effective-authorization", plan_path, profile_path, proposal, authorization)) != 0
    _write(plan_path, plan)
    bad_profile = deepcopy(profile); bad_profile["ram_total_bytes"] = 0; bad_profile["profile_digest"] = machine_profile_digest(bad_profile); _write(profile_path, bad_profile)
    assert main(_args("inspect-execution-guard", plan_path, profile_path, proposal, authorization) + ["--mode", "cpu_parallel_1"]) != 0
    _write(profile_path, profile)
    schema1 = deepcopy(plan); schema1["schema_version"] = 1; _write(plan_path, schema1)
    assert main(_args("render-approval-proposal", plan_path, profile_path) + ["--created-at", "2026-08-21T00:00:00Z"]) != 0


def test_approval_expiry_future_rc_and_launch_replay_fail_closed(tmp_path):
    plan_path, profile_path = tmp_path / "plan.json", tmp_path / "profile.json"
    proposal, authorization, launch = tmp_path / "proposal.json", tmp_path / "authorization.json", tmp_path / "launch.json"
    _write(plan_path, _plan()); _write(profile_path, _profile())
    assert main(_args("render-approval-proposal", plan_path, profile_path) + ["--created-at", "2026-08-21T00:00:00Z", "--output", str(proposal)]) == 0
    base = _args("create-effective-authorization", plan_path, profile_path, proposal)
    invalid = base + ["--approver", "", "--operator-approval", APPROVAL_PHRASE, "--approved-at", "2026-08-21T00:00:00Z", "--created-at", "2099-08-21T00:00:00Z", "--expires-at", "2100-08-21T00:00:00Z"]
    assert main(invalid) != 0
    assert main(base + ["--approver", "TEST_OPERATOR", "--operator-approval", APPROVAL_PHRASE, "--approved-at", "2026-08-21T00:00:00Z", "--created-at", "2026-08-21T00:01:00Z", "--expires-at", "2099-08-21T00:00:00Z", "--output", str(authorization)]) == 0
    assert main(_args("validate-effective-authorization", plan_path, profile_path, proposal, authorization) + ["--approved-execution-rc", "b" * 40]) != 0
    output = tmp_path / "fresh-output"
    command = _args("prepare-launch-record", plan_path, profile_path, proposal, authorization) + ["--mode", "cpu_parallel_2", "--argv-json", '["canonical-dispatcher-not-implemented"]', "--python-executable", str(tmp_path / "python"), "--working-directory", str(tmp_path), "--output-directory", str(output), "--log-path", str(tmp_path / "log.txt"), "--unit-identity", "unit", "--operator-identity", "TEST_OPERATOR", "--created-at", "2026-08-21T00:02:00Z", "--output", str(launch)]
    assert main(command) == 0
    assert main(command) != 0
    output.mkdir()
    assert main(_args("inspect-execution-guard", plan_path, profile_path, proposal, authorization) + ["--mode", "cpu_parallel_2", "--output-directory", str(output)]) != 0


def test_explicit_missing_fields_and_foreign_controls_fail_closed(tmp_path):
    plan_path, profile_path = tmp_path / "plan.json", tmp_path / "profile.json"
    proposal, authorization = tmp_path / "proposal.json", tmp_path / "authorization.json"
    _write(plan_path, _plan()); _write(profile_path, _profile())
    assert main(_args("render-approval-proposal", plan_path, profile_path) + ["--created-at", "2026-08-21T00:00:00Z", "--output", str(proposal)]) == 0
    base = _args("create-effective-authorization", plan_path, profile_path, proposal)
    valid_times = ["--approved-at", "2026-08-21T00:00:00Z", "--created-at", "2026-08-21T00:01:00Z", "--expires-at", "2099-08-21T00:00:00Z"]
    assert main(base + ["--operator-approval", APPROVAL_PHRASE, *valid_times]) != 0
    assert main(base + ["--approver", "TEST_OPERATOR", "--operator-approval", APPROVAL_PHRASE, "--created-at", "2026-08-21T00:01:00Z", "--expires-at", "2099-08-21T00:00:00Z"]) != 0
    assert main(base + ["--approver", "TEST_OPERATOR", "--operator-approval", APPROVAL_PHRASE, *valid_times, "--output", str(authorization)]) == 0
    assert main(_args("inspect-execution-guard", plan_path, profile_path, proposal, authorization) + ["--mode", "cpu_parallel_1"]) != 0
    _write(authorization, {"artifact_type": "p7c4b2b_target_effective_authorization"})
    assert main(_args("validate-effective-authorization", plan_path, profile_path, proposal, authorization)) != 0
    _write(authorization, {"artifact_type": "p7c4b2d_effective_authorization"})
    assert main(_args("validate-effective-authorization", plan_path, profile_path, proposal, authorization)) != 0


def test_foreign_plan_projection_expiry_future_and_machine_matrix(tmp_path):
    plan_path, profile_path = tmp_path / "plan.json", tmp_path / "profile.json"
    proposal, authorization = tmp_path / "proposal.json", tmp_path / "authorization.json"
    plan, profile = _plan(), _profile()
    _write(plan_path, plan); _write(profile_path, profile)
    assert main(_args("render-approval-proposal", plan_path, profile_path) + ["--created-at", "2026-08-21T00:00:00Z", "--output", str(proposal)]) == 0
    base = _args("create-effective-authorization", plan_path, profile_path, proposal) + ["--approver", "TEST_OPERATOR", "--operator-approval", APPROVAL_PHRASE, "--approved-at", "2026-08-21T00:00:00Z"]
    assert main(base + ["--created-at", "2099-08-21T00:01:00Z", "--expires-at", "2100-08-21T00:00:00Z"]) != 0
    assert main(base + ["--created-at", "2026-08-21T00:01:00Z", "--expires-at", "2026-08-22T00:00:00Z"]) != 0
    foreign = _plan()
    foreign["execution_projection_binding"]["combined_projection_digest"] = "9" * 64
    foreign = proposed_execution_plan(
        git_commit="", preflight_plan_digest=foreign["preflight_plan_digest"],
        evidence_digest=foreign["preflight_evidence_digest"], mode="cpu_parallel_2",
        runtime_range=foreign["runtime_range"], ram=foreign["ram_requirements"],
        cost=foreign["cost_range"],
        execution_projection_binding=foreign["execution_projection_binding"],
    )
    _write(plan_path, foreign)
    assert main(_args("validate-approval-proposal", plan_path, profile_path, proposal)) != 0
    _write(plan_path, plan)
    wrong_machine = deepcopy(profile); wrong_machine["machine_id"] = "foreign-machine"; wrong_machine["profile_digest"] = machine_profile_digest(wrong_machine)
    _write(profile_path, wrong_machine)
    assert main(_args("validate-approval-proposal", plan_path, profile_path, proposal)) != 0
    insufficient = deepcopy(profile); insufficient["ram_total_bytes"] = 8 * 1024**3; insufficient["profile_digest"] = machine_profile_digest(insufficient)
    _write(profile_path, insufficient)
    assert main(_args("render-approval-proposal", plan_path, profile_path) + ["--created-at", "2026-08-21T00:00:00Z"]) != 0


def test_launch_digest_bindings_guard_stop_and_no_submit_api(tmp_path):
    plan_path, profile_path = tmp_path / "plan.json", tmp_path / "profile.json"
    proposal, authorization, launch = tmp_path / "proposal.json", tmp_path / "authorization.json", tmp_path / "launch.json"
    _write(plan_path, _plan()); _write(profile_path, _profile())
    assert main(_args("render-approval-proposal", plan_path, profile_path) + ["--created-at", "2026-08-21T00:00:00Z", "--output", str(proposal)]) == 0
    assert main(_args("create-effective-authorization", plan_path, profile_path, proposal) + ["--approver", "TEST_OPERATOR", "--operator-approval", APPROVAL_PHRASE, "--approved-at", "2026-08-21T00:00:00Z", "--created-at", "2026-08-21T00:01:00Z", "--expires-at", "2099-08-21T00:00:00Z", "--output", str(authorization)]) == 0
    output = tmp_path / "fresh-output"
    launch_args = _args("prepare-launch-record", plan_path, profile_path, proposal, authorization) + ["--mode", "cpu_parallel_2", "--argv-json", '["canonical-dispatcher-not-implemented"]', "--python-executable", str(tmp_path / "python"), "--working-directory", str(tmp_path), "--output-directory", str(output), "--log-path", str(tmp_path / "log"), "--unit-identity", "unit", "--operator-identity", "TEST_OPERATOR", "--created-at", "2026-08-21T00:02:00Z", "--output", str(launch)]
    assert main(launch_args) == 0
    original = _read(launch)
    for field in ("execution_plan_digest", "canonical_authorization_digest"):
        tampered = deepcopy(original); tampered[field] = "0" * 64; _write(launch, tampered)
        assert main(_args("validate-launch-record", plan_path, profile_path, proposal, authorization) + ["--output", str(launch)]) != 0
    bad_auth = _read(authorization); bad_auth["authorization_digest"] = "0" * 64; _write(authorization, bad_auth)
    blocked = tmp_path / "blocked-launch.json"
    assert main(_args("prepare-launch-record", plan_path, profile_path, proposal, authorization) + launch_args[len(_args("prepare-launch-record", plan_path, profile_path, proposal, authorization)):-2] + ["--output", str(blocked)]) != 0
    assert not blocked.exists()
    with pytest.raises(SystemExit):
        main(["submit-systemd-run"])
