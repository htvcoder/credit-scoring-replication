"""Authorized bounded target runner for clean P7C.4B.2 orchestration overhead."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
import json
import os
from pathlib import Path
import tempfile
import time
import subprocess
from multiprocessing import get_context
from queue import Empty
import psutil
from creditrep.process_tree import terminate_and_reap, close_process_queue
from typing import Any

from creditrep.config.loader import sha256_canonical
from creditrep.protocols.p7c4b2_overhead_measurement import (
    APPROVAL, BOUNDARY, EVENT_KINDS, EXCLUDED, RESOURCE_POLICY, STAGE,
    MeasurementError, digest, validate_controls, validate_plan, validate_result,
)
from creditrep.strict_json import load_strict_json_object
from creditrep.datasets.registry import find_repo_root


def _utc() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def atomic_create(path: Path, value: dict[str, Any]) -> None:
    if path.exists():
        raise MeasurementError("measurement_output_collision")
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n"
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent, text=True)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            handle.write(payload); handle.flush(); os.fsync(handle.fileno())
        os.link(temporary, path)
    except FileExistsError as exc:
        raise MeasurementError("measurement_output_collision") from exc
    finally:
        Path(temporary).unlink(missing_ok=True)


def create_environment(plan: dict[str, Any], *, output_directory: Path, machine_identity: dict[str, Any]) -> dict[str, Any]:
    from creditrep.protocols.p7c4b2d import collect_overhead_measurement_environment
    return collect_overhead_measurement_environment(
        plan, output_directory=output_directory, machine_identity=machine_identity
    )


def create_proposal(plan: dict[str, Any], environment: dict[str, Any]) -> dict[str, Any]:
    from creditrep.protocols.p7c4b2d import render_overhead_measurement_proposal
    return render_overhead_measurement_proposal(plan, environment)


def create_authorization(plan: dict[str, Any], environment: dict[str, Any], proposal: dict[str, Any], *, approval: str, created_utc: str, expires_utc: str) -> dict[str, Any]:
    from creditrep.protocols.p7c4b2d import create_overhead_measurement_authorization
    return create_overhead_measurement_authorization(
        plan, environment, proposal, operator_approval=approval,
        created_utc=created_utc, expires_utc=expires_utc,
    )


def _measure(task: dict[str, Any], sample: Path, manifest: dict[str, Any]) -> dict[str, Any]:
    if task["event_kind"] == "inner_fit_overhead":
        from creditrep.experiments.p7c4b2b_preflight import replay_inner_orchestration_without_fit
        replay = replay_inner_orchestration_without_fit(task)
    elif task["event_kind"] == "outer_refit_overhead":
        from creditrep.experiments.p7c4b2c_preflight import replay_outer_orchestration_without_refit
        replay = replay_outer_orchestration_without_refit(task)
    else:  # plan validation makes this unreachable; retain a local fail-closed guard.
        raise MeasurementError("measurement_event_kind_invalid")
    start = replay["orchestration_started_monotonic"]
    excluded_start = replay["primitive_started_monotonic"]
    excluded_end = replay["primitive_completed_monotonic"]
    end = replay["orchestration_completed_monotonic"]
    clean = (end - start) - (excluded_end - excluded_start)
    value = {
        **task, "schema_version": 1, "artifact_type": "p7c4b2_overhead_measurement_result",
        "run_id": manifest["run_id"], "implementation_git_commit": manifest["implementation_git_commit"],
        "plan_digest": manifest["plan_digest"], "environment_digest": manifest["environment_digest"],
        "authorization_digest": manifest["authorization_digest"], "status": "completed",
        "enclosing_started_monotonic": float(start), "excluded_started_monotonic": float(excluded_start),
        "excluded_completed_monotonic": float(excluded_end), "enclosing_completed_monotonic": float(end),
        "clean_overhead_seconds": float(clean),
        "replacement_method": replay["replacement_method"],
    }
    value["record_digest"] = digest(value, "record_digest")
    validate_result(value, task, manifest)
    return value


def _measurement_child(queue: Any, task: dict[str, Any], manifest: dict[str, Any]) -> None:
    try:
        queue.put({"ok": True, "record": _measure(task, Path("."), manifest)})
    except BaseException as exc:
        queue.put({"ok": False, "reason": type(exc).__name__, "message": str(exc)[:300]})


def _supervised_measure(task: dict[str, Any], manifest: dict[str, Any]) -> dict[str, Any]:
    context = get_context("spawn")
    queue = context.Queue()
    process = context.Process(target=_measurement_child, args=(queue, task, manifest))
    started = time.perf_counter(); process.start()
    violation = None
    try:
        while process.is_alive():
            elapsed = time.perf_counter() - started
            if elapsed > RESOURCE_POLICY["per_task_timeout_seconds"]:
                violation = "measurement_task_timeout"
                break
            try:
                root = psutil.Process(process.pid)
                rss = root.memory_info().rss + sum(
                    child.memory_info().rss for child in root.children(recursive=True)
                    if child.is_running()
                )
                if rss > RESOURCE_POLICY["aggregate_rss_limit_bytes"]:
                    violation = "measurement_rss_limit_exceeded"
                    break
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass
            process.join(0.01)
        if violation:
            terminate_and_reap([process])
            raise MeasurementError(violation)
        process.join()
        try:
            message = queue.get(timeout=1)
        except Empty:
            raise MeasurementError("measurement_child_result_missing") from None
        if process.exitcode != 0 or message.get("ok") is not True:
            raise MeasurementError("measurement_task_failed")
        return message["record"]
    finally:
        if process.is_alive():
            terminate_and_reap([process])
        close_process_queue(queue)


def run(plan: dict[str, Any], environment: dict[str, Any], proposal: dict[str, Any], authorization: dict[str, Any], output: Path, *, repo_root: Path | None = None) -> dict[str, Any]:
    validate_controls(environment, proposal, authorization, plan)
    root = (repo_root or find_repo_root()).resolve()
    head = subprocess.run(["git", "-c", f"safe.directory={root.as_posix()}", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, check=False).stdout.strip()
    if head != plan["implementation_git_commit"]:
        raise MeasurementError("measurement_implementation_git_mismatch")
    if output.exists() or str(output.resolve()) != environment["output_directory"]:
        raise MeasurementError("measurement_output_collision" if output.exists() else "measurement_output_mismatch")
    now = datetime.now(UTC)
    expiry = datetime.fromisoformat(authorization["expires_utc"].replace("Z", "+00:00"))
    if now >= expiry:
        raise MeasurementError("measurement_authorization_expired")
    if len(plan["tasks"]) != RESOURCE_POLICY["maximum_task_count"]:
        raise MeasurementError("measurement_task_count_limit_mismatch")
    run_started = time.perf_counter()
    output.mkdir(parents=True)
    manifest = {
        "schema_version": 1, "artifact_type": "p7c4b2_overhead_measurement_manifest",
        "run_id": output.name, "execution_stage": STAGE, "execution_class": "target_overhead_measurement",
        "implementation_git_commit": plan["implementation_git_commit"],
        "locked_scientific_plan_digest": plan["locked_scientific_plan_digest"],
        "plan_digest": plan["plan_digest"], "selected_mode": plan["selected_mode"],
        "environment_digest": environment["environment_digest"], "proposal_digest": proposal["proposal_digest"],
        "authorization_digest": authorization["authorization_digest"], "expected_task_ids": [x["task_id"] for x in plan["tasks"]],
        "measurement_boundary": BOUNDARY, "excluded_non_additive_components": EXCLUDED,
    }
    manifest["manifest_digest"] = digest(manifest, "manifest_digest")
    for name, value in (("plan.json", plan), ("environment.json", environment), ("authorization_proposal.json", proposal), ("effective_authorization.json", authorization), ("manifest.json", manifest)):
        atomic_create(output / name, value)
    for task in plan["tasks"]:
        elapsed = time.perf_counter() - run_started
        if elapsed >= RESOURCE_POLICY["maximum_runtime_hours"] * 3600:
            raise MeasurementError("measurement_runtime_budget_exceeded")
        if elapsed / 3600 * float(environment["machine_identity"]["hourly_price"]) >= RESOURCE_POLICY["maximum_monetary_budget"]:
            raise MeasurementError("measurement_monetary_budget_exceeded")
        if now + timedelta(seconds=elapsed) >= expiry:
            raise MeasurementError("measurement_authorization_expired")
        sample = output / "samples" / task["task_id"]
        try:
            result = _supervised_measure(task, manifest)
        except MeasurementError as exc:
            atomic_create(output / "failures" / f"{task['task_id']}.json", {"task_id": task["task_id"], "reason_code": str(exc)})
            raise
        elapsed = time.perf_counter() - run_started
        if elapsed > RESOURCE_POLICY["maximum_runtime_hours"] * 3600:
            raise MeasurementError("measurement_runtime_budget_exceeded")
        if elapsed / 3600 * float(environment["machine_identity"]["hourly_price"]) > RESOURCE_POLICY["maximum_monetary_budget"]:
            raise MeasurementError("measurement_monetary_budget_exceeded")
        atomic_create(sample / "telemetry.json", result)
        atomic_create(sample / "result.json", result)
        atomic_create(sample / "COMPLETED.json", {"task_id": task["task_id"], "record_digest": result["record_digest"]})
    report = validate_run(output, require_finalized=False)
    atomic_create(output / "coverage.json", report["coverage"])
    atomic_create(output / "validation.json", report)
    atomic_create(output / "COMPLETED.json", {"validation_digest": report["validation_digest"], "measurement_digest": report["measurement"]["measurement_digest"]})
    return report


def validate_run(run_dir: Path, *, require_finalized: bool = True) -> dict[str, Any]:
    plan = load_strict_json_object(run_dir / "plan.json"); validate_plan(plan)
    environment = load_strict_json_object(run_dir / "environment.json")
    proposal = load_strict_json_object(run_dir / "authorization_proposal.json")
    authorization = load_strict_json_object(run_dir / "effective_authorization.json")
    validate_controls(environment, proposal, authorization, plan)
    manifest = load_strict_json_object(run_dir / "manifest.json")
    expected_manifest = {
        "schema_version": 1, "artifact_type": "p7c4b2_overhead_measurement_manifest",
        "run_id": run_dir.name, "execution_stage": STAGE, "execution_class": "target_overhead_measurement",
        "implementation_git_commit": plan["implementation_git_commit"], "locked_scientific_plan_digest": plan["locked_scientific_plan_digest"],
        "plan_digest": plan["plan_digest"], "selected_mode": plan["selected_mode"],
        "environment_digest": environment["environment_digest"], "proposal_digest": proposal["proposal_digest"],
        "authorization_digest": authorization["authorization_digest"], "expected_task_ids": [x["task_id"] for x in plan["tasks"]],
        "measurement_boundary": BOUNDARY, "excluded_non_additive_components": EXCLUDED,
    }
    expected_manifest["manifest_digest"] = digest(expected_manifest, "manifest_digest")
    if manifest != expected_manifest:
        raise MeasurementError("measurement_manifest_mismatch")
    actual = [p.parent.name for p in (run_dir / "samples").glob("*/result.json")]
    expected = manifest["expected_task_ids"]
    if len(actual) != len(set(actual)) or sorted(actual) != sorted(expected):
        raise MeasurementError("measurement_task_coverage_mismatch")
    measured = {kind: [] for kind in EVENT_KINDS}; measured_ids = []
    for task in plan["tasks"]:
        sample = run_dir / "samples" / task["task_id"]
        record = load_strict_json_object(sample / "result.json")
        telemetry = load_strict_json_object(sample / "telemetry.json")
        marker = load_strict_json_object(sample / "COMPLETED.json")
        seconds = validate_result(record, task, manifest)
        if telemetry != record or set(marker) != {"task_id", "record_digest"} or marker != {"task_id": task["task_id"], "record_digest": record["record_digest"]}:
            raise MeasurementError("measurement_completion_marker_invalid")
        if task["classification"] == "measured":
            measured[task["event_kind"]].append(seconds); measured_ids.append(task["task_id"])
    counts = {kind: len(measured[kind]) for kind in EVENT_KINDS}
    seconds = {kind: sum(measured[kind]) for kind in EVENT_KINDS}
    if counts != {kind: 2 for kind in EVENT_KINDS} or any(value <= 0 for value in seconds.values()):
        raise MeasurementError("measurement_measured_coverage_invalid")
    measurement = {
        "schema_version": 2, "artifact_type": "p7c4b2_clean_orchestration_io_measurement",
        "measurement_run_directory": str(run_dir.resolve()), "measurement_plan_digest": plan["plan_digest"],
        "implementation_git_commit": plan["implementation_git_commit"], "locked_scientific_plan_digest": plan["locked_scientific_plan_digest"],
        "selected_mode": plan["selected_mode"], "measurement_boundary": BOUNDARY,
        "measured_task_ids": measured_ids, "measured_task_set_digest": sha256_canonical(sorted(measured_ids)),
        "observed_event_counts": counts, "observed_event_overhead_seconds": seconds,
        "excluded_non_additive_components": EXCLUDED, "run_evidence_digest": sha256_canonical({"manifest": manifest, "records": [load_strict_json_object(run_dir / "samples" / t["task_id"] / "result.json") for t in plan["tasks"]]}),
    }
    measurement["measurement_digest"] = digest(measurement, "measurement_digest")
    coverage = {"expected_tasks": 6, "completed_tasks": 6, "warmup_tasks": 2, "measured_tasks": 4, "measured_event_counts": counts}
    report = {"schema_version": 1, "artifact_type": "p7c4b2_overhead_measurement_validation", "valid": True, "reason_codes": [], "coverage": coverage, "measurement": measurement}
    report["validation_digest"] = digest(report, "validation_digest")
    if require_finalized:
        stored_coverage = load_strict_json_object(run_dir / "coverage.json")
        stored_validation = load_strict_json_object(run_dir / "validation.json")
        completed = load_strict_json_object(run_dir / "COMPLETED.json")
        if stored_coverage != coverage or stored_validation != report or set(completed) != {"validation_digest", "measurement_digest"} or completed != {"validation_digest": report["validation_digest"], "measurement_digest": measurement["measurement_digest"]}:
            raise MeasurementError("measurement_run_completion_invalid")
    return report


def resume(*_args: Any, **_kwargs: Any) -> None:
    raise MeasurementError("measurement_resume_forbidden_fresh_run_required")
