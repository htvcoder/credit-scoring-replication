"""Closed contracts for bounded target-only orchestration/I/O measurement."""

from __future__ import annotations

from datetime import datetime
import math
import re
from typing import Any

from creditrep.config.loader import sha256_canonical
from creditrep.protocols.p7c4b2d import (
    TARGET_OVERHEAD_MEASUREMENT_APPROVAL as APPROVAL,
    TARGET_OVERHEAD_MEASUREMENT_STAGE as STAGE,
)

EXECUTION_CLASS = "target_overhead_measurement"
EVENT_KINDS = ("inner_fit_overhead", "outer_refit_overhead")
REPLACEMENT_METHODS = {
    "inner_fit_overhead": "p7c4b2b_worker_orchestration_closed_noop_v1",
    "outer_refit_overhead": "p7c4b2c_task_orchestration_closed_noop_v1",
}
MODES = ("cpu_parallel_1", "cpu_parallel_2")
CANONICAL_EVENT_COUNTS = {"inner_fit_overhead": 54_000, "outer_refit_overhead": 270}
RESOURCE_POLICY = {
    "maximum_task_count": 6,
    "maximum_in_flight_tasks": 1,
    "per_task_timeout_seconds": 30,
    "aggregate_rss_limit_bytes": 1_073_741_824,
    "maximum_runtime_hours": 0.05,
    "maximum_monetary_budget": 0.10,
}
BOUNDARY = "enclosing_external_orchestration_and_io_minus_excluded_primitive"
EXCLUDED = [
    "preprocessing_elapsed_seconds", "model_fit_elapsed_seconds",
    "prediction_elapsed_seconds", "metric_elapsed_seconds",
    "artifact_write_elapsed_seconds", "other_measured_orchestration_elapsed_seconds",
    "worker_process_startup_elapsed_seconds", "task_dispatch_or_queue_elapsed_seconds",
    "measured_phase_elapsed_seconds", "bounded_observed_elapsed_over_ideal_capacity_seconds",
]


class MeasurementError(ValueError):
    pass


def digest(value: dict[str, Any], field: str) -> str:
    return sha256_canonical({k: v for k, v in value.items() if k != field})


def build_plan(*, source_git_commit: str, scientific_plan_digest: str, selected_mode: str) -> dict[str, Any]:
    if re.fullmatch(r"[0-9a-f]{40}", source_git_commit or "") is None:
        raise MeasurementError("invalid_git_commit")
    if re.fullmatch(r"[0-9a-f]{64}", scientific_plan_digest or "") is None:
        raise MeasurementError("invalid_scientific_plan_digest")
    if selected_mode not in MODES:
        raise MeasurementError("invalid_selected_mode")
    tasks = []
    for event_kind in EVENT_KINDS:
        for classification, repetitions in (("warmup", 1), ("measured", 2)):
            for repetition in range(repetitions):
                identity = {
                    "event_kind": event_kind, "classification": classification,
                    "repetition": repetition, "selected_mode": selected_mode,
                }
                tasks.append({**identity, "task_id": sha256_canonical(identity)})
    value = {
        "schema_version": 1, "artifact_type": "p7c4b2_overhead_measurement_plan",
        "execution_stage": STAGE, "execution_class": EXECUTION_CLASS,
        "implementation_git_commit": source_git_commit,
        "locked_scientific_plan_digest": scientific_plan_digest,
        "selected_mode": selected_mode, "measurement_boundary": BOUNDARY,
        "excluded_non_additive_components": EXCLUDED,
        "resource_policy": RESOURCE_POLICY, "tasks": tasks,
    }
    value["plan_digest"] = digest(value, "plan_digest")
    return value


def validate_plan(value: dict[str, Any]) -> None:
    required = {
        "schema_version", "artifact_type", "execution_stage", "execution_class",
        "implementation_git_commit", "locked_scientific_plan_digest", "selected_mode",
        "measurement_boundary", "excluded_non_additive_components", "resource_policy",
        "tasks", "plan_digest",
    }
    if not isinstance(value, dict) or set(value) != required:
        raise MeasurementError("measurement_plan_schema_invalid")
    rebuilt = build_plan(
        source_git_commit=value.get("implementation_git_commit"),
        scientific_plan_digest=value.get("locked_scientific_plan_digest"),
        selected_mode=value.get("selected_mode"),
    )
    if value != rebuilt:
        raise MeasurementError("measurement_plan_mismatch")


def validate_controls(environment: dict[str, Any], proposal: dict[str, Any], authorization: dict[str, Any], plan: dict[str, Any]) -> None:
    """Compatibility facade; B2d is the sole control-contract owner."""
    from creditrep.protocols.p7c4b2d import validate_overhead_measurement_controls
    report = validate_overhead_measurement_controls(
        environment, proposal, authorization, plan, require_live_git=False
    )
    if not report["valid"]:
        raise MeasurementError(",".join(report["reason_codes"]))


def validate_result(record: dict[str, Any], task: dict[str, Any], manifest: dict[str, Any]) -> float:
    fields = {
        *task.keys(), "schema_version", "artifact_type", "run_id", "implementation_git_commit",
        "plan_digest", "environment_digest", "authorization_digest", "status",
        "enclosing_started_monotonic", "excluded_started_monotonic",
        "excluded_completed_monotonic", "enclosing_completed_monotonic",
        "clean_overhead_seconds", "record_digest",
        "replacement_method",
    }
    if not isinstance(record, dict) or set(record) != fields:
        raise MeasurementError("measurement_result_schema_invalid")
    if any(record.get(k) != v for k, v in task.items()) or record.get("status") != "completed":
        raise MeasurementError("measurement_task_identity_mismatch")
    if record.get("replacement_method") != REPLACEMENT_METHODS[task["event_kind"]]:
        raise MeasurementError("measurement_replacement_method_mismatch")
    if record.get("implementation_git_commit") != manifest.get("implementation_git_commit") or record.get("plan_digest") != manifest.get("plan_digest"):
        raise MeasurementError("measurement_provenance_mismatch")
    values = [record.get(k) for k in ("enclosing_started_monotonic", "excluded_started_monotonic", "excluded_completed_monotonic", "enclosing_completed_monotonic", "clean_overhead_seconds")]
    if any(not isinstance(x, float) or not math.isfinite(x) for x in values):
        raise MeasurementError("measurement_timing_invalid")
    start, excluded_start, excluded_end, end, claimed = values
    if not start <= excluded_start <= excluded_end <= end:
        raise MeasurementError("measurement_timestamp_order_invalid")
    recomputed = (end - start) - (excluded_end - excluded_start)
    if recomputed <= 0 or claimed != recomputed:
        raise MeasurementError("measurement_timing_additivity_invalid")
    if record.get("record_digest") != digest(record, "record_digest"):
        raise MeasurementError("measurement_record_digest_mismatch")
    return recomputed
