"""Pure P7C.4B.2c plan, telemetry, projection, and eligibility contracts."""

from __future__ import annotations

from collections import defaultdict
from copy import deepcopy
from datetime import datetime
import math
from pathlib import Path
import re
from statistics import median
from typing import Any

from creditrep.config.loader import sha256_canonical
from creditrep.protocols.p7c4b2a import P7C4B2AError, load_manifest
from creditrep.protocols.p7c4b2b_authorization import (
    EXECUTION_STAGE as INNER_TARGET_EXECUTION_STAGE,
    validate_authorization_proposal as validate_inner_proposal,
    validate_effective_authorization as validate_inner_authorization,
    validate_target_environment as validate_inner_environment,
)

SCHEMA_VERSION = 1
EXECUTION_CLASSES = {"synthetic_validation", "target_preflight"}
MODES = {"cpu_parallel_1": 1, "cpu_parallel_2": 2}
SCIENTIFIC_COVERAGE_REASON_CODES = (
    "incomplete_required_stratum",
    "insufficient_repetitions",
)
DATASET_OUTER_REPEATS = {"AC": 10, "GC": 10, "TH02": 10, "HMEQ": 5, "TC": 5, "GMC": 5}
PROXIES = ("low_cost_proxy", "typical_proxy", "high_cost_proxy")
ADDITIVE_COMPONENTS = (
    "preprocessing_elapsed_seconds",
    "model_fit_elapsed_seconds",
    "prediction_elapsed_seconds",
    "metric_elapsed_seconds",
    "artifact_write_elapsed_seconds",
    "other_measured_orchestration_elapsed_seconds",
)
NON_ADDITIVE_TIMINGS = (
    "warmup_elapsed_seconds",
    "measured_phase_elapsed_seconds",
    "aggregate_measured_fit_runtime_seconds",
    "aggregate_outer_refit_runtime_seconds",
    "worker_process_startup_elapsed_seconds",
    "task_dispatch_or_queue_elapsed_seconds",
)
TIMING_FIELDS = ADDITIVE_COMPONENTS + NON_ADDITIVE_TIMINGS
LOCKED_SCIENTIFIC_MANIFEST = Path(
    "configs/protocols/p7c/p7c4b2a_mlp_scientific_manifest.yaml"
)
PLAN_FIELDS = frozenset(
    {
        "schema_version",
        "checkpoint",
        "scientific_manifest_digest",
        "runtime_input_binding",
        "population",
        "sampling",
        "timing_contract",
        "execution",
        "tasks",
        "plan_digest",
    }
)


def _runtime_input_binding() -> dict[str, Any]:
    return {
        "schema_version": 1,
        "strategy": "semantic_projection",
        "digest_field": "locked_runtime_inputs_digest",
        "target_datasets": ["AC", "GMC"],
        "worker_recheck": "required_before_dataset_consumption",
    }


POPULATION_FIELDS = frozenset(
    {"count", "outer_partitions", "models", "dataset_partition_counts", "derivation"}
)
SAMPLING_FIELDS = frozenset(
    {
        "seed",
        "strata",
        "minimum_repetitions",
        "warmup_per_stratum",
        "measured_per_stratum",
        "proxy_limitation",
        "maximum_tasks",
        "maximum_measured_tasks",
        "stop_conditions",
    }
)
TIMING_CONTRACT_FIELDS = frozenset(
    {
        "clock",
        "additive_components",
        "non_additive_timings",
        "unknown_representation",
        "warmup_projection",
        "aggregate_outer_refit",
        "measured_phase",
        "telemetry_collection",
    }
)
EXECUTION_FIELDS = frozenset(
    {"classes", "target_authorization", "synthetic_scope", "output_collision"}
)
TASK_FIELDS = frozenset(
    {
        "dataset_id",
        "model_id",
        "candidate_proxy",
        "candidate_id",
        "candidate",
        "outer_repeat",
        "outer_fold",
        "dataset_size_class",
        "feature_count_class",
        "mode",
        "worker_count",
        "classification",
        "repetition",
        "seed",
        "sample_id",
    }
)
CANDIDATE_FIELDS = frozenset(
    {"hidden_units", "dropout", "l2", "learning_rate", "batch_normalization"}
)
MODEL_DEPTHS = {"mlp_1": 1, "mlp_3": 3, "mlp_5": 5}
HEX_DIGEST = re.compile(r"[0-9a-f]{64}")


class P7C4B2CError(ValueError):
    """Stable planning, validation, or execution-boundary failure."""


def canonical_digest(value: dict[str, Any], field: str) -> str:
    payload = deepcopy(value)
    payload.pop(field, None)
    return sha256_canonical(payload)


def _plain_int(value: Any, *, minimum: int = 0) -> bool:
    return type(value) is int and value >= minimum


def _plain_float(
    value: Any, *, minimum: float = 0.0, maximum: float | None = None
) -> bool:
    return (
        type(value) is float
        and math.isfinite(value)
        and value >= minimum
        and (maximum is None or value < maximum)
    )


def _nonempty(value: Any) -> bool:
    return type(value) is str and bool(value.strip())


def _digest(value: Any) -> bool:
    return type(value) is str and HEX_DIGEST.fullmatch(value) is not None


def _exact_keys(value: Any, fields: frozenset[str]) -> bool:
    return type(value) is dict and set(value) == fields


def _task_sort_key(task: dict[str, Any]) -> tuple[Any, ...]:
    return (
        list(MODES).index(task["mode"]),
        ("warmup", "measured").index(task["classification"]),
        list(DATASET_OUTER_REPEATS).index(task["dataset_id"]),
        list(MODEL_DEPTHS).index(task["model_id"]),
        PROXIES.index(task["candidate_proxy"]),
        task["repetition"],
    )


def _finite_nonnegative(value: Any, *, nullable: bool = False) -> bool:
    if value is None:
        return nullable
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
        and value >= 0
    )


def _complexity(candidate: dict[str, Any]) -> tuple[Any, ...]:
    return (
        sum(candidate["hidden_units"]),
        max(candidate["hidden_units"]),
        candidate["dropout"],
        candidate["l2"],
        -float(candidate["learning_rate"]),
        candidate["candidate_id"],
    )


def _representatives(candidates: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    ordered = sorted(candidates, key=_complexity)
    return {
        "low_cost_proxy": ordered[0],
        "typical_proxy": ordered[len(ordered) // 2],
        "high_cost_proxy": ordered[-1],
    }


def outer_population(manifest: dict[str, Any]) -> list[dict[str, Any]]:
    """Materialize 6 datasets × 90 partitions × 3 MLP families = 270 refits."""
    partitions = [
        {
            "dataset_id": dataset_id,
            "outer_repeat": repeat,
            "outer_fold": fold,
        }
        for dataset_id, repeats in DATASET_OUTER_REPEATS.items()
        for repeat in range(repeats)
        for fold in range(2)
    ]
    result = []
    for model in manifest["models"]:
        for partition in partitions:
            identity = {"model_id": model["id"], **partition}
            result.append({**identity, "population_id": sha256_canonical(identity)})
    expected = manifest["workload"]["total_outer_refits"]
    if (
        len(partitions) != manifest["workload"]["outer_partitions"]
        or len(result) != expected
    ):
        raise P7C4B2CError("outer_refit_population_mismatch")
    return result


def build_plan(manifest: dict[str, Any], *, seed: int = 4202) -> dict[str, Any]:
    """Build a deterministic, bounded, stratified target plan."""
    population = outer_population(manifest)
    model_candidates = {
        item["id"]: _representatives(item["candidates"]) for item in manifest["models"]
    }
    strata = []
    for dataset_index, dataset_id in enumerate(DATASET_OUTER_REPEATS):
        for model_id, representatives in model_candidates.items():
            for proxy, candidate in representatives.items():
                partition_count = DATASET_OUTER_REPEATS[dataset_id] * 2
                outer_ordinal = (
                    int(
                        sha256_canonical(
                            {
                                "seed": seed,
                                "dataset_id": dataset_id,
                                "model_id": model_id,
                                "proxy": proxy,
                            }
                        ),
                        16,
                    )
                    % partition_count
                )
                strata.append(
                    {
                        "dataset_id": dataset_id,
                        "model_id": model_id,
                        "candidate_proxy": proxy,
                        "candidate_id": candidate["candidate_id"],
                        "candidate": {
                            key: candidate[key]
                            for key in (
                                "hidden_units",
                                "dropout",
                                "l2",
                                "learning_rate",
                                "batch_normalization",
                            )
                        },
                        "outer_repeat": outer_ordinal // 2,
                        "outer_fold": outer_ordinal % 2,
                        "dataset_size_class": (
                            "large" if dataset_index >= 4 else "small_or_medium"
                        ),
                        "feature_count_class": "materialize_at_execution",
                    }
                )
    tasks = []
    for mode, workers in MODES.items():
        for classification, repetitions in (("warmup", 1), ("measured", 2)):
            for stratum in strata:
                for repetition in range(repetitions):
                    identity = {
                        **stratum,
                        "mode": mode,
                        "worker_count": workers,
                        "classification": classification,
                        "repetition": repetition,
                        "seed": seed + repetition,
                    }
                    tasks.append({**identity, "sample_id": sha256_canonical(identity)})
    value = {
        "schema_version": SCHEMA_VERSION,
        "checkpoint": "P7C.4B.2c",
        "scientific_manifest_digest": manifest["lock"]["manifest_sha256"],
        "runtime_input_binding": _runtime_input_binding(),
        "population": {
            "count": len(population),
            "outer_partitions": len(population) // len(manifest["models"]),
            "models": [item["id"] for item in manifest["models"]],
            "dataset_partition_counts": {
                key: repeats * 2 for key, repeats in DATASET_OUTER_REPEATS.items()
            },
            "derivation": "sum(dataset outer repeats * two folds) * model families",
        },
        "sampling": {
            "seed": seed,
            "strata": [
                "dataset_id",
                "model_id",
                "candidate_proxy",
                "outer_repeat",
                "outer_fold",
                "mode",
            ],
            "minimum_repetitions": 2,
            "warmup_per_stratum": 1,
            "measured_per_stratum": 2,
            "proxy_limitation": "proxy_not_observed_canonical_selection",
            "maximum_tasks": len(tasks),
            "maximum_measured_tasks": sum(
                x["classification"] == "measured" for x in tasks
            ),
            "stop_conditions": [
                "per_sample_failure",
                "wall_clock_budget",
                "artifact_budget",
                "required_coverage_incomplete",
            ],
        },
        "timing_contract": {
            "clock": "time.perf_counter_monotonic",
            "additive_components": list(ADDITIVE_COMPONENTS),
            "non_additive_timings": list(NON_ADDITIVE_TIMINGS),
            "unknown_representation": None,
            "warmup_projection": "forbidden",
            "aggregate_outer_refit": "sum(additive_components)",
            "measured_phase": "dispatch_to_validated_artifact_promotion_wall_clock",
            "telemetry_collection": "included_in_other_measured_orchestration",
        },
        "execution": {
            "classes": sorted(EXECUTION_CLASSES),
            "target_authorization": "effective_authorization_and_locked_input_rebuild",
            "synthetic_scope": "pipeline_validation_only_non_scientific",
            "output_collision": "forbidden",
        },
        "tasks": tasks,
    }
    value["plan_digest"] = canonical_digest(value, "plan_digest")
    validate_plan(value)
    return value


def validate_plan(plan: dict[str, Any]) -> dict[str, Any]:
    """Validate the complete plan shape without treating its digests as authority."""
    codes: list[str] = []
    if not _exact_keys(plan, PLAN_FIELDS):
        raise P7C4B2CError("plan_schema_invalid")
    if (
        type(plan["schema_version"]) is not int
        or plan["schema_version"] != SCHEMA_VERSION
    ):
        codes.extend(["plan_schema_invalid", "unsupported_schema_version"])
    if plan["checkpoint"] != "P7C.4B.2c":
        codes.extend(["plan_schema_invalid", "checkpoint_mismatch"])
    if not _digest(plan["scientific_manifest_digest"]):
        codes.append("plan_schema_invalid")
    if plan.get("runtime_input_binding") != _runtime_input_binding():
        codes.append("plan_schema_invalid")
    if not _digest(plan["plan_digest"]):
        codes.append("plan_schema_invalid")
    else:
        try:
            if plan["plan_digest"] != canonical_digest(plan, "plan_digest"):
                codes.append("plan_hash_mismatch")
        except (TypeError, ValueError):
            codes.extend(["plan_schema_invalid", "plan_hash_mismatch"])

    population = plan["population"]
    expected_partition_counts = {
        dataset: repeats * 2 for dataset, repeats in DATASET_OUTER_REPEATS.items()
    }
    if (
        not _exact_keys(population, POPULATION_FIELDS)
        or type(population.get("count")) is not int
        or type(population.get("outer_partitions")) is not int
        or population.get("count") != 270
        or population.get("outer_partitions") != 90
        or population.get("models") != list(MODEL_DEPTHS)
        or population.get("dataset_partition_counts") != expected_partition_counts
        or not _nonempty(population.get("derivation"))
    ):
        codes.extend(["plan_schema_invalid", "outer_refit_population_mismatch"])

    sampling = plan["sampling"]
    if (
        not _exact_keys(sampling, SAMPLING_FIELDS)
        or type(sampling.get("seed")) is not int
        or sampling.get("strata")
        != [
            "dataset_id",
            "model_id",
            "candidate_proxy",
            "outer_repeat",
            "outer_fold",
            "mode",
        ]
        or type(sampling.get("minimum_repetitions")) is not int
        or type(sampling.get("warmup_per_stratum")) is not int
        or type(sampling.get("measured_per_stratum")) is not int
        or type(sampling.get("maximum_tasks")) is not int
        or type(sampling.get("maximum_measured_tasks")) is not int
        or sampling.get("minimum_repetitions") != 2
        or sampling.get("warmup_per_stratum") != 1
        or sampling.get("measured_per_stratum") != 2
        or sampling.get("maximum_tasks") != 324
        or sampling.get("maximum_measured_tasks") != 216
        or not _nonempty(sampling.get("proxy_limitation"))
        or sampling.get("stop_conditions")
        != [
            "per_sample_failure",
            "wall_clock_budget",
            "artifact_budget",
            "required_coverage_incomplete",
        ]
    ):
        codes.append("plan_schema_invalid")

    timing = plan["timing_contract"]
    if (
        not _exact_keys(timing, TIMING_CONTRACT_FIELDS)
        or timing.get("clock") != "time.perf_counter_monotonic"
        or timing.get("additive_components") != list(ADDITIVE_COMPONENTS)
        or timing.get("non_additive_timings") != list(NON_ADDITIVE_TIMINGS)
        or timing.get("unknown_representation") is not None
        or timing.get("warmup_projection") != "forbidden"
        or timing.get("aggregate_outer_refit") != "sum(additive_components)"
        or timing.get("measured_phase")
        != "dispatch_to_validated_artifact_promotion_wall_clock"
        or timing.get("telemetry_collection")
        != "included_in_other_measured_orchestration"
    ):
        codes.append("plan_schema_invalid")

    execution = plan["execution"]
    if (
        not _exact_keys(execution, EXECUTION_FIELDS)
        or execution.get("classes") != sorted(EXECUTION_CLASSES)
        or execution.get("target_authorization")
        != "effective_authorization_and_locked_input_rebuild"
        or execution.get("synthetic_scope") != "pipeline_validation_only_non_scientific"
        or execution.get("output_collision") != "forbidden"
    ):
        codes.append("plan_schema_invalid")

    tasks = plan["tasks"]
    if type(tasks) is not list or len(tasks) != 324:
        codes.extend(["plan_task_schema_invalid", "plan_task_set_mismatch"])
        tasks = []
    ids: list[str] = []
    candidate_bindings: dict[str, tuple[str, str]] = {}
    for task in tasks:
        if not _exact_keys(task, TASK_FIELDS):
            codes.append("plan_task_schema_invalid")
            continue
        candidate = task["candidate"]
        if not _exact_keys(candidate, CANDIDATE_FIELDS):
            codes.append("plan_candidate_schema_invalid")
            continue
        model_id = task["model_id"]
        hidden = candidate["hidden_units"]
        candidate_valid = (
            type(hidden) is list
            and type(model_id) is str
            and model_id in MODEL_DEPTHS
            and len(hidden) == MODEL_DEPTHS.get(model_id)
            and all(_plain_int(unit, minimum=1) for unit in hidden)
            and hidden == sorted(hidden, reverse=True)
            and _plain_float(candidate["dropout"], maximum=1.0)
            and _plain_float(candidate["l2"])
            and _plain_float(candidate["learning_rate"], minimum=1e-300)
            and type(candidate["batch_normalization"]) is bool
        )
        if not candidate_valid:
            codes.append("plan_candidate_schema_invalid")
        dataset_id = task["dataset_id"]
        classification = task["classification"]
        repetition = task["repetition"]
        task_valid = (
            type(dataset_id) is str
            and dataset_id in DATASET_OUTER_REPEATS
            and type(model_id) is str
            and model_id in MODEL_DEPTHS
            and type(task["candidate_proxy"]) is str
            and task["candidate_proxy"] in PROXIES
            and _nonempty(task["candidate_id"])
            and _plain_int(task["outer_repeat"])
            and task["outer_repeat"] < DATASET_OUTER_REPEATS.get(dataset_id, 0)
            and type(task["outer_fold"]) is int
            and task["outer_fold"] in (0, 1)
            and type(task["dataset_size_class"]) is str
            and task["dataset_size_class"] in ("small_or_medium", "large")
            and task["feature_count_class"] == "materialize_at_execution"
            and type(task["mode"]) is str
            and task["mode"] in MODES
            and type(task["worker_count"]) is int
            and task["worker_count"] == MODES.get(task["mode"])
            and type(classification) is str
            and classification in ("warmup", "measured")
            and type(repetition) is int
            and repetition in ((0,) if classification == "warmup" else (0, 1))
            and type(task["seed"]) is int
            and task["seed"] == sampling.get("seed", 0) + repetition
            and _digest(task["sample_id"])
        )
        if not task_valid:
            codes.append("plan_task_schema_invalid")
        if (
            type(task["mode"]) is str
            and task["mode"] in MODES
            and task["worker_count"] != MODES[task["mode"]]
        ):
            codes.append("execution_mode_worker_mismatch")
        identity = {key: value for key, value in task.items() if key != "sample_id"}
        try:
            identity_matches = task["sample_id"] == sha256_canonical(identity)
        except (TypeError, ValueError):
            identity_matches = False
        if not identity_matches:
            codes.append("sample_identity_mismatch")
        if type(task["sample_id"]) is str:
            ids.append(task["sample_id"])
        else:
            codes.append("plan_task_schema_invalid")
        try:
            binding = (model_id, sha256_canonical(candidate))
        except (TypeError, ValueError):
            binding = (model_id, "invalid")
        candidate_id = task["candidate_id"]
        if _nonempty(candidate_id):
            previous = candidate_bindings.setdefault(candidate_id, binding)
        else:
            previous = None
        if previous != binding or binding[1] == "invalid":
            codes.append("plan_candidate_schema_invalid")

    if len(ids) != len(set(ids)):
        codes.extend(["duplicate_sample_identity", "plan_task_set_mismatch"])
    if tasks:
        try:
            if tasks != sorted(tasks, key=_task_sort_key):
                codes.append("plan_task_set_mismatch")
        except (KeyError, ValueError, TypeError):
            codes.append("plan_task_schema_invalid")
    measured = [x for x in tasks if x.get("classification") == "measured"]
    groups: dict[tuple[Any, ...], int] = defaultdict(int)
    for task in measured:
        try:
            groups[
                (
                    task["dataset_id"],
                    task["model_id"],
                    task["candidate_proxy"],
                    task["mode"],
                )
            ] += 1
        except (KeyError, TypeError):
            codes.append("plan_task_schema_invalid")
    if (
        len(measured) != 216
        or len(groups) != 108
        or any(count != 2 for count in groups.values())
    ):
        codes.extend(["insufficient_repetitions", "plan_task_set_mismatch"])
    if codes:
        raise P7C4B2CError(",".join(sorted(set(codes))))
    return {
        "valid": True,
        "population_count": 270,
        "tasks": len(tasks),
        "measured_tasks": len(measured),
        "strata": len(groups),
    }


def rebuild_canonical_plan(repo_root: Path) -> dict[str, Any]:
    """Rebuild the target authority only from the locked scientific inputs."""
    root = repo_root.resolve()
    expected_rates = None
    try:
        manifest = load_manifest(
            LOCKED_SCIENTIFIC_MANIFEST
            if root == Path.cwd().resolve()
            else root / LOCKED_SCIENTIFIC_MANIFEST,
            repo_root=root,
        )
        expected = build_plan(manifest)
    except (
        OSError,
        P7C4B2AError,
        P7C4B2CError,
        KeyError,
        TypeError,
        ValueError,
    ) as exc:
        raise P7C4B2CError("plan_locked_input_mismatch") from exc
    return expected


def validate_canonical_plan(plan: dict[str, Any], repo_root: Path) -> dict[str, Any]:
    """Return a rebuilt canonical plan after strict validation and exact comparison."""
    validate_plan(plan)
    expected = rebuild_canonical_plan(repo_root)
    if plan["scientific_manifest_digest"] != expected["scientific_manifest_digest"]:
        raise P7C4B2CError("plan_locked_input_mismatch")
    if sha256_canonical(plan["tasks"]) != sha256_canonical(expected["tasks"]):
        raise P7C4B2CError("plan_task_set_mismatch")
    if sha256_canonical(plan) != sha256_canonical(expected):
        raise P7C4B2CError("plan_not_canonical")
    return expected


def validate_sample(
    record: dict[str, Any], task: dict[str, Any], manifest: dict[str, Any]
) -> list[str]:
    codes = []
    if record.get("schema_version") != SCHEMA_VERSION:
        codes.append("unsupported_schema_version")
    for key in (
        "sample_id",
        "dataset_id",
        "model_id",
        "candidate_proxy",
        "outer_repeat",
        "outer_fold",
        "mode",
        "worker_count",
        "classification",
        "repetition",
        "seed",
    ):
        if record.get(key) != task.get(key):
            codes.append("sample_identity_mismatch")
            break
    if record.get("plan_digest") != manifest.get("plan_digest"):
        codes.append("plan_hash_mismatch")
    if not record.get("git_commit"):
        codes.append("git_provenance_missing")
    if record.get("execution_class") != manifest.get("execution_class"):
        codes.append("execution_class_mismatch")
    if record.get("input_hash") != sha256_canonical(record.get("input_identity")):
        codes.append("input_hash_mismatch")
    if record.get("mode") not in MODES or record.get("worker_count") != MODES.get(
        record.get("mode")
    ):
        codes.append("execution_mode_worker_mismatch")
    started, ended = record.get("started_monotonic"), record.get("completed_monotonic")
    if (
        not _finite_nonnegative(started)
        or not _finite_nonnegative(ended)
        or ended < started
    ):
        codes.append("invalid_timestamp_order")
    for field in TIMING_FIELDS:
        if not _finite_nonnegative(record.get(field), nullable=True):
            codes.append("invalid_timing_component")
            break
    components = [record.get(field) for field in ADDITIVE_COMPONENTS]
    aggregate = record.get("aggregate_outer_refit_runtime_seconds")
    if any(value is None for value in components) or aggregate is None:
        codes.append("required_component_unknown")
    elif not math.isclose(sum(components), aggregate, rel_tol=1e-9, abs_tol=1e-6):
        codes.append("invalid_additivity_semantics")
    enclosing = (
        ended - started
        if _finite_nonnegative(started) and _finite_nonnegative(ended)
        else None
    )
    if enclosing is not None and any(
        value is not None and value > enclosing + 1e-6 for value in components
    ):
        codes.append("component_exceeds_enclosing_interval")
    if (
        record.get("classification") == "warmup"
        and record.get("projection_eligible") is not False
    ):
        codes.append("warmup_mixed_into_projection")
    if record.get("status") != "completed":
        codes.append("failed_sample")
    return sorted(set(codes))


def summarize(
    records: list[dict[str, Any]],
    plan: dict[str, Any],
    *,
    expected_tasks: list[dict[str, Any]] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    measured = [
        x
        for x in records
        if x.get("classification") == "measured" and x.get("status") == "completed"
    ]
    expected = [
        x
        for x in (expected_tasks if expected_tasks is not None else plan["tasks"])
        if x["classification"] == "measured"
    ]
    expected_groups = {
        (x["dataset_id"], x["model_id"], x["candidate_proxy"], x["mode"])
        for x in expected
    }
    actual_groups: dict[tuple[Any, ...], list[float]] = defaultdict(list)
    for record in measured:
        actual_groups[
            (
                record["dataset_id"],
                record["model_id"],
                record["candidate_proxy"],
                record["mode"],
            )
        ].append(record["aggregate_outer_refit_runtime_seconds"])
    incomplete = [
        list(key)
        for key in sorted(expected_groups)
        if len(actual_groups.get(key, [])) < 2
    ]
    coverage = {
        "schema_version": SCHEMA_VERSION,
        "expected_measured": len(expected),
        "completed_measured": len(measured),
        "expected_strata": len(expected_groups),
        "covered_strata": sum(
            len(actual_groups.get(key, [])) >= 2 for key in expected_groups
        ),
        "incomplete_strata": incomplete,
        "minimum_repetitions": 2,
    }
    strata = [
        {
            "dataset_id": key[0],
            "model_id": key[1],
            "candidate_proxy": key[2],
            "mode": key[3],
            "count": len(values),
            "median_outer_refit_seconds": median(values),
            "minimum_outer_refit_seconds": min(values),
            "maximum_outer_refit_seconds": max(values),
        }
        for key, values in sorted(actual_groups.items())
    ]
    return coverage, {"schema_version": SCHEMA_VERSION, "strata": strata}


def eligibility(
    *,
    artifact_valid: bool,
    execution_class: str,
    coverage_complete: bool,
    clean_overhead: bool,
    inner_evidence_valid: bool,
    total_elapsed: dict[str, float] | None,
    cost_complete: bool,
    high_severity_warnings: list[str] | None = None,
) -> dict[str, Any]:
    codes = []
    if not artifact_valid:
        codes.append("invalid_artifact_evidence")
    if execution_class != "target_preflight":
        codes.append("synthetic_evidence_not_target_evidence")
    if not coverage_complete:
        codes.append("outer_refit_coverage_incomplete")
    if not clean_overhead:
        codes.append("clean_overhead_measurement_missing")
    if not inner_evidence_valid:
        codes.append("inner_fit_evidence_missing")
    if total_elapsed is None:
        codes.append("required_component_unknown")
    if not cost_complete:
        codes.append("operator_price_input_missing")
    if high_severity_warnings:
        codes.append("high_severity_warning_present")
    return {
        "schema_version": SCHEMA_VERSION,
        "execution_plan_eligible": not codes,
        "reason_codes": sorted(codes),
    }


def validate_combined_projection_sources(
    records: list[dict[str, Any]],
    plan: dict[str, Any],
    artifact_reports: list[dict[str, Any]],
) -> dict[str, Any]:
    """Require an exact, duplicate-free canonical task set before projection."""
    expected_ids = [task["sample_id"] for task in plan["tasks"]]
    actual_ids = [record.get("sample_id") for record in records]
    codes: list[str] = []
    if not artifact_reports or any(
        report.get("valid") is not True for report in artifact_reports
    ):
        codes.append("invalid_artifact_evidence")
    if len(actual_ids) != len(set(actual_ids)):
        codes.append("duplicate_projection_sample")
    if set(actual_ids) - set(expected_ids):
        codes.append("unexpected_projection_sample")
    if set(expected_ids) - set(actual_ids):
        codes.append("incomplete_projection_task_scope")
    return {
        "valid": not codes,
        "reason_codes": sorted(set(codes)),
        "expected_tasks": len(expected_ids),
        "completed_tasks": len(actual_ids),
        "evidence_digest": sha256_canonical(records),
        "source_artifact_hashes": [
            report.get("evidence_digest") for report in artifact_reports
        ],
    }


def validate_combined_projection_identity(
    outer_runs: list[dict[str, Any]],
    inner_runs: list[dict[str, Any]],
    outer_plan: dict[str, Any],
) -> dict[str, Any]:
    """Cross-bind the exact two outer and two inner validator-passed run roots."""
    codes: list[str] = []
    required_outer = {"run_directory", "manifest", "environment", "validation"}
    required_inner = {
        "run_directory",
        "manifest",
        "profile",
        "plan",
        "environment",
        "proposal",
        "authorization",
        "validation",
    }
    if len(outer_runs) != 2 or any(
        not isinstance(run, dict) or set(run) != required_outer for run in outer_runs
    ):
        codes.append("outer_run_contract_mismatch")
    if len(inner_runs) != 2 or any(
        not isinstance(run, dict) or set(run) != required_inner for run in inner_runs
    ):
        codes.append("inner_run_contract_mismatch")
    if codes:
        return {"valid": False, "reason_codes": sorted(set(codes))}

    source_shas: list[Any] = []
    outer_modes: list[Any] = []
    outer_plan_digests: list[Any] = []
    scientific_digests: list[Any] = []
    run_ids: list[Any] = []
    output_paths: list[Any] = []
    environment_digests: list[Any] = []
    proposal_digests: list[Any] = []
    authorization_digests: list[Any] = []
    for run in outer_runs:
        manifest = run["manifest"]
        environment = run["environment"]
        validation = run["validation"]
        provenance = (
            manifest.get("authorization_provenance")
            if isinstance(manifest, dict)
            else None
        )
        if validation.get("valid") is not True:
            codes.append("invalid_artifact_evidence")
        if (
            not isinstance(provenance, dict)
            or manifest.get("execution_class") != "target_preflight"
            or provenance.get("execution_stage") != "target_projection_preflight"
        ):
            codes.append("projection_execution_stage_mismatch")
            provenance = {}
        mode = manifest.get("mode")
        outer_modes.append(mode)
        if provenance.get("execution_mode") != mode:
            codes.append("projection_mode_identity_mismatch")
        run_directory = run["run_directory"]
        if (
            not isinstance(run_directory, str)
            or not run_directory
            or manifest.get("run_id") != Path(run_directory).name
            or provenance.get("normalized_output_directory") != run_directory
        ):
            codes.append("projection_output_identity_mismatch")
        source_shas.extend(
            [provenance.get("git_commit"), environment.get("git_commit")]
        )
        outer_plan_digests.append(manifest.get("plan_digest"))
        scientific_digests.append(manifest.get("scientific_manifest_digest"))
        run_ids.append(manifest.get("run_id"))
        output_paths.append(run_directory)
        environment_digests.append(provenance.get("target_environment_digest"))
        proposal_digests.append(provenance.get("proposal_digest"))
        authorization_digests.append(provenance.get("authorization_digest"))
    if set(outer_modes) != set(MODES) or len(outer_modes) != len(set(outer_modes)):
        codes.append("outer_mode_scope_mismatch")
    if set(outer_plan_digests) != {outer_plan.get("plan_digest")}:
        codes.append("combined_plan_hash_mismatch")

    inner_modes: list[Any] = []
    inner_plan_digests: list[Any] = []
    inner_run_ids: list[Any] = []
    inner_paths: list[Any] = []
    inner_profile_digests: list[Any] = []
    inner_environment_digests: list[Any] = []
    inner_proposal_digests: list[Any] = []
    inner_authorization_digests: list[Any] = []
    for run in inner_runs:
        manifest = run["manifest"]
        profile = run["profile"]
        plan = run["plan"]
        environment = run["environment"]
        proposal = run["proposal"]
        authorization = run["authorization"]
        validation = run["validation"]
        if validation.get("valid") is not True:
            codes.append("invalid_inner_artifact_evidence")
        try:
            inner_reports = (
                validate_inner_environment(environment, plan, profile),
                validate_inner_proposal(proposal, environment, plan, profile),
                validate_inner_authorization(
                    authorization,
                    proposal,
                    environment,
                    plan,
                    profile,
                    enforce_current_expiry=False,
                ),
            )
        except (TypeError, KeyError, ValueError):
            inner_reports = ()
        if len(inner_reports) != 3 or any(
            report.get("valid") is not True for report in inner_reports
        ):
            codes.append("invalid_inner_authorization")
        mode = manifest.get("mode")
        inner_modes.append(mode)
        run_directory = run["run_directory"]
        if (
            manifest.get("evidence_scope") != "target_single_vm_measured"
            or profile.get("machine_role") != "intended_single_vm_target"
            or not isinstance(run_directory, str)
            or not run_directory
            or manifest.get("run_id") != Path(run_directory).name
            or manifest.get("normalized_output_directory") != run_directory
            or manifest.get("machine_profile_digest") != profile.get("profile_digest")
            or manifest.get("plan_digest") != plan.get("plan_digest")
            or manifest.get("execution_stage") != INNER_TARGET_EXECUTION_STAGE
            or manifest.get("target_environment_digest")
            != environment.get("environment_digest")
            or manifest.get("proposal_digest") != proposal.get("proposal_digest")
            or manifest.get("authorization_digest")
            != authorization.get("authorization_digest")
        ):
            codes.append("inner_run_identity_mismatch")
        source_shas.append(profile.get("git_commit"))
        scientific_digests.extend(
            [
                manifest.get("scientific_manifest_digest"),
                profile.get("scientific_manifest_digest"),
            ]
        )
        inner_plan_digests.append(manifest.get("plan_digest"))
        inner_run_ids.append(manifest.get("run_id"))
        inner_paths.append(run_directory)
        inner_profile_digests.append(profile.get("profile_digest"))
        inner_environment_digests.append(environment.get("environment_digest"))
        inner_proposal_digests.append(proposal.get("proposal_digest"))
        inner_authorization_digests.append(authorization.get("authorization_digest"))
    if set(inner_modes) != set(MODES) or len(inner_modes) != len(set(inner_modes)):
        codes.append("inner_mode_scope_mismatch")
    if len(set(inner_plan_digests)) != 1:
        codes.append("inner_plan_hash_mismatch")
    if len(set(scientific_digests)) != 1 or None in scientific_digests:
        codes.append("scientific_manifest_digest_mismatch")
    if any(
        not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{40}", value) is None
        for value in source_shas
    ):
        codes.append("git_provenance_mismatch")
    for values, code in (
        (run_ids, "outer_run_identity_collision"),
        (output_paths, "outer_output_identity_collision"),
        (environment_digests, "outer_environment_identity_collision"),
        (proposal_digests, "outer_proposal_identity_collision"),
        (authorization_digests, "outer_authorization_identity_collision"),
        (inner_run_ids, "inner_run_identity_collision"),
        (inner_paths, "inner_output_identity_collision"),
        (inner_profile_digests, "inner_environment_identity_collision"),
        (inner_environment_digests, "inner_environment_identity_collision"),
        (inner_proposal_digests, "inner_proposal_identity_collision"),
        (inner_authorization_digests, "inner_authorization_identity_collision"),
    ):
        if any(not isinstance(value, str) or not value for value in values) or len(
            set(values)
        ) != len(values):
            codes.append(code)
    return {
        "valid": not codes,
        "reason_codes": sorted(set(codes)),
        # Source revisions record implementation provenance.  They need not be
        # identical when every scientific identity above is independently
        # locked and validated (the inner and outer plans are intentionally
        # different protocol plans).  Consumers must retain the complete set
        # rather than inventing one representative commit.
        "source_git_commit": source_shas[0]
        if len(set(source_shas)) == 1 and not codes
        else None,
        "source_git_commits": sorted(set(source_shas)) if not codes else [],
        "scientific_identity_compatible": not codes,
        "outer_modes": sorted(value for value in outer_modes if isinstance(value, str)),
        "inner_modes": sorted(value for value in inner_modes if isinstance(value, str)),
    }


def _validated_inner_elapsed(
    value: dict[str, Any] | None, selected_mode: Any
) -> dict[str, float] | None:
    required = {
        "schema_version",
        "artifact_type",
        "valid_for_combination",
        "selected_mode",
        "conditional_elapsed_seconds",
        "source_evidence_digest",
        "source_artifact_hashes",
    }
    if not isinstance(value, dict) or set(value) != required:
        return None
    elapsed = value.get("conditional_elapsed_seconds")
    if (
        value.get("schema_version") != 1
        or value.get("artifact_type") != "p7c4b2b_validated_inner_projection"
        or value.get("valid_for_combination") is not True
        or value.get("selected_mode") != selected_mode
        or not _digest(value.get("source_evidence_digest"))
        or not isinstance(value.get("source_artifact_hashes"), list)
        or not value["source_artifact_hashes"]
        or any(not _digest(item) for item in value["source_artifact_hashes"])
        or not isinstance(elapsed, dict)
        or set(elapsed) != {"point", "lower", "upper"}
        or any(not _plain_float(elapsed.get(key), minimum=0.0) for key in elapsed)
        or elapsed["lower"] > elapsed["point"]
        or elapsed["point"] > elapsed["upper"]
    ):
        return None
    return {key: float(elapsed[key]) for key in ("point", "lower", "upper")}


OVERHEAD_EVENT_COUNTS = {
    "canonical_inner_fits": 54_000,
    "canonical_outer_refits": 270,
}
OVERHEAD_METHOD_IDENTITY = "operator_reviewed_additive_canonical_orchestration_v1"
OVERHEAD_MEASUREMENT_BOUNDARY = "enclosing_external_orchestration_and_io_minus_excluded_primitive"
OVERHEAD_EXCLUDED_NON_ADDITIVE = [
    "preprocessing_elapsed_seconds",
    "model_fit_elapsed_seconds",
    "prediction_elapsed_seconds",
    "metric_elapsed_seconds",
    "artifact_write_elapsed_seconds",
    "other_measured_orchestration_elapsed_seconds",
    "worker_process_startup_elapsed_seconds",
    "task_dispatch_or_queue_elapsed_seconds",
    "measured_phase_elapsed_seconds",
    "bounded_observed_elapsed_over_ideal_capacity_seconds",
]


def overhead_artifact_digest(value: dict[str, Any]) -> str:
    return sha256_canonical(
        {key: item for key, item in value.items() if key != "artifact_digest"}
    )


COMBINED_PROJECTION_ARTIFACT_TYPE = "p7c4b2c_combined_canonical_projection"


def combined_projection_digest(value: dict[str, Any]) -> str:
    """Digest the persisted combined projection without its self-reference."""
    return sha256_canonical(
        {key: item for key, item in value.items() if key != "combined_projection_digest"}
    )


def execution_plan_binding_from_combined_projection(
    value: Any,
) -> dict[str, Any] | None:
    """Return the exact B2c evidence binding accepted for execution planning."""
    if not isinstance(value, dict):
        return None
    total = value.get("total_canonical_elapsed_seconds")
    cost = value.get("cost_projection")
    source_hashes = value.get("source_artifact_hashes")
    source_commits = value.get("source_git_commits")
    required_digests = (
        value.get("source_evidence_digest"),
        value.get("inner_projection_source_evidence_digest"),
        value.get("overhead_mapping_digest"),
        value.get("overhead_measurement_digest"),
        value.get("price_input_digest"),
        value.get("locked_plan_digest"),
        value.get("scientific_manifest_digest"),
        value.get("combined_projection_digest"),
    )
    if (
        value.get("artifact_type") != COMBINED_PROJECTION_ARTIFACT_TYPE
        or value.get("schema_version") != SCHEMA_VERSION
        or value.get("status") != "complete"
        or value.get("execution_plan_eligible") is not True
        or value.get("scientific_projection_eligible") is not True
        or value.get("canonical_scientific_execution_authorized") is not False
        or value.get("combined_projection_digest") != combined_projection_digest(value)
        or not all(_digest(item) for item in required_digests)
        or not _valid_git_commit_set(source_commits)
        or not isinstance(source_hashes, list)
        or not source_hashes
        or any(not _digest(item) for item in source_hashes)
        or not isinstance(total, dict)
        or set(total) != {"point", "lower", "upper"}
        or any(
            not _plain_float(total.get(key), minimum=0.0) or total[key] <= 0
            for key in total
        )
        or not (total["lower"] <= total["point"] <= total["upper"])
        or not isinstance(cost, dict)
        or set(cost) != {
            "currency", "point", "lower", "upper", "price_per_hour", "vm_count",
            "billing_unit", "pricing_timestamp", "source",
        }
        or any(
            not _plain_float(cost.get(key), minimum=0.0) or cost[key] <= 0
            for key in ("point", "lower", "upper", "price_per_hour")
        )
        or not _plain_int(cost.get("vm_count"), minimum=1)
        or not all(isinstance(cost.get(key), str) and cost[key] for key in (
            "currency", "billing_unit", "pricing_timestamp", "source",
        ))
        or not (cost["lower"] <= cost["point"] <= cost["upper"])
    ):
        return None
    multiplier = float(cost["price_per_hour"]) * int(cost["vm_count"]) / 3600
    if any(float(cost[key]) != float(total[key]) * multiplier for key in total):
        return None
    return {
        "combined_projection_digest": value["combined_projection_digest"],
        "locked_plan_digest": value["locked_plan_digest"],
        "scientific_manifest_digest": value["scientific_manifest_digest"],
        "source_evidence_digest": value["source_evidence_digest"],
        "source_artifact_hashes": source_hashes,
        "inner_projection_source_evidence_digest": value[
            "inner_projection_source_evidence_digest"
        ],
        "overhead_mapping_digest": value["overhead_mapping_digest"],
        "overhead_measurement_digest": value["overhead_measurement_digest"],
        "price_input_digest": value["price_input_digest"],
        "source_git_commits": source_commits,
        "selected_mode": value["selected_mode"],
        "runtime_range": {
            "status": "complete_total_elapsed_supported",
            **total,
        },
        "cost_range": cost,
    }


def validate_combined_execution_projection(value: Any) -> dict[str, Any]:
    """Fail closed unless a persisted B2c projection can drive planning."""
    binding = execution_plan_binding_from_combined_projection(value)
    return {
        "valid": binding is not None,
        "reason_codes": [] if binding is not None else ["combined_projection_invalid"],
        "execution_plan_binding": binding,
    }


def overhead_measurement_digest(value: dict[str, Any]) -> str:
    return sha256_canonical({key: item for key, item in value.items() if key != "measurement_digest"})


def _valid_git_commit_set(value: Any) -> bool:
    """Require a non-empty canonical set rather than a representative SHA."""
    return (
        isinstance(value, list)
        and bool(value)
        and all(
            isinstance(item, str) and re.fullmatch(r"[0-9a-f]{40}", item)
            for item in value
        )
        and value == sorted(set(value))
    )


def derive_overhead_mapping(
    measurement: dict[str, Any], *, artifact_validation: dict[str, Any],
    plan: dict[str, Any], inner_projection: dict[str, Any] | None,
) -> dict[str, Any]:
    """Derive (never hand-enter) canonical overhead from a bounded clean measurement."""
    required = {
        "schema_version", "artifact_type", "measurement_run_directory",
        "measurement_plan_digest", "implementation_git_commit",
        "locked_scientific_plan_digest", "selected_mode", "measurement_boundary",
        "measured_task_ids", "measured_task_set_digest", "observed_event_counts",
        "observed_event_overhead_seconds", "excluded_non_additive_components",
        "run_evidence_digest", "measurement_digest",
    }
    source_commits = artifact_validation.get("source_git_commits")
    if source_commits is None:
        source_commit = artifact_validation.get("source_git_commit")
        source_commits = [source_commit] if source_commit is not None else []
    references = sorted([*artifact_validation.get("source_artifact_hashes", []), *((inner_projection or {}).get("source_artifact_hashes", []))])
    counts = measurement.get("observed_event_counts") if isinstance(measurement, dict) else None
    observed = measurement.get("observed_event_overhead_seconds") if isinstance(measurement, dict) else None
    valid = (
        isinstance(artifact_validation, dict)
        and artifact_validation.get("valid") is True
        and _valid_git_commit_set(source_commits)
        and isinstance(artifact_validation.get("source_artifact_hashes"), list)
        and bool(artifact_validation["source_artifact_hashes"])
        and all(_digest(item) for item in artifact_validation["source_artifact_hashes"])
        and _validated_inner_elapsed(
            inner_projection,
            measurement.get("selected_mode") if isinstance(measurement, dict) else None,
        )
        is not None
        and isinstance(measurement, dict)
        and set(measurement) == required
        and measurement.get("schema_version") == 2
        and measurement.get("artifact_type") == "p7c4b2_clean_orchestration_io_measurement"
        and isinstance(measurement.get("implementation_git_commit"), str)
        and re.fullmatch(r"[0-9a-f]{40}", measurement["implementation_git_commit"]) is not None
        and measurement.get("locked_scientific_plan_digest") == plan.get("plan_digest")
        and measurement.get("selected_mode") in MODES
        and measurement.get("measurement_boundary") == OVERHEAD_MEASUREMENT_BOUNDARY
        and isinstance(counts, dict) and set(counts) == {"inner_fit_overhead", "outer_refit_overhead"}
        and counts == {"inner_fit_overhead": 2, "outer_refit_overhead": 2}
        and isinstance(observed, dict) and set(observed) == set(counts)
        and all(_plain_float(observed.get(key), minimum=0.0) and observed[key] > 0 for key in observed)
        and measurement.get("excluded_non_additive_components") == OVERHEAD_EXCLUDED_NON_ADDITIVE
        and isinstance(measurement.get("measured_task_ids"), list) and len(measurement["measured_task_ids"]) == 4
        and len(set(measurement["measured_task_ids"])) == 4
        and measurement.get("measured_task_set_digest") == sha256_canonical(sorted(measurement["measured_task_ids"]))
        and _digest(measurement.get("run_evidence_digest"))
        and measurement.get("measurement_digest") == overhead_measurement_digest(measurement)
    )
    if not valid:
        raise P7C4B2CError("invalid_clean_overhead_measurement")
    rates = {
        "canonical_inner_fits": float(observed["inner_fit_overhead"]) / int(counts["inner_fit_overhead"]),
        "canonical_outer_refits": float(observed["outer_refit_overhead"]) / int(counts["outer_refit_overhead"]),
    }
    projected = sum(rates[key] * OVERHEAD_EVENT_COUNTS[key] for key in OVERHEAD_EVENT_COUNTS)
    value = {
        "schema_version": 2, "artifact_type": "p7c4b2_outer_projection_overhead",
        "source_git_commits": source_commits, "locked_plan_digest": plan["plan_digest"],
        "selected_mode": measurement["selected_mode"], "method_identity": "bounded_clean_orchestration_io_event_rate_v2",
        "event_counts": OVERHEAD_EVENT_COUNTS, "event_overhead_seconds": {"canonical_orchestration_and_io": projected},
        "outer_refits_parallel": True, "measurement_digest": measurement["measurement_digest"],
        "measurement": measurement,
        "measurement_boundary": measurement["measurement_boundary"], "observed_event_counts": counts,
        "observed_event_overhead_seconds": observed, "excluded_non_additive_components": OVERHEAD_EXCLUDED_NON_ADDITIVE,
        "per_event_overhead_seconds": rates,
        "source_evidence_references": references, "source_evidence_digest": sha256_canonical({"source_evidence_references": references}),
    }
    value["artifact_digest"] = overhead_artifact_digest(value)
    return value


def _validated_overhead_mapping(
    value: dict[str, Any] | None,
    *,
    artifact_validation: dict[str, Any],
    plan: dict[str, Any],
    inner_projection: dict[str, Any] | None,
) -> dict[str, Any] | None:
    required = {
        "schema_version",
        "artifact_type",
        "source_git_commits",
        "locked_plan_digest",
        "selected_mode",
        "method_identity",
        "event_counts",
        "event_overhead_seconds",
        "outer_refits_parallel",
        "source_evidence_references",
        "source_evidence_digest",
        "measurement_digest",
        "measurement",
        "measurement_boundary",
        "observed_event_counts",
        "observed_event_overhead_seconds",
        "per_event_overhead_seconds",
        "excluded_non_additive_components",
        "artifact_digest",
    }
    if not isinstance(value, dict) or set(value) != required:
        return None
    references = sorted(
        [
            *artifact_validation.get("source_artifact_hashes", []),
            *((inner_projection or {}).get("source_artifact_hashes", [])),
        ]
    )
    overhead = value.get("event_overhead_seconds")
    counts = value.get("observed_event_counts")
    observed = value.get("observed_event_overhead_seconds")
    try:
        exact_derivation = derive_overhead_mapping(
            value.get("measurement"), artifact_validation=artifact_validation,
            plan=plan, inner_projection=inner_projection,
        )
    except P7C4B2CError:
        exact_derivation = None
    try:
        expected_rates = {
            "canonical_inner_fits": float(observed["inner_fit_overhead"]) / int(counts["inner_fit_overhead"]),
            "canonical_outer_refits": float(observed["outer_refit_overhead"]) / int(counts["outer_refit_overhead"]),
        }
        expected = sum(expected_rates[key] * OVERHEAD_EVENT_COUNTS[key] for key in OVERHEAD_EVENT_COUNTS)
    except (KeyError, TypeError, ValueError, ZeroDivisionError):
        expected = None
    if (
        value.get("schema_version") != 2
        or value.get("artifact_type") != "p7c4b2_outer_projection_overhead"
        or exact_derivation is None
        or value.get("source_git_commits")
        != exact_derivation.get("source_git_commits")
        or value.get("locked_plan_digest") != plan.get("plan_digest")
        or value.get("selected_mode") not in MODES
        or value.get("method_identity") != "bounded_clean_orchestration_io_event_rate_v2"
        or value.get("event_counts") != OVERHEAD_EVENT_COUNTS
        or not isinstance(overhead, dict)
        or set(overhead) != {"canonical_orchestration_and_io"}
        or not _plain_float(overhead.get("canonical_orchestration_and_io"), minimum=0.0)
        or overhead["canonical_orchestration_and_io"] <= 0
        or not isinstance(value.get("outer_refits_parallel"), bool)
        or not _digest(value.get("measurement_digest"))
        or exact_derivation != value
        or value.get("measurement_boundary") != OVERHEAD_MEASUREMENT_BOUNDARY
        or counts != {"inner_fit_overhead": 2, "outer_refit_overhead": 2}
        or not isinstance(observed, dict) or set(observed) != set(counts or {})
        or any(not _plain_float(observed.get(key), minimum=0.0) or observed[key] <= 0 for key in observed)
        or expected_rates is None
        or value.get("per_event_overhead_seconds") != expected_rates
        or value.get("excluded_non_additive_components") != OVERHEAD_EXCLUDED_NON_ADDITIVE
        or expected is None or float(overhead["canonical_orchestration_and_io"]) != expected
        or references != value.get("source_evidence_references")
        or not references
        or any(not _digest(item) for item in references)
        or value.get("source_evidence_digest")
        != sha256_canonical({"source_evidence_references": references})
        or value.get("artifact_digest") != overhead_artifact_digest(value)
    ):
        return None
    return {
        **value,
        "projected_seconds": float(overhead["canonical_orchestration_and_io"]),
    }


def _validated_price_input(value: dict[str, Any] | None) -> dict[str, Any] | None:
    if not isinstance(value, dict) or set(value) != {
        "price_per_hour",
        "currency",
        "billing_unit",
        "pricing_timestamp",
        "source",
        "vm_count",
    }:
        return None
    try:
        pricing_timestamp = datetime.fromisoformat(
            str(value.get("pricing_timestamp", "")).replace("Z", "+00:00")
        )
    except ValueError:
        pricing_timestamp = None
    if (
        not _plain_float(value.get("price_per_hour"), minimum=0.0)
        or value.get("price_per_hour") <= 0
        or not _nonempty(value.get("currency"))
        or not _nonempty(value.get("billing_unit"))
        or pricing_timestamp is None
        or pricing_timestamp.tzinfo is None
        or not _nonempty(value.get("source"))
        or not _plain_int(value.get("vm_count"), minimum=1)
    ):
        return None
    return value


def project_validated(
    records: list[dict[str, Any]],
    plan: dict[str, Any],
    *,
    artifact_validation: dict[str, Any],
    execution_class: str,
    inner_projection: dict[str, Any] | None = None,
    overhead_mapping: dict[str, Any] | None = None,
    price_input: dict[str, Any] | None = None,
    allow_controlled_fixture_eligibility: bool = False,
) -> dict[str, Any]:
    """Create a projection only from a validator PASS bound to these artifacts."""
    valid_source = artifact_validation.get("valid") is True and artifact_validation.get(
        "evidence_digest"
    ) == sha256_canonical(records)
    coverage, summary = summarize(records, plan)
    coverage_complete = coverage["covered_strata"] == coverage["expected_strata"]
    controlled = (
        execution_class == "controlled_target_fixture"
        and allow_controlled_fixture_eligibility
    )
    target = execution_class == "target_preflight" or controlled
    warnings = ["proxy_based_outer_refit_projection"]
    if not valid_source or not target or not coverage_complete:
        gate = eligibility(
            artifact_valid=valid_source,
            execution_class="target_preflight" if controlled else execution_class,
            coverage_complete=coverage_complete,
            clean_overhead=False,
            inner_evidence_valid=False,
            total_elapsed=None,
            cost_complete=False,
        )
        if not coverage_complete:
            gate["reason_codes"] = sorted(
                set([*gate["reason_codes"], *SCIENTIFIC_COVERAGE_REASON_CODES])
            )
        return {
            "schema_version": SCHEMA_VERSION,
            "status": "incomplete",
            "source_evidence_digest": artifact_validation.get("evidence_digest"),
            "source_artifact_hashes": artifact_validation.get(
                "source_artifact_hashes", []
            ),
            "coverage": coverage,
            "total_canonical_elapsed_seconds": None,
            "warnings": warnings,
            "scientific_projection_eligible": False,
            "canonical_scientific_execution_authorized": False,
            **gate,
        }
    mapping = _validated_overhead_mapping(
        overhead_mapping,
        artifact_validation=artifact_validation,
        plan=plan,
        inner_projection=inner_projection,
    )
    selected_mode = mapping.get("selected_mode") if mapping else None
    inner_elapsed = _validated_inner_elapsed(inner_projection, selected_mode)
    strict_price = _validated_price_input(price_input)
    price = strict_price
    if controlled and allow_controlled_fixture_eligibility:
        mapping = overhead_mapping
        selected_mode = (mapping or {}).get("selected_mode")
        if inner_projection and inner_projection.get("valid_for_combination"):
            inner_elapsed = inner_projection.get("conditional_elapsed_seconds")
        price = price_input
    by_mode: dict[str, dict[str, Any]] = {}
    population_counts = plan["population"]["dataset_partition_counts"]
    for mode, workers in MODES.items():
        rows = [x for x in summary["strata"] if x["mode"] == mode]
        point = lower = upper = 0.0
        for row in rows:
            weight = population_counts[row["dataset_id"]] / 3
            point += weight * row["median_outer_refit_seconds"]
            lower += weight * row["minimum_outer_refit_seconds"]
            upper += weight * row["maximum_outer_refit_seconds"]
        scheduler_parallel = bool((mapping or {}).get("outer_refits_parallel", False))
        divisor = workers if scheduler_parallel else 1
        by_mode[mode] = {
            "aggregate_work_seconds": point,
            "conditional_elapsed_seconds": point / divisor,
            "lower_seconds": lower / divisor,
            "upper_seconds": upper / divisor,
            "worker_divisor": divisor,
        }
    mapping_complete = mapping is not None
    inner_valid = inner_elapsed is not None
    total = None
    if selected_mode in by_mode and mapping_complete and inner_valid:
        overhead = float(mapping["projected_seconds"])
        inner = inner_elapsed
        total = {
            "point": inner["point"]
            + by_mode[selected_mode]["conditional_elapsed_seconds"]
            + overhead,
            "lower": inner["lower"]
            + by_mode[selected_mode]["lower_seconds"]
            + overhead,
            "upper": inner["upper"]
            + by_mode[selected_mode]["upper_seconds"]
            + overhead,
        }
    gate = eligibility(
        artifact_valid=valid_source,
        execution_class="target_preflight" if controlled else execution_class,
        coverage_complete=coverage_complete,
        clean_overhead=mapping_complete,
        inner_evidence_valid=inner_valid,
        total_elapsed=total,
        cost_complete=price is not None,
        high_severity_warnings=[],
    )
    cost_projection = None
    if total is not None and strict_price is not None:
        multiplier = (
            float(strict_price["price_per_hour"]) * int(strict_price["vm_count"]) / 3600
        )
        cost_projection = {
            "currency": strict_price["currency"],
            "point": total["point"] * multiplier,
            "lower": total["lower"] * multiplier,
            "upper": total["upper"] * multiplier,
            "price_per_hour": strict_price["price_per_hour"],
            "vm_count": strict_price["vm_count"],
            "billing_unit": strict_price["billing_unit"],
            "pricing_timestamp": strict_price["pricing_timestamp"],
            "source": strict_price["source"],
        }
    value = {
        "schema_version": SCHEMA_VERSION,
        "artifact_type": COMBINED_PROJECTION_ARTIFACT_TYPE,
        "status": "complete" if gate["execution_plan_eligible"] else "incomplete",
        "locked_plan_digest": plan["plan_digest"],
        "scientific_manifest_digest": plan["scientific_manifest_digest"],
        "source_evidence_digest": artifact_validation["evidence_digest"],
        "source_artifact_hashes": artifact_validation.get("source_artifact_hashes", []),
        "source_git_commits": artifact_validation.get("source_git_commits", []),
        "coverage": coverage,
        "outer_refit_projection_by_mode": by_mode,
        "total_canonical_elapsed_seconds": total,
        "cost_projection": cost_projection,
        "selected_mode": selected_mode,
        "inner_projection_source_evidence_digest": (inner_projection or {}).get(
            "source_evidence_digest"
        ),
        "overhead_mapping_digest": (mapping or {}).get("artifact_digest"),
        "overhead_measurement_digest": (mapping or {}).get("measurement_digest"),
        "price_input_digest": sha256_canonical(strict_price)
        if strict_price is not None
        else None,
        "extrapolation_ratio": 270
        / max(len([x for x in records if x.get("classification") == "measured"]), 1),
        "warnings": warnings,
        "scientific_projection_eligible": gate["execution_plan_eligible"],
        "canonical_scientific_execution_authorized": False,
        **gate,
    }
    value["combined_projection_digest"] = combined_projection_digest(value)
    return value
