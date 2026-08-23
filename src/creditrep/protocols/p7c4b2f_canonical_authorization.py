"""Fail-closed, zero-submit controls for canonical scientific execution.

This module deliberately has no runner or submission API.  It binds a human
approval to the final schema-2 execution plan and can only prepare an immutable
launch record for a future, separately implemented canonical dispatcher.
"""

from __future__ import annotations

from copy import deepcopy
from datetime import UTC, datetime
import re
from pathlib import Path
from typing import Any

from creditrep.config.loader import sha256_canonical
from creditrep.protocols.p7c4b2b import (
    MODES,
    SCIENTIFIC_DIGEST,
    execution_plan_digest,
    machine_profile_digest,
    validate_execution_plan,
    validate_machine,
)
from creditrep.experiments.p7c4b2b_preflight import load_default_plan


SCHEMA_VERSION = 1
PROPOSAL_TYPE = "p7c4b2f_canonical_execution_approval_proposal"
AUTHORIZATION_TYPE = "p7c4b2f_canonical_execution_effective_authorization"
LAUNCH_TYPE = "p7c4b2f_canonical_execution_launch_preparation"
AUTHORIZATION_SCOPE = "canonical_scientific_execution"
APPROVAL_PHRASE = "APPROVE_P7_CANONICAL_SCIENTIFIC_EXECUTION"
GIT_RE = re.compile(r"^[0-9a-f]{40}$")
DIGEST_RE = re.compile(r"^[0-9a-f]{64}$")


class CanonicalAuthorizationError(ValueError):
    """Stable error raised by canonical approval controls."""


def _digest(value: Any) -> bool:
    return isinstance(value, str) and DIGEST_RE.fullmatch(value) is not None


def _timestamp(value: Any) -> datetime | None:
    if not isinstance(value, str):
        return None
    try:
        result = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    return result if result.tzinfo is not None else None


def _canonical_digest(value: dict[str, Any], field: str) -> str:
    payload = deepcopy(value)
    payload.pop(field, None)
    return sha256_canonical(payload)


def _profile_requirements(profile: dict[str, Any], *, mode: str) -> dict[str, Any]:
    limits = load_default_plan()["limits"]
    return {
        "machine_role": "intended_single_vm_target",
        "cloud_provider": profile.get("cloud_provider"),
        "instance_type": profile.get("instance_type"),
        "logical_cores_minimum": MODES[mode],
        "ram_total_bytes_minimum": (
            limits["aggregate_process_tree_rss_bytes"]["value"]
            + limits["minimum_system_available_ram_bytes"]["value"]
        ),
        "disk_free_bytes_minimum": limits["minimum_free_disk_bytes"]["value"],
        "python_executable": profile.get("python_executable"),
        "python_version": profile.get("python_version"),
        "dependency_fingerprint": profile.get("dependency_fingerprint"),
        "worker_limit": 2,
        "threads_per_worker": 2,
    }


def validate_canonical_machine_profile(
    profile: Any, *, approved_execution_rc: str, mode: str
) -> dict[str, Any]:
    """Validate the existing B2b profile as a frozen canonical environment."""
    codes: list[str] = []
    if not isinstance(profile, dict):
        return {"valid": False, "reason_codes": ["machine_profile_invalid"]}
    required = {
        "schema_version", "machine_role", "machine_id", "cloud_provider",
        "instance_type", "os", "cpu_model", "physical_cores", "logical_cores",
        "ram_total_bytes", "disk_free_bytes", "python_executable", "python_version",
        "dependency_fingerprint", "git_commit", "scientific_manifest_digest",
        "dataset_fingerprints", "worker_limit", "threads_per_worker", "utc_captured",
        "profile_digest",
    }
    if not required <= set(profile):
        codes.append("machine_profile_schema_invalid")
    if profile.get("profile_digest") != machine_profile_digest(profile):
        codes.append("machine_profile_digest_mismatch")
    if profile.get("machine_role") != "intended_single_vm_target":
        codes.append("target_machine_not_confirmed")
    if not isinstance(approved_execution_rc, str) or GIT_RE.fullmatch(approved_execution_rc) is None:
        codes.append("approved_execution_rc_invalid")
    elif profile.get("git_commit") != approved_execution_rc:
        codes.append("machine_execution_rc_mismatch")
    if profile.get("scientific_manifest_digest") != SCIENTIFIC_DIGEST:
        codes.append("scientific_manifest_digest_mismatch")
    if mode not in MODES:
        codes.append("selected_mode_invalid")
    if profile.get("worker_limit") != MODES.get(mode) or profile.get("threads_per_worker") != 2:
        codes.append("machine_worker_thread_mismatch")
    if not isinstance(profile.get("logical_cores"), int) or profile.get("logical_cores", 0) < MODES.get(mode, 99):
        codes.append("machine_cpu_insufficient")
    if any(not isinstance(profile.get(k), str) or not profile[k] for k in ("cloud_provider", "instance_type", "python_executable", "python_version", "dependency_fingerprint")):
        codes.append("machine_runtime_identity_missing")
    try:
        validate_machine(profile, load_default_plan())
    except Exception as exc:
        codes.extend(str(exc).split(","))
    return {"valid": not codes, "reason_codes": sorted(set(codes))}


def _plan_binding(plan: Any) -> tuple[dict[str, Any] | None, list[str]]:
    codes: list[str] = []
    if not isinstance(plan, dict) or plan.get("schema_version") != 2:
        return None, ["schema2_execution_plan_required"]
    try:
        validate_execution_plan(plan)
    except Exception as exc:  # stable protocol errors are intentionally collapsed
        codes.extend(str(exc).split(","))
    binding = plan.get("execution_projection_binding")
    if plan.get("ram_requirements") != {
        "status": "machine_profile_required_for_execution_authorization"
    }:
        codes.append("machine_profile_requirement_missing")
    if not isinstance(binding, dict):
        codes.append("combined_projection_binding_invalid")
    elif not _digest(binding.get("combined_projection_digest")):
        codes.append("combined_projection_binding_invalid")
    return (binding if not codes else None), sorted(set(codes))


def _proposal_fields() -> frozenset[str]:
    return frozenset({
        "schema_version", "artifact_type", "authorization_scope", "execution_plan_digest",
        "execution_plan_schema_version", "approved_execution_rc", "control_plane_git_commit", "combined_projection_digest",
        "scientific_manifest_digest", "locked_plan_digest", "selected_compute_mode",
        "runtime_range", "cost_range", "source_evidence_digest", "source_artifact_hashes",
        "source_git_commits", "machine_profile_digest", "machine_requirements",
        "created_at", "approval_state", "proposal_digest",
    })


def render_approval_proposal(
    plan: dict[str, Any], profile: dict[str, Any], *, approved_execution_rc: str, control_plane_git_commit: str, created_at: str
) -> dict[str, Any]:
    binding, codes = _plan_binding(plan)
    if codes or binding is None:
        raise CanonicalAuthorizationError(",".join(codes or ["combined_projection_binding_invalid"]))
    if GIT_RE.fullmatch(approved_execution_rc) is None:
        raise CanonicalAuthorizationError("approved_execution_rc_invalid")
    if GIT_RE.fullmatch(control_plane_git_commit) is None:
        raise CanonicalAuthorizationError("control_plane_git_commit_invalid")
    machine = validate_canonical_machine_profile(profile, approved_execution_rc=approved_execution_rc, mode=plan["proposed_compute_mode"])
    if not machine["valid"]:
        raise CanonicalAuthorizationError(",".join(machine["reason_codes"]))
    if _timestamp(created_at) is None:
        raise CanonicalAuthorizationError("timestamp_invalid")
    value = {
        "schema_version": SCHEMA_VERSION, "artifact_type": PROPOSAL_TYPE,
        "authorization_scope": AUTHORIZATION_SCOPE,
        "execution_plan_digest": plan["execution_plan_digest"],
        "execution_plan_schema_version": 2, "approved_execution_rc": approved_execution_rc, "control_plane_git_commit": control_plane_git_commit,
        "combined_projection_digest": binding["combined_projection_digest"],
        "scientific_manifest_digest": binding["scientific_manifest_digest"],
        "locked_plan_digest": binding["locked_plan_digest"],
        "selected_compute_mode": binding["selected_mode"],
        "runtime_range": binding["runtime_range"], "cost_range": binding["cost_range"],
        "source_evidence_digest": binding["source_evidence_digest"],
        "source_artifact_hashes": binding["source_artifact_hashes"],
        "source_git_commits": binding["source_git_commits"],
        "machine_profile_digest": profile["profile_digest"],
        "machine_requirements": _profile_requirements(
            profile, mode=plan["proposed_compute_mode"]
        ),
        "created_at": created_at, "approval_state": "pending_human_approval",
    }
    value["proposal_digest"] = _canonical_digest(value, "proposal_digest")
    return value


def validate_approval_proposal(value: Any, plan: dict[str, Any], profile: dict[str, Any], *, approved_execution_rc: str, control_plane_git_commit: str) -> dict[str, Any]:
    if not isinstance(value, dict) or set(value) != _proposal_fields():
        return {"valid": False, "reason_codes": ["proposal_schema_invalid"]}
    try:
        expected = render_approval_proposal(plan, profile, approved_execution_rc=approved_execution_rc, control_plane_git_commit=control_plane_git_commit, created_at=value.get("created_at"))
    except CanonicalAuthorizationError as exc:
        return {"valid": False, "reason_codes": sorted(set(str(exc).split(",")))}
    codes = ["proposal_binding_mismatch"] if value != expected else []
    if value.get("proposal_digest") != _canonical_digest(value, "proposal_digest"):
        codes.append("proposal_digest_mismatch")
    return {"valid": not codes, "reason_codes": sorted(set(codes))}


def _authorization_fields() -> frozenset[str]:
    return frozenset({
        "schema_version", "artifact_type", "authorization_scope", "execution_plan_digest",
        "approved_execution_rc", "control_plane_git_commit", "proposal_digest", "machine_profile_digest", "selected_compute_mode",
        "approver", "operator_approval", "approved_at", "created_at", "expires_at",
        "authorization_effective", "authorization_digest",
    })


def create_effective_authorization(
    proposal: dict[str, Any], plan: dict[str, Any], profile: dict[str, Any], *, approved_execution_rc: str, control_plane_git_commit: str,
    approver: str, operator_approval: str, approved_at: str, created_at: str, expires_at: str,
    now: datetime | None = None,
) -> dict[str, Any]:
    report = validate_approval_proposal(proposal, plan, profile, approved_execution_rc=approved_execution_rc, control_plane_git_commit=control_plane_git_commit)
    if not report["valid"]:
        raise CanonicalAuthorizationError(",".join(report["reason_codes"]))
    if operator_approval != APPROVAL_PHRASE:
        raise CanonicalAuthorizationError("canonical_approval_phrase_invalid")
    if not isinstance(approver, str) or not approver.strip():
        raise CanonicalAuthorizationError("canonical_approver_missing")
    approved, created, expires = (_timestamp(item) for item in (approved_at, created_at, expires_at))
    if None in (approved, created, expires):
        raise CanonicalAuthorizationError("timestamp_invalid")
    reference = now or datetime.now(UTC)
    if created > reference:
        raise CanonicalAuthorizationError("authorization_created_in_future")
    if approved > created or expires <= created:
        raise CanonicalAuthorizationError("authorization_timestamp_order_invalid")
    if expires <= reference:
        raise CanonicalAuthorizationError("authorization_expired")
    value = {
        "schema_version": SCHEMA_VERSION, "artifact_type": AUTHORIZATION_TYPE,
        "authorization_scope": AUTHORIZATION_SCOPE,
        "execution_plan_digest": proposal["execution_plan_digest"], "approved_execution_rc": approved_execution_rc, "control_plane_git_commit": control_plane_git_commit,
        "proposal_digest": proposal["proposal_digest"], "machine_profile_digest": profile["profile_digest"],
        "selected_compute_mode": proposal["selected_compute_mode"], "approver": approver,
        "operator_approval": operator_approval, "approved_at": approved_at, "created_at": created_at,
        "expires_at": expires_at, "authorization_effective": True,
    }
    value["authorization_digest"] = _canonical_digest(value, "authorization_digest")
    return value


def validate_effective_authorization(value: Any, proposal: dict[str, Any], plan: dict[str, Any], profile: dict[str, Any], *, approved_execution_rc: str, control_plane_git_commit: str, now: datetime | None = None) -> dict[str, Any]:
    if not isinstance(value, dict) or set(value) != _authorization_fields():
        return {"valid": False, "reason_codes": ["authorization_schema_invalid"]}
    codes: list[str] = []
    proposal_report = validate_approval_proposal(proposal, plan, profile, approved_execution_rc=approved_execution_rc, control_plane_git_commit=control_plane_git_commit)
    if not proposal_report["valid"]:
        codes.append("approval_proposal_invalid")
    if value.get("authorization_digest") != _canonical_digest(value, "authorization_digest"):
        codes.append("authorization_digest_mismatch")
    for field, expected in {
        "authorization_scope": AUTHORIZATION_SCOPE, "execution_plan_digest": plan.get("execution_plan_digest"),
        "approved_execution_rc": approved_execution_rc, "control_plane_git_commit": control_plane_git_commit, "proposal_digest": proposal.get("proposal_digest"),
        "machine_profile_digest": profile.get("profile_digest"), "selected_compute_mode": plan.get("proposed_compute_mode"),
    }.items():
        if value.get(field) != expected:
            codes.append("authorization_binding_mismatch")
    if value.get("schema_version") != SCHEMA_VERSION or value.get("artifact_type") != AUTHORIZATION_TYPE or value.get("authorization_effective") is not True:
        codes.append("authorization_schema_invalid")
    if value.get("operator_approval") != APPROVAL_PHRASE:
        codes.append("canonical_approval_phrase_invalid")
    if not isinstance(value.get("approver"), str) or not value["approver"].strip():
        codes.append("canonical_approver_missing")
    approved, created, expires = (_timestamp(value.get(key)) for key in ("approved_at", "created_at", "expires_at"))
    reference = now or datetime.now(UTC)
    if None in (approved, created, expires):
        codes.append("timestamp_invalid")
    elif created > reference:
        codes.append("authorization_created_in_future")
    elif approved > created or expires <= created:
        codes.append("authorization_timestamp_order_invalid")
    elif expires <= reference:
        codes.append("authorization_expired")
    return {"valid": not codes, "reason_codes": sorted(set(codes))}


def canonical_execution_guard(plan: dict[str, Any], proposal: dict[str, Any], authorization: dict[str, Any] | None, profile: dict[str, Any], *, approved_execution_rc: str, control_plane_git_commit: str, requested_mode: str, output_directory: str | None = None, now: datetime | None = None) -> dict[str, Any]:
    codes: list[str] = []
    binding, plan_codes = _plan_binding(plan)
    codes.extend(plan_codes)
    if requested_mode != plan.get("proposed_compute_mode"):
        codes.append("requested_mode_mismatch")
    machine = validate_canonical_machine_profile(profile, approved_execution_rc=approved_execution_rc, mode=requested_mode)
    codes.extend(machine["reason_codes"])
    proposal_report = validate_approval_proposal(proposal, plan, profile, approved_execution_rc=approved_execution_rc, control_plane_git_commit=control_plane_git_commit)
    if not proposal_report["valid"]:
        codes.append("approval_proposal_invalid")
    if authorization is None:
        codes.append("canonical_effective_authorization_missing")
    else:
        report = validate_effective_authorization(authorization, proposal, plan, profile, approved_execution_rc=approved_execution_rc, control_plane_git_commit=control_plane_git_commit, now=now)
        codes.extend(report["reason_codes"])
    if output_directory is not None:
        path = Path(output_directory)
        if not path.is_absolute() or path.exists():
            codes.append("canonical_output_namespace_not_fresh")
    return {"authorized": not codes, "reason_codes": sorted(set(codes)), "execution_plan_digest": plan.get("execution_plan_digest"), "combined_projection_digest": None if binding is None else binding.get("combined_projection_digest")}


def _launch_fields() -> frozenset[str]:
    return frozenset({
        "schema_version", "artifact_type", "authorization_scope", "execution_plan_digest",
        "canonical_authorization_digest", "combined_projection_digest", "approved_execution_rc", "control_plane_git_commit",
        "machine_profile_digest", "selected_compute_mode", "canonical_command_argv",
        "python_executable", "working_directory", "output_directory", "log_path",
        "unit_identity", "operator_identity", "created_at", "submission_state", "dispatcher_status",
        "launch_digest",
    })


def prepare_launch_record(plan: dict[str, Any], proposal: dict[str, Any], authorization: dict[str, Any], profile: dict[str, Any], *, approved_execution_rc: str, control_plane_git_commit: str, requested_mode: str, command_argv: list[Any], python_executable: str, working_directory: str, output_directory: str, log_path: str, unit_identity: str, operator_identity: str, created_at: str, now: datetime | None = None) -> dict[str, Any]:
    guard = canonical_execution_guard(plan, proposal, authorization, profile, approved_execution_rc=approved_execution_rc, control_plane_git_commit=control_plane_git_commit, requested_mode=requested_mode, output_directory=output_directory, now=now)
    if not guard["authorized"]:
        raise CanonicalAuthorizationError(",".join(guard["reason_codes"]))
    paths = (python_executable, working_directory, output_directory, log_path)
    if (not isinstance(command_argv, list) or not command_argv or any(not isinstance(item, str) or not item for item in command_argv)
        or any(item == "systemd-run" for item in command_argv) or not all(Path(item).is_absolute() for item in paths)):
        raise CanonicalAuthorizationError("canonical_launch_path_or_argv_invalid")
    if not all(isinstance(item, str) and item for item in (unit_identity, operator_identity)) or _timestamp(created_at) is None:
        raise CanonicalAuthorizationError("canonical_launch_identity_invalid")
    binding = plan["execution_projection_binding"]
    value = {
        "schema_version": SCHEMA_VERSION, "artifact_type": LAUNCH_TYPE,
        "authorization_scope": AUTHORIZATION_SCOPE, "execution_plan_digest": plan["execution_plan_digest"],
        "canonical_authorization_digest": authorization["authorization_digest"],
        "combined_projection_digest": binding["combined_projection_digest"], "approved_execution_rc": approved_execution_rc, "control_plane_git_commit": control_plane_git_commit,
        "machine_profile_digest": profile["profile_digest"], "selected_compute_mode": requested_mode,
        "canonical_command_argv": command_argv, "python_executable": python_executable,
        "working_directory": working_directory, "output_directory": output_directory, "log_path": log_path,
        "unit_identity": unit_identity, "operator_identity": operator_identity, "created_at": created_at,
        "submission_state": "prepared_not_submitted", "dispatcher_status": "not_implemented_no_submit_api",
    }
    value["launch_digest"] = _canonical_digest(value, "launch_digest")
    return value


def validate_launch_record(value: Any, plan: dict[str, Any], proposal: dict[str, Any], authorization: dict[str, Any], profile: dict[str, Any], *, approved_execution_rc: str, control_plane_git_commit: str, now: datetime | None = None) -> dict[str, Any]:
    if not isinstance(value, dict) or set(value) != _launch_fields():
        return {"valid": False, "reason_codes": ["launch_schema_invalid"]}
    try:
        expected = prepare_launch_record(plan, proposal, authorization, profile, approved_execution_rc=approved_execution_rc, control_plane_git_commit=control_plane_git_commit, requested_mode=value.get("selected_compute_mode"), command_argv=value.get("canonical_command_argv"), python_executable=value.get("python_executable"), working_directory=value.get("working_directory"), output_directory=value.get("output_directory"), log_path=value.get("log_path"), unit_identity=value.get("unit_identity"), operator_identity=value.get("operator_identity"), created_at=value.get("created_at"), now=now)
    except CanonicalAuthorizationError as exc:
        return {"valid": False, "reason_codes": sorted(set(str(exc).split(",")))}
    codes = ["launch_binding_mismatch"] if expected != value else []
    if value.get("launch_digest") != _canonical_digest(value, "launch_digest"):
        codes.append("launch_digest_mismatch")
    return {"valid": not codes, "reason_codes": sorted(set(codes)), "submission_state": value.get("submission_state")}
