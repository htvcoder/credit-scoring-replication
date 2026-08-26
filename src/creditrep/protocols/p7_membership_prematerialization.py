"""Fail-closed pre-materialization gate for canonical P3C memberships.

The module validates repository provenance, frozen zero-compute planning
metadata, exact environment provenance, dataset bytes, and a future output
location.  It deliberately has no materialization, parsing, preprocessing,
model, training, prediction, metric, or authorization interface.
"""

from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
from importlib.metadata import version as package_version
import json
import os
from pathlib import Path
import platform
import stat
import subprocess
import sys
from typing import Any, Mapping, Sequence

from creditrep.config.loader import canonical_json, sha256_canonical
from creditrep.datasets.registry import (
    find_repo_root,
    read_repo_file_no_symlinks,
    resolve_repo_path,
)
from creditrep.protocols.p7_canonical_split_authority import (
    authority_digest,
    load_authority,
    validate_designated_materialization_environment,
    validate_split_runtime_semantics,
)
from creditrep.protocols.p7_canonical_task_plan import (
    FROZEN_P7C7B2_TASK_PLAN_BINDING,
    build_checksums,
    build_manifest,
    iter_inner_tasks,
    iter_outer_refit_slots,
    load_plan_sources,
)
class P7MembershipPrematerializationError(ValueError):
    """The preflight request or receipt is malformed or unsafe."""


SCHEMA_VERSION = 1
RECEIPT_KIND = "P7_CANONICAL_MEMBERSHIP_PREMATERIALIZATION_PREFLIGHT"
RECEIPT_DIGEST_DOMAIN = "p7-canonical-membership-prematerialization-receipt-v1"
EXPECTED_BRANCH = "feature/p7-canonical-membership-prematerialization"
IMPLEMENTATION_BASELINE_COMMIT = "0cc3920833327486407f3a51755d56c43a950590"
DOWNSTREAM_REBIND_COMMIT = "c7c3e9007b82e3c6f50258e1e9afeee3b2360fde"
MATERIALIZED_BINDING_PATH = Path(
    "src/creditrep/protocols/p7_materialized_split_binding.py"
)
ZERO_EXECUTION_STATE = {
    "canonical_membership_generated": False,
    "real_dataset_loaded": False,
    "model_scientific_execution": False,
    "canonical_execution_authorized": False,
}
HISTORICAL_P7C7B1_IDENTITIES = {
    "frozen_task_plan_commit": "9dfd7249b5e937564d38f9511ed89048ea833fae",
    "scientific_content_digest": "c9cce396fc9ad391be36bd94f0ecacfeb3569ac4b65f8676f94d6a20e61a6c40",
    "bundle_digest": "5e2d5c91bad2f5380bdce516ac7c50db5d076489131c9f9f0b92266119dcd546",
}


def _run_git(repo_root: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [
            "git",
            "-c",
            f"safe.directory={repo_root.as_posix()}",
            *args,
        ],
        cwd=repo_root,
        check=False,
        capture_output=True,
        text=True,
    )


def _git_value(repo_root: Path, *args: str) -> str:
    result = _run_git(repo_root, *args)
    if result.returncode:
        message = result.stderr.strip() or result.stdout.strip() or "git command failed"
        raise P7MembershipPrematerializationError(message)
    return result.stdout.strip()


def observe_repository_provenance(repo_root: Path) -> dict[str, Any]:
    """Observe the exact frozen chain without changing repository state."""

    head = _git_value(repo_root, "rev-parse", "HEAD")
    branch = _git_value(repo_root, "branch", "--show-current")
    status = _run_git(repo_root, "status", "--porcelain")
    if status.returncode:
        message = status.stderr.strip() or status.stdout.strip() or "git status failed"
        raise P7MembershipPrematerializationError(message)
    frozen = FROZEN_P7C7B2_TASK_PLAN_BINDING
    required_commits = {
        "p7c7b2_split_task_plan": frozen["frozen_task_plan_commit"],
        "p7c7c_downstream_rebind": DOWNSTREAM_REBIND_COMMIT,
        "p7c7c2a_r_implementation": IMPLEMENTATION_BASELINE_COMMIT,
    }
    commit_checks: dict[str, dict[str, Any]] = {}
    for identity, commit in required_commits.items():
        exists = _run_git(repo_root, "cat-file", "-e", f"{commit}^{{commit}}").returncode == 0
        ancestor = (
            exists
            and _run_git(repo_root, "merge-base", "--is-ancestor", commit, head).returncode
            == 0
        )
        commit_checks[identity] = {
            "commit": commit,
            "exists": exists,
            "ancestor_of_head": ancestor,
        }
    binding_unchanged = (
        _run_git(
            repo_root,
            "diff",
            "--quiet",
            IMPLEMENTATION_BASELINE_COMMIT,
            "--",
            MATERIALIZED_BINDING_PATH.as_posix(),
        ).returncode
        == 0
    )
    immutable_provenance_valid = (
        all(item["exists"] and item["ancestor_of_head"] for item in commit_checks.values())
        and binding_unchanged
    )
    return {
        "valid": immutable_provenance_valid,
        "git_available": True,
        "git_dirty": bool(status.stdout.strip()),
        "git_dirty_policy": "git_status_porcelain_honors_repository_ignore_rules",
        "expected_branch": EXPECTED_BRANCH,
        "observed_branch": branch,
        "branch_matches_expected": branch == EXPECTED_BRANCH,
        "head_detached": branch == "",
        "observed_head": head,
        "required_commits": commit_checks,
        "materialized_binding_path": MATERIALIZED_BINDING_PATH.as_posix(),
        "materialized_binding_matches_baseline": binding_unchanged,
        "identity_policy": (
            "scientific_and_control_identity_follows_immutable_commits_and_"
            "content_bindings_not_mutable_branch_labels"
        ),
        "branch_policy": "informational_only_not_a_readiness_requirement",
        "head_policy": "required_frozen_commits_must_exist_and_be_ancestors_of_head",
    }


def observe_environment() -> dict[str, str]:
    """Read package metadata without importing any parser package."""

    def installed(distribution: str) -> str:
        try:
            return package_version(distribution)
        except Exception:
            return "NOT_INSTALLED"

    return {
        "python_implementation": sys.implementation.name,
        "python_version": platform.python_version(),
        "pandas_version": installed("pandas"),
        "xlrd_version": installed("xlrd"),
        "pyyaml_version": installed("PyYAML"),
    }


def validate_environment(
    authority: Mapping[str, Any], observed: Mapping[str, str]
) -> dict[str, Any]:
    expected = authority["designated_materialization_environment"]
    required = {
        "python_implementation": expected["interpreter"]["implementation"],
        "python_version": expected["interpreter"]["version"],
        "pandas_version": expected["parsing_packages"]["pandas"],
        "xlrd_version": expected["parsing_packages"]["xlrd"],
        "pyyaml_version": expected["validation_tooling"]["pyyaml"],
    }
    mismatches = {
        field: {"expected": value, "observed": observed.get(field)}
        for field, value in required.items()
        if observed.get(field) != value
    }
    scientific_authority_valid = False
    scientific_runtime_error: str | None = None
    scientific_contract: str | None = None
    try:
        runtime_authority = authority["runtime_semantic_authority"]
        scientific_contract = runtime_authority["python_random_contract"]
        # Always validate the authority vectors and the executing interpreter.
        # Injected observation metadata must never select a weaker path.
        validate_split_runtime_semantics(authority)
        scientific_authority_valid = True
    except Exception as exc:
        scientific_runtime_error = str(exc)

    runtime_authority = authority.get("runtime_semantic_authority")
    if isinstance(runtime_authority, Mapping):
        expected_runtime_implementation = runtime_authority.get(
            "python_implementation"
        )
        expected_runtime_family = runtime_authority.get("python_version_family")
    else:
        expected_runtime_implementation = None
        expected_runtime_family = None
    observed_version = str(observed.get("python_version", ""))
    observed_runtime_family = ".".join(observed_version.split(".")[:2])
    runtime_mismatches: dict[str, dict[str, Any]] = {}
    if observed.get("python_implementation") != expected_runtime_implementation:
        runtime_mismatches["python_implementation"] = {
            "expected": expected_runtime_implementation,
            "observed": observed.get("python_implementation"),
        }
    if observed_runtime_family != expected_runtime_family:
        runtime_mismatches["python_version_family"] = {
            "expected": expected_runtime_family,
            "observed": observed_runtime_family,
        }
    observed_runtime_compatible = not runtime_mismatches

    designated_valid = not mismatches
    if designated_valid:
        try:
            validate_designated_materialization_environment(authority, observed=observed)
        except Exception as exc:
            designated_valid = False
            mismatches["validator"] = {"expected": "PASS", "observed": str(exc)}
    return {
        "valid": (
            designated_valid
            and scientific_authority_valid
            and observed_runtime_compatible
        ),
        "environment_id": expected["environment_id"],
        "expected": required,
        "observed": dict(observed),
        "mismatches": mismatches,
        "scientific_runtime": {
            "valid": scientific_authority_valid and observed_runtime_compatible,
            "authority_and_execution_host_conformance_valid": scientific_authority_valid,
            "observed_runtime_compatible": observed_runtime_compatible,
            "expected_observed_runtime": {
                "python_implementation": expected_runtime_implementation,
                "python_version_family": expected_runtime_family,
            },
            "observed_runtime": {
                "python_implementation": observed.get("python_implementation"),
                "python_version_family": observed_runtime_family,
            },
            "observed_runtime_mismatches": runtime_mismatches,
            "contract": scientific_contract,
            "error": scientific_runtime_error,
        },
        "identity_distinction": (
            "cpython_3_11_rng_semantics_are_scientific_authority;"
            "exact_patch_and_package_versions_are_materialization_provenance"
        ),
    }


def validate_dataset_bytes(
    authority: Mapping[str, Any], repo_root: Path
) -> list[dict[str, Any]]:
    """Hash exact frozen source bytes without parsing dataset content."""

    results: list[dict[str, Any]] = []
    root = repo_root.resolve(strict=True)
    for record in authority["datasets"]:
        dataset_id = record["dataset_id"]
        source_file = record["source_file"]
        expected = record["source_sha256"].lower()
        item: dict[str, Any] = {
            "dataset_id": dataset_id,
            "source_file": source_file,
            "expected_sha256": expected,
            "resolved_inside_repository": False,
            "regular_file": False,
            "symlink_free": False,
            "readable": False,
            "observed_sha256": None,
            "valid": False,
            "error": None,
        }
        try:
            source = resolve_repo_path(
                source_file, repo_root=root, context=f"{dataset_id}.source_file"
            )
            resolved = source.resolve(strict=True)
            resolved.relative_to(root)
            item["resolved_inside_repository"] = True
            mode = source.lstat().st_mode
            item["regular_file"] = stat.S_ISREG(mode)
            cursor = root
            symlink_free = True
            for component in Path(source_file).parts:
                cursor = cursor / component
                if cursor.is_symlink():
                    symlink_free = False
                    break
            item["symlink_free"] = symlink_free
            payload = read_repo_file_no_symlinks(
                source_file, repo_root=root, context=f"{dataset_id}.source_file"
            )
            item["readable"] = True
            item["observed_sha256"] = hashlib.sha256(payload).hexdigest()
            item["valid"] = (
                item["regular_file"]
                and item["symlink_free"]
                and item["observed_sha256"] == expected
            )
            if not item["valid"]:
                item["error"] = "source type, symlink, or checksum mismatch"
        except Exception as exc:
            item["error"] = str(exc)
        results.append(item)
    return results


def _stream_stats(records: Any) -> dict[str, Any]:
    digest = hashlib.sha256()
    count = 0
    size = 0
    for record in records:
        raw = (canonical_json(record) + "\n").encode("utf-8")
        digest.update(raw)
        count += 1
        size += len(raw)
    return {"sha256": digest.hexdigest(), "records": count, "bytes": size}


def regenerate_task_plan_identity(repo_root: Path) -> dict[str, Any]:
    """Regenerate task-plan hashes in memory; no plan or evidence is written."""

    sources = load_plan_sources(repo_root=repo_root)
    inner = _stream_stats(iter_inner_tasks(sources))
    outer = _stream_stats(iter_outer_refit_slots(sources))
    manifest = build_manifest(sources, inner_stats=inner, outer_stats=outer)
    manifest_raw = (canonical_json(manifest) + "\n").encode("utf-8")
    checksums = build_checksums(
        {"sha256": hashlib.sha256(manifest_raw).hexdigest(), "bytes": len(manifest_raw)},
        inner,
        outer,
    )
    observed = {
        "task_plan_schema_version": manifest["schema_version"],
        "split_authority_id": sources.split_authority["authority_id"],
        "split_authority_digest": authority_digest(sources.split_authority),
        "task_plan_policy_digest": sources.policy_digest,
        "task_plan_scientific_policy_digest": sources.scientific_policy_digest,
        "scientific_content_digest": manifest["content_digests"]["scientific_content_digest"],
        "bundle_digest": checksums["bundle_digest"],
        "outer_partitions": manifest["record_counts"]["outer_partitions"],
        "inner_logical_fits": inner["records"],
        "outer_refit_slots": outer["records"],
        "executable_outer_refits": manifest["record_counts"]["executable_outer_refits"],
    }
    frozen = FROZEN_P7C7B2_TASK_PLAN_BINDING
    compared = {
        key: frozen[key]
        for key in (
            "task_plan_schema_version",
            "split_authority_id",
            "split_authority_digest",
            "task_plan_policy_digest",
            "task_plan_scientific_policy_digest",
            "scientific_content_digest",
            "bundle_digest",
            "inner_logical_fits",
            "outer_refit_slots",
            "executable_outer_refits",
        )
    }
    historical_rejected = not (
        observed["scientific_content_digest"]
        == HISTORICAL_P7C7B1_IDENTITIES["scientific_content_digest"]
        or observed["bundle_digest"] == HISTORICAL_P7C7B1_IDENTITIES["bundle_digest"]
    )
    valid = all(observed[key] == value for key, value in compared.items()) and historical_rejected
    return {
        "valid": valid,
        "regeneration_mode": "in_memory_zero_compute_no_output_files",
        "frozen_task_plan_commit": frozen["frozen_task_plan_commit"],
        "expected": compared,
        "observed": observed,
        "historical_p7c7b1_rejected": historical_rejected,
        "historical_p7c7b1": deepcopy(HISTORICAL_P7C7B1_IDENTITIES),
    }


def derive_future_topology(
    authority: Mapping[str, Any], task_plan: Mapping[str, Any]
) -> dict[str, Any]:
    outer_splits = authority["outer_cv_authority"]["n_splits"]
    inner_splits = authority["inner_cv_authority"]["n_splits"]
    repeats = authority["outer_cv_authority"]["repeats"]
    outer_partitions = sum(repeats[item["dataset_id"]] * outer_splits for item in authority["datasets"])
    unique_bindings = outer_partitions * inner_splits
    observed = task_plan.get("observed", {})
    topology = {
        "outer_partitions": outer_partitions,
        "unique_inner_split_membership_bindings": unique_bindings,
        "inner_logical_fits": observed.get("inner_logical_fits"),
        "deferred_outer_refit_slots": observed.get("outer_refit_slots"),
        "executable_outer_refits": observed.get("executable_outer_refits"),
    }
    topology["valid"] = topology == {
        "outer_partitions": observed.get("outer_partitions"),
        "unique_inner_split_membership_bindings": unique_bindings,
        "inner_logical_fits": FROZEN_P7C7B2_TASK_PLAN_BINDING["inner_logical_fits"],
        "deferred_outer_refit_slots": FROZEN_P7C7B2_TASK_PLAN_BINDING["outer_refit_slots"],
        "executable_outer_refits": FROZEN_P7C7B2_TASK_PLAN_BINDING["executable_outer_refits"],
    }
    return topology


def _is_relative_to(path: Path, parent: Path) -> bool:
    try:
        path.relative_to(parent)
        return True
    except ValueError:
        return False


def _existing_components_are_symlink_free(path: Path) -> bool:
    anchor = Path(path.anchor)
    cursor = anchor
    for component in path.parts[1:]:
        cursor = cursor / component
        if os.path.lexists(cursor) and cursor.is_symlink():
            return False
    return True


def validate_future_output_target(
    future_output: Path, approved_output_root: Path, repo_root: Path
) -> dict[str, Any]:
    requested_target = Path(future_output)
    requested_approved = Path(approved_output_root)
    target = future_output.absolute()
    approved = approved_output_root.absolute()
    repository = repo_root.resolve(strict=True)
    errors: list[str] = []
    if not requested_approved.is_absolute() or not requested_target.is_absolute():
        errors.append("paths_must_be_absolute")
    if not approved.exists() or not approved.is_dir():
        errors.append("approved_output_root_must_be_existing_directory")
    if approved == Path(approved.anchor):
        errors.append("filesystem_root_is_not_an_approved_output_root")
    if not _existing_components_are_symlink_free(approved):
        errors.append("approved_output_root_has_symlink_component")
    if not _existing_components_are_symlink_free(target):
        errors.append("future_output_has_symlink_component")
    if os.path.lexists(target):
        errors.append("future_output_already_exists")
    if target == approved or not _is_relative_to(target, approved):
        errors.append("future_output_not_below_approved_output_root")
    if _is_relative_to(approved, repository) or _is_relative_to(repository, approved):
        errors.append("approved_output_root_overlaps_repository")
    if _is_relative_to(target, repository) or _is_relative_to(repository, target):
        errors.append("future_output_overlaps_repository")
    parent = target.parent
    if not parent.exists() or not parent.is_dir():
        errors.append("future_output_parent_must_exist")
    elif not os.access(parent, os.W_OK):
        errors.append("future_output_parent_not_writable")
    return {
        "valid": not errors,
        "approved_output_root": str(approved),
        "future_output": str(target),
        "parent": str(parent),
        "target_exists": os.path.lexists(target),
        "create_only_enforceable": not os.path.lexists(target),
        "creation_procedure": "create_target_directory_with_exist_ok_false_after_revalidating_preflight",
        "acceptance_marker_policy": "partial_or_failed_target_is_never_accepted_without_separate_post_materialization_acceptance",
        "errors": errors,
    }


def _check(check_id: str, valid: bool, detail: str) -> dict[str, Any]:
    return {"id": check_id, "status": "PASS" if valid else "FAIL", "detail": detail}


def _seal_receipt(receipt: dict[str, Any]) -> dict[str, Any]:
    payload = deepcopy(receipt)
    payload.pop("receipt_integrity", None)
    receipt["receipt_integrity"] = {
        "algorithm": "sha256-canonical-json",
        "domain": RECEIPT_DIGEST_DOMAIN,
        "scope": "all_fields_except_receipt_integrity",
        "sha256": sha256_canonical({"domain": RECEIPT_DIGEST_DOMAIN, "receipt": payload}),
    }
    return receipt


def build_preflight_receipt(
    *,
    future_output: str | Path,
    approved_output_root: str | Path,
    repo_root: str | Path | None = None,
    observed_environment: Mapping[str, str] | None = None,
    repository_provenance: Mapping[str, Any] | None = None,
    authority_override: Mapping[str, Any] | None = None,
    authority_record_override: Mapping[str, Any] | None = None,
    task_plan_override: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a deterministic receipt; overrides exist for synthetic unit tests."""

    root = Path(repo_root).resolve() if repo_root is not None else find_repo_root()
    failures: list[str] = []

    try:
        repository = dict(repository_provenance or observe_repository_provenance(root))
    except Exception as exc:
        repository = {"valid": False, "error": str(exc)}
    if not repository.get("valid"):
        failures.append("repository_provenance")

    try:
        authority = deepcopy(dict(authority_override or load_authority(repo_root=root)))
        if authority_record_override is not None:
            authority_record = dict(authority_record_override)
        else:
            authority_record = {
                "valid": True,
                "authority_id": authority["authority_id"],
                "authority_digest": authority_digest(authority),
                "expected_authority_id": FROZEN_P7C7B2_TASK_PLAN_BINDING["split_authority_id"],
                "expected_authority_digest": FROZEN_P7C7B2_TASK_PLAN_BINDING["split_authority_digest"],
            }
            authority_record["valid"] = (
                authority_record["authority_id"] == authority_record["expected_authority_id"]
                and authority_record["authority_digest"] == authority_record["expected_authority_digest"]
            )
    except Exception as exc:
        authority = None
        authority_record = {"valid": False, "error": str(exc)}
    if not authority_record.get("valid"):
        failures.append("split_authority")

    if authority is None:
        environment = {"valid": False, "error": "split authority unavailable"}
        datasets: list[dict[str, Any]] = []
    else:
        environment = validate_environment(authority, observed_environment or observe_environment())
        datasets = validate_dataset_bytes(authority, root)
    if not environment.get("valid"):
        failures.append("designated_environment")
    if len(datasets) != 6 or any(not item["valid"] for item in datasets):
        failures.append("canonical_datasets")

    try:
        task_plan = dict(task_plan_override or regenerate_task_plan_identity(root))
    except Exception as exc:
        task_plan = {"valid": False, "error": str(exc), "observed": {}}
    if not task_plan.get("valid"):
        failures.append("task_plan")

    topology = (
        derive_future_topology(authority, task_plan)
        if authority is not None
        else {"valid": False, "error": "split authority unavailable"}
    )
    if not topology.get("valid"):
        failures.append("future_topology")

    output = validate_future_output_target(
        Path(future_output), Path(approved_output_root), root
    )
    if not output["valid"]:
        failures.append("future_output")

    failures = sorted(set(failures))
    checks = [
        _check("repository_provenance", repository.get("valid") is True, "frozen commit chain and binding baseline"),
        _check("split_authority", authority_record.get("valid") is True, "closed authority schema and frozen digest"),
        _check("designated_environment", environment.get("valid") is True, "scientific RNG semantics plus exact materialization provenance"),
        _check("canonical_datasets", len(datasets) == 6 and all(item["valid"] for item in datasets), "six exact regular non-symlink source files hashed as bytes only"),
        _check("task_plan", task_plan.get("valid") is True, "in-memory zero-compute deterministic P7C.7B.2 regeneration"),
        _check("future_topology", topology.get("valid") is True, "authority-derived membership and task cardinalities"),
        _check("future_output", output.get("valid") is True, "operator-supplied isolated create-only target"),
        _check("no_execution_boundary", True, "preflight exposes no materialization or model execution command"),
    ]
    receipt = {
        "schema_version": SCHEMA_VERSION,
        "receipt_kind": RECEIPT_KIND,
        "status": "READY" if not failures else "BLOCKED",
        "failure_codes": failures,
        "checks": checks,
        "repository_provenance": repository,
        "split_authority": authority_record,
        "task_plan": task_plan,
        "designated_environment": environment,
        "datasets": datasets,
        "future_output": output,
        "future_topology": topology,
        "zero_execution_state": deepcopy(ZERO_EXECUTION_STATE),
        "authorization_effect": "NONE_PREMATERIALIZATION_ONLY",
    }
    return _seal_receipt(receipt)


def validate_receipt(receipt: Any) -> dict[str, Any]:
    if not isinstance(receipt, dict):
        raise P7MembershipPrematerializationError("receipt must be a JSON object")
    expected_keys = {
        "schema_version",
        "receipt_kind",
        "status",
        "failure_codes",
        "checks",
        "repository_provenance",
        "split_authority",
        "task_plan",
        "designated_environment",
        "datasets",
        "future_output",
        "future_topology",
        "zero_execution_state",
        "authorization_effect",
        "receipt_integrity",
    }
    if set(receipt) != expected_keys:
        raise P7MembershipPrematerializationError("receipt closed schema mismatch")
    if receipt["schema_version"] != SCHEMA_VERSION or receipt["receipt_kind"] != RECEIPT_KIND:
        raise P7MembershipPrematerializationError("receipt identity mismatch")
    integrity = receipt["receipt_integrity"]
    if not isinstance(integrity, dict) or set(integrity) != {
        "algorithm", "domain", "scope", "sha256"
    }:
        raise P7MembershipPrematerializationError("receipt integrity schema mismatch")
    expected = deepcopy(receipt)
    expected.pop("receipt_integrity")
    actual_digest = sha256_canonical({"domain": RECEIPT_DIGEST_DOMAIN, "receipt": expected})
    if integrity != {
        "algorithm": "sha256-canonical-json",
        "domain": RECEIPT_DIGEST_DOMAIN,
        "scope": "all_fields_except_receipt_integrity",
        "sha256": actual_digest,
    }:
        raise P7MembershipPrematerializationError("receipt integrity digest mismatch")
    if receipt["zero_execution_state"] != ZERO_EXECUTION_STATE:
        raise P7MembershipPrematerializationError("zero-execution boundary drifted")
    if receipt["authorization_effect"] != "NONE_PREMATERIALIZATION_ONLY":
        raise P7MembershipPrematerializationError("receipt cannot authorize execution")
    if not isinstance(receipt["checks"], list) or not receipt["checks"]:
        raise P7MembershipPrematerializationError("receipt checks missing")
    failed_checks = sorted(item["id"] for item in receipt["checks"] if item.get("status") != "PASS")
    failure_codes = sorted(receipt["failure_codes"])
    expected_status = "READY" if not failed_checks and not failure_codes else "BLOCKED"
    if receipt["status"] != expected_status:
        raise P7MembershipPrematerializationError("receipt verdict is inconsistent")
    return {
        "valid": True,
        "status": receipt["status"],
        "receipt_sha256": actual_digest,
        **ZERO_EXECUTION_STATE,
    }


def load_receipt(path: str | Path) -> dict[str, Any]:
    receipt_path = Path(path)
    try:
        raw = receipt_path.read_bytes()
        receipt = json.loads(raw.decode("utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise P7MembershipPrematerializationError(f"cannot read receipt: {exc}") from exc
    if raw != (canonical_json(receipt) + "\n").encode("utf-8"):
        raise P7MembershipPrematerializationError(
            "receipt bytes must be canonical UTF-8 JSON with one LF terminator"
        )
    validate_receipt(receipt)
    return receipt


def _write_receipt_create_only(path: Path, receipt: Mapping[str, Any], repo_root: Path) -> None:
    target = path.absolute()
    repository = repo_root.resolve(strict=True)
    if _is_relative_to(target, repository):
        raise P7MembershipPrematerializationError(
            "transient receipt path must be outside the repository"
        )
    if not target.parent.is_dir() or not _existing_components_are_symlink_free(target):
        raise P7MembershipPrematerializationError(
            "receipt parent must exist and all path components must be symlink-free"
        )
    raw = (canonical_json(receipt) + "\n").encode("utf-8")
    try:
        with target.open("xb") as handle:
            handle.write(raw)
            handle.flush()
            os.fsync(handle.fileno())
    except FileExistsError as exc:
        raise P7MembershipPrematerializationError(
            "receipt already exists; refusing to overwrite"
        ) from exc


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Zero-compute canonical membership pre-materialization gate."
    )
    parser.add_argument("--repo-root", type=Path, default=None)
    commands = parser.add_subparsers(dest="command", required=True)
    preflight = commands.add_parser("preflight")
    preflight.add_argument("--approved-output-root", type=Path, required=True)
    preflight.add_argument("--future-output", type=Path, required=True)
    preflight.add_argument("--receipt", type=Path, required=True)
    validate = commands.add_parser("validate-receipt")
    validate.add_argument("--receipt", type=Path, required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    root = Path(args.repo_root).resolve() if args.repo_root is not None else find_repo_root()
    try:
        if args.command == "preflight":
            receipt = build_preflight_receipt(
                future_output=args.future_output,
                approved_output_root=args.approved_output_root,
                repo_root=root,
            )
            _write_receipt_create_only(args.receipt, receipt, root)
            print(canonical_json(receipt))
            return 0 if receipt["status"] == "READY" else 2
        receipt = load_receipt(args.receipt)
        print(canonical_json(validate_receipt(receipt)))
        return 0
    except P7MembershipPrematerializationError as exc:
        print(canonical_json({"valid": False, "error": str(exc)}), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
