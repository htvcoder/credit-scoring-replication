from __future__ import annotations

from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from creditrep.config.loader import canonical_json
from creditrep.protocols.p7_canonical_split_authority import load_authority
import creditrep.protocols.p7_membership_prematerialization as prematerialization
from creditrep.protocols.p7_membership_prematerialization import (
    P7MembershipPrematerializationError,
    ZERO_EXECUTION_STATE,
    build_preflight_receipt,
    derive_future_topology,
    load_receipt,
    observe_repository_provenance,
    regenerate_task_plan_identity,
    validate_future_output_target,
    validate_receipt,
)


ROOT = Path(__file__).resolve().parents[1]
CANONICAL_AUTHORITY = load_authority(repo_root=ROOT)
DATASETS = ("AC", "GC", "HMEQ", "TH02", "TC", "GMC")
EXPECTED_ENVIRONMENT = {
    "python_implementation": "cpython",
    "python_version": "3.11.15",
    "pandas_version": "3.0.3",
    "xlrd_version": "2.0.2",
    "pyyaml_version": "6.0.3",
}


def _git(repo: Path, *args: str) -> str:
    result = subprocess.run(
        ["git", "-c", f"safe.directory={repo.as_posix()}", *args],
        cwd=repo,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr or result.stdout
    return result.stdout.strip()


def _commit_file(repo: Path, relative: str, content: str, message: str) -> str:
    path = repo / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8", newline="\n")
    _git(repo, "add", relative)
    _git(repo, "commit", "-m", message)
    return _git(repo, "rev-parse", "HEAD")


@pytest.fixture
def provenance_repo(tmp_path, monkeypatch):
    repo = tmp_path / "provenance-repo"
    repo.mkdir()
    _git(repo, "init")
    _git(repo, "config", "user.name", "P7 provenance test")
    _git(repo, "config", "user.email", "p7-provenance@example.invalid")
    task_commit = _commit_file(repo, "task-plan.txt", "frozen task plan\n", "task plan")
    rebind_commit = _commit_file(repo, "rebind.txt", "frozen rebind\n", "rebind")
    binding_path = Path("src/creditrep/protocols/p7_materialized_split_binding.py")
    baseline_commit = _commit_file(
        repo,
        binding_path.as_posix(),
        '"""Frozen materialized binding fixture."""\n',
        "materialized binding baseline",
    )
    development_branch = "feature/test-membership-prematerialization"
    _git(repo, "switch", "-c", development_branch)

    frozen = dict(prematerialization.FROZEN_P7C7B2_TASK_PLAN_BINDING)
    frozen["frozen_task_plan_commit"] = task_commit
    monkeypatch.setattr(prematerialization, "FROZEN_P7C7B2_TASK_PLAN_BINDING", frozen)
    monkeypatch.setattr(prematerialization, "DOWNSTREAM_REBIND_COMMIT", rebind_commit)
    monkeypatch.setattr(prematerialization, "IMPLEMENTATION_BASELINE_COMMIT", baseline_commit)
    monkeypatch.setattr(prematerialization, "MATERIALIZED_BINDING_PATH", binding_path)
    monkeypatch.setattr(prematerialization, "EXPECTED_BRANCH", development_branch)
    return {
        "repo": repo,
        "task_commit": task_commit,
        "rebind_commit": rebind_commit,
        "baseline_commit": baseline_commit,
        "binding_path": binding_path,
        "development_branch": development_branch,
    }


def _fixture_authority(repo: Path) -> dict:
    records = []
    for index, dataset_id in enumerate(DATASETS):
        relative = f"fixture-data/{dataset_id.lower()}.bin"
        path = repo / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = f"fixture-controlled-{dataset_id}-{index}\n".encode()
        path.write_bytes(payload)
        records.append(
            {
                "dataset_id": dataset_id,
                "source_file": relative,
                "source_sha256": hashlib.sha256(payload).hexdigest(),
            }
        )
    return {
        "authority_id": "P7_CANONICAL_SPLIT_AUTHORITY_V1",
        "datasets": records,
        "outer_cv_authority": {
            "n_splits": 2,
            "repeats": {"AC": 10, "GC": 10, "HMEQ": 5, "TH02": 10, "TC": 5, "GMC": 5},
        },
        "inner_cv_authority": {"n_splits": 5},
        "runtime_semantic_authority": deepcopy(
            CANONICAL_AUTHORITY["runtime_semantic_authority"]
        ),
        "split_algorithm_authority": deepcopy(
            CANONICAL_AUTHORITY["split_algorithm_authority"]
        ),
        "designated_materialization_environment": {
            "environment_id": "P7_CANONICAL_SPLIT_LINUX_MATERIALIZATION_V1",
            "interpreter": {"implementation": "cpython", "version": "3.11.15"},
            "parsing_packages": {"pandas": "3.0.3", "xlrd": "2.0.2"},
            "validation_tooling": {"pyyaml": "6.0.3"},
        },
    }


def _task_plan(*, valid: bool = True) -> dict:
    return {
        "valid": valid,
        "observed": {
            "outer_partitions": 90,
            "inner_logical_fits": 54000,
            "outer_refit_slots": 270,
            "executable_outer_refits": 0,
            "scientific_content_digest": "9cd45ae8873d643835186ddca05e8ca978e2de174a44bb82098c579f6a53bbf8",
            "bundle_digest": "8abff2c2947569372190e5dc673e70c8e6e5619ca7be095d0bb41b61d51a5599",
        },
        "historical_p7c7b1_rejected": True,
    }


def _authority_record(*, valid: bool = True) -> dict:
    return {
        "valid": valid,
        "authority_id": "P7_CANONICAL_SPLIT_AUTHORITY_V1",
        "authority_digest": "2be47069bbca75b3cb87c2cc5069479e317c1e72e3971c941b9af74cb004a87a",
        "expected_authority_id": "P7_CANONICAL_SPLIT_AUTHORITY_V1",
        "expected_authority_digest": "2be47069bbca75b3cb87c2cc5069479e317c1e72e3971c941b9af74cb004a87a",
    }


def _build(tmp_path: Path, **changes) -> tuple[dict, dict, Path, Path, Path]:
    repo = tmp_path / "repo"
    repo.mkdir()
    authority = _fixture_authority(repo)
    approved = tmp_path / "approved"
    approved.mkdir()
    future = approved / "canonical-run-001"
    kwargs = {
        "future_output": future,
        "approved_output_root": approved,
        "repo_root": repo,
        "observed_environment": EXPECTED_ENVIRONMENT,
        "repository_provenance": {"valid": True, "observed_head": "synthetic"},
        "authority_override": authority,
        "authority_record_override": _authority_record(),
        "task_plan_override": _task_plan(),
    }
    kwargs.update(changes)
    return build_preflight_receipt(**kwargs), authority, repo, approved, future


def test_repository_provenance_passes_on_expected_development_branch(
    provenance_repo,
):
    observed = observe_repository_provenance(provenance_repo["repo"])
    assert observed["valid"] is True
    assert observed["observed_branch"] == provenance_repo["development_branch"]
    assert observed["branch_matches_expected"] is True
    assert observed["head_detached"] is False
    assert observed["git_available"] is True
    assert observed["git_dirty"] is False
    assert observed["git_dirty_policy"] == (
        "git_status_porcelain_honors_repository_ignore_rules"
    )


def test_repository_provenance_observes_dirty_state_without_blocking_identity(
    provenance_repo,
):
    (provenance_repo["repo"] / "untracked-provenance.txt").write_text(
        "dirty\n", encoding="utf-8"
    )
    observed = observe_repository_provenance(provenance_repo["repo"])
    assert observed["valid"] is True
    assert observed["git_dirty"] is True


def test_repository_provenance_passes_on_different_branch_and_receipt_records_it(
    provenance_repo, tmp_path
):
    alternate_branch = "feature/independent-server-validation"
    _git(provenance_repo["repo"], "switch", "-c", alternate_branch)
    observed = observe_repository_provenance(provenance_repo["repo"])

    assert observed["valid"] is True
    assert observed["observed_branch"] == alternate_branch
    assert observed["expected_branch"] == provenance_repo["development_branch"]
    assert observed["branch_matches_expected"] is False
    assert observed["branch_policy"] == "informational_only_not_a_readiness_requirement"
    assert observed["identity_policy"].endswith(
        "immutable_commits_and_content_bindings_not_mutable_branch_labels"
    )

    receipt_root = tmp_path / "receipt-fixture"
    receipt_root.mkdir()
    receipt, *_ = _build(receipt_root, repository_provenance=observed)
    assert receipt["status"] == "READY"
    assert receipt["repository_provenance"]["observed_branch"] == alternate_branch
    assert receipt["repository_provenance"]["branch_matches_expected"] is False


def test_repository_provenance_passes_with_detached_head(provenance_repo):
    _git(provenance_repo["repo"], "switch", "--detach", provenance_repo["baseline_commit"])
    observed = observe_repository_provenance(provenance_repo["repo"])
    assert observed["valid"] is True
    assert observed["observed_branch"] == ""
    assert observed["head_detached"] is True
    assert observed["branch_matches_expected"] is False
    assert observed["observed_head"] == provenance_repo["baseline_commit"]


def test_repository_provenance_blocks_missing_required_commit(
    provenance_repo, monkeypatch
):
    missing_commit = "f" * 40
    monkeypatch.setattr(
        prematerialization, "DOWNSTREAM_REBIND_COMMIT", missing_commit
    )
    observed = observe_repository_provenance(provenance_repo["repo"])
    required = observed["required_commits"]["p7c7c_downstream_rebind"]
    assert observed["valid"] is False
    assert required == {
        "commit": missing_commit,
        "exists": False,
        "ancestor_of_head": False,
    }


def test_repository_provenance_blocks_required_commit_not_ancestor(
    provenance_repo, monkeypatch
):
    repo = provenance_repo["repo"]
    _git(repo, "switch", "-c", "unmerged-required-commit", provenance_repo["task_commit"])
    unmerged_commit = _commit_file(
        repo, "unmerged.txt", "not merged into observed head\n", "unmerged required commit"
    )
    _git(repo, "switch", provenance_repo["development_branch"])
    monkeypatch.setattr(
        prematerialization, "DOWNSTREAM_REBIND_COMMIT", unmerged_commit
    )

    observed = observe_repository_provenance(repo)
    required = observed["required_commits"]["p7c7c_downstream_rebind"]
    assert observed["valid"] is False
    assert required["exists"] is True
    assert required["ancestor_of_head"] is False


def test_repository_provenance_blocks_materialized_binding_content_mismatch(
    provenance_repo,
):
    binding = provenance_repo["repo"] / provenance_repo["binding_path"]
    binding.write_text('"""Tampered materialized binding."""\n', encoding="utf-8")
    observed = observe_repository_provenance(provenance_repo["repo"])
    assert observed["valid"] is False
    assert observed["materialized_binding_matches_baseline"] is False
    assert all(
        item["exists"] and item["ancestor_of_head"]
        for item in observed["required_commits"].values()
    )


def test_non_git_worktree_is_blocked_by_repository_provenance(tmp_path):
    _, authority, repo, approved, future = _build(tmp_path)
    receipt = build_preflight_receipt(
        future_output=future,
        approved_output_root=approved,
        repo_root=repo,
        observed_environment=EXPECTED_ENVIRONMENT,
        authority_override=authority,
        authority_record_override=_authority_record(),
        task_plan_override=_task_plan(),
    )
    assert receipt["status"] == "BLOCKED"
    assert receipt["failure_codes"] == ["repository_provenance"]
    assert receipt["repository_provenance"]["valid"] is False


def test_valid_synthetic_fixture_is_ready(tmp_path):
    receipt, _, _, _, _ = _build(tmp_path)
    assert receipt["status"] == "READY"
    assert receipt["failure_codes"] == []
    assert validate_receipt(receipt)["valid"] is True
    assert receipt["zero_execution_state"] == ZERO_EXECUTION_STATE


def test_wrong_frozen_commit_binding_is_blocked(tmp_path):
    receipt, *_ = _build(
        tmp_path,
        repository_provenance={"valid": False, "error": "wrong frozen commit"},
    )
    assert receipt["status"] == "BLOCKED"
    assert "repository_provenance" in receipt["failure_codes"]


def test_wrong_split_authority_digest_is_blocked(tmp_path):
    record = _authority_record(valid=False)
    record["authority_digest"] = "0" * 64
    receipt, *_ = _build(tmp_path, authority_record_override=record)
    assert receipt["status"] == "BLOCKED"
    assert "split_authority" in receipt["failure_codes"]


def test_wrong_or_historical_task_plan_identity_is_blocked(tmp_path):
    plan = _task_plan(valid=False)
    plan["historical_p7c7b1_rejected"] = False
    receipt, *_ = _build(tmp_path, task_plan_override=plan)
    assert receipt["status"] == "BLOCKED"
    assert "task_plan" in receipt["failure_codes"]


def test_python_runtime_mismatch_is_blocked(tmp_path):
    observed = dict(EXPECTED_ENVIRONMENT, python_version="3.12.0")
    receipt, *_ = _build(tmp_path, observed_environment=observed)
    assert receipt["status"] == "BLOCKED"
    assert "python_version" in receipt["designated_environment"]["mismatches"]
    assert (
        receipt["designated_environment"]["scientific_runtime"]
        ["observed_runtime_compatible"]
        is False
    )


@pytest.mark.parametrize(
    "field,value",
    [("python_implementation", "pypy"), ("python_version", "3.12.0")],
)
def test_incompatible_observed_scientific_runtime_is_blocked(
    tmp_path, field, value
):
    observed = dict(EXPECTED_ENVIRONMENT)
    observed[field] = value
    receipt, *_ = _build(tmp_path, observed_environment=observed)
    scientific = receipt["designated_environment"]["scientific_runtime"]
    assert receipt["status"] == "BLOCKED"
    assert scientific["observed_runtime_compatible"] is False
    assert scientific["observed_runtime_mismatches"]


def test_missing_split_algorithm_authority_is_blocked_not_raised(tmp_path):
    _, authority, repo, approved, future = _build(tmp_path)
    authority.pop("split_algorithm_authority")
    receipt = build_preflight_receipt(
        future_output=future,
        approved_output_root=approved,
        repo_root=repo,
        observed_environment=EXPECTED_ENVIRONMENT,
        repository_provenance={"valid": True},
        authority_override=authority,
        authority_record_override=_authority_record(),
        task_plan_override=_task_plan(),
    )
    scientific = receipt["designated_environment"]["scientific_runtime"]
    assert receipt["status"] == "BLOCKED"
    assert receipt["failure_codes"] == ["designated_environment"]
    assert scientific["authority_and_execution_host_conformance_valid"] is False
    assert "split_algorithm_authority" in scientific["error"]


def test_malformed_scientific_runtime_vector_is_blocked(tmp_path):
    _, authority, repo, approved, future = _build(tmp_path)
    vector = authority["split_algorithm_authority"]["runtime_conformance_vectors"][0]
    vector["shuffled_positions"] = list(reversed(vector["shuffled_positions"]))
    receipt = build_preflight_receipt(
        future_output=future,
        approved_output_root=approved,
        repo_root=repo,
        observed_environment=EXPECTED_ENVIRONMENT,
        repository_provenance={"valid": True},
        authority_override=authority,
        authority_record_override=_authority_record(),
        task_plan_override=_task_plan(),
    )
    scientific = receipt["designated_environment"]["scientific_runtime"]
    assert receipt["status"] == "BLOCKED"
    assert scientific["authority_and_execution_host_conformance_valid"] is False
    assert "runtime_conformance_vectors[0]" in scientific["error"]


def test_injected_non_host_patch_uses_same_scientific_validator(
    tmp_path, monkeypatch
):
    _, authority, repo, approved, future = _build(tmp_path)
    authority["designated_materialization_environment"]["interpreter"][
        "version"
    ] = "3.11.99"
    observed = dict(EXPECTED_ENVIRONMENT, python_version="3.11.99")
    calls = 0
    original = prematerialization.validate_split_runtime_semantics

    def tracked(candidate):
        nonlocal calls
        calls += 1
        return original(candidate)

    monkeypatch.setattr(
        prematerialization, "validate_split_runtime_semantics", tracked
    )
    receipt = build_preflight_receipt(
        future_output=future,
        approved_output_root=approved,
        repo_root=repo,
        observed_environment=observed,
        repository_provenance={"valid": True},
        authority_override=authority,
        authority_record_override=_authority_record(),
        task_plan_override=_task_plan(),
    )
    assert calls == 1
    assert receipt["status"] == "READY"
    assert (
        receipt["designated_environment"]["scientific_runtime"]
        ["authority_and_execution_host_conformance_valid"]
        is True
    )


@pytest.mark.parametrize("field", ["pandas_version", "xlrd_version", "pyyaml_version"])
def test_designated_package_version_mismatch_is_blocked(tmp_path, field):
    observed = dict(EXPECTED_ENVIRONMENT)
    observed[field] = "0.0.0"
    receipt, *_ = _build(tmp_path, observed_environment=observed)
    assert receipt["status"] == "BLOCKED"
    assert field in receipt["designated_environment"]["mismatches"]


def test_missing_dataset_is_blocked(tmp_path):
    receipt, authority, repo, approved, future = _build(tmp_path)
    (repo / authority["datasets"][0]["source_file"]).unlink()
    receipt = build_preflight_receipt(
        future_output=future,
        approved_output_root=approved,
        repo_root=repo,
        observed_environment=EXPECTED_ENVIRONMENT,
        repository_provenance={"valid": True},
        authority_override=authority,
        authority_record_override=_authority_record(),
        task_plan_override=_task_plan(),
    )
    assert receipt["status"] == "BLOCKED"
    assert receipt["datasets"][0]["valid"] is False


def test_dataset_checksum_mismatch_is_blocked(tmp_path):
    _, authority, repo, approved, future = _build(tmp_path)
    (repo / authority["datasets"][1]["source_file"]).write_bytes(b"tampered")
    receipt = build_preflight_receipt(
        future_output=future,
        approved_output_root=approved,
        repo_root=repo,
        observed_environment=EXPECTED_ENVIRONMENT,
        repository_provenance={"valid": True},
        authority_override=authority,
        authority_record_override=_authority_record(),
        task_plan_override=_task_plan(),
    )
    assert receipt["datasets"][1]["observed_sha256"] != receipt["datasets"][1]["expected_sha256"]
    assert receipt["status"] == "BLOCKED"


def test_dataset_symlink_is_blocked_where_supported(tmp_path):
    _, authority, repo, approved, future = _build(tmp_path)
    source = repo / authority["datasets"][2]["source_file"]
    real = source.with_suffix(".real")
    source.rename(real)
    try:
        source.symlink_to(real)
    except OSError:
        pytest.skip("symlink creation is not supported for this test user")
    receipt = build_preflight_receipt(
        future_output=future,
        approved_output_root=approved,
        repo_root=repo,
        observed_environment=EXPECTED_ENVIRONMENT,
        repository_provenance={"valid": True},
        authority_override=authority,
        authority_record_override=_authority_record(),
        task_plan_override=_task_plan(),
    )
    assert receipt["datasets"][2]["valid"] is False


def test_unsafe_existing_and_symlink_output_targets_are_blocked(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    approved = tmp_path / "approved"
    approved.mkdir()
    existing = approved / "existing"
    existing.mkdir()
    assert not validate_future_output_target(existing, approved, repo)["valid"]
    assert not validate_future_output_target(repo / "inside", repo, repo)["valid"]
    assert not validate_future_output_target(Path("relative-run"), approved, repo)["valid"]
    link = tmp_path / "approved-link"
    try:
        link.symlink_to(approved, target_is_directory=True)
    except OSError:
        return
    assert not validate_future_output_target(link / "future", link, repo)["valid"]


def test_valid_output_is_ready_without_creating_membership_evidence(tmp_path):
    receipt, _, _, _, future = _build(tmp_path)
    assert receipt["future_output"]["valid"] is True
    assert not future.exists()
    assert receipt["status"] == "READY"


def test_expected_topology_is_derived(tmp_path):
    _, authority, *_ = _build(tmp_path)
    topology = derive_future_topology(authority, _task_plan())
    assert topology == {
        "outer_partitions": 90,
        "unique_inner_split_membership_bindings": 450,
        "inner_logical_fits": 54000,
        "deferred_outer_refit_slots": 270,
        "executable_outer_refits": 0,
        "valid": True,
    }


def test_in_memory_regeneration_matches_frozen_task_plan_identity():
    result = regenerate_task_plan_identity(ROOT)
    assert result["valid"] is True
    assert result["historical_p7c7b1_rejected"] is True
    assert result["observed"]["outer_partitions"] == 90
    assert result["observed"]["inner_logical_fits"] == 54000
    assert result["observed"]["outer_refit_slots"] == 270
    assert result["observed"]["executable_outer_refits"] == 0


def test_receipt_is_deterministic(tmp_path):
    first, *_ = _build(tmp_path)
    second = build_preflight_receipt(
        future_output=first["future_output"]["future_output"],
        approved_output_root=first["future_output"]["approved_output_root"],
        repo_root=tmp_path / "repo",
        observed_environment=EXPECTED_ENVIRONMENT,
        repository_provenance={"valid": True, "observed_head": "synthetic"},
        authority_override=_fixture_authority(tmp_path / "repo"),
        authority_record_override=_authority_record(),
        task_plan_override=_task_plan(),
    )
    assert canonical_json(first) == canonical_json(second)


def test_receipt_tampering_is_rejected(tmp_path):
    receipt, *_ = _build(tmp_path)
    changed = deepcopy(receipt)
    changed["future_topology"]["outer_partitions"] = 91
    with pytest.raises(P7MembershipPrematerializationError, match="integrity"):
        validate_receipt(changed)


def test_canonical_receipt_file_validation(tmp_path):
    receipt, _, repo, _, _ = _build(tmp_path)
    path = tmp_path / "receipt.json"
    path.write_text(canonical_json(receipt) + "\n", encoding="utf-8", newline="\n")
    assert load_receipt(path)["status"] == "READY"
    path.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    with pytest.raises(P7MembershipPrematerializationError, match="canonical"):
        load_receipt(path)
    assert repo.exists()


def test_preflight_imports_no_parser_split_generation_or_execution_modules():
    code = """
import sys
import creditrep.protocols.p7_membership_prematerialization
for name in (
    'creditrep.datasets.loader',
    'creditrep.splitting.nested',
    'creditrep.preprocessing',
        'creditrep.models.factory',
        'creditrep.models.neural',
    'creditrep.experiments.model_validation',
    'creditrep.protocols.p7_materialized_split_binding',
):
    assert name not in sys.modules, name
"""
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=ROOT,
        env={**os.environ, "PYTHONPATH": str(ROOT / "src")},
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def test_lazy_public_imports_preserve_api_compatibility():
    code = """
from creditrep import LoadedDataset, load_dataset
from creditrep.datasets import load_registry
from creditrep.datasets.loader import load_dataset as direct_load_dataset
from creditrep.datasets.models import LoadedDataset as DirectLoadedDataset
from creditrep.datasets.registry import load_registry as direct_load_registry
from creditrep.models import (
    MODEL_REGISTRY,
    ModelArtifactMetadata,
    ModelCapability,
    ModelConfig,
    ModelRegistry,
    build_model_metadata,
    create_model,
    positive_class_probabilities,
)
from creditrep.models.contract import (
    ModelArtifactMetadata as DirectModelArtifactMetadata,
    ModelCapability as DirectModelCapability,
    ModelConfig as DirectModelConfig,
    positive_class_probabilities as direct_positive_class_probabilities,
)
from creditrep.models.factory import create_model as direct_create_model
from creditrep.models.metadata import build_model_metadata as direct_build_model_metadata
from creditrep.models.registry import MODEL_REGISTRY as DIRECT_MODEL_REGISTRY
from creditrep.models.registry import ModelRegistry as DirectModelRegistry

assert load_dataset is direct_load_dataset
assert LoadedDataset is DirectLoadedDataset
assert load_registry is direct_load_registry
assert MODEL_REGISTRY is DIRECT_MODEL_REGISTRY
assert ModelArtifactMetadata is DirectModelArtifactMetadata
assert ModelCapability is DirectModelCapability
assert ModelConfig is DirectModelConfig
assert ModelRegistry is DirectModelRegistry
assert build_model_metadata is direct_build_model_metadata
assert create_model is direct_create_model
assert positive_class_probabilities is direct_positive_class_probabilities
"""
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=ROOT,
        env={**os.environ, "PYTHONPATH": str(ROOT / "src")},
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def test_cli_exposes_only_preflight_and_receipt_validation():
    result = subprocess.run(
        [sys.executable, "-m", "creditrep.protocols.p7_membership_prematerialization", "--help"],
        cwd=ROOT,
        env={**os.environ, "PYTHONPATH": str(ROOT / "src")},
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0
    assert "preflight" in result.stdout
    assert "validate-receipt" in result.stdout
    for forbidden in ("materialize", "train", "predict", "metric"):
        assert forbidden not in result.stdout.lower()
