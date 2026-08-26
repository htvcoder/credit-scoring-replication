from __future__ import annotations

from copy import deepcopy
import json
import os
from pathlib import Path
import subprocess
import sys

import pandas as pd
import pytest

from creditrep.config.loader import canonical_json
from creditrep.datasets.models import LoadedDataset
from creditrep.protocols import p7_canonical_membership_materializer as materializer
from creditrep.protocols.p7_canonical_membership_materializer import (
    FAILED_MARKER,
    MANIFEST_FILE,
    MATERIALIZATION_STATUS,
    P7CanonicalMembershipMaterializerError,
    materialize_memberships,
    validate_materialization_bundle,
)
from creditrep.protocols.p7_canonical_split_authority import load_authority
from creditrep.protocols.p7_canonical_task_plan import (
    FROZEN_P7C7B2_TASK_PLAN_BINDING,
    generate_plan,
)
from creditrep.protocols.p7_membership_prematerialization import (
    RECEIPT_KIND,
    ZERO_EXECUTION_STATE,
    _seal_receipt,
    validate_future_output_target,
)


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def canonical_plan_dir(tmp_path_factory):
    plan = tmp_path_factory.mktemp("p7-m1-plan") / "plan"
    generate_plan(plan)
    return plan


def _task_plan_record() -> dict:
    frozen = FROZEN_P7C7B2_TASK_PLAN_BINDING
    observed = {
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
    observed["outer_partitions"] = 90
    return {"valid": True, "observed": observed}


def _dataset_checks(authority: dict) -> list[dict]:
    return [
        {
            "dataset_id": record["dataset_id"],
            "source_file": record["source_file"],
            "expected_sha256": record["source_sha256"].lower(),
            "resolved_inside_repository": True,
            "regular_file": True,
            "symlink_free": True,
            "readable": True,
            "observed_sha256": record["source_sha256"].lower(),
            "valid": True,
            "error": None,
        }
        for record in authority["datasets"]
    ]


def _ready_receipt(
    *, authority: dict, repo: Path, approved: Path, target: Path
) -> dict:
    future = validate_future_output_target(target, approved, repo)
    receipt = {
        "schema_version": 1,
        "receipt_kind": RECEIPT_KIND,
        "status": "READY",
        "failure_codes": [],
        "checks": [{"id": "synthetic_fixture", "status": "PASS", "detail": "synthetic"}],
        "repository_provenance": {"valid": True, "observed_head": "synthetic-head"},
        "split_authority": {
            "valid": True,
            "authority_id": authority["authority_id"],
            "authority_digest": FROZEN_P7C7B2_TASK_PLAN_BINDING["split_authority_digest"],
        },
        "task_plan": _task_plan_record(),
        "designated_environment": {"valid": True},
        "datasets": _dataset_checks(authority),
        "future_output": future,
        "future_topology": deepcopy(materializer.EXPECTED_TOPOLOGY),
        "zero_execution_state": deepcopy(ZERO_EXECUTION_STATE),
        "authorization_effect": "NONE_PREMATERIALIZATION_ONLY",
    }
    return _seal_receipt(receipt)


def _write_receipt(path: Path, receipt: dict) -> None:
    path.write_text(canonical_json(receipt) + "\n", encoding="utf-8", newline="\n")


def _synthetic_loader(authority: dict, calls: list[str] | None = None):
    records = {item["registry_key"]: item for item in authority["datasets"]}

    def load(dataset_id: str, *, repo_root: Path, expected_source_sha256: str):
        if calls is not None:
            calls.append(dataset_id)
        record = records[dataset_id]
        assert expected_source_sha256 == record["source_sha256"]
        # Alternating labels deliberately make positional row order observable.
        target = pd.Series(([0, 1] * 20), name=record["target_column"], dtype="int8")
        features = pd.DataFrame({"synthetic_only": list(range(40))})
        return LoadedDataset(
            dataset_id=dataset_id,
            features=features,
            target=target,
            metadata={"source_file": record["source_file"], "row_count": 40},
            source_path=repo_root / record["source_file"],
        )

    return load


def _patch_gates(
    monkeypatch, authority: dict, *, dataset_checks=None, repository_dirty: bool = False
) -> None:
    task_plan = _task_plan_record()
    monkeypatch.setattr(materializer, "load_authority", lambda **_: deepcopy(authority))
    monkeypatch.setattr(
        materializer,
        "observe_repository_provenance",
        lambda _: {
            "valid": True,
            "git_available": True,
            "git_dirty": repository_dirty,
            "observed_head": "synthetic-head",
        },
    )
    monkeypatch.setattr(materializer, "observe_environment", lambda: {"synthetic": "true"})
    monkeypatch.setattr(materializer, "validate_environment", lambda *_: {"valid": True})
    monkeypatch.setattr(
        materializer, "regenerate_task_plan_identity", lambda _: deepcopy(task_plan)
    )
    monkeypatch.setattr(
        materializer,
        "validate_dataset_bytes",
        lambda *_: deepcopy(dataset_checks if dataset_checks is not None else _dataset_checks(authority)),
    )


def _case(
    tmp_path: Path,
    monkeypatch,
    *,
    receipt_change=None,
    dataset_checks=None,
    repository_dirty: bool = False,
):
    authority = load_authority(repo_root=ROOT)
    approved = tmp_path / "approved"
    approved.mkdir()
    target = approved / "synthetic-run-001"
    receipt = _ready_receipt(authority=authority, repo=ROOT, approved=approved, target=target)
    if receipt_change is not None:
        receipt = receipt_change(deepcopy(receipt))
    receipt_path = tmp_path / "receipt.json"
    _write_receipt(receipt_path, receipt)
    _patch_gates(
        monkeypatch,
        authority,
        dataset_checks=dataset_checks,
        repository_dirty=repository_dirty,
    )
    return authority, approved, target, receipt_path


def _materialize_case(
    tmp_path: Path, monkeypatch, *, calls=None, repository_dirty: bool = False
):
    authority, approved, target, receipt = _case(
        tmp_path, monkeypatch, repository_dirty=repository_dirty
    )
    monkeypatch.setattr(
        materializer, "_load_canonical_dataset", _synthetic_loader(authority, calls)
    )
    manifest = materialize_memberships(
        repo_root=ROOT,
        approved_output_root=approved,
        output=target,
        preflight_receipt=receipt,
    )
    return authority, approved, target, receipt, manifest


def test_valid_synthetic_materialization_is_create_only_membership_evidence(tmp_path, monkeypatch):
    _, _, target, _, manifest = _materialize_case(tmp_path, monkeypatch)
    assert target.is_dir()
    assert manifest["status"] == MATERIALIZATION_STATUS
    assert manifest["topology"] == materializer.EXPECTED_TOPOLOGY
    assert len(manifest["dataset_evidence"]) == 6
    assert sum(item["outer_partitions"] for item in manifest["dataset_evidence"]) == 90
    assert sum(item["inner_split_bindings"] for item in manifest["dataset_evidence"]) == 450
    compatibility = manifest["legacy_p3c_compatibility"]
    assert compatibility == materializer.LEGACY_P3C_COMPATIBILITY_DECLARATION
    assert compatibility["preprocessing_validation_performed"] is False
    assert compatibility["preprocessing_performed"] is False
    assert compatibility["model_scientific_execution"] is False
    assert manifest["execution_boundary"]["canonical_execution_authorized"] is False
    assert not (target / FAILED_MARKER).exists()


@pytest.mark.parametrize("observed_dirty", [False, True])
def test_observed_repository_dirty_state_is_propagated_to_p3c_provenance(
    tmp_path, monkeypatch, observed_dirty
):
    _, _, target, _, _ = _materialize_case(
        tmp_path, monkeypatch, repository_dirty=observed_dirty
    )
    for path in target.glob("datasets/*/p3c-membership-evidence/manifest.json"):
        p3c = json.loads(path.read_text(encoding="utf-8"))
        assert p3c["provenance"]["git_dirty"] is observed_dirty


def test_legacy_p3c_envelope_literals_remain_exact(tmp_path, monkeypatch):
    _, _, target, _, _ = _materialize_case(tmp_path, monkeypatch)
    for path in target.glob("datasets/*/p3c-membership-evidence/manifest.json"):
        p3c = json.loads(path.read_text(encoding="utf-8"))
        assert p3c["schema_version"] == "0.1.0"
        assert p3c["status"] == "completed"
        assert p3c["result_scope"] == "preprocessing_validation"
        assert p3c["publishable"] is False
        assert set(p3c["preprocessing"]) == {
            "protocol_name",
            "protocol_version",
            "protocol_config_hash",
        }


def test_existing_target_blocks_before_loader_and_retry_in_place_is_rejected(tmp_path, monkeypatch):
    authority, approved, target, receipt, _ = _materialize_case(tmp_path, monkeypatch)
    calls: list[str] = []
    monkeypatch.setattr(
        materializer, "_load_canonical_dataset", _synthetic_loader(authority, calls)
    )
    with pytest.raises(P7CanonicalMembershipMaterializerError, match="target|exists"):
        materialize_memberships(
            repo_root=ROOT,
            approved_output_root=approved,
            output=target,
            preflight_receipt=receipt,
        )
    assert calls == []


def test_symlink_output_path_blocks_where_supported(tmp_path, monkeypatch):
    authority, approved, target, receipt = _case(tmp_path, monkeypatch)
    monkeypatch.setattr(
        materializer, "_load_canonical_dataset", _synthetic_loader(authority)
    )
    real = approved / "real"
    real.mkdir()
    try:
        target.symlink_to(real, target_is_directory=True)
    except OSError:
        pytest.skip("symlink creation is unavailable")
    with pytest.raises(P7CanonicalMembershipMaterializerError, match="output"):
        materialize_memberships(
            repo_root=ROOT,
            approved_output_root=approved,
            output=target,
            preflight_receipt=receipt,
        )


def test_missing_or_invalid_receipt_blocks(tmp_path, monkeypatch):
    authority = load_authority(repo_root=ROOT)
    _patch_gates(monkeypatch, authority)
    monkeypatch.setattr(
        materializer, "_load_canonical_dataset", _synthetic_loader(authority)
    )
    approved = tmp_path / "approved"
    approved.mkdir()
    with pytest.raises(Exception):
        materialize_memberships(
            repo_root=ROOT,
            approved_output_root=approved,
            output=approved / "run",
            preflight_receipt=tmp_path / "missing.json",
        )
    bad = tmp_path / "bad.json"
    bad.write_text("{}\n", encoding="utf-8")
    with pytest.raises(Exception):
        materialize_memberships(
            repo_root=ROOT,
            approved_output_root=approved,
            output=approved / "run",
            preflight_receipt=bad,
        )


def test_blocked_receipt_blocks(tmp_path, monkeypatch):
    def block(receipt):
        receipt["status"] = "BLOCKED"
        receipt["failure_codes"] = ["synthetic"]
        receipt["checks"][0]["status"] = "FAIL"
        return _seal_receipt(receipt)

    authority, approved, target, path = _case(tmp_path, monkeypatch, receipt_change=block)
    monkeypatch.setattr(
        materializer, "_load_canonical_dataset", _synthetic_loader(authority)
    )
    with pytest.raises(P7CanonicalMembershipMaterializerError, match="READY"):
        materialize_memberships(
            repo_root=ROOT,
            approved_output_root=approved,
            output=target,
            preflight_receipt=path,
        )


def test_receipt_future_output_mismatch_blocks(tmp_path, monkeypatch):
    authority, approved, target, path = _case(tmp_path, monkeypatch)
    monkeypatch.setattr(
        materializer, "_load_canonical_dataset", _synthetic_loader(authority)
    )
    with pytest.raises(P7CanonicalMembershipMaterializerError, match="exactly match"):
        materialize_memberships(
            repo_root=ROOT,
            approved_output_root=approved,
            output=approved / "different-run",
            preflight_receipt=path,
        )
    assert not target.exists()


@pytest.mark.parametrize("failure", ["checksum", "source_symlink"])
def test_source_provenance_failure_blocks_before_parsing(tmp_path, monkeypatch, failure):
    authority = load_authority(repo_root=ROOT)
    checks = _dataset_checks(authority)
    checks[0]["valid"] = False
    checks[0]["error"] = failure
    authority, approved, target, path = _case(
        tmp_path, monkeypatch, dataset_checks=checks
    )
    calls: list[str] = []
    monkeypatch.setattr(
        materializer, "_load_canonical_dataset", _synthetic_loader(authority, calls)
    )
    with pytest.raises(P7CanonicalMembershipMaterializerError, match="before parsing"):
        materialize_memberships(
            repo_root=ROOT,
            approved_output_root=approved,
            output=target,
            preflight_receipt=path,
        )
    assert calls == []
    assert not target.exists()


def test_loader_runs_only_after_all_provenance_gates_pass(tmp_path, monkeypatch):
    calls: list[str] = []
    authority, _, _, _, _ = _materialize_case(tmp_path, monkeypatch, calls=calls)
    assert calls == [item["registry_key"] for item in authority["datasets"]]


def test_row_order_and_outer_inner_memberships_are_exact_and_valid(tmp_path, monkeypatch):
    _, _, target, _, _ = _materialize_case(tmp_path, monkeypatch)
    folds = json.loads(
        (target / "datasets/AC/p3c-membership-evidence/nested_cv/outer_folds.json").read_text(
            encoding="utf-8"
        )
    )
    assert folds["row_count"] == 40
    all_rows = set(range(40))
    for outer in folds["outer_folds"]:
        train = set(outer["train_indices"])
        test = set(outer["test_indices"])
        assert not train & test
        assert train | test == all_rows
        validation_seen = []
        for inner in outer["inner_folds"]:
            inner_train = set(inner["train_indices"])
            validation = set(inner["validation_indices"])
            assert not inner_train & validation
            assert inner_train | validation == train
            assert inner_train <= train and validation <= train
            validation_seen.extend(inner["validation_indices"])
        assert sorted(validation_seen) == sorted(train)


def test_separate_fresh_targets_have_byte_identical_membership_content(tmp_path, monkeypatch):
    authority, approved, first, _, _ = _materialize_case(tmp_path, monkeypatch)
    second = approved / "synthetic-run-002"
    receipt = _ready_receipt(authority=authority, repo=ROOT, approved=approved, target=second)
    receipt_path = tmp_path / "receipt-2.json"
    _write_receipt(receipt_path, receipt)
    monkeypatch.setattr(
        materializer, "_load_canonical_dataset", _synthetic_loader(authority)
    )
    materialize_memberships(
        repo_root=ROOT,
        approved_output_root=approved,
        output=second,
        preflight_receipt=receipt_path,
    )
    first_files = {
        path.relative_to(first).as_posix(): path.read_bytes()
        for path in first.rglob("*")
        if path.is_file() and path.name != MANIFEST_FILE
    }
    second_files = {
        path.relative_to(second).as_posix(): path.read_bytes()
        for path in second.rglob("*")
        if path.is_file() and path.name != MANIFEST_FILE
    }
    assert first_files == second_files


def test_expected_topology_is_authority_derived_not_dataset_row_count(tmp_path, monkeypatch):
    _, _, _, _, manifest = _materialize_case(tmp_path, monkeypatch)
    assert manifest["topology"] == materializer.EXPECTED_TOPOLOGY
    assert {item["row_count"] for item in manifest["dataset_evidence"]} == {40}


def test_persisted_evidence_is_consumable_by_materialized_binding(
    tmp_path, monkeypatch, canonical_plan_dir
):
    authority, _, target, _, _ = _materialize_case(tmp_path, monkeypatch)
    monkeypatch.setattr(materializer, "load_authority", lambda **_: deepcopy(authority))
    result = validate_materialization_bundle(
        output=target, task_plan_dir=canonical_plan_dir, repo_root=ROOT
    )
    assert result["valid"] is True
    assert result["outer_partition_count"] == 90
    assert result["inner_split_binding_count"] == 450
    assert result["binding_manifest_supplied_and_accepted"] is False
    assert result["canonical_execution_authorized"] is False


@pytest.mark.parametrize("mutation", ["missing", "duplicate", "unexpected", "tampered"])
def test_membership_mutation_blocks_read_only_validator(
    tmp_path, monkeypatch, mutation, canonical_plan_dir
):
    authority, _, target, _, _ = _materialize_case(tmp_path, monkeypatch)
    folds_path = target / "datasets/AC/p3c-membership-evidence/nested_cv/outer_folds.json"
    folds = json.loads(folds_path.read_text(encoding="utf-8"))
    membership = folds["outer_folds"][0]["inner_folds"][0]["validation_indices"]
    if mutation == "missing":
        membership.pop()
    elif mutation == "duplicate":
        membership.append(membership[0])
    elif mutation == "unexpected":
        membership.append(39 if 39 not in membership else 38)
    else:
        membership[0] = membership[0] + 1
    folds_path.write_text(canonical_json(folds) + "\n", encoding="utf-8", newline="\n")
    monkeypatch.setattr(materializer, "load_authority", lambda **_: deepcopy(authority))
    before = {path.as_posix(): path.read_bytes() for path in target.rglob("*") if path.is_file()}
    with pytest.raises(P7CanonicalMembershipMaterializerError):
        validate_materialization_bundle(
            output=target, task_plan_dir=canonical_plan_dir, repo_root=ROOT
        )
    after = {path.as_posix(): path.read_bytes() for path in target.rglob("*") if path.is_file()}
    assert after == before


def test_tampered_materialization_manifest_digest_blocks(
    tmp_path, monkeypatch, canonical_plan_dir
):
    authority, _, target, _, _ = _materialize_case(tmp_path, monkeypatch)
    path = target / MANIFEST_FILE
    manifest = json.loads(path.read_text(encoding="utf-8"))
    manifest["topology"]["outer_partitions"] = 91
    path.write_text(canonical_json(manifest) + "\n", encoding="utf-8", newline="\n")
    monkeypatch.setattr(materializer, "load_authority", lambda **_: deepcopy(authority))
    with pytest.raises(P7CanonicalMembershipMaterializerError, match="integrity"):
        validate_materialization_bundle(
            output=target, task_plan_dir=canonical_plan_dir, repo_root=ROOT
        )


@pytest.mark.parametrize(
    "mutation", ["missing_declaration", "unknown_field", "semantic_tamper"]
)
def test_compatibility_declaration_drift_blocks_closed_schema_validation(
    tmp_path, monkeypatch, canonical_plan_dir, mutation
):
    authority, _, target, _, _ = _materialize_case(tmp_path, monkeypatch)
    path = target / MANIFEST_FILE
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if mutation == "missing_declaration":
        manifest.pop("legacy_p3c_compatibility")
    elif mutation == "unknown_field":
        manifest["legacy_p3c_compatibility"]["unexpected"] = True
    else:
        manifest["legacy_p3c_compatibility"][
            "preprocessing_validation_performed"
        ] = True
    manifest["manifest_integrity_digest"] = materializer._manifest_digest(manifest)
    path.write_text(canonical_json(manifest) + "\n", encoding="utf-8", newline="\n")
    monkeypatch.setattr(materializer, "load_authority", lambda **_: deepcopy(authority))
    before = {
        item.as_posix(): item.read_bytes()
        for item in target.rglob("*")
        if item.is_file()
    }
    with pytest.raises(P7CanonicalMembershipMaterializerError):
        validate_materialization_bundle(
            output=target, task_plan_dir=canonical_plan_dir, repo_root=ROOT
        )
    after = {
        item.as_posix(): item.read_bytes()
        for item in target.rglob("*")
        if item.is_file()
    }
    assert after == before


def test_validator_performs_no_writes_on_valid_bundle(
    tmp_path, monkeypatch, canonical_plan_dir
):
    authority, _, target, _, _ = _materialize_case(tmp_path, monkeypatch)
    monkeypatch.setattr(materializer, "load_authority", lambda **_: deepcopy(authority))
    before = {path.as_posix(): path.read_bytes() for path in target.rglob("*") if path.is_file()}
    validate_materialization_bundle(
        output=target, task_plan_dir=canonical_plan_dir, repo_root=ROOT
    )
    after = {path.as_posix(): path.read_bytes() for path in target.rglob("*") if path.is_file()}
    assert after == before


def test_failure_after_target_creation_preserves_partial_and_marks_failed(tmp_path, monkeypatch):
    authority, approved, target, receipt = _case(tmp_path, monkeypatch)

    def fail_loader(*args, **kwargs):
        raise RuntimeError("synthetic parse failure")

    monkeypatch.setattr(materializer, "_load_canonical_dataset", fail_loader)

    with pytest.raises(RuntimeError, match="synthetic parse failure"):
        materialize_memberships(
            repo_root=ROOT,
            approved_output_root=approved,
            output=target,
            preflight_receipt=receipt,
        )
    assert target.is_dir()
    assert (target / FAILED_MARKER).is_file()
    marker = json.loads((target / FAILED_MARKER).read_text(encoding="utf-8"))
    assert marker["status"] == "FAILED_INCOMPLETE_PRESERVED_NO_RESUME"
    monkeypatch.setattr(
        materializer, "_load_canonical_dataset", _synthetic_loader(authority)
    )
    with pytest.raises(P7CanonicalMembershipMaterializerError):
        materialize_memberships(
            repo_root=ROOT,
            approved_output_root=approved,
            output=target,
            preflight_receipt=receipt,
        )


def test_static_import_boundary_excludes_preprocessing_models_and_execution():
    code = """
import sys
import creditrep.protocols.p7_canonical_membership_materializer
for name in (
    'creditrep.preprocessing',
    'creditrep.models.factory',
    'creditrep.models.neural',
    'torch',
    'sklearn.ensemble',
    'sklearn.tree',
    'creditrep.experiments.model_validation',
    'creditrep.protocols.p7_canonical_inner_runner',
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


def test_cli_exposes_only_materialize_and_read_only_validate():
    result = subprocess.run(
        [sys.executable, "-m", "creditrep.protocols.p7_canonical_membership_materializer", "--help"],
        cwd=ROOT,
        env={**os.environ, "PYTHONPATH": str(ROOT / "src")},
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0
    assert "{materialize,validate}" in result.stdout
