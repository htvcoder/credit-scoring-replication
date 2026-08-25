from __future__ import annotations

from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest
import yaml

from creditrep.config.loader import canonical_json, sha256_canonical
from creditrep.protocols.p7_canonical_task_plan import (
    INNER_TASKS_FILE,
    MANIFEST_FILE,
    OUTER_SLOTS_FILE,
    generate_plan,
    load_plan_sources,
)
from creditrep.protocols.p7_canonical_split_authority import derive_split_seed
from creditrep.protocols.p7_materialized_split_binding import (
    ARTIFACT_KIND,
    CANONICAL_TASK_PLAN_BUNDLE_DIGEST,
    CANONICAL_TASK_PLAN_SCIENTIFIC_CONTENT_DIGEST,
    MANIFEST_DIGEST_DOMAIN,
    P7MaterializedSplitBindingError,
    build_split_binding_manifest,
    generate_split_binding_manifest,
    membership_digest,
    validate_manifest_schema,
    validate_split_binding_manifest,
)
from creditrep.splitting.hashing import split_hash


ROOT = Path(__file__).resolve().parents[1]


def _counts(length: int) -> dict[str, int]:
    return {"0": length // 2, "1": length - length // 2}


def _fixture_definition(dataset_id: str, repeats: int, authority: dict) -> dict:
    row_count = 20
    outer_folds = []
    for repeat in range(repeats):
        for outer_fold in range(2):
            if outer_fold == 0:
                test = tuple(range(0, 10))
                train = tuple(range(10, 20))
            else:
                test = tuple(range(10, 20))
                train = tuple(range(0, 10))
            outer_id = f"repeat_{repeat:02d}_fold_{outer_fold:02d}"
            inner_folds = []
            for inner_fold in range(5):
                validation = train[inner_fold * 2 : inner_fold * 2 + 2]
                validation_set = set(validation)
                inner_train = tuple(row for row in train if row not in validation_set)
                inner_id = f"{outer_id}_inner_{inner_fold:02d}"
                inner_folds.append(
                    {
                        "parent_outer_fold_id": outer_id,
                        "inner_fold_id": inner_id,
                        "train_indices": list(inner_train),
                        "validation_indices": list(validation),
                        "train_class_counts": _counts(len(inner_train)),
                        "validation_class_counts": _counts(len(validation)),
                        "seed": derive_split_seed(
                            authority,
                            dataset_id=dataset_id,
                            stage="inner_fold",
                            repeat_index=repeat,
                            outer_fold_index=outer_fold,
                            inner_fold_index=inner_fold,
                        ),
                        "split_hash": sha256_canonical(
                            {"fixture": "inner", "dataset_id": dataset_id, "id": inner_id}
                        ),
                    }
                )
            outer_folds.append(
                {
                    "outer_fold_id": outer_id,
                    "repeat_index": repeat,
                    "fold_index": outer_fold,
                    "train_indices": list(train),
                    "test_indices": list(test),
                    "train_class_counts": _counts(len(train)),
                    "test_class_counts": _counts(len(test)),
                    "seed": derive_split_seed(
                        authority,
                        dataset_id=dataset_id,
                        stage="outer_fold",
                        repeat_index=repeat,
                        outer_fold_index=outer_fold,
                    ),
                    "split_hash": sha256_canonical(
                        {"fixture": "outer", "dataset_id": dataset_id, "id": outer_id}
                    ),
                    "inner_folds": inner_folds,
                }
            )
    definition = {
        "schema_version": "0.1.0",
        "dataset_id": dataset_id,
        "row_count": row_count,
        "outer_strategy": "repeated_stratified_2fold",
        "outer_n_repeats": repeats,
        "outer_n_splits": 2,
        "inner_strategy": "stratified_kfold",
        "inner_n_splits": 5,
        "shuffle": True,
        "base_seed": 42,
        "dataset_checksum": next(
            record["source_sha256"]
            for record in authority["datasets"]
            if record["dataset_id"] == dataset_id
        ),
        "outer_folds": outer_folds,
    }
    definition["nested_cv_hash"] = split_hash(definition)
    return definition


def _write_artifact(root: Path, dataset_id: str, repeats: int, authority: dict) -> None:
    artifact = root / f"accepted-{dataset_id}"
    nested_dir = artifact / "nested_cv"
    nested_dir.mkdir(parents=True)
    definition = _fixture_definition(dataset_id, repeats, authority)
    source_file = next(
        record["source_file"]
        for record in authority["datasets"]
        if record["dataset_id"] == dataset_id
    )
    config = {
        "cross_validation": {
            "inner": {
                "n_splits": 5,
                "random_seed_policy": "derived_from_outer",
                "shuffle": True,
                "strategy": "stratified_kfold",
            },
            "outer": {
                "n_repeats": repeats,
                "n_splits": 2,
                "random_seed": 42,
                "shuffle": True,
                "strategy": "repeated_stratified_2fold",
            },
        },
        "dataset": {"id": dataset_id},
        "experiment": {
            "name": f"fixture_{dataset_id.lower()}",
            "publishable": False,
            "result_scope": "preprocessing_validation",
        },
        "output": {"root_dir": "artifacts/experiments"},
        "preprocessing": {"protocol_config": "configs/protocols/protocol_a.yaml"},
        "tuning": {
            "candidates": [{"name": "fixture"}],
            "purpose": "infrastructure_validation",
        },
    }
    protocol_hash = hashlib.sha256(b"fixture-protocol-a").hexdigest()
    manifest = {
        "schema_version": "0.1.0",
        "experiment_id": f"fixture-{dataset_id}",
        "experiment_name": f"fixture_{dataset_id.lower()}",
        "status": "completed",
        "result_scope": "preprocessing_validation",
        "publishable": False,
        "dataset": {
            "id": dataset_id,
            "source_file": source_file,
            "checksum_sha256": definition["dataset_checksum"],
            "checksum_declared_sha256": definition["dataset_checksum"],
            "checksum_match": True,
            "row_count": definition["row_count"],
            "feature_count": 3,
        },
        "nested_cv": {
            "manifest": "nested_cv/manifest.json",
            "outer_folds": "nested_cv/outer_folds.json",
            "outer_folds_csv": "nested_cv/outer_folds.csv",
            "nested_cv_hash": definition["nested_cv_hash"],
            "outer_fold_count": repeats * 2,
            "inner_fold_count": repeats * 2 * 5,
        },
        "preprocessing": {
            "protocol_name": "protocol_a",
            "protocol_version": "p3b-v1",
            "protocol_config_hash": protocol_hash,
        },
        "provenance": {
            "git_available": True,
            "git_commit": "0" * 40,
            "git_dirty": False,
            "config_hash": split_hash(config),
            "created_at_utc": "2026-08-24T00:00:00Z",
            "package_version": "0.2.0",
            "protocol_config_hash": protocol_hash,
        },
        "reserved_artifacts": {
            "metrics": None,
            "predictions": None,
            "trained_model": None,
            "plots": None,
        },
    }
    (artifact / "config.yaml").write_text(
        yaml.safe_dump(config, sort_keys=True), encoding="utf-8"
    )
    (artifact / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    (nested_dir / "outer_folds.json").write_text(
        json.dumps(definition), encoding="utf-8"
    )


@pytest.fixture(scope="module")
def canonical_inputs(tmp_path_factory):
    base = tmp_path_factory.mktemp("p7-materialized-binding")
    plan = base / "plan"
    evidence = base / "p3c"
    generate_plan(plan)
    sources = load_plan_sources()
    for dataset_id in sources.contract["dataset_scope"]:
        _write_artifact(
            evidence,
            dataset_id,
            sources.contract["split_protocol"]["outer_repeats"][dataset_id],
            sources.split_authority,
        )
    return plan, evidence


@pytest.fixture(scope="module")
def canonical_manifest(canonical_inputs):
    plan, evidence = canonical_inputs
    return build_split_binding_manifest(
        task_plan_dir=plan, p3c_evidence_root=evidence
    )


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _reseal_definition(path: Path, payload: dict) -> None:
    payload["nested_cv_hash"] = split_hash(
        {key: value for key, value in payload.items() if key != "nested_cv_hash"}
    )
    path.write_text(json.dumps(payload), encoding="utf-8")
    manifest_path = path.parent.parent / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["nested_cv"]["nested_cv_hash"] = payload["nested_cv_hash"]
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")


def _resign_manifest(payload: dict) -> None:
    payload["manifest_integrity_digest"] = sha256_canonical(
        {
            "domain": MANIFEST_DIGEST_DOMAIN,
            "manifest": {
                key: value
                for key, value in payload.items()
                if key != "manifest_integrity_digest"
            },
        }
    )


def test_current_v2_authority_binding_is_accepted(canonical_manifest):
    validated = validate_manifest_schema(canonical_manifest)
    assert validated["canonical_task_plan_binding"]["schema_version"] == 2
    assert validated["split_authority_binding"] == {
        "frozen_commit": "c4b1579c513152895cfea1b7fc67a0b871c816e9",
        "authority_id": "P7_CANONICAL_SPLIT_AUTHORITY_V1",
        "authority_digest": "2be47069bbca75b3cb87c2cc5069479e317c1e72e3971c941b9af74cb004a87a",
        "downstream_rebind_commit": "c7c3e9007b82e3c6f50258e1e9afeee3b2360fde",
    }


def test_historical_p7c7b1_binding_is_rejected(canonical_manifest):
    changed = deepcopy(canonical_manifest)
    changed["canonical_task_plan_binding"].update(
        {
            "commit": "9dfd7249b5e937564d38f9511ed89048ea833fae",
            "schema_version": 1,
            "scientific_content_digest": "c9cce396fc9ad391be36bd94f0ecacfeb3569ac4b65f8676f94d6a20e61a6c40",
            "bundle_digest": "5e2d5c91bad2f5380bdce516ac7c50db5d076489131c9f9f0b92266119dcd546",
        }
    )
    _resign_manifest(changed)
    with pytest.raises(P7MaterializedSplitBindingError, match="historical|tampered"):
        validate_manifest_schema(changed)


def test_wrong_split_authority_digest_is_rejected(canonical_manifest):
    changed = deepcopy(canonical_manifest)
    changed["split_authority_binding"]["authority_digest"] = "0" * 64
    _resign_manifest(changed)
    with pytest.raises(P7MaterializedSplitBindingError, match="authority identity"):
        validate_manifest_schema(changed)


def test_task_plan_v2_identity_tampering_is_rejected(canonical_manifest):
    changed = deepcopy(canonical_manifest)
    changed["canonical_task_plan_binding"]["policy_digest"] = "0" * 64
    _resign_manifest(changed)
    with pytest.raises(P7MaterializedSplitBindingError, match="historical|tampered"):
        validate_manifest_schema(changed)


@pytest.mark.parametrize("mutation", ["duplicate", "missing", "unexpected"])
def test_membership_record_coverage_fails_closed(canonical_manifest, mutation):
    changed = deepcopy(canonical_manifest)
    if mutation == "duplicate":
        changed["records"][-1] = deepcopy(changed["records"][0])
    elif mutation == "missing":
        changed["records"].pop()
        changed["coverage"]["inner_split_binding_count"] -= 1
    else:
        changed["records"][-1]["inner_fold"] = 99
    _resign_manifest(changed)
    with pytest.raises(
        P7MaterializedSplitBindingError, match="duplicate|coverage mismatch|topology"
    ):
        validate_manifest_schema(changed)


def test_membership_digest_is_domain_separated_and_known_canonical_encoding():
    indices = (0, 2, 7)
    expected = sha256_canonical(
        {
            "domain": "p7-materialized-p3c-membership-v1",
            "membership_kind": "outer_train",
            "indices": [0, 2, 7],
        }
    )
    assert membership_digest("outer_train", indices) == expected
    assert membership_digest("outer_train", indices) != membership_digest(
        "inner_train", indices
    )
    with pytest.raises(P7MaterializedSplitBindingError, match="duplicate"):
        membership_digest("outer_train", (0, 0))


def test_full_manifest_binds_450_splits_and_all_54000_tasks(canonical_inputs):
    plan, evidence = canonical_inputs
    manifest = build_split_binding_manifest(
        task_plan_dir=plan, p3c_evidence_root=evidence
    )
    assert manifest["artifact_kind"] == ARTIFACT_KIND
    assert manifest["coverage"] == {
        "dataset_count": 6,
        "outer_partition_count": 90,
        "inner_split_binding_count": 450,
        "resolved_inner_logical_fit_count": 54000,
        "outer_refit_slot_count": 270,
        "executable_outer_refit_count": 0,
        "every_task_resolves_exactly_once": True,
        "shared_task_variants_use_one_materialized_split": True,
    }
    assert len(manifest["records"]) == 450
    assert len(
        {
            (
                row["dataset_id"],
                row["outer_repeat"],
                row["outer_fold"],
                row["inner_fold"],
            )
            for row in manifest["records"]
        }
    ) == 450
    assert all("indices" not in canonical_json(row) for row in manifest["records"])
    assert manifest["canonical_task_plan_binding"]["scientific_content_digest"] == CANONICAL_TASK_PLAN_SCIENTIFIC_CONTENT_DIGEST
    assert manifest["canonical_task_plan_binding"]["bundle_digest"] == CANONICAL_TASK_PLAN_BUNDLE_DIGEST


def test_task_variants_share_one_materialized_digest(canonical_inputs):
    plan, evidence = canonical_inputs
    manifest = build_split_binding_manifest(
        task_plan_dir=plan, p3c_evidence_root=evidence
    )
    digest_by_key = {
        (
            row["dataset_id"],
            row["outer_repeat"],
            row["outer_fold"],
            row["inner_fold"],
        ): row["materialized_split_digest"]
        for row in manifest["records"]
    }
    observed: dict[tuple, set[str]] = {}
    with (plan / INNER_TASKS_FILE).open(encoding="utf-8") as handle:
        for line in handle:
            task = json.loads(line)
            key = (
                task["dataset_id"],
                task["outer_repeat"],
                task["outer_fold"],
                task["inner_fold"],
            )
            observed.setdefault(key, set()).add(digest_by_key[key])
    assert len(observed) == 450
    assert all(len(values) == 1 for values in observed.values())


def test_generation_is_deterministic_and_task_plan_is_byte_immutable(
    canonical_inputs, tmp_path
):
    plan, evidence = canonical_inputs
    before = {
        name: _sha(plan / name)
        for name in (MANIFEST_FILE, INNER_TASKS_FILE, OUTER_SLOTS_FILE)
    }
    first_path = tmp_path / "first.json"
    second_path = tmp_path / "second.json"
    first = generate_split_binding_manifest(
        task_plan_dir=plan,
        p3c_evidence_root=evidence,
        output_path=first_path,
    )
    second = generate_split_binding_manifest(
        task_plan_dir=plan,
        p3c_evidence_root=evidence,
        output_path=second_path,
    )
    after = {
        name: _sha(plan / name)
        for name in (MANIFEST_FILE, INNER_TASKS_FILE, OUTER_SLOTS_FILE)
    }
    assert before == after
    assert first == second
    assert first_path.read_bytes() == second_path.read_bytes()
    assert validate_split_binding_manifest(
        manifest_path=first_path,
        task_plan_dir=plan,
        p3c_evidence_root=evidence,
    )["valid"] is True


def test_create_only_and_symlink_output_boundaries(canonical_inputs, tmp_path):
    plan, evidence = canonical_inputs
    output = tmp_path / "manifest.json"
    output.write_text("user-owned", encoding="utf-8")
    with pytest.raises(P7MaterializedSplitBindingError, match="overwrite"):
        generate_split_binding_manifest(
            task_plan_dir=plan,
            p3c_evidence_root=evidence,
            output_path=output,
        )
    assert output.read_text(encoding="utf-8") == "user-owned"

    real = tmp_path / "real"
    real.mkdir()
    link = tmp_path / "linked"
    try:
        os.symlink(real, link, target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("directory symlinks are unavailable on this platform")
    with pytest.raises(P7MaterializedSplitBindingError, match="symlink"):
        generate_split_binding_manifest(
            task_plan_dir=plan,
            p3c_evidence_root=evidence,
            output_path=link / "manifest.json",
        )


@pytest.mark.parametrize("mutation", ["membership", "duplicate", "overlap", "missing", "coordinate", "dataset", "nested_hash"])
def test_tampered_p3c_evidence_fails_closed(canonical_inputs, tmp_path, mutation):
    plan, evidence = canonical_inputs
    changed = tmp_path / mutation
    shutil.copytree(evidence, changed)
    path = changed / "accepted-AC" / "nested_cv" / "outer_folds.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    outer = payload["outer_folds"][0]
    inner = outer["inner_folds"][0]
    if mutation == "membership":
        inner["train_indices"][0] = 9
        inner["train_indices"].sort()
        _reseal_definition(path, payload)
    elif mutation == "duplicate":
        inner["validation_indices"][1] = inner["validation_indices"][0]
        _reseal_definition(path, payload)
    elif mutation == "overlap":
        inner["validation_indices"][0] = inner["train_indices"][0]
        inner["validation_indices"].sort()
        _reseal_definition(path, payload)
    elif mutation == "missing":
        inner["train_indices"].pop()
        _reseal_definition(path, payload)
    elif mutation == "coordinate":
        outer["repeat_index"] = 99
        _reseal_definition(path, payload)
    elif mutation == "dataset":
        payload["dataset_id"] = "AC_CHANGED"
        _reseal_definition(path, payload)
    else:
        payload["nested_cv_hash"] = "0" * 64
        path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(P7MaterializedSplitBindingError):
        build_split_binding_manifest(task_plan_dir=plan, p3c_evidence_root=changed)


def test_authoritative_p3c_split_hash_tampering_breaks_manifest_replay(
    canonical_inputs, tmp_path
):
    plan, evidence = canonical_inputs
    manifest_path = tmp_path / "binding.json"
    generate_split_binding_manifest(
        task_plan_dir=plan,
        p3c_evidence_root=evidence,
        output_path=manifest_path,
    )
    changed = tmp_path / "changed-p3c-hash"
    shutil.copytree(evidence, changed)
    folds_path = changed / "accepted-AC" / "nested_cv" / "outer_folds.json"
    payload = json.loads(folds_path.read_text(encoding="utf-8"))
    payload["outer_folds"][0]["inner_folds"][0]["split_hash"] = "f" * 64
    _reseal_definition(folds_path, payload)
    with pytest.raises(P7MaterializedSplitBindingError, match="deterministic"):
        validate_split_binding_manifest(
            manifest_path=manifest_path,
            task_plan_dir=plan,
            p3c_evidence_root=changed,
        )


def test_tampered_manifest_digest_record_and_unknown_field_fail(canonical_inputs, tmp_path):
    plan, evidence = canonical_inputs
    path = tmp_path / "manifest.json"
    generate_split_binding_manifest(
        task_plan_dir=plan, p3c_evidence_root=evidence, output_path=path
    )
    original = json.loads(path.read_text(encoding="utf-8"))

    changed = deepcopy(original)
    changed["records"][0]["materialized_split_digest"] = "0" * 64
    changed["manifest_integrity_digest"] = sha256_canonical(
        {
            "domain": MANIFEST_DIGEST_DOMAIN,
            "manifest": {
                key: value
                for key, value in changed.items()
                if key != "manifest_integrity_digest"
            },
        }
    )
    path.write_bytes((canonical_json(changed) + "\n").encode())
    with pytest.raises(P7MaterializedSplitBindingError, match="deterministic"):
        validate_split_binding_manifest(
            manifest_path=path,
            task_plan_dir=plan,
            p3c_evidence_root=evidence,
        )

    changed = deepcopy(original)
    changed["unknown"] = True
    changed["manifest_integrity_digest"] = sha256_canonical(
        {
            "domain": MANIFEST_DIGEST_DOMAIN,
            "manifest": {
                key: value
                for key, value in changed.items()
                if key != "manifest_integrity_digest"
            },
        }
    )
    with pytest.raises(P7MaterializedSplitBindingError, match="closed schema"):
        validate_manifest_schema(changed)


def test_manifest_integrity_rejects_all_unresigned_binding_tampering(canonical_inputs):
    plan, evidence = canonical_inputs
    original = build_split_binding_manifest(
        task_plan_dir=plan, p3c_evidence_root=evidence
    )
    mutations = []
    for mutate in (
        lambda item: item["scientific_contract_binding"].__setitem__("digest", "0" * 64),
        lambda item: item["canonical_task_plan_binding"].__setitem__("bundle_digest", "0" * 64),
        lambda item: item["records"][0].__setitem__("dataset_id", "CHANGED"),
        lambda item: item["records"][0].__setitem__("outer_repeat", 1),
        lambda item: item["records"][0].__setitem__("outer_fold", 1),
        lambda item: item["records"][0].__setitem__("inner_fold", 1),
        lambda item: item["records"][0]["logical_split_binding"].__setitem__("inner_split_key", "wrong"),
        lambda item: item["records"][0]["persisted_p3c_membership_evidence"].__setitem__("nested_cv_hash", "0" * 64),
        lambda item: item["records"][0]["membership_digests"].__setitem__("inner_train_membership_digest", "0" * 64),
        lambda item: item["records"][0].__setitem__("materialized_split_digest", "0" * 64),
    ):
        changed = deepcopy(original)
        mutate(changed)
        mutations.append(changed)
    changed_digest = deepcopy(original)
    changed_digest["manifest_integrity_digest"] = "0" * 64
    mutations.append(changed_digest)
    for changed in mutations:
        with pytest.raises(P7MaterializedSplitBindingError, match="integrity"):
            validate_manifest_schema(changed)


def test_zero_model_compute_guards_are_not_invoked(canonical_inputs, monkeypatch):
    plan, evidence = canonical_inputs
    from creditrep.experiments import p7_canonical_inner_runner as runner

    def forbidden(*args, **kwargs):
        raise AssertionError("model/training component was invoked")

    monkeypatch.setattr(runner, "build_canonical_initialized_model", forbidden)
    monkeypatch.setattr(runner, "build_canonical_rmsprop", forbidden)
    monkeypatch.setattr(runner, "_train_canonical_inner", forbidden)
    monkeypatch.setattr(runner, "execute_synthetic_inner_logical_fit", forbidden)
    manifest = build_split_binding_manifest(
        task_plan_dir=plan, p3c_evidence_root=evidence
    )
    assert manifest["coverage"]["resolved_inner_logical_fit_count"] == 54000


def test_canonical_dataset_loader_is_not_invoked(canonical_inputs, monkeypatch):
    plan, evidence = canonical_inputs
    from creditrep.datasets import loader

    def forbidden(*args, **kwargs):
        raise AssertionError("canonical dataset parse/load was invoked")

    monkeypatch.setattr(loader, "load_dataset", forbidden)
    manifest = build_split_binding_manifest(
        task_plan_dir=plan, p3c_evidence_root=evidence
    )
    assert manifest["coverage"]["inner_split_binding_count"] == 450


def test_cli_generate_validate_summary_end_to_end(canonical_inputs, tmp_path):
    plan, evidence = canonical_inputs
    output = tmp_path / "binding.json"
    base = [sys.executable, "-m", "creditrep.protocols.p7_materialized_split_binding"]
    command_environment = os.environ.copy()
    command_environment["PYTHONPATH"] = os.pathsep.join(
        [str(ROOT / "src"), command_environment.get("PYTHONPATH", "")]
    )
    generated = subprocess.run(
        base
        + [
            "generate-split-binding-manifest",
            "--task-plan-dir",
            str(plan),
            "--p3c-evidence-root",
            str(evidence),
            "--output",
            str(output),
        ],
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=False,
        env=command_environment,
    )
    assert generated.returncode == 0, generated.stderr
    validated = subprocess.run(
        base
        + [
            "validate-split-binding-manifest",
            "--manifest",
            str(output),
            "--task-plan-dir",
            str(plan),
            "--p3c-evidence-root",
            str(evidence),
        ],
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=False,
        env=command_environment,
    )
    assert validated.returncode == 0, validated.stderr
    assert json.loads(validated.stdout)["valid"] is True
    summary = subprocess.run(
        base
        + [
            "summary",
            "--manifest",
            str(output),
            "--task-plan-dir",
            str(plan),
            "--p3c-evidence-root",
            str(evidence),
        ],
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=False,
        env=command_environment,
    )
    assert summary.returncode == 0, summary.stderr
    assert json.loads(summary.stdout)["inner_split_binding_count"] == 450


def _leaf_paths(value, prefix=""):
    if isinstance(value, dict):
        for key, item in value.items():
            yield from _leaf_paths(item, f"{prefix}.{key}" if prefix else key)
    elif isinstance(value, list):
        if not value:
            yield f"{prefix}[]"
        else:
            yield from _leaf_paths(value[0], f"{prefix}[]")
    else:
        yield prefix


def _authority(path: str) -> str | None:
    if path.startswith("scientific_contract_binding"):
        return "A"
    if path.startswith(("canonical_task_plan_binding", "records[].logical_split_binding")):
        return "B"
    if path.startswith("split_authority_binding"):
        return "C"
    if path.startswith(("dataset_coverage", "records[].persisted_p3c_membership_evidence")):
        return "D"
    if path.startswith(
        (
            "schema_version",
            "artifact_kind",
            "binding_status",
            "membership_evidence_binding",
            "coverage",
            "task_plan_non_mutation",
            "records[].dataset_id",
            "records[].outer_",
            "records[].inner_fold",
            "records[].membership_",
            "records[].materialized_split_digest",
            "manifest_integrity_digest",
        )
    ):
        return "E"
    return None


def test_recursive_authority_audit_has_no_g_or_h(canonical_inputs):
    plan, evidence = canonical_inputs
    manifest = build_split_binding_manifest(
        task_plan_dir=plan, p3c_evidence_root=evidence
    )
    paths = set(_leaf_paths(manifest))
    classified = [_authority(path) for path in paths]
    assert None not in classified, sorted(path for path in paths if _authority(path) is None)
    counts = {letter: classified.count(letter) for letter in "ABCDEFGH"}
    assert counts["G"] == counts["H"] == 0
    assert all(counts[letter] > 0 for letter in "ABCDE")
    assert counts["F"] == 0


def test_module_has_no_heavy_or_execution_imports():
    source = (
        ROOT / "src/creditrep/protocols/p7_materialized_split_binding.py"
    ).read_text(encoding="utf-8")
    forbidden_imports = (
        "import torch",
        "import pandas",
        "creditrep.models",
        "creditrep.preprocessing",
        "p7_canonical_inner_runner",
        "p7_canonical_batch_executor",
        "creditrep.metrics",
    )
    assert not [name for name in forbidden_imports if name in source]
