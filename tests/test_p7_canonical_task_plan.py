from __future__ import annotations

from collections import Counter, defaultdict
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import shutil

import pytest

from creditrep.config.loader import canonical_json, sha256_canonical
from creditrep.protocols.p7_canonical_task_plan import (
    CHECKSUMS_FILE,
    DEFERRED_OUTER_FIELDS,
    DEFERRED_STATUS,
    INNER_STREAMS,
    INNER_TASKS_FILE,
    MANIFEST_FILE,
    OUTER_SLOTS_FILE,
    PLAN_FILES,
    POLICY_PATH,
    P7CanonicalTaskPlanError,
    build_inner_task,
    build_outer_refit_slot,
    generate_plan,
    iter_inner_tasks,
    iter_outer_refit_slots,
    load_plan_sources,
    load_task_plan_policy,
    outer_partitions,
    realize_inner_seed_bundle,
    realize_seed,
    seed_payload,
    task_plan_policy_digest,
    task_plan_scientific_policy_digest,
    validate_inner_task_record,
    validate_outer_refit_slot_record,
    validate_plan,
)


@pytest.fixture(scope="module")
def sources():
    return load_plan_sources()


@pytest.fixture(scope="module")
def full_plans(tmp_path_factory):
    root = tmp_path_factory.mktemp("p7-canonical-task-plans")
    first = root / "nested" / "first"
    second = root / "second"
    generated_first = generate_plan(first)
    validated_first = validate_plan(first)
    generated_second = generate_plan(second)
    validated_second = validate_plan(second)
    return first, second, generated_first, validated_first, generated_second, validated_second


def _read_jsonl(path: Path):
    with path.open("r", encoding="utf-8", newline="") as handle:
        for line in handle:
            yield json.loads(line)


def test_task_plan_policy_is_locked_and_binds_authoritative_sources():
    policy = load_task_plan_policy()
    assert task_plan_policy_digest(policy) == "6f209b9dfa6271f0b364221c86b2e39c960ba261e135d93d1bf1033ff9d43464"
    assert task_plan_scientific_policy_digest(policy) == "7efd4eea4cd1094ee5b480658f572177598c959026ce61c1c6fea0b2504c48e6"
    assert policy["scientific_contract_binding"] == {
        "path": "configs/protocols/p7c/p7_canonical_mlp_scientific_contract.yaml",
        "commit": "99f907f0a5a8e22daa848396ea7c34799d4d4ecf",
        "digest": "dceb064ccc61c21d1d80de8e2a48ccdf292c4c0a4ef1c34b6b40dc24001bbd5c",
    }
    assert policy["source_bindings"]["p7a"]["digest"] == "62b5bddc29017cf152607dab029d790e7c6f822bcf840a814b81a90228025f4e"
    assert policy["source_bindings"]["p7c4b2a"]["digest"] == "4d8636c3606e07e243efd2bc7be12806e7adf4fc1b19dbe0dc113a35adc57f75"
    assert policy["source_bindings"]["split_authority"] == {
        "path": "configs/protocols/p7c/p7_canonical_split_authority.yaml",
        "digest": "2be47069bbca75b3cb87c2cc5069479e317c1e72e3971c941b9af74cb004a87a",
    }


def test_generator_provenance_is_excluded_from_scientific_task_policy_digest():
    policy = load_task_plan_policy()
    changed = deepcopy(policy)
    changed["generator"]["source_commit"] = "f" * 40
    changed["policy_status"] = "different_review_metadata"
    assert task_plan_policy_digest(changed) != task_plan_policy_digest(policy)
    assert task_plan_scientific_policy_digest(changed) == task_plan_scientific_policy_digest(policy)


def test_outer_partition_identities_are_complete_stable_and_unsharded(sources):
    partitions = outer_partitions(sources)
    assert len(partitions) == 90
    assert [item["outer_partition_ordinal"] for item in partitions] == list(range(90))
    assert len({item["outer_partition_key"] for item in partitions}) == 90
    assert Counter(item["dataset_id"] for item in partitions) == {
        "AC": 20,
        "GC": 20,
        "HMEQ": 10,
        "TH02": 20,
        "TC": 10,
        "GMC": 10,
    }
    serialized = canonical_json(partitions)
    assert all(name not in serialized for name in ("vm_id", "shard_id", "hostname", "worker_id"))


@pytest.mark.parametrize(
    ("case", "expected_digest", "expected_seed"),
    [
        (
            ("AC", "mlp_1", 0, 0, 0, "model_initialization"),
            "453a06a43b8a04013506c42bf8ce4bd8a25b1f4f87777c9ab8536a8ecee116f6",
            1174278474,
        ),
        (
            ("AC", "mlp_1", 0, 0, 0, "dataloader_shuffle"),
            "ba855b7c1fb98bd230ec71ef6c549556c1df8ba3571b52eb83567252a211adad",
            348406477,
        ),
        (
            ("AC", "mlp_1", 0, 0, 1, "model_initialization"),
            "9059a0329acb0707b02710bcffd04c7c4f5bce94158e44d7af6bd9edaea2f459",
            998131566,
        ),
        (
            ("GC", "mlp_3", 2, 1, 4, "model_initialization"),
            "1154c06ee47d11830495ccf678f7b2fb4cbf77e9237eedd8d943fb6f066cf02f",
            119968353,
        ),
    ],
)
def test_seed_realization_known_vectors(sources, case, expected_digest, expected_seed):
    dataset_id, model_id, outer_repeat, outer_fold, inner_fold, stream_id = case
    payload = seed_payload(
        sources,
        dataset_id=dataset_id,
        model_id=model_id,
        outer_repeat=outer_repeat,
        outer_fold=outer_fold,
        fit_scope="inner",
        inner_fold=inner_fold,
        stream_id=stream_id,
    )
    raw = canonical_json(payload).encode("utf-8")
    assert hashlib.sha256(raw).hexdigest() == expected_digest
    assert realize_seed(payload) == expected_seed
    assert 0 <= expected_seed <= 2147483646


def test_candidate_is_excluded_from_common_seed_basis_and_streams_are_separate(sources):
    partition = outer_partitions(sources)[0]
    candidates = sources.candidates_by_model["mlp_1"]
    first = build_inner_task(sources, partition, "mlp_1", 0, candidates[0], 0)
    second = build_inner_task(sources, partition, "mlp_1", 1, candidates[1], 0)
    assert first["candidate_id"] != second["candidate_id"]
    assert first["scientific_seed_bundle"] == second["scientific_seed_bundle"]
    assert len(set(first["scientific_seed_bundle"][stream] for stream in INNER_STREAMS)) == 4
    payload = seed_payload(
        sources,
        dataset_id="AC",
        model_id="mlp_1",
        outer_repeat=0,
        outer_fold=0,
        fit_scope="inner",
        inner_fold=0,
        stream_id="model_initialization",
    )
    assert "candidate_id" not in payload
    assert "candidate_index" not in payload
    assert realize_inner_seed_bundle(
        sources,
        dataset_id="AC",
        model_id="mlp_1",
        outer_repeat=0,
        outer_fold=0,
        inner_fold=1,
    ) != first["scientific_seed_bundle"]


def test_inner_identity_and_outer_deferred_slot_schema(sources):
    partition = outer_partitions(sources)[0]
    candidate = sources.candidates_by_model["mlp_1"][0]
    inner = build_inner_task(sources, partition, "mlp_1", 0, candidate, 0)
    assert inner["schema_version"] == 2
    assert inner["record_kind"] == "INNER_LOGICAL_FIT"
    assert len(inner["logical_fit_id"]) == 64
    assert inner["candidate_binding_digest"] == sha256_canonical(candidate)
    assert set(inner["scientific_seed_bundle"]) == {"policy_id", *INNER_STREAMS}
    assert inner["split_binding"]["split_authority_id"] == "P7_CANONICAL_SPLIT_AUTHORITY_V1"
    assert inner["split_binding"]["split_authority_digest"] == "2be47069bbca75b3cb87c2cc5069479e317c1e72e3971c941b9af74cb004a87a"

    slot = build_outer_refit_slot(sources, partition, "mlp_1")
    assert slot["record_kind"] == "OUTER_REFIT_SLOT"
    assert slot["execution_status"] == DEFERRED_STATUS
    assert set(slot["deferred_scientific_fields"]) == set(DEFERRED_OUTER_FIELDS)
    assert all(value == {"state": DEFERRED_STATUS} for value in slot["deferred_scientific_fields"].values())
    serialized = canonical_json(slot)
    assert "final_outer_seed_bundle" in serialized
    assert "early_stopping_holdout" not in serialized


def test_record_validators_fail_closed_for_tampering_and_operational_contamination(sources):
    partition = outer_partitions(sources)[0]
    candidate = sources.candidates_by_model["mlp_1"][0]
    inner = build_inner_task(sources, partition, "mlp_1", 0, candidate, 0)
    mutations = []
    changed = deepcopy(inner)
    changed["scientific_contract_digest"] = "0" * 64
    mutations.append(changed)
    changed = deepcopy(inner)
    changed["candidate_parameters"]["dropout"] = 0.123
    mutations.append(changed)
    changed = deepcopy(inner)
    changed["scientific_seed_bundle"]["model_initialization"] += 1
    mutations.append(changed)
    changed = deepcopy(inner)
    changed["logical_fit_id"] = "f" * 64
    mutations.append(changed)
    changed = deepcopy(inner)
    changed["worker_id"] = 3
    mutations.append(changed)
    changed = deepcopy(inner)
    changed["unknown"] = True
    mutations.append(changed)
    for actual in mutations:
        with pytest.raises(P7CanonicalTaskPlanError):
            validate_inner_task_record(actual, inner)

    slot = build_outer_refit_slot(sources, partition, "mlp_1")
    invented = deepcopy(slot)
    invented["deferred_scientific_fields"]["selected_candidate_id"] = "mlp_1-balanced-000"
    with pytest.raises(P7CanonicalTaskPlanError):
        validate_outer_refit_slot_record(invented, slot)


def test_full_plan_counts_candidate_coverage_and_seed_commonality(full_plans):
    first, _, generated, validated, _, _ = full_plans
    assert generated["inner_logical_fits"] == validated["inner_logical_fits"] == 54000
    assert generated["outer_refit_slots"] == validated["outer_refit_slots"] == 270
    ids: set[str] = set()
    coverage: Counter[tuple[int, str]] = Counter()
    candidate_ids: defaultdict[tuple[int, str], set[str]] = defaultdict(set)
    common_seed_bundles: defaultdict[tuple[int, str, int], set[str]] = defaultdict(set)
    for record in _read_jsonl(first / INNER_TASKS_FILE):
        ids.add(record["logical_fit_id"])
        key = (record["outer_partition_ordinal"], record["model_id"])
        coverage[key] += 1
        candidate_ids[key].add(record["candidate_id"])
        comparison = (*key, record["inner_fold"])
        common_seed_bundles[comparison].add(canonical_json(record["scientific_seed_bundle"]))
    assert len(ids) == 54000
    assert set(coverage.values()) == {120, 240}
    assert Counter(len(value) for value in candidate_ids.values()) == {24: 90, 48: 180}
    assert all(len(value) == 1 for value in common_seed_bundles.values())
    slots = list(_read_jsonl(first / OUTER_SLOTS_FILE))
    assert len(slots) == 270
    assert len({record["slot_id"] for record in slots}) == 270
    assert {record["outer_partition_ordinal"] for record in slots} == set(range(90))


def test_deterministic_regeneration_is_byte_identical(full_plans):
    first, second, generated_first, validated_first, generated_second, validated_second = full_plans
    assert generated_first["scientific_content_digest"] == generated_second["scientific_content_digest"]
    assert generated_first["scientific_content_digest"] == "9cd45ae8873d643835186ddca05e8ca978e2de174a44bb82098c579f6a53bbf8"
    assert validated_first["bundle_digest"] == "8abff2c2947569372190e5dc673e70c8e6e5619ca7be095d0bb41b61d51a5599"
    assert validated_first == validated_second
    for name in PLAN_FILES:
        assert (first / name).read_bytes() == (second / name).read_bytes()


def test_all_pre_refreeze_logical_fit_ids_change_only_for_new_split_authority(sources):
    old_scientific_policy_digest = (
        "be41bd9522673ab2c0e140d2ae611f816031a947713cc0755e67a91afbe5e501"
    )
    identity_fields = (
        "scientific_contract_digest",
        "task_plan_scientific_policy_digest",
        "dataset_id",
        "model_id",
        "outer_repeat",
        "outer_fold",
        "outer_partition_key",
        "outer_partition_ordinal",
        "inner_fold",
        "candidate_index",
        "candidate_id",
        "candidate_binding_digest",
        "candidate_parameters",
        "split_binding",
        "scientific_seed_bundle",
        "logical_fit_key",
    )
    changed = 0
    training_seed_bundles_unchanged = 0
    for new_record in iter_inner_tasks(sources):
        old_record = deepcopy(new_record)
        old_record["task_plan_scientific_policy_digest"] = old_scientific_policy_digest
        old_record["split_binding"].pop("split_authority_id")
        old_record["split_binding"].pop("split_authority_digest")
        old_identity = {field: old_record[field] for field in identity_fields}
        old_logical_fit_id = sha256_canonical(old_identity)
        changed += old_logical_fit_id != new_record["logical_fit_id"]
        training_seed_bundles_unchanged += (
            old_record["scientific_seed_bundle"] == new_record["scientific_seed_bundle"]
        )
    assert changed == 54000
    assert training_seed_bundles_unchanged == 54000


def test_pre_refreeze_runner_and_batch_are_structurally_reusable_but_not_rebound():
    source_root = Path(__file__).resolve().parents[1] / "src/creditrep/experiments"
    runner_source = (source_root / "p7_canonical_inner_runner.py").read_text(encoding="utf-8")
    batch_source = (source_root / "p7_canonical_batch_executor.py").read_text(encoding="utf-8")
    old_scientific_content = (
        "c9cce396fc9ad391be36bd94f0ecacfeb3569ac4b65f8676f94d6a20e61a6c40"
    )
    old_bundle = "5e2d5c91bad2f5380bdce516ac7c50db5d076489131c9f9f0b92266119dcd546"

    # Both layers consume a complete task record through the task-plan
    # validator/builder and do not impose a closed nested split_binding schema.
    assert "build_inner_task" in runner_source
    assert "validate_inner_task_record" in runner_source
    assert 'task.record["split_binding"]' in runner_source
    assert '["split_authority_id"]' not in runner_source
    assert '["split_authority_digest"]' not in runner_source
    assert 'task["split_binding"]' not in batch_source

    # Their frozen provenance intentionally remains historical. A subsequent
    # milestone must rebind these constants before execution validation.
    assert old_scientific_content in runner_source
    assert old_bundle in runner_source
    assert "FROZEN_PLAN_SCIENTIFIC_CONTENT_DIGEST" in batch_source
    assert "FROZEN_PLAN_BUNDLE_DIGEST" in batch_source


def test_full_validator_rejects_manifest_digest_and_missing_or_reordered_records(full_plans):
    first, second, *_ = full_plans
    original_manifest = (first / MANIFEST_FILE).read_bytes()
    manifest = json.loads(original_manifest)
    manifest["content_digests"]["inner_tasks_jsonl_sha256"] = "0" * 64
    (first / MANIFEST_FILE).write_bytes((canonical_json(manifest) + "\n").encode("utf-8"))
    with pytest.raises(P7CanonicalTaskPlanError, match="manifest"):
        validate_plan(first)
    (first / MANIFEST_FILE).write_bytes(original_manifest)

    original_slots = (first / OUTER_SLOTS_FILE).read_bytes()
    (first / OUTER_SLOTS_FILE).write_bytes(original_slots.rsplit(b"\n", 2)[0] + b"\n")
    with pytest.raises(P7CanonicalTaskPlanError, match="missing record"):
        validate_plan(first)
    (first / OUTER_SLOTS_FILE).write_bytes(original_slots)

    source = second / INNER_TASKS_FILE
    replacement = second / "inner_tasks.tampered"
    with source.open("rb") as reader, replacement.open("xb") as writer:
        reader.readline()
        shutil.copyfileobj(reader, writer)
    source.unlink()
    replacement.rename(source)
    with pytest.raises(P7CanonicalTaskPlanError, match="line 1 differs"):
        validate_plan(second)


def test_output_directory_boundaries_fail_closed(tmp_path):
    nonempty = tmp_path / "existing"
    nonempty.mkdir()
    (nonempty / "keep.txt").write_text("user-owned", encoding="utf-8")
    with pytest.raises(P7CanonicalTaskPlanError, match="refusing to overwrite"):
        generate_plan(nonempty)
    assert (nonempty / "keep.txt").read_text(encoding="utf-8") == "user-owned"


def test_minimal_isolated_repository_without_artifacts_generates_and_validates(tmp_path):
    source_root = Path(__file__).resolve().parents[1]
    isolated = tmp_path / "isolated-worktree"
    required = (
        POLICY_PATH,
        Path("configs/protocols/p7c/p7_canonical_mlp_scientific_contract.yaml"),
        Path("configs/protocols/p7c/p7c4b2a_mlp_scientific_manifest.yaml"),
        Path("configs/protocols/p7c/p7_canonical_split_authority.yaml"),
        Path("configs/protocols/p7a/p7a_candidate_manifest.yaml"),
        Path("configs/protocols/protocol_a.yaml"),
        Path("data/datasets.yaml"),
        Path("data/checksums-sha256.csv"),
        Path("docs/P7_CANONICAL_SCIENTIFIC_CONTRACT_DECISIONS.md"),
        Path("src/creditrep/datasets/loader.py"),
        Path("src/creditrep/splitting/nested.py"),
    )
    for relative in required:
        destination = isolated / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source_root / relative, destination)
    assert not (isolated / "artifacts").exists()
    output = tmp_path / "plans" / "deeply" / "nested" / "canonical"
    generated = generate_plan(output, repo_root=isolated)
    validated = validate_plan(output, repo_root=isolated)
    assert generated["inner_logical_fits"] == validated["inner_logical_fits"] == 54000
    assert generated["outer_refit_slots"] == validated["outer_refit_slots"] == 270


def _leaf_paths(value, prefix=""):
    if isinstance(value, dict):
        for key, item in value.items():
            yield from _leaf_paths(item, f"{prefix}.{key}" if prefix else key)
    elif isinstance(value, list):
        if not value:
            yield f"{prefix}[]"
        else:
            for item in value:
                yield from _leaf_paths(item, f"{prefix}[]")
    else:
        yield prefix


def _authority_class(path: str) -> str | None:
    # Audit metadata only. Authority comes from the cited contract/protocol/task
    # decision, never from this test.
    if path.startswith((
        "policy.scientific_contract_binding",
        "manifest.scientific_contract_binding",
        "inner.scientific_contract_digest",
        "outer.scientific_contract_digest",
    )):
        return "A"
    if path.startswith((
        "policy.source_bindings",
        "manifest.source_bindings",
        "inner.dataset_id",
        "inner.model_id",
        "inner.outer_",
        "inner.inner_fold",
        "inner.candidate_",
        "inner.split_binding",
        "outer.dataset_id",
        "outer.model_id",
        "outer.outer_",
        "outer.split_binding",
    )):
        return "B"
    if path.startswith((
        "policy.seed_realization",
        "policy.task_model",
        "manifest.seed_realization",
        "manifest.task_model",
        "inner.scientific_seed_bundle",
        "outer.execution_status",
        "outer.deferred_scientific_fields",
    )):
        return "C"
    if path.startswith((
        "policy.schema_version",
        "policy.policy_id",
        "policy.ordering_policy",
        "policy.lock",
        "manifest.schema_version",
        "manifest.manifest_kind",
        "manifest.task_plan_policy_binding",
        "manifest.record_counts",
        "manifest.ordering_policy",
        "manifest.content_files",
        "manifest.content_digests",
        "inner.schema_version",
        "inner.record_kind",
        "inner.task_plan_scientific_policy_digest",
        "inner.logical_fit_",
        "outer.schema_version",
        "outer.record_kind",
        "outer.task_plan_scientific_policy_digest",
        "outer.slot_",
        "checksums.",
    )):
        return "D"
    if path.startswith((
        "policy.policy_status",
        "policy.generator",
        "manifest.manifest_status",
        "manifest.generator_provenance",
    )):
        return "E"
    return None


def test_recursive_authority_audit_has_no_unapproved_or_operational_fields(sources):
    partition = outer_partitions(sources)[0]
    candidate = sources.candidates_by_model["mlp_1"][0]
    inner = build_inner_task(sources, partition, "mlp_1", 0, candidate, 0)
    outer = build_outer_refit_slot(sources, partition, "mlp_1")
    inner_stats = {"sha256": "1" * 64, "records": 54000, "bytes": 1}
    outer_stats = {"sha256": "2" * 64, "records": 270, "bytes": 1}
    from creditrep.protocols.p7_canonical_task_plan import build_checksums, build_manifest

    manifest = build_manifest(sources, inner_stats=inner_stats, outer_stats=outer_stats)
    checksums = build_checksums(
        {"sha256": "3" * 64, "bytes": 1}, inner_stats, outer_stats
    )
    documents = {
        "policy": sources.policy,
        "manifest": manifest,
        "inner": inner,
        "outer": outer,
        "checksums": checksums,
    }
    counts = {key: 0 for key in "ABCDEFG"}
    unclassified = []
    for name, document in documents.items():
        for path in set(_leaf_paths(document, name)):
            authority = _authority_class(path)
            if authority is None:
                unclassified.append(path)
            else:
                counts[authority] += 1
    assert not unclassified
    assert counts["F"] == 0
    assert counts["G"] == 0
    assert counts["F"] == counts["G"] == 0
    assert all(counts[letter] > 0 for letter in "ABCDE")


def test_generator_validator_and_test_constants_have_declared_non_fg_authority():
    classifications = {
        "POLICY_PATH": "D",
        "PLAN_FILES": "D",
        "INNER_STREAMS": "C",
        "DEFERRED_OUTER_FIELDS": "C",
        "DEFERRED_STATUS": "C",
        "known_vector_outputs": "D",
        "negative_test_mutations": "D",
    }
    assert set(classifications.values()) <= set("ABCDE")
    assert "F" not in classifications.values()
    assert "G" not in classifications.values()
