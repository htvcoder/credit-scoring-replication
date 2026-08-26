from __future__ import annotations

import copy
import importlib.util
import sys
from pathlib import Path

import pytest
import yaml


MODULE_PATH = Path(__file__).resolve().parents[1] / "scripts" / "sync_project_status.py"
spec = importlib.util.spec_from_file_location("sync_project_status", MODULE_PATH)
sync = importlib.util.module_from_spec(spec)
assert spec.loader is not None
sys.modules[spec.name] = sync
spec.loader.exec_module(sync)


def load_status() -> dict:
    return sync.read_status()


def assert_invalid(status: dict, expected: str) -> None:
    result = sync.validate_status_schema(status, check_tags=False)
    assert any(expected in error for error in result.errors), result.errors


def test_current_repository_state_passes_without_tag_existence() -> None:
    status = load_status()
    assert sync.validate_status_schema(status, check_tags=False).ok
    assert sync.validate_no_local_absolute_paths(status).ok


def test_invalid_status_enum_fails() -> None:
    status = load_status()
    status["phases"][0]["status"] = "done"
    assert_invalid(status, "invalid status")


def test_current_status_summary_is_required() -> None:
    status = load_status()
    status["project"].pop("current_status_summary")
    assert_invalid(status, "project.current_status_summary is required")


def test_duplicate_phase_id_fails() -> None:
    status = load_status()
    status["phases"][1]["numeric_id"] = 0
    assert_invalid(status, "Duplicate phase id")


def test_duplicate_checkpoint_id_fails() -> None:
    status = load_status()
    phase3 = status["phases"][3]
    phase3["checkpoints"].append(copy.deepcopy(phase3["checkpoints"][0]))
    assert_invalid(status, "duplicate checkpoint id")


def test_two_in_progress_phases_fail() -> None:
    status = load_status()
    status["phases"][4]["status"] = "in_progress"
    status["phases"][5]["status"] = "in_progress"
    assert_invalid(status, "Only one phase may be in_progress")


def test_two_next_phases_fail() -> None:
    status = load_status()
    status["phases"][4]["status"] = "next"
    status["phases"][5]["status"] = "next"
    assert_invalid(status, "Only one phase may be next")


def test_completed_phase_missing_tag_fails() -> None:
    status = load_status()
    del status["phases"][3]["tag"]
    assert_invalid(status, "must declare a milestone tag")


def test_completed_phase_with_pending_required_checkpoint_fails() -> None:
    status = load_status()
    status["phases"][3]["checkpoints"][2]["status"] = "planned"
    assert_invalid(status, "non-completed checkpoint")


def test_phase3_stale_website_text_fails(tmp_path: Path) -> None:
    stale = tmp_path / "page.tsx"
    stale.write_text("Current status: Phase 3: In Progress\n", encoding="utf-8")
    result = sync.validate_current_status_text([stale])
    assert any("Stale current status" in error for error in result.errors)


@pytest.mark.parametrize(
    "stale_text",
    [
        "Canonical membership evidence does not exist.",
        "Canonical memberships remain unmaterialized.",
        "Real data has not been parsed.",
        "M1 under engineering review.",
        "P7C.7C.3A is next.",
        "Next engineering milestone: P7C.7C.3A.",
    ],
)
def test_stale_membership_current_status_fails(
    tmp_path: Path, stale_text: str
) -> None:
    stale = tmp_path / "status.md"
    stale.write_text(f"Current status: {stale_text}\n", encoding="utf-8")
    result = sync.validate_current_status_text([stale])
    assert any("Stale current status" in error for error in result.errors)


def test_canonical_membership_evidence_freeze_is_recorded() -> None:
    status = load_status()
    phase7 = sync.phases_by_number(status)[7]
    checkpoint = next(
        item for item in phase7["checkpoints"] if item["id"] == "P7C.7C.2A"
    )
    evidence = checkpoint["evidence"]

    assert checkpoint["status"] == "completed"
    assert evidence["m1_implementation_commit"] == (
        "3227861d6f58fb23d090e98f71b71bff8b38bb6b"
    )
    assert evidence["run_root"] == "/secure/p7c7c2a-m2-20260826-01"
    assert evidence["task_plan"] == {
        "bundle_digest": "8abff2c2947569372190e5dc673e70c8e6e5619ca7be095d0bb41b61d51a5599",
        "scientific_content_digest": "9cd45ae8873d643835186ddca05e8ca978e2de174a44bb82098c579f6a53bbf8",
        "policy_digest": "6f209b9dfa6271f0b364221c86b2e39c960ba261e135d93d1bf1033ff9d43464",
        "scientific_policy_digest": "7efd4eea4cd1094ee5b480658f572177598c959026ce61c1c6fea0b2504c48e6",
    }
    assert evidence["split_authority"] == {
        "id": "P7_CANONICAL_SPLIT_AUTHORITY_V1",
        "digest": "2be47069bbca75b3cb87c2cc5069479e317c1e72e3971c941b9af74cb004a87a",
    }
    assert evidence["membership_manifest"] == {
        "manifest_integrity_digest": "1e2430746b5d060e5b372c19ea4f279c4f11517998c596192efb757aaaae7fd6",
        "file_sha256": "afe298fbfae62cd5d06cd5cf900f025c835f748b91f3cb36a6be2bc4f3109afd",
    }
    assert evidence["binding_manifest_identity"] == {
        "manifest_integrity_digest": "c601c5726466ff044d0351f5dbdd3b452beae520c7b6df330bf5dc950f2db7ea",
        "file_sha256": "af9597aee4ca6a308e3c40131620d79a24ad6666aa47e000623abbb3c450c666",
    }
    assert evidence["validation"] == {
        "canonical_membership_materialization": "PASS",
        "post_materialization_validation": "PASS",
        "binding_manifest_generation": "PASS",
        "binding_manifest_validation": "PASS",
        "every_task_resolves_exactly_once": True,
        "shared_task_variants_use_one_materialized_split": True,
    }
    assert evidence["cardinalities"]["resolved_inner_logical_fits"] == 54000
    assert evidence["cardinalities"]["executable_outer_refits"] == 0
    assert evidence["control_state"] == {
        "canonical_membership_generated": True,
        "canonical_membership_validated": True,
        "canonical_membership_binding_accepted": True,
        "real_dataset_rows_parsed_for_membership_only": True,
        "preprocessing_performed": False,
        "model_scientific_execution": False,
        "predictions_or_metrics_generated": False,
        "canonical_scientific_execution_authorized": False,
    }


def test_phase7_closure_status_is_recorded() -> None:
    status = load_status()
    phase7 = sync.phases_by_number(status)[7]
    checkpoints = {item["id"]: item for item in phase7["checkpoints"]}

    assert phase7["status"] == "in_progress"

    three_a = checkpoints["P7C.7C.3A"]
    assert three_a["status"] == "completed"
    assert three_a["evidence"] == {
        "closure": "repository_frozen",
        "frozen_commit": "28108ac4221b9ece1efb868d5b5b880181278c3e",
        "merged_on_main": True,
        "certifications": {"windows": "certified", "linux": "certified"},
    }

    three_b0 = checkpoints["P7C.7C.3B0"]
    assert three_b0["status"] == "completed"
    assert three_b0["evidence"] == {
        "closure": "contract_frozen",
        "frozen_commit": "ec8d6d078b6d0ac7c19554d9be7447cbd88ba963",
        "merged_on_main": True,
        "audit_verdict": "READY_FOR_3B_IMPLEMENTATION",
        "certification": {"linux": "certified"},
    }

    assert checkpoints["P7C.7C.3B"]["status"] == "next"
    assert checkpoints["P7C.7C.3"]["status"] == "blocked"
    assert "P7C.7C.3A is next" not in status["project"][
        "current_status_summary"
    ]


def test_phase4_planned_still_fails() -> None:
    status = load_status()
    status["phases"][4]["status"] = "planned"
    assert_invalid(status, "Phase 4 must be next, in_progress, or completed")


def test_phase4_completed_requires_phase5_next_and_project_pointer_updates() -> None:
    status = load_status()
    status["project"]["last_completed_phase"] = 4
    status["project"]["current_phase"] = 5
    status["project"]["next_phase"] = 5
    status["phases"][4]["status"] = "completed"
    status["phases"][4]["tag"] = "p4-metric-validation-complete"
    status["phases"][4]["checkpoints"][2]["status"] = "completed"
    status["phases"][5]["status"] = "next"
    status["phases"][5].pop("tag", None)
    status["phases"][5]["checkpoints"][2]["status"] = "planned"
    status["phases"][6]["status"] = "planned"
    status["phases"][7]["status"] = "planned"
    assert sync.validate_status_schema(status, check_tags=False).ok


def test_phase6_completed_advances_project_to_phase7() -> None:
    status = load_status()
    assert status["project"]["last_completed_phase"] == 6
    assert status["project"]["current_phase"] == status["project"]["next_phase"] == 7
    assert status["phases"][5]["status"] == "completed"
    assert status["phases"][5]["tag"] == "p5-classical-replication-complete"
    assert status["phases"][6]["status"] == "completed"
    assert status["phases"][6]["tag_status"] == "proposed"
    checkpoints = {
        item["id"]: item["status"] for item in status["phases"][6]["checkpoints"]
    }
    assert checkpoints == {"P6A": "completed", "P6B": "completed", "P6C": "completed"}


def test_proposed_completed_tag_does_not_require_a_local_git_tag(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    status = load_status()
    monkeypatch.setattr(
        sync,
        "git_tag_exists",
        lambda tag: tag != "p6-mlp-depth-replication-complete",
    )
    assert sync.validate_status_schema(status, check_tags=True).ok


def test_phase6_completed_requires_phase7_next_and_updated_pointers() -> None:
    status = load_status()
    phase6 = status["phases"][6]
    phase6["status"] = "completed"
    phase6["tag"] = "p6-mlp-depth-replication-complete"
    for checkpoint in phase6["checkpoints"]:
        checkpoint["status"] = "completed"
    status["phases"][7]["status"] = "next"
    status["project"].update(
        {"last_completed_phase": 6, "current_phase": 7, "next_phase": 7}
    )
    assert sync.validate_status_schema(status, check_tags=False).ok


def test_website_derivative_matches_source_policy() -> None:
    status = load_status()
    phase3 = sync.phases_by_number(status)[3]
    assert phase3["status"] == "completed"
    assert phase3["tag"] == "p3-leakage-safe-preprocessing-complete"


def test_readme_docs_managed_section_stale_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    status = load_status()
    doc = tmp_path / "README.md"
    doc.write_text(f"{sync.BEGIN}\nstale\n{sync.END}\n", encoding="utf-8")
    monkeypatch.setattr(sync, "MANAGED_DOCS", [doc])
    expected = sync.expected_managed_outputs(status)
    assert expected[doc] != doc.read_text(encoding="utf-8")


def test_missing_required_phase_fails() -> None:
    status = load_status()
    status["phases"] = [
        phase for phase in status["phases"] if phase.get("numeric_id") != 4
    ]
    assert_invalid(status, "Missing required Phase 4")


def test_check_mode_does_not_modify_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path
    status_path = repo / "website" / "content" / "progress.yaml"
    status_path.parent.mkdir(parents=True)
    status_path.write_text(
        yaml.safe_dump(load_status(), allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )
    doc = repo / "README.md"
    doc.write_text(f"{sync.BEGIN}\nstale\n{sync.END}\n", encoding="utf-8")
    monkeypatch.setattr(sync, "REPO_ROOT", repo)
    monkeypatch.setattr(sync, "STATUS_PATH", status_path)
    monkeypatch.setattr(sync, "MANAGED_DOCS", [doc])
    monkeypatch.setattr(sync, "WEBSITE_STATUS_FILES", [status_path])
    monkeypatch.setattr(sync, "DOC_STATUS_FILES", [doc])
    before = doc.read_text(encoding="utf-8")
    assert sync.run(check=True, skip_tag_existence=True) == 1
    assert doc.read_text(encoding="utf-8") == before


def test_sync_mode_only_updates_managed_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path
    status_path = repo / "website" / "content" / "progress.yaml"
    status_path.parent.mkdir(parents=True)
    status_path.write_text(
        yaml.safe_dump(load_status(), allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )
    doc = repo / "README.md"
    doc.write_text(f"intro\n{sync.BEGIN}\nstale\n{sync.END}\noutro\n", encoding="utf-8")
    untouched = repo / "NOTES.md"
    untouched.write_text("manual prose\n", encoding="utf-8")
    monkeypatch.setattr(sync, "REPO_ROOT", repo)
    monkeypatch.setattr(sync, "STATUS_PATH", status_path)
    monkeypatch.setattr(sync, "MANAGED_DOCS", [doc])
    monkeypatch.setattr(sync, "WEBSITE_STATUS_FILES", [status_path])
    monkeypatch.setattr(sync, "DOC_STATUS_FILES", [doc])
    assert sync.run(check=False, skip_tag_existence=True) == 0
    assert untouched.read_text(encoding="utf-8") == "manual prose\n"
    assert "intro" in doc.read_text(encoding="utf-8")
    assert "outro" in doc.read_text(encoding="utf-8")


def test_generated_output_is_deterministic() -> None:
    status = load_status()
    assert sync.render_managed_section(status) == sync.render_managed_section(
        copy.deepcopy(status)
    )


def test_does_not_depend_on_raw_data() -> None:
    source = MODULE_PATH.read_text(encoding="utf-8")
    assert "data/raw" not in source
    assert "data\\raw" not in source


def test_rejects_local_absolute_path() -> None:
    status = load_status()
    status["project"]["note"] = r"C:\local\secret"
    result = sync.validate_no_local_absolute_paths(status)
    assert result.errors


def test_phase_status_update_updates_rendered_status() -> None:
    status = load_status()
    status["phases"][4]["status"] = "in_progress"
    rendered = sync.render_managed_section(status)
    assert (
        "| Phase 4 - Metric validation | In Progress | p4-metric-validation-complete |"
        in rendered
    )


def test_historical_text_is_not_misread_as_stale(tmp_path: Path) -> None:
    doc = tmp_path / "history.md"
    doc.write_text(
        "Historical note: Phase 3: Next was true in an old plan.\n", encoding="utf-8"
    )
    assert sync.validate_current_status_text([doc]).ok


def test_completed_tag_name_is_validated() -> None:
    status = load_status()
    status["phases"][3]["tag"] = "bad tag"
    assert_invalid(status, "invalid format")


def test_shallow_clone_tag_check_policy_skips_existence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    status = load_status()
    monkeypatch.setattr(sync, "git_tag_exists", lambda tag: False)
    assert not sync.validate_status_schema(status, check_tags=True).ok
    assert sync.validate_status_schema(status, check_tags=False).ok
