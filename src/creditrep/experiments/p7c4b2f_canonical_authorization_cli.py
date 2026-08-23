"""CLI for canonical execution approval and zero-submit launch preparation."""
from __future__ import annotations

import argparse
from datetime import UTC, datetime
import json
import os
from pathlib import Path
import subprocess
from uuid import uuid4

from creditrep.protocols.p7c4b2f_canonical_authorization import (
    CanonicalAuthorizationError,
    canonical_execution_guard,
    create_effective_authorization,
    prepare_launch_record,
    render_approval_proposal,
    validate_approval_proposal,
    validate_effective_authorization,
    validate_launch_record,
)


def _read(path: Path | None, reason: str) -> dict:
    if path is None:
        raise CanonicalAuthorizationError(reason)
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        raise CanonicalAuthorizationError(reason) from exc
    if not isinstance(value, dict):
        raise CanonicalAuthorizationError(reason)
    return value


def _write_new(path: Path | None, value: dict) -> None:
    if path is None:
        return
    if path.exists():
        raise CanonicalAuthorizationError("artifact_namespace_already_exists")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        temporary.write_text(json.dumps(value, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _utc() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def _current_rc() -> str:
    root = Path.cwd().resolve()
    return subprocess.check_output(
        ["git", "-c", f"safe.directory={root.as_posix()}", "-C", str(root), "rev-parse", "HEAD"],
        text=True,
    ).strip()


def _common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--execution-plan", type=Path, required=True)
    parser.add_argument("--machine-profile", type=Path, required=True)
    parser.add_argument("--approved-execution-rc", required=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=(
        "render-approval-proposal", "validate-approval-proposal",
        "create-effective-authorization", "validate-effective-authorization",
        "inspect-execution-guard", "prepare-launch-record", "validate-launch-record",
    ))
    _common(parser)
    parser.add_argument("--proposal", type=Path)
    parser.add_argument("--authorization", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--mode")
    parser.add_argument("--approver")
    parser.add_argument("--operator-approval")
    parser.add_argument("--approved-at")
    parser.add_argument("--created-at")
    parser.add_argument("--expires-at")
    parser.add_argument("--argv-json")
    parser.add_argument("--python-executable")
    parser.add_argument("--working-directory")
    parser.add_argument("--output-directory")
    parser.add_argument("--log-path")
    parser.add_argument("--unit-identity")
    parser.add_argument("--operator-identity")
    args = parser.parse_args(argv)
    try:
        plan = _read(args.execution_plan, "execution_plan_missing")
        profile = _read(args.machine_profile, "machine_profile_missing")
        control_plane_git_commit = _current_rc()
        approved_execution_rc = args.approved_execution_rc
        created_at = args.created_at or _utc()
        if args.command == "render-approval-proposal":
            value = render_approval_proposal(plan, profile, approved_execution_rc=approved_execution_rc, control_plane_git_commit=control_plane_git_commit, created_at=created_at)
        else:
            proposal = _read(args.proposal, "approval_proposal_missing")
            if args.command == "validate-approval-proposal":
                value = validate_approval_proposal(proposal, plan, profile, approved_execution_rc=approved_execution_rc, control_plane_git_commit=control_plane_git_commit)
            elif args.command == "create-effective-authorization":
                value = create_effective_authorization(
                    proposal, plan, profile, approved_execution_rc=approved_execution_rc, control_plane_git_commit=control_plane_git_commit, approver=args.approver or "",
                    operator_approval=args.operator_approval or "", approved_at=args.approved_at or "",
                    created_at=created_at, expires_at=args.expires_at or "",
                )
            else:
                authorization = _read(args.authorization, "canonical_authorization_missing")
                if args.command == "validate-effective-authorization":
                    value = validate_effective_authorization(authorization, proposal, plan, profile, approved_execution_rc=approved_execution_rc, control_plane_git_commit=control_plane_git_commit)
                elif args.command == "inspect-execution-guard":
                    value = canonical_execution_guard(
                        plan, proposal, authorization, profile, approved_execution_rc=approved_execution_rc, control_plane_git_commit=control_plane_git_commit,
                        requested_mode=args.mode or "", output_directory=args.output_directory,
                    )
                elif args.command == "prepare-launch-record":
                    try:
                        command = json.loads(args.argv_json or "")
                    except json.JSONDecodeError as exc:
                        raise CanonicalAuthorizationError("canonical_launch_path_or_argv_invalid") from exc
                    value = prepare_launch_record(
                        plan, proposal, authorization, profile, approved_execution_rc=approved_execution_rc, control_plane_git_commit=control_plane_git_commit,
                        requested_mode=args.mode or "", command_argv=command,
                        python_executable=args.python_executable or "", working_directory=args.working_directory or "",
                        output_directory=args.output_directory or "", log_path=args.log_path or "",
                        unit_identity=args.unit_identity or "", operator_identity=args.operator_identity or "",
                        created_at=created_at,
                    )
                else:
                    record = _read(args.output, "launch_record_missing")
                    value = validate_launch_record(record, plan, proposal, authorization, profile, approved_execution_rc=approved_execution_rc, control_plane_git_commit=control_plane_git_commit)
        if args.command in {"render-approval-proposal", "create-effective-authorization", "prepare-launch-record"}:
            _write_new(args.output, value)
        print(json.dumps(value, sort_keys=True))
        return 0 if value.get("valid", value.get("authorized", True)) else 3
    except (CanonicalAuthorizationError, OSError, subprocess.SubprocessError) as exc:
        print(json.dumps({"valid": False, "reason_codes": [str(exc)]}, sort_keys=True))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
