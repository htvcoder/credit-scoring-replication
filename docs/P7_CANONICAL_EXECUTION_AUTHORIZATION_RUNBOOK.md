# P7 canonical execution authorization and launch preparation

> **Supersession boundary (2026-08-24):** this runbook documents the historical
> pre-runner schema-2 plan and `VALIDATED_PRE_RUNNER_EXECUTION_RC`. The
> human-approved P7C.7A content is represented by an under-review contract
> patch; the schema-2 plan remains valid
> historical evidence but is not applicable to the future runner. Future B2f
> schemas must bind the scientific-contract digest, canonical task-manifest
> digest, and validated runner identity before a new execution RC or approval is
> possible.

This is a control-plane runbook, not a scientific-execution runbook. The
Linux real-artifact rehearsal passed G1--G9 on frozen release candidate
`c3e1ce32113d7bccd3653a6b65499ef917656c32`. Its combined-projection digest is
`bbf82c4e36a8835ff7f29741d28cfd739dde83fa0ab4ef96c7c93dafa110cecb` and its
schema-2 execution-plan digest is
`d46091811f55ba993004a769a13913e8352fcbec26bf9a18ce4876255c8c3626`.

Local stabilization, filesystem full-path validation, CLI operator-path
validation, and the zero-compute Linux rehearsal are PASS. These facts mean the
execution plan is validated and eligible; they do **not** mean it is approved,
authorized, submitted, completed, accepted, or scientifically executed.

The plan remains `pending_human_approval`. Canonical scientific execution is
not authorized and the full workload has not executed.

## Separate approval domain

The control-plane CLI is `creditrep.experiments.p7c4b2f_canonical_authorization_cli`.
It never submits a unit, creates a claim/attempt/receipt, or starts a workload.
It uses separate artifact types:

- `p7c4b2f_canonical_execution_approval_proposal` (schema 1)
- `p7c4b2f_canonical_execution_effective_authorization` (schema 1)
- `p7c4b2f_canonical_execution_launch_preparation` (schema 1)

The only accepted approval phrase is:

```text
APPROVE_P7_CANONICAL_SCIENTIFIC_EXECUTION
```

Every artifact records two non-interchangeable identities:
`approved_execution_rc` is the frozen scientific/runtime implementation named
by the schema-2 plan; `control_plane_git_commit` is the checked-out commit that
created or validated the authorization artifact. The latter may be newer than
the approved execution RC. Both are SHA-validated and digest-bound.

B2b, B2d, overhead, canary, and B2e authorization artifacts are not inputs to
this domain and cannot authorize canonical scientific execution.

## Required lifecycle

1. Validate the persisted schema-2 execution plan.
2. Render and validate the canonical approval proposal using a fresh
   `intended_single_vm_target` machine profile captured on the frozen candidate.
3. Stop for explicit human approval.
4. Only after that approval, create and validate the effective canonical
   authorization.
5. Inspect the canonical execution guard for the exact requested mode and a
   fresh output namespace.
6. Prepare and validate an immutable launch record.
7. Stop. A separately reviewed future dispatcher/submission layer is required.

The profile is bound by digest, candidate Git commit, role, provider, instance
type, CPU/RAM, Python/runtime fingerprint, and worker/thread caps. The current
canonical topology is one target VM, `cpu_parallel_2`, two workers, and two
threads per worker.

Launch preparation is one-time: the record and output namespace must be fresh.
There is no canonical resume or retry API. A future failed or ambiguous
submission must require a fresh reviewed action and must not reset the planned
runtime or cost constraints. A receipt, if later introduced, may prove only a
submission outcome—not compute completion or scientific acceptance.

The current repository has no canonical dispatcher consuming the schema-2 plan.
The launch artifact therefore records `dispatcher_status` as
`not_implemented_no_submit_api`; it cannot be submitted by B2e.
