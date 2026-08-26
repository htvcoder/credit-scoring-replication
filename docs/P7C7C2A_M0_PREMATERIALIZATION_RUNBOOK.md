# P7C.7C.2A-M0 canonical membership pre-materialization runbook

## Status and immutable boundary

P7C.7C.2A-R is repository-frozen at
`0cc3920833327486407f3a51755d56c43a950590`. M0 is repository-frozen at
`426b01347e1749ab98caa455446f36f0d6a95aed`, and its designated-Linux
preflight returned `READY`.
M0 audited whether one designated Linux environment was ready for a later,
separately authorized, one-time canonical P3C membership materialization.

M1 is repository-frozen at
`3227861d6f58fb23d090e98f71b71bff8b38bb6b`. A separate membership-only
authorization was subsequently issued, and canonical M2 evidence was
materialized, validated, and binding-accepted at the designated training-server
control/evidence root `/secure/p7c7c2a-m2-20260826-01`. This `/secure` path is
not a repository-portable source path. The current control state is:

```text
canonical_membership_generated = true
canonical_membership_validated = true
canonical_membership_binding_accepted = true
real_dataset_rows_parsed_for_membership_only = true
preprocessing_performed = false
model_scientific_execution = false
predictions_or_metrics_generated = false
canonical_scientific_execution_authorized = false
```

The M0 receipt and Stages 1–4 below are retained as the historical control
procedure used for that one-time membership-only operation. They do not
authorize a repeat materialization or any scientific execution.

The frozen chain is:

- P7C.7B.2 split/task-plan authority commit
  `c4b1579c513152895cfea1b7fc67a0b871c816e9`;
- split authority `P7_CANONICAL_SPLIT_AUTHORITY_V1`, digest
  `2be47069bbca75b3cb87c2cc5069479e317c1e72e3971c941b9af74cb004a87a`;
- task-plan schema `2`, scientific-content digest
  `9cd45ae8873d643835186ddca05e8ca978e2de174a44bb82098c579f6a53bbf8`,
  and bundle digest
  `8abff2c2947569372190e5dc673e70c8e6e5619ca7be095d0bb41b61d51a5599`;
- P7C.7C.1/P7C.7C.2 downstream rebind commit
  `c7c3e9007b82e3c6f50258e1e9afeee3b2360fde`;
- P7C.7C.2A-R implementation commit
  `0cc3920833327486407f3a51755d56c43a950590`.

Historical P7C.7B.1 scientific-content/bundle identities cannot satisfy this
gate.

## Existing-interface audit

The future row-loading path is
`creditrep.datasets.loader.load_dataset()`. It resolves the exact registry
source, reads regular non-symlink bytes, checks the optional expected SHA-256,
then calls the private per-reader dispatch `_read_frame()`. The frozen readers
are whitespace-delimited AC/GC, CSV HMEQ/TH02/GMC, and `xlrd` Excel for TC.

The future membership-derivation library path is
`creditrep.splitting.nested.create_nested_cv_definition()`, followed by
`validate_nested_cv_definition()`. It derives repeated stratified two-fold
outer membership and stratified five-fold inner membership from the loaded
target using the accepted P3C seed and positional-index rules.

The existing P7C.7C.2A-R evidence-binding publisher is:

```bash
python -m creditrep.protocols.p7_materialized_split_binding generate-split-binding-manifest \
  --task-plan-dir <frozen-v2-plan> \
  --p3c-evidence-root <accepted-p3c-evidence-root> \
  --output <new-binding-manifest.json>
```

That command consumes already-materialized P3C evidence; it does not create
memberships. Its output is canonical JSON, created with no-overwrite hard-link
publication after symlink checks. Validation deterministically replays the
task plan and evidence.

P7C.7C.2A-M1 implements the safe canonical six-dataset membership-only CLI and
read-only validator. M1 is repository-frozen, and the authorized canonical M2
run passed Stage 3 and Stage 4.
`scripts/create_nested_cv_artifact.py` remains unsuitable because it runs the
P3C preprocessing-validation harness and its writer has old temporary-output
cleanup behavior.

## Stage 1 — pre-materialization audit/preflight

Use the designated Linux Git worktree. The receipt records the observed branch,
the expected development branch
`feature/p7-canonical-membership-prematerialization`, and the observed `HEAD`
for operational provenance. Branch labels are mutable and informational: an
alternate branch name or detached `HEAD` does not by itself block preflight.
Scientific/control repository identity follows immutable commits and content
bindings. The required frozen commits must exist and be ancestors of `HEAD`;
the materialized binding implementation must match its `0cc392...` baseline.

Verify the designated environment without installing or changing packages:

```bash
python -VV
python -c "import importlib.metadata as m; print('pandas', m.version('pandas')); print('xlrd', m.version('xlrd')); print('PyYAML', m.version('PyYAML'))"
```

Required exact materialization provenance is CPython `3.11.15`, pandas
`3.0.3`, xlrd `2.0.2`, and PyYAML `6.0.3`. CPython 3.11 RNG behavior is part
of scientific split authority; exact interpreter patch and package versions
are designated-environment provenance.

Choose an existing, operator-owned output root outside the repository. Choose
a new run-specific child path that does not exist. Store the transient receipt
outside the repository as well:

```bash
python -m creditrep.protocols.p7_membership_prematerialization \
  --repo-root /srv/credit-scoring-membership-prematerialization \
  preflight \
  --approved-output-root /srv/credit-scoring-canonical-evidence \
  --future-output /srv/credit-scoring-canonical-evidence/p7c-memberships-run-001 \
  --receipt /srv/credit-scoring-preflight-receipts/p7c-memberships-run-001.json
```

The gate reads the six source files only as opaque bytes. It accepts no
fallback path. AC, GC, HMEQ, TH02, TC, and GMC must each be a readable regular
file, every existing path component must be non-symlink, and the SHA-256 must
match the frozen authority. It then regenerates the P7C.7B.2 task-plan identity
in memory without writing a plan or executing a model.

Exit `0` and receipt status `READY` mean all pre-materialization checks passed.
Exit `2` or receipt status `BLOCKED` means stop. A READY receipt is only a
pre-materialization audit result; it is not materialization acceptance and is
not scientific execution authorization.

Validate the create-only canonical receipt independently:

```bash
python -m creditrep.protocols.p7_membership_prematerialization \
  --repo-root /srv/credit-scoring-membership-prematerialization \
  validate-receipt \
  --receipt /srv/credit-scoring-preflight-receipts/p7c-memberships-run-001.json
```

## Stage 2 — human review

Two-person review should confirm all receipt checks are `PASS`, the integrity
digest validates, all six observed hashes equal the expected hashes, and the
future topology is exactly:

```text
90 outer partitions
450 unique inner split membership bindings
54,000 inner logical fits
270 deferred outer-refit slots
0 executable outer refits
```

Reviewers must also confirm the approved output root and future output target
are intentional, external to the repository, symlink-free, and unused. A
READY receipt does not waive the missing materializer or create an execution
authorization.

## Stage 3 — historical explicit materialization procedure

**THE MEMBERSHIP-ONLY AUTHORIZATION WAS CONSUMED — DO NOT RERUN.**

The authorized M2 operation used this command interface:

```bash
python -m creditrep.protocols.p7_canonical_membership_materializer \
  --repo-root <repo> \
  materialize \
  --approved-output-root <approved-root> \
  --output <fresh-target> \
  --preflight-receipt <fresh-M0-receipt>
```

Do not rerun it from this status-freeze milestone and do not substitute the
historical P3C preprocessing-validation script. The M1 interface:

- revalidates the M0 receipt and all inputs immediately before creation;
- loads each frozen source once with its expected checksum;
- creates only the authority-defined P3C memberships;
- creates the selected target with exclusive/create-only semantics;
- never overwrites, resumes, or repairs an existing run;
- preserves enough immutable source evidence for P7C.7C.2A-R replay;
- emits no model, preprocessing, prediction, metric, or authorization output.

## Stage 4 — historical post-materialization validation

M1 implements the read-only validator below. The canonical M2 output was
validated with this interface, and binding generation/validation also passed:

```bash
python -m creditrep.protocols.p7_canonical_membership_materializer \
  --repo-root <repo> \
  validate \
  --output <existing-target> \
  --task-plan-dir <frozen-v2-plan>
```

The validator verifies the closed evidence file set and checksums, validates
P3C structure and all membership invariants, reproduces exactly 90/450
membership topology, proves all 54,000 logical fits resolve once, confirms all
270 outer refits remain deferred and zero are executable; and proves
P7C.7C.2A-R compatibility by full deterministic in-memory replay.

Materialization and binding acceptance establish immutable split evidence
only. They do not authorize canonical model execution. The separate P3C
inner-validation scoring boundary, real-data model adapter, execution plan,
and explicit scientific authorization remain independent prerequisites.

## Failure and retry policy

Never overwrite a target. If a future materializer creates a partial or failed
target, preserve it for audit and mark it unaccepted. Do not resume or repair
it in place. Diagnose the failure, choose a fresh run identity and fresh
nonexistent output target, run Stage 1 again, obtain human review again, and
only retry under a new explicit materialization authorization.

Do not delete failed evidence as part of this workflow. Do not treat directory
existence, a partial manifest, or an M0 receipt as accepted canonical evidence.
