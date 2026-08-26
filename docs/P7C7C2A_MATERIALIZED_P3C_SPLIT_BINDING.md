# P7C.7C.2A-R materialized P3C split-binding adaptation

## Status and boundary

P7C.7B.2 split authority and zero-compute task-plan v2 are repository-frozen at
`c4b1579c513152895cfea1b7fc67a0b871c816e9`. The P7C.7C.1/P7C.7C.2
downstream provenance rebind is repository-frozen at
`c7c3e9007b82e3c6f50258e1e9afeee3b2360fde`.

P7C.7C.2A-R adapts the previously suspended membership-binding implementation
to those identities. The implementation is repository-frozen at
`0cc3920833327486407f3a51755d56c43a950590`. The subsequent P7C.7C.2A-M0
pre-materialization gate is repository-frozen at
`426b01347e1749ab98caa455446f36f0d6a95aed`, and M1 is repository-frozen at
`3227861d6f58fb23d090e98f71b71bff8b38bb6b`.

Canonical six-dataset membership evidence was subsequently materialized and
validated under explicit membership-only authorization. Binding-manifest
generation and validation passed, and the binding was accepted:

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

No generated evidence is checked into the repository. The canonical artifacts
remain at designated training-server control/evidence locations under
`/secure/p7c7c2a-m2-20260826-01`; these are not repository-portable source
paths. At the time of this M2 binding-acceptance record, P7C.7C.3 remained
blocked and P7C.7C.3A was the next engineering milestone. That historical
status snapshot is superseded by `website/content/progress.yaml`: 3A is
repository-frozen, 3B0 is contract-frozen, and 3B is the next engineering
milestone. The real-data adapter, production/batch execution validation,
execution planning/RC refreeze, and explicit scientific execution authorization
remain pending.

## Accepted M2 binding evidence

The accepted binding manifest is at the designated training-server evidence
location
`/secure/p7c7c2a-m2-20260826-01/canonical-split-binding-manifest.json`.
Its logical `manifest_integrity_digest` is
`c601c5726466ff044d0351f5dbdd3b452beae520c7b6df330bf5dc950f2db7ea`;
the separate raw file SHA-256 is
`af9597aee4ca6a308e3c40131620d79a24ad6666aa47e000623abbb3c450c666`.
The source membership top manifest has logical integrity digest
`1e2430746b5d060e5b372c19ea4f279c4f11517998c596192efb757aaaae7fd6`
and separate raw file SHA-256
`afe298fbfae62cd5d06cd5cf900f025c835f748b91f3cb36a6be2bc4f3109afd`.

The accepted replay resolves all 54,000 logical fits exactly once across 450
inner bindings and confirms that shared task variants use one materialized
split. All 270 outer-refit slots remain deferred and zero are executable.

## Authority rule

`P7_CANONICAL_SPLIT_AUTHORITY_V1` is the sole scientific split authority. Its
digest is
`2be47069bbca75b3cb87c2cc5069479e317c1e72e3971c941b9af74cb004a87a`.
It owns dataset source/checksum and registry semantics, loader/row order,
positional indices, repeated stratified 2-fold outer CV, stratified 5-fold inner
CV, shuffle behavior, split-seed derivation, split algorithm, and CPython 3.11
RNG semantics.

The P7C.7C.2A manifest adds evidence/integrity provenance only:

- four domain-separated membership digests per logical inner split;
- one composite materialized-split digest;
- one manifest integrity digest;
- exact replay against the frozen task-plan and source evidence.

These values do not replace scientific authority, alter task identities, or
enter logical-fit IDs.

## Frozen identities

The implementation consumes
`frozen_p7c7b2_task_plan_binding()` from
`creditrep.protocols.p7_canonical_task_plan`. It binds:

- task-plan schema: `2`;
- task-plan policy digest:
  `6f209b9dfa6271f0b364221c86b2e39c960ba261e135d93d1bf1033ff9d43464`;
- scientific-policy digest:
  `7efd4eea4cd1094ee5b480658f572177598c959026ce61c1c6fea0b2504c48e6`;
- scientific-content digest:
  `9cd45ae8873d643835186ddca05e8ca978e2de174a44bb82098c579f6a53bbf8`;
- bundle digest:
  `8abff2c2947569372190e5dc673e70c8e6e5619ca7be095d0bb41b61d51a5599`;
- 54,000 inner logical fits, 270 deferred outer-refit slots, and zero
  executable outer refits.

Historical P7C.7B.1 bindings fail closed.

## Old-implementation audit

| Class | Old design element | Adaptation |
| --- | --- | --- |
| A — reusable unchanged | Closed schemas, canonical JSON, domain-separated membership/composite/manifest digests, create-only publication, symlink rejection, task-plan byte snapshot, exact coordinate lookup, and 450-to-54,000 resolution proof | Retained |
| B — rebind/adapt | Frozen-plan commit/digests, task-plan schema, logical split bindings, manifest provenance, dataset source/checksum checks, and P3C artifact seed checks | Rebound through P7C.7B.2 v2 and the downstream rebind |
| C — obsolete | P7C.7B.1 constants and treating P3C artifact fields as an independent scientific split authority | Removed; frozen split authority is sole source |
| D — unsafe/redundant | Duplicated outer/inner/shuffle/root-seed semantics in the binding identity, arbitrary synthetic checksums/seeds, and language implying membership evidence already exists | Removed or replaced with authority-derived validation and explicit synthetic-only wording |

Absolute evidence paths, timestamps, hosts, PIDs, and execution state are
excluded from manifest identity. The API accepts paths only to locate a frozen
task plan, persisted P3C evidence, and a create-only output; it accepts no
loader callable, dataset loader override, model function, executor, or
authorization object.

## Evidence and topology validation

The reader expects one P3C artifact directory per canonical dataset containing
`manifest.json`, `config.yaml`, and `nested_cv/outer_folds.json`. It
validates the evidence as persisted positional membership, then checks its
source file/checksum, protocol shape, and artifact seeds against the loaded
frozen authority.

M1 retains the legacy P3C `status=completed`,
`result_scope=preprocessing_validation`, `publishable=false`, and
`preprocessing` block because this closed reader requires them. For M1,
`completed` means only that the compatibility envelope is complete. The
top-level M1 compatibility declaration states explicitly and fail-closed that
preprocessing validation, preprocessing, and model scientific execution were
not performed.

Membership arrays must be sorted, unique, zero-based integer positions.
Outer train/test must be disjoint complete complements; inner train/validation
must be disjoint complete complements of outer train. Every repeat covers all
rows once in outer test, and every outer training set is covered once across
inner validation folds.

The binding granularity is one record per
`dataset × outer_repeat × outer_fold × inner_fold`. Counts are derived from
the frozen authority/task plan:

```text
90 outer partitions × 5 inner folds = 450 unique bindings
54,000 inner logical fits -> exactly one of those 450 bindings each
270 outer-refit slots remain deferred
0 executable outer refits
```

Duplicate, missing, or unexpected membership records fail closed. Manifest
membership-digest tampering fails integrity validation or deterministic replay.

## Designated materialization environment

Exact package versions remain materialization provenance, not scientific
identity:

- CPython 3.11.15
- pandas 3.0.3
- xlrd 2.0.2
- PyYAML 6.0.3

This adaptation does not weaken or change that distinction.

## CLI boundary

```bash
python -m creditrep.protocols.p7_materialized_split_binding generate-split-binding-manifest --task-plan-dir <frozen-v2-plan> --p3c-evidence-root <accepted-evidence-root> --output <new-manifest.json>
python -m creditrep.protocols.p7_materialized_split_binding validate-split-binding-manifest --manifest <manifest.json> --task-plan-dir <frozen-v2-plan> --p3c-evidence-root <accepted-evidence-root>
python -m creditrep.protocols.p7_materialized_split_binding summary --manifest <manifest.json> --task-plan-dir <frozen-v2-plan> --p3c-evidence-root <accepted-evidence-root>
```

Generation is create-only. Validation independently replays the frozen plan and
membership evidence. None of these commands loads canonical dataset rows,
generates memberships, executes a model, submits work, or authorizes canonical
execution.

P7C.7C.2A-M1 now supplies the safe six-dataset membership-only materializer
and read-only validator described in
`docs/P7C7C2A_M1_CANONICAL_MEMBERSHIP_MATERIALIZER.md`. M1 is
repository-frozen, and canonical membership evidence is materialized,
validated, and binding-accepted. Canonical scientific execution remains
explicitly unauthorized.
