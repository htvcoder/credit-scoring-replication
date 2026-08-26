# P7C.7C.2A-M1 canonical membership-only materializer

## Status and execution boundary

P7C.7C.2A-M0 is repository-frozen at
`426b01347e1749ab98caa455446f36f0d6a95aed`; its designated-Linux preflight
returned `READY`. M1 implements the membership-only publisher and read-only
validator and is repository-frozen at
`3227861d6f58fb23d090e98f71b71bff8b38bb6b`.

Under explicit membership-only authorization, the canonical six-dataset
materialization and post-materialization validation passed. Binding-manifest
generation and validation also passed, and the binding was accepted. The
current control state is:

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

M0 `READY` was consumed as an integrity/provenance gate, not as scientific
execution authorization. The materialization authorization was membership-only
and created no broader authorization. A separate explicit operator decision is
still required before canonical scientific execution.

## Canonical M2 evidence provenance

The following `/secure` paths are designated training-server control/evidence
locations. They are not repository-portable source paths, and neither the
94 MB membership bundle nor the 82 MB frozen task-plan bundle is copied into
Git:

```text
/secure/p7c7c2a-m2-20260826-01/
  preflight-receipt.json
  frozen-p7c7b2-task-plan-v2/
  canonical-membership-run-001/
  canonical-split-binding-manifest.json
```

Frozen task-plan and split-authority identity:

- task-plan bundle digest:
  `8abff2c2947569372190e5dc673e70c8e6e5619ca7be095d0bb41b61d51a5599`;
- scientific-content digest:
  `9cd45ae8873d643835186ddca05e8ca978e2de174a44bb82098c579f6a53bbf8`;
- task-plan policy digest:
  `6f209b9dfa6271f0b364221c86b2e39c960ba261e135d93d1bf1033ff9d43464`;
- task-plan scientific-policy digest:
  `7efd4eea4cd1094ee5b480658f572177598c959026ce61c1c6fea0b2504c48e6`;
- split authority `P7_CANONICAL_SPLIT_AUTHORITY_V1`, digest
  `2be47069bbca75b3cb87c2cc5069479e317c1e72e3971c941b9af74cb004a87a`.

Logical integrity digests and raw file SHA-256 values are distinct:

| Evidence | Manifest integrity digest | Raw file SHA-256 |
| --- | --- | --- |
| Membership top manifest | `1e2430746b5d060e5b372c19ea4f279c4f11517998c596192efb757aaaae7fd6` | `afe298fbfae62cd5d06cd5cf900f025c835f748b91f3cb36a6be2bc4f3109afd` |
| Binding manifest | `c601c5726466ff044d0351f5dbdd3b452beae520c7b6df330bf5dc950f2db7ea` | `af9597aee4ca6a308e3c40131620d79a24ad6666aa47e000623abbb3c450c666` |

Validated cardinalities are six datasets, 90 outer partitions, 450 inner
split bindings, 54,000 resolved inner logical fits, 270 deferred outer-refit
slots, and zero executable outer refits. Validation also established
`every_task_resolves_exactly_once = true` and
`shared_task_variants_use_one_materialized_split = true`.

## Existing-interface audit

M1 reuses these frozen-compatible interfaces:

- `p7_membership_prematerialization.load_receipt()` and `validate_receipt()`
  for canonical M0 receipt bytes and integrity;
- `load_authority()` and `authority_digest()` for the sole P7C.7B.2 split
  authority;
- `observe_repository_provenance()`, `validate_environment()`,
  `validate_dataset_bytes()`, `regenerate_task_plan_identity()`, and
  `validate_future_output_target()` for immediate pre-write revalidation;
- `datasets.loader.load_dataset()` as the only production parse path, with
  `expected_source_sha256` supplied before parsing;
- `create_nested_cv_definition()` and `validate_nested_cv_definition()` for
  the accepted P3C positional split algorithm and invariants;
- `p7_materialized_split_binding.load_p3c_evidence_root()` and
  `build_split_binding_manifest()` for schema validation and a deterministic
  compatibility proof.

The historical `scripts/create_nested_cv_artifact.py` and
`artifacts.nested_cv.create_nested_cv_artifact()` are deliberately not reused.
They invoke the preprocessing-validation harness, import preprocessing and
experiment execution code, write preprocessing/tuning outputs, remove a
temporary directory on failure, and rename it into a completed experiment
artifact. Those semantics conflict with membership-only output, partial-target
preservation, and no-resume/no-repair publication.

## CLI contract

The module exposes exactly two operations:

```bash
python -m creditrep.protocols.p7_canonical_membership_materializer \
  --repo-root <repo> \
  materialize \
  --approved-output-root <existing-external-root> \
  --output <new-run-target> \
  --preflight-receipt <canonical-M0-receipt>

python -m creditrep.protocols.p7_canonical_membership_materializer \
  --repo-root <repo> \
  validate \
  --output <existing-run-target> \
  --task-plan-dir <frozen-P7C.7B.2-plan> \
  [--binding-manifest <existing-binding-manifest>]
```

`validate` is read-only. It builds the expected P7C.7C.2A-R binding manifest
in memory; when an existing binding manifest is supplied, it validates it by
full deterministic replay without writing or mutating either input.

## M0 consumption and dataset parse boundary

Before target creation, `materialize` requires and revalidates:

- canonical receipt bytes, closed receipt schema, integrity digest, `READY`,
  an all-false zero-execution state, and
  `NONE_PREMATERIALIZATION_ONLY` authorization effect;
- exact receipt/requested target and approved-root equality;
- frozen authority/task-plan identities and exact topology
  `90 / 450 / 54,000 / 270 / 0`;
- current repository provenance, designated environment, in-memory task-plan
  regeneration, all six non-symlink source files and byte SHA-256 values;
- a still-nonexistent target below an existing external approved root, with
  all existing components symlink-free.

Only after every gate passes is the target created once. Each dataset is then
loaded through `load_dataset(..., expected_source_sha256=...)`; that loader
reads exact regular non-symlink bytes, hashes them, rejects drift, and only then
parses with the frozen registry reader. M1 passes the unchanged target row
sequence to P3C splitting and uses zero-based positions. It performs no
imputation, encoding, scaling, feature selection, estimator construction,
training, prediction, or scoring.

Git provenance is taken from the existing M0 repository-provenance
observation. Its dirty bit uses `git status --porcelain`, so normal repository
ignore rules continue to exclude established ignored operational paths. M1
does not hard-code a clean state and does not implement another Git observer.

## Persisted layout and schema

The deterministic create-only layout is:

```text
<run-target>/
  materialization-manifest.json
  datasets/
    AC/p3c-membership-evidence/
      config.yaml
      manifest.json
      nested_cv/manifest.json
      nested_cv/outer_folds.json
      nested_cv/outer_folds.csv
    GC/...
    HMEQ/...
    TH02/...
    TC/...
    GMC/...
```

`outer_folds.json` is the native P3C schema `0.1.0`: dataset/checksum/row
metadata; repeated outer definitions with sorted train/test positions, class
counts, artifact seeds and split hashes; and five sorted inner
train/validation memberships per outer partition. The P3C manifest/config are
the minimum compatibility envelope required by the existing binding. Their
historical `preprocessing_validation` labels are retained only because the
closed P3C reader requires them; M1 explicitly records a
`p7_canonical_membership_only` protocol and persists no preprocessing state or
output.

In particular, the legacy envelope remains literally compatible:

```text
schema_version = "0.1.0"
status = "completed"
result_scope = "preprocessing_validation"
publishable = false
preprocessing = {protocol_name, protocol_version, protocol_config_hash}
```

Here `completed` means only that the compatibility artifact envelope is
complete. It does not mean preprocessing validation, preprocessing, model
execution, training, prediction, or scoring occurred.

The top-level M1 manifest disambiguates those literals with this exact
closed-schema declaration:

```json
{
  "legacy_p3c_artifact_schema_version": "0.1.0",
  "envelope_purpose": "COMPATIBILITY_WITH_EXISTING_P7_MATERIALIZED_SPLIT_BINDING",
  "preprocessing_validation_performed": false,
  "preprocessing_performed": false,
  "model_scientific_execution": false,
  "required_legacy_envelope": {
    "status": "completed",
    "result_scope": "preprocessing_validation",
    "publishable": false,
    "preprocessing_block_required": true
  },
  "legacy_status_result_scope_preprocessing_role": "COMPATIBILITY_FIELDS_NOT_EXECUTION_EVIDENCE",
  "completed_semantics": "COMPATIBILITY_ARTIFACT_ENVELOPE_COMPLETE_ONLY"
}
```

Missing, unknown, or changed declaration fields fail closed even when the
top-level manifest is otherwise re-sealed.

The top-level manifest is written last with status
`MATERIALIZED_PENDING_VALIDATION`. It seals the exact file inventory, byte
sizes and SHA-256 values, authority/task-plan/receipt bindings, 90/450
topology, per-dataset nested-CV hashes, and the no-model execution boundary.
Its existence does not mean the evidence is accepted.

## Publication, failure, retry, and validation

The target is created with exclusive directory semantics and every file is
opened create-only. Existing targets, overwrite, resume, and repair-in-place
are rejected. If any failure occurs after target creation, the partial target
is preserved and M1 makes a best-effort create-only
`FAILED-INCOMPLETE.json` marker. It never deletes or repairs partial evidence.
Retry requires a fresh run identity, fresh M0 receipt, and fresh nonexistent
target.

The read-only validator rejects symlinks, partial markers, non-canonical JSON,
unknown/missing files or schema fields, file/hash/manifest mutation, missing,
duplicate or unexpected partitions, invalid membership bounds/ordering,
overlap or incomplete coverage, source checksum or authority drift, and any
topology other than 90 outer partitions and 450 inner bindings. It then proves
that all 54,000 task-plan logical fits resolve through the existing
P7C.7C.2A-R binding while 270 outer slots remain deferred and zero outer
refits are executable.

The canonical M2 validator reported post-materialization validation PASS. The
separately generated binding manifest also validated and was binding-accepted.
Binding acceptance is evidence acceptance only; canonical scientific execution
authorization remains a separate, currently false control decision.
