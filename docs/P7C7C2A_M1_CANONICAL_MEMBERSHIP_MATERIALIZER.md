# P7C.7C.2A-M1 canonical membership-only materializer

## Status and execution boundary

P7C.7C.2A-M0 is repository-frozen at
`426b01347e1749ab98caa455446f36f0d6a95aed`; its designated-Linux preflight
returned `READY`. M1 implements the missing membership-only publisher and
read-only validator. The implementation is under engineering review and has
been exercised with synthetic fixtures only.

This repository milestone did not run the materializer against the canonical
six datasets:

```text
canonical_membership_generated = false
real_dataset_loaded = false
model_scientific_execution = false
canonical_execution_authorized = false
```

M0 `READY` is consumed as an integrity/provenance gate, not as scientific
execution authorization. No broad authorization mechanism was added. A later
operator decision is still required before the canonical command may be run.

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

Validation success is reported as
`POST_MATERIALIZATION_VALIDATION_PASSED_BINDING_NOT_ACCEPTED`. Binding
acceptance and scientific execution authorization remain separate later
decisions.
