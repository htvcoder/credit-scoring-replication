# P7C.7C.3B0 — Real-Data Adapter Contract & Readiness

## Milestone identity and verdict

P7C.7C.3B0 freezes the engineering/readiness contract for the future
P7C.7C.3B real-data adapter. It is a contract and readiness record, **not**
canonical scientific-execution authorization.

| Field | Value |
| --- | --- |
| Milestone | P7C.7C.3B0 — Real-Data Adapter Contract & Readiness |
| Verdict | `READY_FOR_3B_IMPLEMENTATION` |
| Baseline | P7C.7C.3A frozen commit `28108ac4221b9ece1efb868d5b5b880181278c3e` |

P7C.7C.3B implementation is engineering-ready. Canonical scientific
execution remains unauthorized and has not begun.

## Scope and non-goals

This documentation-only contract freeze did not:

- fit real-data models or run canonical scientific execution;
- authorize execution or change authorization state;
- modify M2 membership evidence;
- modify split authority, task-plan authority, or scientific authority;
- enable outer refits; or
- generate predictions, metrics, or publishable scientific results.

Membership acceptance is infrastructure-evidence acceptance only. It is not
permission to preprocess, construct a model, construct an optimizer, execute a
logical fit, or publish a scientific result.

## Authoritative input chain

```text
frozen P7C.7B.2 task plan
  -> accepted split-binding manifest
  -> accepted M2 materialized membership evidence
  -> source P3C outer_folds.json exact memberships
  -> checksum-bound dataset loader
  -> zero-based positional row coordinates
  -> future RealDataAdapter
  -> common inner execution input
```

The frozen task plan supplies logical task, candidate, seed, and split-binding
identity. The accepted binding manifest supplies the coordinate-level mapping,
counts, and role-specific membership digests. It deliberately does **not**
store exact membership arrays. Those arrays are authoritative only in the
accepted M2 P3C source evidence:

```text
<canonical-membership-run>/datasets/<DATASET>/p3c-membership-evidence/
  nested_cv/outer_folds.json
```

The M2 evidence paths are designated training-server control/evidence paths;
they are not repository-portable source paths and must not be copied into Git.

Relevant implementation boundaries are:

- `creditrep.protocols.p7_canonical_task_plan` for frozen logical tasks;
- `creditrep.protocols.p7_materialized_split_binding` for P3C evidence and
  binding-manifest validation;
- `creditrep.protocols.p7_canonical_membership_materializer` for read-only M2
  bundle validation;
- `creditrep.datasets.loader.load_dataset` for the canonical loader; and
- `creditrep.experiments.p7_canonical_inner_runner` for the frozen single-inner
  execution semantics.

## Exact membership-resolution contract

For one coordinate
`(dataset_id, outer_repeat, outer_fold, inner_fold)`, a future adapter must:

1. validate and select the exact frozen `INNER_LOGICAL_FIT` task;
2. validate the M2 materialization bundle read-only;
3. validate the accepted split-binding manifest by deterministic replay;
4. locate the exact P3C coordinate in `outer_folds.json`;
5. resolve sorted `inner_train_indices` and `inner_validation_indices`;
6. recompute domain-separated role digests for both arrays; and
7. require equality of task identity, coordinate, split hashes, dataset
   checksum, counts, role digests, and logical split binding.

The adapter must fail closed before any preprocessing or model work when it
observes a mutated array, swapped role, stale evidence, wrong coordinate, wrong
dataset, wrong task, or wrong split identity. It must also require non-empty,
unique, sorted, in-range, disjoint memberships.

The existing `membership_digest()` and `load_p3c_evidence_root()` validation
primitives support this reconstruction. P7C.7C.3B must add a public typed,
read-only resolver for one real logical-fit coordinate; a binding manifest by
itself is not an array resolver.

## Dataset-loading and coordinate contract

The adapter must load the split-authority registry key with:

```python
load_dataset(registry_key, expected_source_sha256=authority_checksum)
```

The loader reads exact regular non-symlink bytes, verifies the source checksum
before parsing, normalizes the target, removes declared target/identifier/
ignored columns, and retains parser emission order.

| Dataset | Class-1 target semantics | Identifier exclusion / note |
| --- | --- | --- |
| AC | raw `1 -> 1`; bad/default | No identifier. The bad/default interpretation is the documented AC inference. |
| GC | raw `2 -> 1`, raw `1 -> 0`; bad/default | No identifier. |
| HMEQ | `BAD=1`; bad/default | No identifier; use the full 5,960-row source. |
| TH02 | `BAD=1`; bad/default | No identifier; canonical input is the processed format-only CSV. |
| TC | `default payment next month=1`; default | Exclude `ID`. |
| GMC | `SeriousDlqin2yrs=1`; serious delinquency/default | Exclude `Unnamed: 0`. |

For every dataset, class `1` means bad/default and class `0` means
good/non-default. The coordinate policy is frozen as:

```text
RangeIndex(0..N-1)
  + positional .iloc
  + NO sort/filter/deduplicate/reindex between loading and membership resolution
```

The adapter must assert this policy, exact row count, source checksum, target
mapping, and feature-column order. Pandas label-based selection is forbidden at
the membership boundary.

## Preprocessing contract

The P7C.7C.3A boundary is frozen and must not be reinterpreted:

```text
inner_train
  -> deterministic 20% stratified early-stop split

gradient-training
  -> preprocessing FIT

early-stopping holdout
  -> transform only

inner-validation scoring
  -> transform only
```

Gradient-training and early-stopping holdout must partition exact
`inner_train`. Inner-validation scoring rows must be disjoint from both.
`ProtocolAPreprocessingPipeline.fit()` receives only gradient-training rows;
its transform-only state is used for the holdout and scoring sets. Transformed
matrices may be converted to `float32` only at the model-input boundary.

## Recommended adapter architecture

The frozen design is an adapter layer with a small common internal execution
contract:

- retain `SyntheticPartition` and `SyntheticInnerMembership` as
  synthetic-only types;
- introduce a separate `RealDataAdapter`;
- define immutable real-data partition, resolved-membership, and provenance
  objects;
- factor only the data-agnostic execution core into a common internal input;
  and
- avoid duplicating preprocessing, early-stopping, training, or scoring
  semantics between synthetic and real paths.

This preserves the frozen synthetic public boundary while allowing validated
real inputs to reach the same inner-fit semantics.

## Mandatory provenance

### Repository provenance

Each future real logical fit must record:

- repository commit and dirty-state observation;
- scientific-contract digest;
- frozen task-plan commit, schema, policy, scientific-policy, scientific
  content, and bundle digests;
- logical-fit ID/key, candidate ID/index/binding, and logical split binding;
- split-authority ID and digest;
- runner, model, preprocessing-pipeline, Python, and framework versions; and
- the frozen deterministic scientific seed bundle.

### Training-server evidence provenance

Each future real logical fit must also record:

- M2 materialization-manifest integrity digest and raw file SHA-256;
- binding-manifest integrity digest and raw file SHA-256;
- M2/P3C evidence locator, evidence-file hash, nested-CV hash, and P3C config
  hash;
- dataset ID, canonical source file, checksum, row count, and coordinate
  policy;
- exact role-specific membership counts and digests; and
- preprocessing protocol/config/pipeline identity, fitted-row identity/count,
  output schema, and fitted-metadata digest.

Training-server evidence provenance is integrity/provenance evidence, not a
new scientific authority and not an execution authorization.

## Mandatory fail-closed pre-execution gates

All of these gates must pass before preprocessing fit, model construction, or
optimizer construction:

1. frozen task-plan and candidate/task identity validation;
2. read-only M2 bundle validation;
3. deterministic split-binding-manifest replay validation;
4. checksum-bound dataset loading before parsing;
5. row-count, `RangeIndex`, source-order, target, and feature-schema checks;
6. exact membership resolution and role-digest recomputation;
7. equality of dataset, coordinate, task split binding, counts, digests, and
   split hashes;
8. disjoint inner train/scoring memberships and complete early-stop partition
   of inner train;
9. preprocessing fit membership exactly equal to gradient-training; and
10. separate, affirmative canonical scientific-execution authorization for an
    actual execution request.

**Membership acceptance != canonical scientific-execution authorization.**
The adapter must not infer authorization from accepted M2 or split-binding
evidence.

## P7C.7C.3B gaps

### Required before implementing 3B

| Classification | Gap |
| --- | --- |
| CODE GAP | No public typed resolver combines one validated task with M2/P3C evidence into real memberships. |
| CODE GAP | The runner accepts synthetic types only; no common internal real-data input boundary exists. |
| CONTRACT GAP | No typed real coordinate/checksum/provenance payload is yet defined. |
| TEST GAP | No adapter-level mutation, role, replay, coordinate, or six-loader integration suite exists. |
| OPERATIONS GAP | Runtime must receive the accepted `/secure` M2/binding evidence paths without copying evidence into Git. |

### Required only before canonical execution

| Classification | Gap |
| --- | --- |
| OPERATIONS GAP | Production/batch execution and concurrency validation remain unimplemented. |
| OPERATIONS GAP | Execution planning and runtime-configuration/RC refreeze remain required. |
| SCIENTIFIC AUTHORIZATION GAP | Explicit canonical scientific-execution authorization remains required and false. |
| SCIENTIFIC AUTHORIZATION GAP | All outer-refit slots remain deferred; zero are executable. |
| CONTRACT GAP | Outstanding scientific-contract acceptance items, including partial-Gini formula and repetition-SD estimator convention, remain unresolved. |

## Frozen 3B implementation plan

1. Define immutable `RealDataPartition`, `ResolvedRealInnerMembership`, and
   provenance types.
2. Implement a read-only resolver over validated M2 and binding evidence.
3. Load each dataset through the checksum-bound canonical loader.
4. Assert coordinate, columns, target semantics, checksum, and memberships.
5. Factor the shared data-agnostic inner execution core.
6. Add the real adapter call path while retaining synthetic-only public guards.
7. Add synthetic/unit/loader-integration validation with no scientific
   execution or publishable output.
8. Keep production/batch integration as a separate milestone.

## Future test plan

Small, synthetic fixtures must cover:

- wrong dataset checksum, row count, coordinate system, task identity, and
  split identity;
- mutated membership, role-digest mismatch, swapped train/validation roles,
  duplicate/out-of-range positions, and membership overlap;
- scoring rows leaking into training or early-stopping holdout;
- preprocessing fit containing any non-gradient row;
- class-1 sigmoid probability semantics; and
- deterministic adapter replay and stable provenance output.

Dataset-loader integration tests, without model fitting, must cover:

- all six reader/target mappings;
- AC and GC target normalization;
- TC and GMC identifier exclusion;
- TH02 processed-file identity;
- checksum failure before parser invocation; and
- parser-order/`.iloc` alignment with resolved memberships.

## Production/batch boundary

The current canonical batch executor is bounded, serial, and synthetic-only.
It has no real dataset/evidence-path or production execution surface. Future
production work must bind task-plan identity, M2/binding evidence paths,
adapter provenance, immutable attempts, and fail-closed validation. Production
and batch-execution validation remain a separate milestone after 3B.

## Remaining blockers to canonical scientific execution

This contract does not resolve any canonical-execution blocker. The following
remain required:

- production/batch and concurrency validation;
- execution planning and RC refreeze;
- explicit canonical scientific-execution authorization;
- validated selection/best-epoch evidence before outer refits, which remain
  deferred; and
- outstanding scientific-contract acceptance items, including partial-Gini
  formula and repetition-SD estimator convention.

No smoke, reduced, synthetic, preprocessing-validation, membership, or future
adapter-validation artifact may be described as a scientific result.

## Final readiness statement

`READY_FOR_3B_IMPLEMENTATION` means the real-data adapter may now be
implemented against this engineering contract. It does not permit canonical
scientific execution. Canonical scientific execution remains unauthorized and
has not begun.
