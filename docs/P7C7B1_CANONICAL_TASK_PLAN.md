# P7C.7B.1 canonical task plan and scientific seed realization

## Status and boundary

The P7C.7B.1 task plan frozen at Git `9dfd7249b5e937564d38f9511ed89048ea833fae` is retained as `VALIDATED_PRE_SPLIT_AUTHORITY_TASK_PLAN`. Its scientific-content digest `c9cce396fc9ad391be36bd94f0ecacfeb3569ac4b65f8676f94d6a20e61a6c40` and bundle digest `5e2d5c91bad2f5380bdce516ac7c50db5d076489131c9f9f0b92266119dcd546` remain correct for the authority available at that time. It is historical valid evidence, not invalid or corrupted.

P7C.7B.2 now adds the separate split authority documented in `docs/P7C7B2_CANONICAL_SPLIT_AUTHORITY_REFREEZE.md` and refreezes task-plan schema v2 under review. The v2 policy digest is `6f209b9dfa6271f0b364221c86b2e39c960ba261e135d93d1bf1033ff9d43464`, its scientific-policy digest is `7efd4eea4cd1094ee5b480658f572177598c959026ce61c1c6fea0b2504c48e6`, its generated scientific-content digest is `9cd45ae8873d643835186ddca05e8ca978e2de174a44bb82098c579f6a53bbf8`, and its bundle digest is `8abff2c2947569372190e5dc673e70c8e6e5619ca7be095d0bb41b61d51a5599`. No persistent canonical output bundle is checked into the repository.

The remainder of this document records the P7C.7B.1 design; P7C.7B.2 preserves its candidate/model/training semantics and adds split-authority binding to each task identity.

The implementation defines 54,000 executable `INNER_LOGICAL_FIT` identities and 270 non-executable `OUTER_REFIT_SLOT` identities. It does not read dataset contents, train models, select candidates, materialize outer refits, schedule machines, submit work, or authorize execution.

## Authoritative bindings

The historical P7C.7B.1 policy lock was `3a2bc0232789640d04687dd7c6f207e14bd6dc321464947e3c2c25e6b0dd54a8`; its scientific-policy digest was `be41bd9522673ab2c0e140d2ae611f816031a947713cc0755e67a91afbe5e501`. The current repository-native policy path now contains refrozen schema v2 and binds `P7_CANONICAL_SPLIT_AUTHORITY_V1` scientific digest `2be47069bbca75b3cb87c2cc5069479e317c1e72e3971c941b9af74cb004a87a`.

The generator validates and loads rather than reproduces these sources:

- P7A candidate/split protocol: `62b5bddc29017cf152607dab029d790e7c6f822bcf840a814b81a90228025f4e`.
- P7C.4B.2a resolved 24/48/48 candidate manifest: `4d8636c3606e07e243efd2bc7be12806e7adf4fc1b19dbe0dc113a35adc57f75`.
- Canonical MLP scientific contract: `dceb064ccc61c21d1d80de8e2a48ccdf292c4c0a4ef1c34b6b40dc24001bbd5c`.

The six-dataset order comes from the contract. Repetition/fold identities come from the locked P7A split protocol. Candidate IDs, parameter values, ordering, and batch-normalization assignments come from the resolved B2a manifest.

## Output architecture and schemas

`generate-plan` writes only to an explicitly supplied output directory:

```text
<output-dir>/
  manifest.json
  inner_tasks.jsonl
  outer_refit_slots.jsonl
  checksums.json
```

All objects use UTF-8 canonical JSON with sorted keys, compact separators, NaN forbidden, and exactly one LF terminator. The JSONL files contain one canonical object per line. Binary writes prevent Windows newline translation. Absolute paths, timestamps, locale/timezone values, random UUIDs, and operational machine/shard/attempt fields are absent.

`manifest.json` binds the schema/status, contract, task-plan policy, P7A/B2a sources, two-stage task model, seed policy, exact counts, ordering policy, content filenames/digests, and generator provenance. Generator provenance is not part of logical scientific identity.

Each `INNER_LOGICAL_FIT` contains:

- schema and record kind;
- contract and task-plan scientific-policy digests;
- dataset/model and outer repeat/fold;
- stable outer partition key and ordinal;
- inner fold;
- exact B2a candidate index, ID, parameter mapping, and candidate digest;
- P7A logical split binding;
- four explicit scientific stream seeds;
- human-readable `logical_fit_key` and SHA-256 `logical_fit_id`.

Each `OUTER_REFIT_SLOT` contains the contract/policy, dataset/model, outer partition, P7A outer-split binding, stable slot key/ID, and `execution_status = DEFERRED_PENDING_INNER_SELECTION`. Each of these fields has the explicit deferred sentinel state and no fake scientific value: `selected_candidate_id`, `selected_candidate_parameters`, `selection_evidence_digest`, `inner_best_epochs`, `outer_epoch_budget`, `final_outer_seed_bundle`, and `final_outer_logical_fit_id`.

`checksums.json` binds SHA-256, byte counts, record counts, and a canonical bundle digest for the other three files. It does not self-hash.

## Ordering and identities

Outer partitions are ordered by contract dataset order, then outer repeat ascending, then outer fold ascending. Their ordinal is therefore stable in `0..89`. Inner records are ordered by outer partition ordinal, contract model order, authoritative candidate index, then inner fold. Outer slots are ordered by outer partition ordinal, then contract model order.

The human key is formed only from stable scientific components. The machine logical-fit ID is SHA-256 over the complete canonical scientific identity: contract and scientific-policy digests, dataset/model/partition/inner-fold identities, candidate index/ID/digest/parameters, split binding, explicit seed bundle, and human key. VM, host, process, worker, thread, queue, attempt, timestamp, cost, systemd, output path, and shard data are forbidden. A future operational layer can shard by `outer_partition_ordinal` without changing task or slot IDs.

## P7_CANONICAL_COMMON_SEED_V1

The approved project-specific seed payload is canonical JSON over:

```text
domain, root_seed, dataset_id, model_id, outer_repeat, outer_fold,
fit_scope, inner_fold, stream_id
```

For inner tasks, `fit_scope` is `inner` and `inner_fold` is required. `candidate_id` and candidate index are forbidden from the payload. The domain is `p7-canonical-mlp-scientific-seed-v1`, and root seed is 42.

The algorithm is SHA-256 over UTF-8 canonical JSON, interpret the first eight digest bytes as an unsigned big-endian integer, then reduce modulo `2147483647`. The valid range is `0..2147483646`, including zero.

Inner records materialize `model_initialization`, `early_stopping_holdout`, `dataloader_shuffle`, and `stochastic_model_behavior`. The V1 payload stream `early_stopping_holdout` maps explicitly to the contract stream `inner_early_stopping_holdout`. Candidate exclusion ensures all candidates in the same dataset/model/outer/inner comparison fold receive the same bundle. This common basis does not promise identical trajectories across different architectures.

Known vectors:

| Dataset/model/outer/inner/stream | SHA-256 | Seed |
| --- | --- | ---: |
| AC / mlp_1 / r0 f0 / i0 / model_initialization | `453a06a43b8a04013506c42bf8ce4bd8a25b1f4f87777c9ab8536a8ecee116f6` | 1174278474 |
| AC / mlp_1 / r0 f0 / i0 / dataloader_shuffle | `ba855b7c1fb98bd230ec71ef6c549556c1df8ba3571b52eb83567252a211adad` | 348406477 |
| AC / mlp_1 / r0 f0 / i1 / model_initialization | `9059a0329acb0707b02710bcffd04c7c4f5bce94158e44d7af6bd9edaea2f459` | 998131566 |
| GC / mlp_3 / r2 f1 / i4 / model_initialization | `1154c06ee47d11830495ccf678f7b2fb4cbf77e9237eedd8d943fb6f066cf02f` | 119968353 |

Retries will retain the same logical-fit ID and seed bundle. Attempt identity belongs to a future operational layer and is absent here.

## Future outer-refit materialization

An outer slot may become an executable outer logical fit only after a separate materializer validates completion of all five inner folds, applies the accepted P5C ROC-AUC arithmetic-mean/maximize/non-finite/exact/canonical-JSON/candidate-index semantics, binds the selected candidate and selection-evidence digest, validates five best epochs, and applies the locked median rule (`sorted_five_inner_best_epochs_index_2`).

Only then may it realize outer seeds with `P7_CANONICAL_COMMON_SEED_V1`, `fit_scope = outer_refit`, and no `inner_fold`. Outer streams are model initialization, dataloader shuffle, and stochastic model behavior. There is no outer early-stopping-holdout stream because outer-refit early stopping is disabled. This materializer and all outer seeds remain unimplemented.

## CLI

```bash
python -m creditrep.protocols.p7_canonical_task_plan generate-plan --output-dir <new-or-empty-dir>
python -m creditrep.protocols.p7_canonical_task_plan validate-plan --plan-dir <plan-dir>
python -m creditrep.protocols.p7_canonical_task_plan summary --plan-dir <plan-dir>
```

The generator creates missing nested directories, permits an existing empty target, and refuses a non-empty target. The validator recomputes every authoritative record in order, every logical ID and seed, candidate coverage, exact counts, file bytes, and digests. It rejects unknown files/fields, contamination, missing/duplicate/reordered/tampered records, candidate drift, seed drift, and invented outer scientific values.

## Recursive authority audit

The audit covers unique materialized schema leaf paths; repeated JSONL records reuse the same closed schema. Counts are A=8, B=36, C=66, D=54, E=8, F=0, G=0.

| Class | Authority |
| --- | --- |
| A | Locked scientific contract |
| B | Locked P7A/P5C/B2a protocol |
| C | Approved P7C.7B.1 task-manifest realization |
| D | Deterministic schema/canonical encoding, IDs, digests, and validation controls |
| E | Generator/review provenance only; excluded from logical scientific identity |
| F | Unapproved scientific semantic — none |
| G | Unnecessary operational contamination — none |

Generator/validator constants are separately classified: stream and deferred-state constants are C; paths, filenames, canonical encodings, digest/ID controls, and contamination rejection are D. Known-vector literals and negative test mutations are D verification artifacts. Tests and code are not treated as scientific authority.
