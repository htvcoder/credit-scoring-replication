# P7C.7C.2 synthetic batch executor and static shard consumption

Status: the synthetic batch executor exists. The current downstream
authority-rebind patch is under review and is not repository-frozen. This layer
is synthetic validation only; it is not a production batch runner and does not
authorize scientific work.

## Architecture

```text
FROZEN TASK PLAN
  -> STATIC SHARD PLAN
  -> BOUNDED SYNTHETIC BATCH MANIFEST
  -> IMMUTABLE LOGICAL-FIT ATTEMPTS
  -> FROZEN SINGLE-INNER RUNNER
  -> IMMUTABLE RESULTS / ERRORS
  -> BATCH RECEIPT + CHECKSUMS
```

The batch executor scans the validated repository-frozen P7C.7B.2 v2 task plan
at `c4b1579c513152895cfea1b7fc67a0b871c816e9` in its frozen order.
It never rebuilds task identity, changes seeds, resolves data, selects a model,
or changes the P7C.7C.1 training path. Every fit calls
`execute_synthetic_inner_logical_fit` with the exact approved
`p7c7c1-canonical-tiny-mixed-v1` fixture.

## Pre-implementation gap disposition

| Required semantic | Existing source | Disposition |
|---|---|---|
| Static shard selector | Frozen `outer_partition_ordinal` and JSONL ordering | NEW_DETERMINISTIC_ENCODING |
| Attempt identity | B2b deterministic operational attempt identities | ADAPTED |
| Retry versus resume | P5C/P6 historical orchestration; frozen runner starts from seed-bound scratch | NEW_DETERMINISTIC_ENCODING |
| Immutable attempt layout | B2b create-only atomic-link helper pattern | ADAPTED |
| Single-inner result | Frozen P7C.7C.1 result writer/validator | REUSED_AS_IS |
| Failure preservation | Historical evidence concepts, but not mutable P5C resolution | NEW_DETERMINISTIC_ENCODING |
| Duplicate/reentry handling | Existing create-only collision checks | ADAPTED |
| Batch manifest/receipt | B2 operational receipt separation, stripped of systemd/authorization assumptions | NEW_DETERMINISTIC_ENCODING |
| Deterministic replay | Canonical JSON/digest helpers and frozen runner repeatability | ADAPTED |
| Real-data barrier | P7C.7C.1 exact fixture boundary | REUSED_AS_IS |
| Future concurrency | No applicable accepted executor | SYNTHETIC_ONLY serial `in_flight=1` |

There are no `BLOCKING_UNRESOLVED` findings. Historical mutable failure
resolution, checkpoint-like resume wording, systemd receipts, host identity,
and parallel worker behavior are deliberately not reused.

## Static shard identity

For `1 <= N <= 10` and `0 <= i < N`, shard `i` selects exactly those tasks
whose outer partition satisfies:

```text
outer_partition_ordinal % N == i
```

The rule is operational only. It does not enter `logical_fit_id`,
`logical_fit_key`, candidate identity, split identity, or any seed bundle.
Within a shard, records remain in frozen JSONL order.

The zero-compute coverage audit scans all 54,000 records once and proves for
every N from 1 through 10 that the 90-partition and 54,000-logical-fit unions
are complete and that every membership count is exactly one.

Actual derived partition/task count distributions are:

| N | Partitions per shard | Logical fits per shard |
|---:|---|---|
| 1 | 90 | 54,000 |
| 2 | 45, 45 | 27,000, 27,000 |
| 3 | 30 each | 18,000 each |
| 4 | 23, 23, 22, 22 | 13,800, 13,800, 13,200, 13,200 |
| 5 | 18 each | 10,800 each |
| 6 | 15 each | 9,000 each |
| 7 | six shards of 13; one of 12 | six of 7,800; one of 7,200 |
| 8 | two shards of 12; six of 11 | two of 7,200; six of 6,600 |
| 9 | 10 each | 6,000 each |
| 10 | 9 each | 5,400 each |

These values are validation outputs, not hard-coded execution assumptions.

## Shard plan

The closed shard-plan schema binds the contract and the complete frozen P7C.7B.2
task-plan/split-authority identity (commit, schema v2, policy/content/bundle
digests, authority ID/digest); frozen runner ID, version and commit; modulo rule; N and i; ordered
selected partition ordinals; actual partition/task counts; ordered logical-ID
digest; selected full-task-record digest; and task-count invariants. Its lock
is SHA-256 over canonical JSON excluding `shard_plan_digest`.

Shard identity contains no timestamp, path, hostname, VM, PID, worker count,
attempt identity, or runtime order. Independent regeneration is byte-identical.

## Batch manifest and bounded execution

The immutable manifest captures the static-shard binding, ordered bounded
logical-fit IDs, exact fixture, maximum synthetic tasks, requested maximum
attempts, serial execution, retry/resume policies, implementation identities,
and number excluded by the synthetic cap.

`max_synthetic_tasks` is explicitly synthetic-only and is constrained to
1 through 6. `max_attempts_per_logical_fit` defaults to 1 and is constrained
to 1 or 2. `in_flight` is exactly 1. No timing or benchmark artifact is
created.

## Logical fit, attempt, and fresh retry

Attempt ID is deterministic over manifest digest, logical-fit ID, attempt
number, synthetic execution class, and frozen runner commit. It is operational
provenance and never modifies scientific identity.

```text
failed attempt 1 (preserved)
  -> fresh attempt 2
  -> same frozen task and seeds
  -> new attempt number and attempt ID
  -> single-inner runner starts from initialization
```

No model weights, optimizer, epoch, DataLoader, or RNG state is restored.
`resume_state_restored` is always false. Only `RUNTIME_FAILURE` and the
test-only `SYNTHETIC_INTERRUPTED` state are retryable. A success or
deterministic/input failure terminates attempts for that logical fit.

`CANONICAL_RESUME_NOT_YET_PROVEN` remains the explicit resume status.

The deterministic test-only failure hook exists only in the library and is not
exposed by CLI. It injects a failure before calling the single-inner core, so it
does not alter model semantics.

## Immutable layout

```text
<batch-dir>/
  shard-plan.json
  batch-manifest.json
  attempts/<logical-fit-id>/attempt-0001/
    attempt.json
    result.json | error.json
  attempts/<logical-fit-id>/attempt-0002/  # optional fresh retry
    attempt.json
    result.json | error.json
  batch-receipt.json
  checksums.json
```

The batch directory must not already exist. Artifacts use create-only writes
with durable temporary files and hard-link publication where applicable.
Terminal attempts are never replaced or deleted. Validation rejects missing,
extra, symlinked, relocated, overwritten, or digest-mismatched evidence.

## Receipt and acceptance meaning

The receipt records shard-selected, bounded-selected, attempted, succeeded,
failed, retried and cap-excluded counts; ordered logical summaries; every
attempt/result/error digest; and terminal synthetic classification. It never
sets `scientifically_accepted` true. Attempt success means only that the frozen
single-inner synthetic result validates.

The checksum bundle binds raw bytes for the shard plan, manifest, all attempt
and evidence files, and receipt. The receipt and manifest omit timestamps and
host provenance, making supported same-runtime replay byte-identical.

## CLI and concurrency boundary

Allowed commands are `generate-shard-plan`, `validate-shard-plan`,
`run-synthetic-batch`, `validate-batch`, and `summary`.

There is no real/canonical batch command, dataset path/root, production retry,
resume, submit, systemd, process/thread pool, GPU, distributed coordination,
or network state. A future 1–10 VM orchestrator can assign `(total_shards,
shard_index)` independently without changing this static identity.

## Authority audit

Counts treat each meaningful leaf-field definition once and repeated attempt
or logical-summary schemas once.

| Class | Count | Content |
|---|---:|---|
| A. LOCKED_SCIENTIFIC_CONTRACT | 4 | Contract digest, result/training semantic inheritance, outer-refit non-executability |
| B. LOCKED_TASK_PLAN | 15 | Plan digests/counts, logical IDs/keys, task digest, partition ordering, seeds |
| C. LOCKED_SINGLE_INNER_RUNNER | 9 | Runner binding, fixture/result validation, single-inner result digest |
| D. DETERMINISTIC_OPERATIONAL_ENCODING | 55 | Shard/manifest/attempt/receipt schemas, modulo rule, IDs, counts, layout, integrity locks |
| E. RUNTIME_PROVENANCE_ONLY | 0 | No timestamp/host/runtime-duration fields are recorded |
| F. SYNTHETIC_VALIDATION_ONLY | 18 | Execution class, fixture/caps/retry limit, injected failure, non-acceptance states |
| G. UNAPPROVED_SCIENTIFIC_SEMANTIC | 0 | None |
| H. UNNECESSARY_OPERATIONAL_CONTAMINATION | 0 | None |

Tests are evidence, not authority. Hard-coded constants are restricted to
frozen commit/digest bindings (A–C), deterministic schema/selection identities
(D), and explicit synthetic guards (F).

## Current state

```text
CANONICAL_SINGLE_INNER_RUNNER = LOCKED
CANONICAL_SYNTHETIC_BATCH_EXECUTOR = UNDER_REVIEW
REAL_DATA_ADAPTER = NOT IMPLEMENTED
PRODUCTION_BATCH_EXECUTION = NOT IMPLEMENTED
PRODUCTION_CONCURRENCY = NOT IMPLEMENTED
CANONICAL_RESUME_NOT_YET_PROVEN = true
SCIENTIFIC_EXECUTION = NOT AUTHORIZED
```

P7C.7C.2 stops at the bounded serial synthetic batch and immutable receipt.
