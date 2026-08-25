# P7C.7C.1 canonical single-inner runner

Status: the single-inner runner exists. The current downstream authority-rebind
patch is under review and is not repository-frozen. This component remains a
synthetic-validation boundary, not a production or scientific execution boundary.

## Architecture and safety boundary

```text
FROZEN TASK PLAN
  -> VALIDATED INNER TASK
  -> IN-MEMORY SYNTHETIC PARTITION
  -> SINGLE-INNER RUNNER
  -> SYNTHETIC_VALIDATION RESULT
```

`creditrep.experiments.p7_canonical_inner_runner` validates a single
`INNER_LOGICAL_FIT` against the repository-frozen P7C.7B.2 v2 sources at
`c4b1579c513152895cfea1b7fc67a0b871c816e9`. It consumes the four
already materialized seeds and never derives a scientific seed. Its execution
API accepts only a typed `SyntheticPartition` with the approved built-in tiny
fixture identity. The module has no dataset resolver, dataset path option,
production split loader, batch loop, sharding, retry/resume, candidate selector,
outer-refit materializer, submitter, or authorization mechanism.

Every output is marked:

```text
result_kind = P7_CANONICAL_INNER_RUNNER_SYNTHETIC_VALIDATION_RESULT
execution_class = SYNTHETIC_VALIDATION
target_semantics = synthetic_binary_fixture_only_not_scientific_evidence
```

Consequently, these outputs cannot be presented as canonical scientific
results. A later production adapter and a distinct production validator will
be required before any real-data execution can exist.

## Pre-runner gap disposition

| Historical/runtime behavior | Canonical disposition | Classification |
|---|---|---|
| Historical trainer selected Adam/AdamW | Narrow adapter constructs `torch.optim.RMSprop` with the frozen values | ADAPTED_TO_CANONICAL_CONTRACT |
| Historical holdout seed included candidate identity | Consume the task's candidate-independent `early_stopping_holdout` seed directly | ADAPTED_TO_CANONICAL_CONTRACT |
| DataLoader shuffle consumed global RNG | Supply a dedicated CPU `torch.Generator` seeded by `dataloader_shuffle` | ADAPTED_TO_CANONICAL_CONTRACT |
| Model initialization and dropout historically shared global RNG setup | Initialize after seeding `model_initialization`, construct the explicit shuffle generator, then reset the global stochastic stream from `stochastic_model_behavior` before training | ADAPTED_TO_CANONICAL_CONTRACT |
| Existing MLP hidden block and one-logit output | Reuse `ConfigurableMLP` unchanged | REUSED_AS_IS |
| Existing Protocol A pipeline | Split first; fit one pipeline only on gradient-training rows; transform gradient and holdout rows | REUSED_AS_IS |
| Historical early-stop helper tied patience-best and restored-best state | Track min-delta patience reference separately from the absolute minimum state; restore the absolute minimum | ADAPTED_TO_CANONICAL_CONTRACT |
| Existing L2 convention | Pass candidate `l2` as RMSProp `weight_decay` over the single `model.parameters()` collection | REUSED_AS_IS |
| Existing epoch counters could be read ambiguously | Emit only `best_epoch_number_1_based` | ADAPTED_TO_CANONICAL_CONTRACT |
| Historical outer-fold model-selection/result behavior | Outside this inner-only component | HISTORICAL_ONLY_NOT_USED |

There are no `BLOCKING_UNRESOLVED` findings.

## Exact training semantics

- CPU-only deterministic PyTorch runtime, float32 parameters and tensors.
- Existing `ConfigurableMLP`: `Linear -> optional BatchNorm -> ReLU ->
  Dropout`, repeated for the frozen hidden-layer list, followed by one biased
  linear logit.
- `BCEWithLogitsLoss`; class 1 means bad/default; probability remains
  `sigmoid(logit)` at prediction boundaries.
- RMSProp with candidate learning rate and candidate L2/weight decay,
  `alpha=0.99`, `eps=1e-8`, `momentum=0`, `centered=false`.
- No scheduler, batch size 32, at most 200 epochs.
- Stratified 20% holdout from the supplied inner-training partition only.
- Patience 20 and minimum improvement 0.0001 on validation BCE.
- The absolute-minimum validation state is restored. Best epoch is the
  one-based completed epoch of that absolute minimum.

The patience reference changes only after an improvement larger than
`min_delta`. Best-state tracking changes on every strict absolute loss
improvement. This preserves the specified stopping threshold while ensuring
the restored state is the actual minimum recorded validation-loss state.

## Seed consumption

| Stream | Consumer | Control and limitation |
|---|---|---|
| `model_initialization` | deterministic runtime setup immediately before model construction | Controls current PyTorch default parameter initialization independently of later stream setup. |
| `early_stopping_holdout` | stratified holdout constructor | Controls row membership directly; common task-plan basis gives candidates in one comparison fold the same holdout. |
| `dataloader_shuffle` | explicit CPU `torch.Generator` passed to DataLoader | Controls sample permutation without consuming the global model RNG. |
| `stochastic_model_behavior` | Python, NumPy and PyTorch global RNG reset immediately before epochs | Controls dropout and any other current global model stochastic operation. PyTorch dropout does not expose a per-layer generator, so this is deterministic isolation by ordered reset, not a claim of independently injectable dropout generators. |

The runner consumes seed integers from the validated record. SHA-based seed
realization remains exclusively in the frozen task-plan implementation.

## Preprocessing boundary

The synthetic partition is split before preprocessing. A fresh
`ProtocolAPreprocessingPipeline` is fitted on gradient-training rows only.
Both gradient-training and early-stopping rows are transformed through that
fitted state. The result records fitted row count, output feature count,
metadata digest, and separate gradient/holdout row-identity digests. The
execution context has no outer-validation or outer-test member.

## Result integrity

The result uses a closed schema. It binds the frozen task and plan (commit,
schema v2, policy/content/bundle digests, and split-authority ID/digest), exact
candidate, split, four seeds, training policy, runtime provenance, synthetic
fixture, preprocessing state, every validation-loss record, best/restored
loss, optimizer construction, architecture, and restored model-state digest.

The model-state digest is SHA-256 over state-dict entries sorted by name. Each
entry contributes canonical tensor metadata (`name`, dtype, shape and byte
encoding marker), a newline, and contiguous CPU tensor bytes. Pickle bytes are
not used.

The result lock is SHA-256 over canonical JSON for every field except the
`integrity` object. Files are immutable canonical UTF-8 JSON with one trailing
LF. Existing output paths are rejected.

Runtime provenance records Python, PyTorch, runner version, CPU device and
deterministic-algorithm state. Runtime fields do not enter `logical_fit_id`.
The supported claim is exact replay on the same runtime. No cross-platform
bitwise learned-weight identity is claimed.

## CLI

The module exposes only:

- `validate-inner-task`: validates one selected task; performs no fit.
- `run-synthetic-inner`: runs only the approved built-in tiny fixture and
  writes a `SYNTHETIC_VALIDATION` result.
- `validate-inner-result`: validates canonical JSON, closed schema, provenance
  and integrity.

There is deliberately no dataset-path argument and no `run-canonical-inner`,
`run-task`, `run-plan`, sharding, retry, resume, or submission command.

## Authority audit

The count below treats each scientifically meaningful leaf-field definition
once; the repeated validation-history record schema is counted once rather
than once per epoch. Structural container names are not double-counted.

| Class | Leaf definitions | Sources/groups |
|---|---:|---|
| A. LOCKED_SCIENTIFIC_CONTRACT | 29 | Contract binding, fixed optimizer/training/loss/precision/class semantics, one-logit model semantics, absolute-best restoration policy |
| B. LOCKED_TASK_PLAN | 35 | Frozen plan bindings, logical-fit identity, dataset/model/fold/candidate/split bindings, candidate parameters and four materialized seeds |
| C. LOCKED_PREEXISTING_PROTOCOL | 12 | Protocol A pipeline identity and fit boundary, existing MLP construction metadata, existing stratified holdout primitive |
| D. DETERMINISTIC_EXECUTION_ENCODING | 32 | Closed schemas, terminal encoding, counts/hashes/history summaries, one-based epoch encoding, optimizer observation, integrity locks |
| E. RUNTIME_PROVENANCE_ONLY | 9 | Python/PyTorch/runner/device/determinism/repeatability and cross-platform-claim fields |
| F. SYNTHETIC_VALIDATION_ONLY | 8 | Synthetic result/execution kind and fixture identity/schema/scope fields |
| G. UNAPPROVED_SCIENTIFIC_SEMANTIC | 0 | None |
| H. UNNECESSARY_OPERATIONAL_CONTAMINATION | 0 | None |

Hard-coded constants were separately reviewed: frozen commits/digests and
policy IDs are A/B; schema/runner/result IDs and terminal vocabulary are D;
the fixture ID and execution class are F. Trainer adapter constants come from
the locked contract. The validator reconstructs task and preprocessing
identity from authoritative sources. CLI constants only narrow execution.
Tests provide evidence but are not an authority source.

## Current state

```text
SCIENTIFIC_CONTRACT = LOCKED
CANONICAL_TASK_PLAN = LOCKED
CANONICAL_INNER_RUNNER_IMPLEMENTATION = UNDER_REVIEW
REAL_DATA_ADAPTER = NOT IMPLEMENTED
BATCH_EXECUTOR = NOT IMPLEMENTED
OUTER_REFIT_MATERIALIZER = NOT IMPLEMENTED
SCIENTIFIC_EXECUTION = NOT AUTHORIZED
```

P7C.7C.1 stops at this single-fit synthetic boundary.
