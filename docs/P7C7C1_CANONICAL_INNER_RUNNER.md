# P7C.7C.1 canonical single-inner runner

Status: the P7C.7C.1 downstream authority rebind is repository-frozen. The
P7C.7C.3A separate inner-validation scoring boundary is repository-frozen at
`28108ac4221b9ece1efb868d5b5b880181278c3e`, independently audited, and
Windows/Linux certified. This component remains a synthetic-validation boundary, not a production or
scientific execution boundary. Canonical scientific execution is unauthorized.

## Architecture and safety boundary

```text
FROZEN TASK PLAN
  -> VALIDATED INNER TASK
  -> IN-MEMORY SYNTHETIC PARTITION
  -> ROLE-BOUND SYNTHETIC INNER MEMBERSHIP
       -> INNER TRAIN
            -> GRADIENT TRAINING
            -> EARLY-STOPPING HOLDOUT
       -> INNER-VALIDATION SCORING
  -> SINGLE-INNER RUNNER
  -> SYNTHETIC_VALIDATION RESULT
```

`creditrep.experiments.p7_canonical_inner_runner` validates a single
`INNER_LOGICAL_FIT` against the repository-frozen P7C.7B.2 v2 sources at
`c4b1579c513152895cfea1b7fc67a0b871c816e9`. It consumes the four
already materialized seeds and never derives a scientific seed. Its execution
API accepts only a typed `SyntheticPartition` with the approved built-in tiny
fixture identity and a role-bound `SyntheticInnerMembership`. The membership
binds exact inner-train and inner-validation arrays to the validated logical
split coordinate with domain-separated digests; it is synthetic evidence and
does not claim to be canonical M2 evidence. The module has no dataset resolver,
dataset path option, production split loader, batch loop, sharding, retry/resume,
candidate aggregator/ranker, outer-refit materializer, submitter, or
authorization mechanism.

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
| Existing Protocol A pipeline | Split first; fit one pipeline only on gradient-training rows; transform gradient, holdout, and separate inner-validation scoring rows with that fitted state | REUSED_AS_IS |
| Historical early-stop helper tied patience-best and restored-best state | Track min-delta patience reference separately from the absolute minimum state; restore the absolute minimum | ADAPTED_TO_CANONICAL_CONTRACT |
| Existing L2 convention | Pass candidate `l2` as RMSProp `weight_decay` over the single `model.parameters()` collection | REUSED_AS_IS |
| Existing epoch counters could be read ambiguously | Emit only `best_epoch_number_1_based` | ADAPTED_TO_CANONICAL_CONTRACT |
| Historical outer-fold aggregation/ranking/refit behavior | Outside this inner-only component; 3A emits only one typed inner-fold ROC-AUC score | HISTORICAL_ONLY_NOT_USED |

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
- Only after restoration, exact synthetic inner-validation rows are scored in
  `eval()`/`no_grad()` mode using sigmoid probability for class 1. Candidate
  scoring is typed ROC-AUC with direction `maximize`; it does not affect model
  state, optimizer updates, early stopping, or best-epoch selection.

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
Gradient-training, early-stopping, and separate inner-validation scoring rows
are transformed through that one already-fitted state. Inner-validation rows
never affect fitted preprocessing state. The result records fitted row count,
output feature count, metadata digest, explicit fit role, and domain-separated
membership counts/digests for all five roles. The execution context has no
outer-test member.

## Separate candidate-scoring boundary

Early-stopping BCE and candidate-selection ROC-AUC are structurally distinct.
The deterministic 20% holdout is derived only from exact synthetic inner train;
its complement supplies optimizer updates and its BCE controls stopping. Exact
synthetic inner validation is disjoint from both subsets. After best-state
restoration, the runner records ordered scoring rows, class-1 probabilities,
target/probability digests, typed ROC-AUC, and identical pre/post-scoring model
state digests. No five-fold aggregation, candidate ranking, selection, outer
refit, real-data loading, or canonical membership execution is implemented.

## Result integrity

The result uses a closed schema. It binds the frozen task and plan (commit,
schema v2, policy/content/bundle digests, and split-authority ID/digest), exact
candidate, split, four seeds, training policy, runtime provenance, synthetic
fixture, role-bound synthetic memberships, preprocessing state, every
  early-stopping validation-loss record, best/restored loss, optimizer
  construction, architecture, restored model-state digest, ordered scoring
predictions, and typed inner-validation ROC-AUC.

Schema-v2 validation does not trust a re-signed result's model-dependent
fields merely because their internal digests agree. It re-executes the trusted,
deterministic synthetic logical fit from the frozen task, fixture, membership,
and seeds, then requires the supplied non-integrity payload to equal that
authoritative reconstruction. This remains synthetic engineering validation,
not canonical M2 evidence or scientific execution.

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

| Class | Sources/groups |
|---|---|
| A. LOCKED_SCIENTIFIC_CONTRACT | Contract binding, fixed optimizer/training/loss/precision/class semantics, one-logit model semantics, absolute-best restoration, ROC-AUC selector |
| B. LOCKED_TASK_PLAN | Frozen plan bindings, logical-fit identity, dataset/model/fold/candidate/split bindings, candidate parameters and four materialized seeds |
| C. LOCKED_PREEXISTING_PROTOCOL | Protocol A gradient-only fit boundary, existing MLP construction metadata, stratified holdout primitive, typed ROC-AUC helper |
| D. DETERMINISTIC_EXECUTION_ENCODING | Closed schema v2, role-bound counts/digests, target/probability records and digests, history summaries, optimizer observation, integrity locks |
| E. RUNTIME_PROVENANCE_ONLY | Python/PyTorch/runner/device/determinism/repeatability and cross-platform-claim fields |
| F. SYNTHETIC_VALIDATION_ONLY | Synthetic result/execution kind, fixture identity, membership source and non-publishable scope fields |
| G. UNAPPROVED_SCIENTIFIC_SEMANTIC | None |
| H. UNNECESSARY_OPERATIONAL_CONTAMINATION | None |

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
P7C7C1_AUTHORITY_REBIND = REPOSITORY_FROZEN
P7C7C3A_SCORING_BOUNDARY = REPOSITORY_FROZEN_SYNTHETIC_ONLY
REAL_DATA_ADAPTER = NOT IMPLEMENTED
SYNTHETIC_BATCH_EXECUTOR = IMPLEMENTED_SYNTHETIC_ONLY
OUTER_REFIT_MATERIALIZER = NOT IMPLEMENTED
SCIENTIFIC_EXECUTION = NOT AUTHORIZED
```

P7C.7C.3A stops at this single-fit synthetic scoring boundary.
