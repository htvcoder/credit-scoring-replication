# Phase 7 canonical MLP scientific-contract decisions

## Purpose and authority

This decision record formalizes the six human-approved P0 decisions for the
future Phase-7 canonical MLP runner. The machine-readable source is
`configs/protocols/p7c/p7_canonical_mlp_scientific_contract.yaml`. The runner,
task manifest, timing evidence, projection, execution plan, execution RC, and
authorization remain later and separate concerns.

The contract also content-digest-binds the already-locked P7A split protocol
and Protocol A preprocessing configuration. This ensures a preprocessing change
that alters data seen by a fit cannot pass under the same contract digest.

Evidence is interpreted in this order: primary paper and authoritative source
material; accepted immutable evidence; locked project manifests and decision
records; protocol specifications; implementation; engineering/preflight
policy; inference. Paper silence is not represented as paper specification.

The approved scientific content is locked by human decision. The repository
patch that materializes it remains under review and is not yet a historical
repository freeze. The contract uses SHA-256 over canonical JSON (`sort_keys=True`, compact
separators, UTF-8, no NaN), excluding only its self-referential `lock` mapping.
Its current review-candidate digest is
`dceb064ccc61c21d1d80de8e2a48ccdf292c4c0a4ef1c34b6b40dc24001bbd5c`.
Validate it without executing a fit:

```bash
python -m creditrep.protocols.p7_canonical_mlp_contract
```

## P7-MLP-P0-01 — Canonical training regime

RMSProp is locked with candidate-provided learning rate, no scheduler, batch
size 32, and a maximum of 200 epochs. Inner candidate fits use a stratified 20%
holdout drawn only from the inner-training partition. They stop on validation
binary cross-entropy with patience 20 and minimum improvement 0.0001, then
restore the best validation-loss state. RMSProp parameters are explicit:
`alpha=0.99`, `eps=1e-8`, `momentum=0.0`, and `centered=false`.

RMSProp is paper-aligned. The remaining controls are project-specific
completions selected to make the previously feasible training path explicit,
bounded, and reproducible. Outer-test data is forbidden from training,
stopping, epoch selection, or model selection.

## P7-MLP-P0-02 — Canonical outer refit

The selected model's five inner best epochs are sorted and the middle value is
the deterministic outer epoch budget. A fresh model and fresh preprocessing are
then fit on the complete outer-training partition for exactly that many epochs.
There is no new outer-refit holdout and no outer-refit early stopping. Outer-test
evaluation occurs only after the full refit.

This is `PROJECT_SPECIFIC_CANONICAL_REFIT_POLICY`, not a procedure directly
specified by Gunnarsson et al. It was chosen to use all outer-training data
without leaking outer-test information while retaining a deterministic epoch
budget derived from inner evidence.

## P7-MLP-P0-03 — Architecture, loss, initialization, and L2

The contract preserves the existing PyTorch semantics: one output logit,
`BCEWithLogitsLoss`, sigmoid probability for class 1 (bad/default), ReLU, and
hidden blocks ordered Linear → optional BatchNorm → ReLU → Dropout. Linear
biases remain enabled and tensors remain float32.

Initialization remains the existing PyTorch module reset behavior. The contract
binds a policy identifier, references `torch.nn.Linear.reset_parameters` and
`torch.nn.BatchNorm1d.reset_parameters`, forbids initializer overrides, and
requires the future task manifest to bind the exact PyTorch version. It does not
copy framework-internal formulas into a brittle pseudo-specification.

Candidate L2 maps to RMSProp `weight_decay` over the same `model.parameters()`
collection used by the existing optimizer construction. This intentionally
preserves bias and BatchNorm-affine treatment rather than introducing new
parameter groups. These details are project-specific where the paper is silent
or ambiguous.

## P7-MLP-P0-04 — Batch normalization

The exact existing 24/48/48 candidate identities and their BN assignments
remain authoritative. BN is model-affecting metadata embedded in those locked
identities; it is not independently Cartesian-expanded in the reduced project
search. No candidate is regenerated, rebalanced, or restratified.

This is the project's explicit resolution of the unresolved source-paper
BN/count inconsistency and must be disclosed as such.

## P7-MLP-P0-05 — Scientific randomness

`COMMON_RANDOM_NUMBER_POLICY` is locked. Candidates compared within the same
inner fold share a common seed basis for model initialization, early-stop
holdout, DataLoader shuffle, and stochastic model behavior. Candidate identity
is excluded from that common basis.

Separate deterministic streams prevent model initialization from implicitly
changing shuffle identity. Actual RNG consumption may differ by architecture;
the policy is `COMMON_SEED_BASIS`, not `IDENTICAL_RNG_TRAJECTORY`. Derivation is
schedule-invariant. A fresh retry retains the same logical fit and scientific
seed bundle while receiving a new attempt identity. Existing P7A split
identities remain unchanged.

No repository-native helper currently satisfies this complete policy. The P3C
`splitting.nested.derive_seed` helper is authoritative only for locked split
identities. The P6C `derive_early_stopping_seed` includes candidate identity and
therefore cannot be reused for common comparisons. Candidate timing seeds are
operational, and `sha256_canonical` returns a digest rather than defining an
approved integer seed policy. No concrete integer derivation is currently
locked.

The future canonical task-manifest freeze, after separate review, must either
materialize every concrete per-task/per-stream integer seed or bind a reviewed
deterministic derivation algorithm together with its version and identity. The
chosen realization must be reviewed, frozen, digest-bound, schedule-invariant,
candidate-independent wherever the common comparison-fold basis requires it,
and explicit for every scientific RNG stream. The runner only consumes that
frozen realization. It has no authority to construct ad hoc seeds, use Python
`hash()`, process IDs, worker IDs, or execution order, insert candidate identity
where forbidden, or inherit hidden framework randomness.

This project-specific policy was selected to make hyperparameter comparisons
paired on their stochastic basis; multi-seed sensitivity remains downstream
robustness work.

## P7-MLP-P0-06 — Dataset aggregation

Every outer partition retains its predictions and metric record. Each
repetition metric is the arithmetic mean of its two outer-fold metric values;
each dataset metric is the arithmetic mean of its repetition metrics. Standard
deviation across repetition-level metric estimates is recorded. The estimator
denominator is deferred as a downstream reporting decision: it does not affect
runner execution or training identity but blocks scientific acceptance until
approved. Predictions are not pooled by default.

This is classified `SD_CONVENTION_NOT_PREVIOUSLY_LOCKED`. Gunnarsson does not
specify a repetition-SD denominator. The Lessmann online appendix says SD is
computed across randomized Nx2-CV runs but does not state a denominator. The
locked project metric/reporting specification is silent. The existing
`metric_validation.py` use of NumPy `ddof=0` is lower-authority,
non-publishable validation implementation and cannot supply scientific
authority.

Average ranks, Friedman/Rom tests, Bayesian comparisons, confidence intervals,
and other cross-model analyses remain downstream and outside the canonical
training runner.

## Already-locked selector and workload

P7A's single ROC-AUC selector remains locked. Lessmann's metric-specific
selection is a benchmark-comparability disclosure, not authority to change the
project selector. The accepted P5C nested-CV specification already locks valid
candidates to arithmetic mean inner score, then deterministic ranking by score,
canonical parameter JSON, and candidate index. Non-finite candidates are
excluded when a valid candidate remains, and all-invalid candidate sets fail.
Score ordering is exact with no approximate tolerance. The current
`model_validation.py` implementation matches this rule with
`(-mean_score, canonical_json(parameters), index)`. Candidate counts remain
MLP-1=24, MLP-3=48, and MLP-5=48.
The bound workload shape is 90 outer partitions, 54,000 inner logical fits, 270
outer refits, and 54,270 total logical fits.

## Metrics, retry, acceptance, and publication

Paper-core metrics are ROC-AUC, Brier score, partial Gini at paper context
`b=0.4`, and EMP. Log-loss, accuracy, precision, recall, F1, and confusion
matrix are project additions. Numeric EMP remains unsupported and null because
the required economic inputs are absent. The exact partial-Gini formula remains
`PENDING_POSTPROCESSING_FORMULA_LOCK`; immutable outer predictions allow runner
work to proceed, but partial-Gini scientific acceptance remains blocked.

Retry means `FRESH_RETRY_FROM_LOGICAL_FIT_BOUNDARY`, never continuation of a
partial model, optimizer, or epoch. Canonical mid-fit resume remains unproven.
Specific retryable failure categories belong to a future typed operational
policy and are deliberately absent from the scientific contract.
Operational completion is distinct from artifact validation, scientific
coverage, human scientific acceptance, and publication approval. No smoke,
feasibility, timing, or preflight artifact becomes scientific evidence merely
because it completed.

## Historical evidence and future execution RC

Prior accepted inner/outer timing remains historically valid but is not
directly applicable where RMSProp, seed, or full-refit semantics changed. New
accepted timing is required before a new projection. Existing overhead evidence
is reusable only after event-envelope compatibility validation. The historical
combined projection and schema-2 plan remain valid historical evidence but are
not applicable to the future runner. The B2f control architecture remains
reusable, with future schemas required to bind the scientific contract, task
manifest, and runner identities.

Git SHA `c3e1ce32113d7bccd3653a6b65499ef917656c32` is the
`VALIDATED_PRE_RUNNER_EXECUTION_RC`. It is not the future final execution RC.
That RC must be refrozen only after the contract, task manifest, runner,
deterministic tests, tiny synthetic integration, Linux regression, new
timing/projection compatibility work, and real-artifact zero-compute rehearsal
have passed.

## Non-scientific CPU execution intent

CPU is the preferred operational default. Planning may target machines broadly
equivalent to the validated training-server class (approximately 4 vCPU and 16
GB RAM) and, if needed, static horizontal sharding across up to ten equivalent
CPU VMs. This is operational context only and is not part of the scientific
contract or digest.

The intended future shape is immutable task manifest → deterministic
outer-partition shards → independent identical CPU VMs → validated artifacts →
central aggregation. Scientific task identity must not depend on the executing
VM. No distributed PyTorch, Ray, Spark, Kubernetes, or parameter-server design
is intended. GPU remains a fallback only after accepted post-runner CPU timing
shows an economic/deadline need.

No runner, scheduler, dispatcher, task manifest, timing run, projection,
execution plan, authorization, or submission is created by this decision step.

## Materialized-field authority audit

Every scalar/list-item leaf in the machine-readable contract is recursively
covered by the focused authority-classification test. Classification A denotes
human-approved P0 content; B denotes already-locked protocol; C denotes
deterministic schema/provenance encoding; and D denotes disclosure only. The
corrected contract leaf counts are A=71, B=95, C=40, D=14, E=0, and F=0.
Tests are coverage guards only; the decision record and bound protocols remain
the authority.

The correction removed the unapproved SHA-to-integer derivation, `ddof=0`,
copied initializer formulas, terminal-outcome labels, and retry-category
examples. It restored the already-authoritative P5C tie-break and assigns future
scientific seed realization exclusively to a separately reviewed canonical
task-manifest freeze. The SD denominator and partial-Gini formula remain
downstream postprocessing pending items.
