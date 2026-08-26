# P7C.7B.2 canonical split authority refreeze

## Status and safety boundary

`P7_CANONICAL_SPLIT_AUTHORITY_V1` and canonical task-plan v2 are repository-frozen at `c4b1579c513152895cfea1b7fc67a0b871c816e9`. This milestone freezes membership authority and regenerates a zero-compute plan only. It generated no canonical P3C membership, loaded no dataset rows, constructed no model, ran no optimizer or fit, created no executable outer refit, and granted no execution authority.

The provenance chain is:

```text
P3C implementation
  -> P7 split-authority gap audit
  -> P7_CANONICAL_SPLIT_AUTHORITY_V1
  -> refrozen zero-compute canonical task plan v2
  -> future canonical P3C materialization
```

## Authority audits

The initial audit was completed before implementation. `PROPOSED_NEW_AUTHORITY_FIELD` is the resolution applied by this milestone, not the pre-audit state. A focused pre-Linux runtime audit then corrected the initial exact-version over-binding without changing loader, split, seed, source, target, or model semantics.

| Membership-affecting input | Pre-audit classification | Resolution |
| --- | --- | --- |
| Dataset IDs and ordered six-dataset scope | `ALREADY_LOCKED` | Reuse exact `AC, GC, HMEQ, TH02, TC, GMC` order. |
| Dataset source file identity | `REFERENCE_ONLY_NOT_DIGEST_BOUND` | Bind repository-relative active file and a stable source ID per dataset. |
| Dataset source SHA-256 | `REFERENCE_ONLY_NOT_DIGEST_BOUND` | Bind existing verified uppercase SHA-256 from `data/checksums-sha256.csv`. |
| Dataset registry identity | `MISSING` | Bind a closed canonical semantic projection and per-dataset projection digest. |
| Target column and target mapping | `REFERENCE_ONLY_NOT_DIGEST_BOUND` | Bind exact values from `data/datasets.yaml`. |
| Ignored and identifier columns | `REFERENCE_ONLY_NOT_DIGEST_BOUND` | Bind exact ordered lists from the registry. |
| Missing-value and reader configuration | `REFERENCE_ONLY_NOT_DIGEST_BOUND` | Bind exact parser inputs from the registry. |
| Loader implementation/version | `REFERENCE_ONLY_NOT_DIGEST_BOUND` | Bind `P7_CANONICAL_DATASET_LOADER_V1`, its semantic contract, path and source digest. |
| Row ordering | `AMBIGUOUS` | Preserve parser emission/source-record order; forbid sort, filter and deduplication. |
| Positional index / `.iloc` | `ALREADY_LOCKED` in P3C but absent from P7 task identity | Bind zero-based non-negative ordered row positions consumed only with `pandas.iloc`. |
| Outer strategy, folds, repeat counts and root seed | `ALREADY_LOCKED` | Reuse repeated stratified 2-fold, dataset-specific repeats and seed 42. |
| Outer shuffle | `IMPLEMENTATION_DEFAULT` | Bind `true`; historical evidence is consistent and non-contradictory. |
| Inner strategy and fold count | `ALREADY_LOCKED` | Reuse stratified 5-fold within the corresponding outer training partition. |
| Inner shuffle | `IMPLEMENTATION_DEFAULT` | Bind `true`; historical evidence is consistent and non-contradictory. |
| Split-seed derivation | `REFERENCE_ONLY_NOT_DIGEST_BOUND` | Bind exact legacy-compatible `P7_CANONICAL_SPLIT_SEED_V1` with domains and golden vectors. |
| Split algorithm implementation | `IMPLEMENTATION_DEFAULT` | Bind `P7_CANONICAL_STRATIFIED_ROUND_ROBIN_V1`, semantic rules, path and source digest. |
| Canonical integer/member ordering | `MISSING` | Bind integer positions, sorted class order, round-robin assignment and ascending outputs/complements. |
| Runtime/version requirements | `AMBIGUOUS` | Freeze CPython 3.11 RNG semantics with conformance vectors; record exact interpreter/parser package versions in a separately locked designated Linux materialization provenance object, excluded from scientific identity. |
| Split-authority digest in task identity | `MISSING` | Bind authority ID/digest in policy, manifest, each split binding and all logical identities. |

No contradictory evidence was found, so the minimal refreeze could proceed without changing unrelated scientific semantics.

## Dataset, loader, and row-order authority

The machine-readable authority is `configs/protocols/p7c/p7_canonical_split_authority.yaml`, schema 1. Its SHA-256 canonical-JSON **scientific authority** digest is `2be47069bbca75b3cb87c2cc5069479e317c1e72e3971c941b9af74cb004a87a`. The digest excludes the top-level `lock` and `designated_materialization_environment`; the latter has its own provenance lock `9d25414af6c6be21a621bd7a5c85d3b4bba687009e9009aa5e8f8beb2988006b`. Thus incidental host/path data and exact materialization package versions are not scientific identity, while both authority objects remain tamper-evident.

| Dataset | Active source | Source SHA-256 | Target mapping | Registry semantic SHA-256 |
| --- | --- | --- | --- | --- |
| AC | `data/raw/ac/australian.dat` | `3ABE5AF151AFA50B999A9BA21CBC884E80D80A4050B716CF88B34A2E6ECB731C` | `target: 0->0, 1->1` | `77b4696eefd9b0ae41504688fe83f1715910162f4eb9feb76a47d52f6662d176` |
| GC | `data/raw/gc/german.data` | `B21F3D81DB8071257D5FF1DEAEBA1FD4303B62712E6FCC9715C7A86202CB5871` | `target: 1->0, 2->1` | `5e6a210d1e679236f34e99409f5d2fa972bb3e41c5573690ea86bbf3dffeba55` |
| HMEQ | `data/raw/hmeq/hmeq_full.csv` | `DFDBC2B7CDF728A15B53E323CDE6127995715DFA6B178BD3C1E3D9916D0367AA` | `BAD: 0->0, 1->1` | `b2b5d63d222ffb903e84efe8dbabd5ceaae6eab4bc3ff156d15f949eb6956254` |
| TH02 | `data/processed/th02/th02.csv` | `C9CB96394DDE17CF82C3ABC5D8FFE465DC1F68CE442D680E868A7B9224AD59B7` | `BAD: 0->0, 1->1` | `90554ce870c7dadf69b5c5cbbd3295e85a967cccfb8dbfbc15a2a0cc651390d8` |
| TC | `data/raw/tc/default of credit card clients.xls` | `30C6BE3ABD8DCFD3E6096C828BAD8C2F011238620F5369220BD60CFC82700933` | `default payment next month: 0->0, 1->1`; remove `ID` | `94770271be63f1b3398bfebc23fabf0d66517e715507bf2dfd57432b79e4b32b` |
| GMC | `data/raw/gmc/cs-training.csv` | `1BD46DA486A5708C58C7B01A034FAE2A13B327F6F7B62EA7BA4FE3B5824B24AC` | `SeriousDlqin2yrs: 0->0, 1->1`; remove `Unnamed: 0` | `74cf451547fc092b90e794b37668fdd303c1bca9e4d5d66d85fe4ac5192c3283` |

The loader binding is `P7_CANONICAL_DATASET_LOADER_V1`, source `src/creditrep/datasets/loader.py`, SHA-256 `D6D11924444F5A4494BFC39286334985BF6E9C6F7AF5BF42378C1F5D367E2E2C`. It reads verified regular-file bytes without symlink traversal, applies the exact per-dataset parser mapping, normalizes the target through the exact mapping to `int8`, removes target/identifier/ignored columns, and preserves all remaining column and parser-emission row order. Canonical split members are zero-based integer positions into that ordered frame and must be consumed with `.iloc`; label lookup, sorting, filtering and deduplication are forbidden.

## CV, seed, algorithm, and environment authority

Outer CV is `repeated_stratified_2fold`, two folds, seed 42, `shuffle=true`, with repeats AC=10, GC=10, HMEQ=5, TH02=10, TC=5 and GMC=5. Inner CV is stratified 5-fold over only the corresponding outer training positions with `shuffle=true`.

The explicit shuffle value follows the P3C implementation and documentation, the reduced P3C validation configuration, and P5/P6 assumptions; all consistently use `true`. No contrary intended value was found.

`P7_CANONICAL_SPLIT_SEED_V1` serializes this exact mapping as sorted-key, compact, NaN-forbidden UTF-8 canonical JSON:

```text
base_seed, inner_fold_index, outer_fold_index, repeat_index, stage
```

Allowed stage domains are `outer`, `outer_fold`, `inner`, and `inner_fold`. The dataset ID validates coordinate bounds but is deliberately absent from the payload to preserve exact P3C behavior. The seed is the first 16 SHA-256 hex digits interpreted base 16, modulo 2,147,483,647. Golden vectors are:

| Dataset / coordinates | Payload SHA-256 | Seed |
| --- | --- | ---: |
| AC / outer / r0 f0 | `68717c96783d6540053b7e2a91398226f3dc9e13dc65105ae5e007d3925acef3` | 1226858094 |
| GC / outer / r3 f0 | `b5c031c11badd871adefe32ee4f2c16ff9eae3c41ebc96684716f1148f872a5d` | 120470518 |
| HMEQ / inner / r2 f1 | `0a3eaf496e41633ac002e4846ca1083be81d8475a13c13780e4b398c2bcc0a9d` | 46055885 |
| TH02 / outer_fold / r9 f1 | `3446eb171bf0a1b923b7986887b3a3fdd70fb8b5c6aff486fde79b79f5955ba2` | 75397096 |
| TC / inner_fold / r4 f0 i3 | `4f3ffacfa169eceb16b0c0bddcac1a4c36235d29c122ff590ef31fede6897b0b` | 1072292491 |
| GMC / inner_fold / r1 f1 i4 | `11b508b96f31e67791b72f6ef040969d1a041c3799f7f7e3d52873009d202d77` | 312211434 |

`P7_CANONICAL_STRATIFIED_ROUND_ROBIN_V1` binds the implementation source digest `E4DEAEF46135022C47161CA5E13ECBFAEF6651864FFD2EB94759BEB69A359039` and its portable semantics: positions start ascending, binary classes are processed as 0 then 1, one `random.Random(seed)` instance is shared across class shuffles, each shuffled class is assigned by offset modulo fold count, and all emitted members/complements are ascending positions. Three synthetic, non-P3C shuffle conformance vectors are also authority-bound and must pass before materialization.

The scientific runtime authority is the CPython 3.11 `random.seed(version=2)`/MT19937/shuffle contract, not an incidental patch release. CPython 3.11.0 was selected only because it was the audited developer-host interpreter; the pre-Linux audit found no scientific rationale for elevating that patch release into identity. The designated Phase-7 Linux materialization provenance is CPython 3.11.15, pandas 3.0.3 and xlrd 2.0.2; PyYAML 6.0.3 is recorded as validation tooling. Exact designated versions are checked when requested for materialization provenance but do not alter the scientific authority digest. OS identity and paths are not scientific identity. Cross-platform results require exact membership and scientific-authority-digest comparison before acceptance.

## Task-plan refreeze and downstream status

The MLP scientific-contract digest remains unchanged at `dceb064ccc61c21d1d80de8e2a48ccdf292c4c0a4ef1c34b6b40dc24001bbd5c`. Model families, 24/48/48 candidate matrix, parameters, loss/optimizer/L2, class convention, early stopping, selection, refit epoch policy and common-random-number training streams are unchanged.

Task-plan policy v2 has full policy digest `6f209b9dfa6271f0b364221c86b2e39c960ba261e135d93d1bf1033ff9d43464` and scientific-policy digest `7efd4eea4cd1094ee5b480658f572177598c959026ce61c1c6fea0b2504c48e6`. A deterministic temporary regeneration produced scientific-content digest `9cd45ae8873d643835186ddca05e8ca978e2de174a44bb82098c579f6a53bbf8` and bundle digest `8abff2c2947569372190e5dc673e70c8e6e5619ca7be095d0bb41b61d51a5599`. It contains 90 outer partitions, 54,000 inner logical fits, 270 deferred outer-refit slots and zero executable outer refits. All 54,000 logical-fit IDs change from the prior P7C.7B.2 draft because the scientific-policy digest and new split-authority ID/digest are scientific identity fields; all candidate/model fields and all 54,000 training seed bundles are unchanged. Future changes to only the separately locked designated-environment provenance do not change task identities, scientific content, or bundle digest.

The commit `9dfd7249b5e937564d38f9511ed89048ea833fae` plan (`c9cce396...`, bundle `5e2d5c91...`) remains `VALIDATED_PRE_SPLIT_AUTHORITY_TASK_PLAN`. It is valid historical evidence, not invalid or corrupted.

P7C.7C.1 and P7C.7C.2 are rebound to this frozen v2 task-plan/split authority through one task-plan binding path and repository-frozen at `c7c3e9007b82e3c6f50258e1e9afeee3b2360fde`; they reject the P7C.7B.1 historical bundle. The rebind changes neither synthetic training nor batch semantics, and grants no execution authority. The following downstream-status snapshot is historical to this refreeze: P7C.7C.2A-R was under review with synthetic evidence only, canonical membership had not yet been materialized, and P7C.7C.3 was blocked pending materialization, a separate P3C inner-validation scoring boundary, and a real-data adapter. Current status is maintained in `website/content/progress.yaml`.

No persistent generated plan is checked into this patch. Regeneration is deterministic through the existing task-plan CLI and remains zero-compute.
