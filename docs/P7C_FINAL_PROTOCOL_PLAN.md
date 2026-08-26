# P7C.1 — Inventory và kế hoạch final scientific protocol

## Mục tiêu, phạm vi và scientific boundary

P7C.1 lập inventory, readiness matrix và decision register cho P7C; không chạy training, nested CV, candidate selection, ranking, outer refit hoặc tạo metric khoa học. Nguồn máy đọc được là `configs/protocols/p7c/p7c_protocol_inventory.yaml`. P7A giữ protocol sáu dataset, repeated stratified two-fold outer CV (90 outer partitions), five-fold inner CV và seed 42; P7B chỉ khóa CART-A qua decision record, không cung cấp kết quả khoa học.

## Readiness và budget worksheet

| Model | Vai trò | Search space hiện có | Final status | Count | Backend | Bằng chứng/blocker | Checkpoint |
| --- | --- | --- | --- | ---: | --- | --- | --- |
| Logistic Regression | replication baseline | Paper: không tuning | Chưa có final contract | 1 | CPU | Cần ghi contract baseline | P7C.7 |
| CART | replication baseline | CART-A depth 3/5/7/9 × leaf .005/.01/.02 | Locked | 12 | CPU | P7B decision + final manifest | P7C.7 |
| Random Forest | replication baseline | Full P7A/Table-2 reference grid | Locked | 30 | CPU | P7C.2.2 validated; DR-P7C-01 approved | P7C.7 |
| XGBoost | replication baseline | Full P7A/Table-2 reference grid | Locked | 108 | CPU/GPU | P7C.2.2 validated; DR-P7C-02 approved | P7C.7 |
| MLP-1 | replication baseline | Balanced reduced deterministic subset | Scientific contract, P7C.7B.2 task plan, downstream rebind, and membership binding repository-frozen; M2 membership evidence binding-accepted; scientific execution unauthorized | 24 | CPU operational intent | DR-P7C-03 + P7C.7A lock + P7C.7B.2 freeze + accepted membership binding | P7C.7 |
| MLP-3 | replication baseline | Balanced reduced deterministic subset | Scientific contract, P7C.7B.2 task plan, downstream rebind, and membership binding repository-frozen; M2 membership evidence binding-accepted; scientific execution unauthorized | 48 | CPU operational intent | DR-P7C-03 + P7C.7A lock + P7C.7B.2 freeze + accepted membership binding | P7C.7 |
| MLP-5 | replication baseline | Balanced reduced deterministic subset | Scientific contract, P7C.7B.2 task plan, downstream rebind, and membership binding repository-frozen; M2 membership evidence binding-accepted; scientific execution unauthorized | 48 | CPU operational intent | DR-P7C-04 + P7C.7A lock + P7C.7B.2 freeze + accepted membership binding | P7C.7 |
| CatBoost | main-results extension | Chưa có grid | Decision pending | TBD | CPU/GPU | Protocol A/B, grid, budget | P7C.4 |
| TabNet | main-results extension | Chưa có grid | Feasibility required | TBD | GPU khuyến nghị | GPU + protocol + grid | P7C.5 |
| FT-Transformer | optional extension | Chưa có grid | Feasibility required | TBD | GPU khuyến nghị | Scope approval + GPU + grid | P7C.6 |

`candidate_count` của RF/XGBoost/MLP là số tham chiếu từ Table 2, không phải final locked budget. Với model tuning, inner fits = candidate count × 5 × outer partitions; outer refits = outer partitions. CART đã có 5,400 inner fits và 90 refits. Các thời gian chỉ là số đo engineering CART hoặc ngoại suy đã gắn caveat; không có benchmark đủ để báo thời gian chính xác cho model khác.

## Checkpoint plan

| Checkpoint | Nội dung/output | Entry → exit/validation | Có feasibility training? |
| --- | --- | --- | --- |
| P7C.1 | Inventory, validator, readiness matrix, decision register | P7B closed → inventory validated, docs/status/build pass | Không |
| P7C.2 | RF/XGBoost decision records và final manifests | Completed: full grids/provenance locked and protocol tests pass | P7C.2.2 pilot đã completed/validated; không phải scientific execution |
| P7C.3 | MLP-1/3/5 feasibility closeout | **Completed — canonical feasibility pilot accepted:** `vm-run-003` 60/60 completed, validator PASS, CPU/memory/stability PASS; final scope/budget/backend chưa khóa | Engineering feasibility non-publishable; không dùng predictive metric để loại MLP-5 hoặc giảm grid |
| P7C.4 | Model decision and compute-planning track | **In progress:** P7C.4A completed, P7C.4B blocked awaiting human approval; CatBoost decision remains open | Không chạy benchmark; không có scientific result hay quyết định backend |
| P7C.4A | MLP search strategy và compute benchmark plan | **Completed — benchmark plan ready for human review:** decision study, ba proposed budget, threshold định lượng và benchmark matrix đã được kiểm tra | DR-P7C-03/04 và final manifest vẫn mở; không chạy benchmark |
| P7C.4B | Approval-to-execution handoff | **In progress:** P7C.4B.1 harness/readiness đang triển khai theo partition contract đã được human phê duyệt; P7C.4B.2 vẫn blocked canonical execution | DR-P7C-03/04 và final manifest vẫn mở |
| P7C.4B.1 | MLP compute benchmark harness and readiness validation | **In progress:** plan expansion/validation đã bắt đầu; chưa hoàn tất execution, resume, artifact validation và smoke acceptance | Không chạy canonical benchmark |
| P7C.4B.2 | Canonical benchmark execution | **Blocked:** chỉ mở sau P7C.4B.1 acceptance và operator command được review | Không phải scientific result |
| P7C.5 | TabNet feasibility/final decision | P7C.1 → GPU evidence + bounded protocol decision | Có thể, nhưng non-publishable pilot riêng |
| P7C.6 | FT-Transformer extension decision | P7C.1 → scope/GPU/budget decision | Có thể, nhưng non-publishable pilot riêng |
| P7C.7 | Unified final manifest and readiness gate | P7C.2–.6 decisions resolved/deferred explicitly → all references/hashes/tests pass | Không; đây là gate trước execution |
| P7C.7A | Canonical MLP scientific-decision formalization | **Completed:** scientific contract repository-locked at Git `99f907f...`, digest `dceb064...` | Không |
| P7C.7B.1 | Historical pre-split-authority task plan | **Completed historical evidence:** retained as `VALIDATED_PRE_SPLIT_AUTHORITY_TASK_PLAN`; not accepted by current execution paths | Không |
| P7C.7B.2 | Canonical split authority and task-plan v2 refreeze | **Completed:** repository-frozen at `c4b1579c513152895cfea1b7fc67a0b871c816e9`; no canonical memberships or model execution | Không |
| P7C.7C.2A-R | Materialized membership-evidence binding adaptation | **Repository-frozen:** binding implementation remains frozen at `0cc3920833327486407f3a51755d56c43a950590`; M2 replay validated and binding was accepted | Không |
| P7C.7C.2A-M0 | Pre-materialization gate | **Repository-frozen:** `426b01347e1749ab98caa455446f36f0d6a95aed`; designated-Linux preflight `READY`, which is not materialization or execution authorization | Không |
| P7C.7C.2A-M1 | Canonical membership-only materializer | **Repository-frozen:** `3227861d6f58fb23d090e98f71b71bff8b38bb6b` | Không |
| P7C.7C.2A-M2 | Canonical membership evidence | **Materialized / validated / binding-accepted:** membership-only evidence at the designated training-server control/evidence location; no scientific execution authority | Không |
| P7C.7C.3A | Separate inner-validation scoring boundary | **Completed / repository-frozen:** `28108ac4221b9ece1efb868d5b5b880181278c3e`; independently audited and Windows/Linux certified; engineering/synthetic boundary only | Không |
| P7C.7C.3B0 | Real-data adapter contract and readiness | **Completed / contract-frozen:** `ec8d6d078b6d0ac7c19554d9be7447cbd88ba963`; Linux certified, `READY_FOR_3B_IMPLEMENTATION` | Không |
| P7C.7C.3B | Real-data adapter implementation | **Next engineering milestone** | Không |
| P7C.7C.3 | Real-data execution boundary | **Blocked:** requires P7C.7C.3B, production/batch validation, execution planning/RC refreeze, validated outer-refit prerequisites, and explicit scientific execution authorization | Không |

P7C.2 được triển khai theo ba sub-checkpoint: P7C.2.1 hoàn tất immutable 60-fit plan và execution harness; P7C.2.2 đã completed và artifact validation pass với 60/60 fits; P7C.2.3 đã hoàn tất analysis/decision record. Theo approval `user_task_instruction`, DR-P7C-01/02 khóa full P7A/Table-2 grids cho RF/XGBoost trong `configs/protocols/p7c/p7c_rf_xgboost_final_manifest.yaml`. Việc hoàn tất P7C.2 không làm full scientific execution ready.

P7C.3 đã closeout theo Branch B: `vm-run-003` là canonical accepted evidence; `vm-run-001` historical/non-canonical và `vm-run-002` historical invalid không được dùng cho projection hay kết luận khoa học. Kế hoạch feasibility bất biến không phải final search-space/budget manifest; evidence xác nhận CPU/memory/stability, không cho phép ranking, loại MLP-5 hoặc giảm grid hậu nghiệm. GPU không bắt buộc cho correctness/feasibility, nhưng backend/budget tối ưu thời gian còn chờ workload projection và phê duyệt.

P7C.4 overall vẫn in progress. P7C.4B.2a đã khóa proposed scientific scope tại `configs/protocols/p7c/p7c4b2a_mlp_scientific_manifest.yaml`: DR-P7C-03 chọn balanced subset 24/48/48 và DR-P7C-04 giữ MLP-5. Đây là reduced deterministic subset, không equivalent exhaustive Table-2 search. P7C.4B.2b executable bounded-preflight harness đã sẵn sàng và được fixture-validate, nhưng target compute feasibility, canonical mode, runtime/cost và canonical execution vẫn pending/NO-GO; phải thu thập target single-VM preflight trước mọi quyết định execution/GPU/multi-VM.

P7C.7A scientific contract đã repository-lock tại Git `99f907f0a5a8e22daa848396ea7c34799d4d4ecf`, digest `dceb064ccc61c21d1d80de8e2a48ccdf292c4c0a4ef1c34b6b40dc24001bbd5c`. P7C.7B.1 được giữ nguyên như historical `VALIDATED_PRE_SPLIT_AUTHORITY_TASK_PLAN`; P7C.7B.2 task-plan v2 đã repository-freeze tại `c4b1579c513152895cfea1b7fc67a0b871c816e9`. Downstream rebind P7C.7C.1/P7C.7C.2, P7C.7C.2A-R và M0 đã repository-freeze; M1 repository-freeze tại `3227861d6f58fb23d090e98f71b71bff8b38bb6b`. M2 canonical P3C membership evidence đã materialized, post-validated và binding-accepted dưới membership-only authorization. Real rows chỉ được parse cho membership derivation; preprocessing, model scientific execution, prediction và metric không xảy ra. Outer refits vẫn có 270 deferred slot, 0 executable, và không có canonical scientific execution authorization.

P7C.7 chỉ có thể tuyên bố full protocol ready sau khi P7C.7C.3B real-data model adapter được hoàn thành, production/batch execution được validate, rồi execution planning/projection compatibility work và execution-RC refreeze đều pass, sau đó mới có explicit canonical scientific execution authorization. P7C.7C.3A đã repository-frozen và P7C.7C.3B0 đã contract-frozen, nhưng membership evidence acceptance và `READY_FOR_3B_IMPLEMENTATION` không làm full scientific execution ready.

## Current P7C.7 authority note

This historical P7C.1 planning snapshot is superseded for P7C.7 by repository-frozen P7C.7B.2 split authority and zero-compute task-plan v2 at `c4b1579c513152895cfea1b7fc67a0b871c816e9`. M0 is repository-frozen at `426b01347e1749ab98caa455446f36f0d6a95aed`; M1 is repository-frozen at `3227861d6f58fb23d090e98f71b71bff8b38bb6b`. Canonical memberships are materialized, validated, and binding-accepted. P7C.7C.3A is repository-frozen and P7C.7C.3B0 is contract-frozen; P7C.7C.3B real-data adapter implementation remains pending and canonical scientific execution remains unauthorized.

## Decision register

| ID | Quyết định | Trạng thái | Evidence cần có | Checkpoint | Blocking | Hệ quả/artifact |
| --- | --- | --- | --- | --- | --- | --- |
| DR-P7C-01 | RF final grid/budget | Resolved | Full P7A/Table-2 grid, validated CPU pilot, user-task approval | .2 | Không | Shared RF/XGB manifest/record |
| DR-P7C-02 | XGBoost final grid/budget | Resolved | Full P7A/Table-2 grid, validated CPU pilot, user-task approval | .2 | Không | Shared RF/XGB manifest/record |
| DR-P7C-03 | Final MLP-1/3 candidate budget and search strategy | Resolved — balanced/recommended | 24 MLP-1 + 48 MLP-3 deterministic candidates, seed 42, no metric input | .4B.2a | Compute only | Digest-locked MLP manifest/record |
| DR-P7C-04 | MLP-5 core-scope inclusion decision | Resolved — included | 48 deterministic MLP-5 candidates, no predictive exclusion | .4B.2a | Compute only | Digest-locked MLP manifest/record |
| DR-P7C-05 | CatBoost grid and Protocol A/B | Open | Extension scope, native-preprocessing decision | .4 | Có cho extension | Manifest/record |
| DR-P7C-06 | TabNet grid/GPU feasibility | Open | GPU feasibility pilot and budget | .5 | Có cho extension | Manifest/record |
| DR-P7C-07 | FT-Transformer scope | User approval required | Extension-only vs main scope, GPU budget | .6 | Không cho core | Decision record |
| DR-P7C-08 | Unified seed policy | V1 realization repository-frozen through P7C.7B.2 | COMMON_SEED_BASIS plus `P7_CANONICAL_COMMON_SEED_V1`; candidate excluded, four explicit inner streams, task-plan digest binding; runner consumes only | .7B.2 | Có cho task plan | Frozen v2 task-plan policy/downstream rebind and binding-accepted M2 membership evidence |
| DR-P7C-09 | Concurrency, retry/failure, retention | Open | Operational resource and provenance policy | .7 | Có | Unified manifest |
| DR-P7C-10 | Change to locked manifest | Open | New decision record, compatibility/provenance impact | .7 | Có | Superseding manifest |

Rủi ro chính: C4.5-to-CART deviation; HMEQ provenance caveat; unmeasured compute/GPU; MLP/deep-model seed variance; và Protocol A/B không được trộn. Các lựa chọn DR-P7C-04, DR-P7C-07, thu hẹp paper grids hoặc thay CV/dataset scope không được tự động quyết định.
