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
| MLP-1 | replication baseline | Balanced reduced deterministic subset | Human-approved content locked; patch under review | 24 | CPU operational intent | DR-P7C-03 + P7C.7A review candidate; task-manifest seed freeze pending | P7C.7 |
| MLP-3 | replication baseline | Balanced reduced deterministic subset | Human-approved content locked; patch under review | 48 | CPU operational intent | DR-P7C-03 + P7C.7A review candidate; task-manifest seed freeze pending | P7C.7 |
| MLP-5 | replication baseline | Balanced reduced deterministic subset | Human-approved content locked; patch under review | 48 | CPU operational intent | DR-P7C-04 + P7C.7A review candidate; no predictive exclusion | P7C.7 |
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
| P7C.7A | Canonical MLP scientific-decision formalization | **In progress:** six P0 decisions locked by human; corrected contract patch/digest/validator/tests await independent Linux review | Không |

P7C.2 được triển khai theo ba sub-checkpoint: P7C.2.1 hoàn tất immutable 60-fit plan và execution harness; P7C.2.2 đã completed và artifact validation pass với 60/60 fits; P7C.2.3 đã hoàn tất analysis/decision record. Theo approval `user_task_instruction`, DR-P7C-01/02 khóa full P7A/Table-2 grids cho RF/XGBoost trong `configs/protocols/p7c/p7c_rf_xgboost_final_manifest.yaml`. Việc hoàn tất P7C.2 không làm full scientific execution ready.

P7C.3 đã closeout theo Branch B: `vm-run-003` là canonical accepted evidence; `vm-run-001` historical/non-canonical và `vm-run-002` historical invalid không được dùng cho projection hay kết luận khoa học. Kế hoạch feasibility bất biến không phải final search-space/budget manifest; evidence xác nhận CPU/memory/stability, không cho phép ranking, loại MLP-5 hoặc giảm grid hậu nghiệm. GPU không bắt buộc cho correctness/feasibility, nhưng backend/budget tối ưu thời gian còn chờ workload projection và phê duyệt.

P7C.4 overall vẫn in progress. P7C.4B.2a đã khóa proposed scientific scope tại `configs/protocols/p7c/p7c4b2a_mlp_scientific_manifest.yaml`: DR-P7C-03 chọn balanced subset 24/48/48 và DR-P7C-04 giữ MLP-5. Đây là reduced deterministic subset, không equivalent exhaustive Table-2 search. P7C.4B.2b executable bounded-preflight harness đã sẵn sàng và được fixture-validate, nhưng target compute feasibility, canonical mode, runtime/cost và canonical execution vẫn pending/NO-GO; phải thu thập target single-VM preflight trước mọi quyết định execution/GPU/multi-VM.

P7C.7A materializes nội dung P0 đã được human-lock trong patch under review tại digest candidate `dceb064ccc61c21d1d80de8e2a48ccdf292c4c0a4ef1c34b6b40dc24001bbd5c`. Contract content-digest-bind P7A, Protocol A, exact B2a 24/48/48 candidate/BN identities, six human-approved P0 decisions, accepted P5C exact tie-break và lifecycle acceptance/publication. Concrete scientific seed realization phải được separate-review rồi freeze/digest-bind trong future canonical task manifest; runner chỉ consume frozen realization. Repetition-SD denominator và partial-Gini formula là downstream pending. Đây không phải canonical task manifest hoặc runner và không tạo timing, projection, execution plan hay authorization mới.

P7C.7 chỉ có thể tuyên bố full protocol ready khi P7C.7A review/remaining decisions, canonical task manifest, runner, deterministic integration/regression, operational retry categories/retention, Linux rehearsal, new timing/projection compatibility work và execution-RC refreeze đều pass. Việc khóa nội dung P0 không làm full scientific execution ready.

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
| DR-P7C-08 | Unified seed policy | Policy resolved; task-manifest realization freeze pending | COMMON_SEED_BASIS approved; future reviewed manifest materializes seeds or binds a reviewed versioned derivation; runner consumes only | .7A | Có cho task manifest | Under-review scientific contract |
| DR-P7C-09 | Concurrency, retry/failure, retention | Open | Operational resource and provenance policy | .7 | Có | Unified manifest |
| DR-P7C-10 | Change to locked manifest | Open | New decision record, compatibility/provenance impact | .7 | Có | Superseding manifest |

Rủi ro chính: C4.5-to-CART deviation; HMEQ provenance caveat; unmeasured compute/GPU; MLP/deep-model seed variance; và Protocol A/B không được trộn. Các lựa chọn DR-P7C-04, DR-P7C-07, thu hẹp paper grids hoặc thay CV/dataset scope không được tự động quyết định.
