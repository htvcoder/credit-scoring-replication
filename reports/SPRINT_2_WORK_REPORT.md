# BÁO CÁO CÔNG VIỆC – SPRINT 2

- **Người báo cáo:** Hoàng Trọng Vĩnh
- **Người hướng dẫn:** Trần Công Phú Khánh
- **Thời gian:** Sprint 2 (03/08/2026 - 15/08/2026)
- **Đơn vị:** VinSmart Future - Fintech
- **Dự án:** Credit Scoring Replication

| STT | Mô tả | Trạng thái | Ghi chú |
| --: | ----- | ---------- | ------- |
| 1 | Phase 5 – P5A: Model contract và cấu hình chung. | Hoàn thành | Stable model ID, metadata, seed và `y_score = P(class 1 = bad/default)` đã được chuẩn hóa. |
| 2 | Phase 5 – P5B: Logistic Regression, CART, Random Forest và XGBoost. | Hoàn thành | CART deviation so với C4.5 được ghi nhận; reduced defaults không phải paper-reference grid. |
| 3 | Phase 5 – P5C: Classical nested-CV model-validation harness. | Hoàn thành | Atomic per-fold artifacts, resume/retry, provenance và regression tests đã closeout; chưa phải scientific result. |
| 4 | Phase 6 – P6A: Nền tảng huấn luyện PyTorch MLP. | Hoàn thành | Typed config, logits/probability contract, seed/device policy và early stopping foundation. |
| 5 | Phase 6 – P6B: MLP-1, MLP-3 và MLP-5. | Hoàn thành | Độ sâu theo paper; width/training budget có provenance của dự án. |
| 6 | Phase 6 – P6C: Neural nested-CV và engineering validation. | Hoàn thành có lưu ý | GC/TC reduced validation là evidence kỹ thuật non-publishable, không có ranking khoa học. |
| 7 | Phase 7 – P7A: Protocol, candidate manifest và integrity gate. | Hoàn thành | Protocol sáu dataset, CV, seed, preprocessing boundary và manifest hash đã khóa. |
| 8 | Phase 7 – P7B: CART engineering-feasibility và decision closeout. | Hoàn thành có lưu ý | Run-002 60/60 fit, 0 failed/pending; CART-A 12 candidates đã khóa, telemetry vẫn non-publishable. |
| 9 | Phase 7 – P7C.1: Protocol inventory/readiness/validator. | Hoàn thành | Không chạy training, outer refit hay tạo metric khoa học. |
| 10 | Phase 7 – P7C.2: RF/XGBoost feasibility và final grid decision. | Hoàn thành có lưu ý | Pilot 60/60 artifact-validated; RF 30 và XGBoost 108 candidates đã khóa, không authorize scientific execution. |
| 11 | Phase 7 – P7C.3: MLP canonical feasibility pilot. | Hoàn thành có lưu ý | `vm-run-003` validated 60/60; CPU/memory/stability PASS; evidence engineering non-publishable. |
| 12 | Phase 7 – P7C.4A: MLP search/compute benchmark plan. | Hoàn thành | Plan, scenarios, telemetry/artifact contract và digest sẵn sàng cho human review; không chạy benchmark. |
| 13 | Phase 7 – P7C.4B.1: CPU harness và operational readiness. | Hoàn thành có lưu ý | B1a–B1d đã pass; engineering smoke không phải canonical benchmark. |
| 14 | Phase 7 – P7C.4B.2a: Scientific-scope readiness cho MLP. | Hoàn thành | Scope balanced MLP-1/3/5 24/48/48, 54.270 fits, digest-locked; chưa execution. |
| 15 | Phase 7 – P7C.4B.2b: Bounded target-preflight harness. | Hoàn thành | Runner/validator/projection-RAM-cost contracts fixture-validated; target-machine preflight chưa chạy. |
| 16 | Phase 7 – P7C.4B.2c: Outer-refit/overhead preflight framework. | Hoàn thành | Process-isolated run/resume và atomic lifecycle đã controlled-validate; target execution pending. |
| 17 | Phase 7 – P7C.4B.2d: Target evidence/authorization review. | Hoàn thành | Static evidence contract sẵn sàng thu thập môi trường; chưa có effective authorization hoặc preflight. |
| 18 | Phase 7 – P7C.4B.2e: Controlled target-canary operations. | Hoàn thành | Runbook/CLI và fixture tests cho launch record, receipt, monitor/resume và artifact gate; chưa có target operation hay receipt thực tế. |
| 19 | Phase 7 – Core scientific replication. | Đang thực hiện | Trạng thái hiện hành: P7C.7C.3A và P7C.7C.3B0 đã completed; P7C.7C.3B là milestone engineering kế tiếp. P7C.7C.3 vẫn blocked; canonical scientific execution chưa bắt đầu, NO-GO/unauthorized. |
| 20 | Phase 7 – P7C.7C.3A: Separate Inner-Validation Scoring Boundary. | Hoàn thành | Repository-frozen; independently audited; Windows và Linux certified. Chỉ có synthetic/engineering validation, không phải scientific execution. |
| 21 | Phase 7 – P7C.7C.3B0: Real-Data Adapter Contract & Readiness. | Hoàn thành | Contract-frozen; Linux certified; verdict `READY_FOR_3B_IMPLEMENTATION`. Không có real-data model fitting hoặc scientific execution. |
| 22 | Phase 7 – P7C.7C.3B: Real-data adapter implementation. | Kế tiếp | Milestone engineering kế tiếp theo contract đã frozen; không authorize canonical scientific execution. |

## Kết quả Sprint 2

Sprint đã closeout Phase 5 classical/ensemble validation infrastructure và Phase 6 MLP infrastructure/hardening. Trong chronology Sprint, Phase 7 đã hoàn thiện protocol, feasibility, final-grid/scientific-scope decisions và target-canary operational controls đến P7C.4B.2e. Cập nhật tiếp diễn sau Sprint ghi nhận P7C.7C.3A đã repository-frozen và P7C.7C.3B0 đã contract-frozen; P7C.7C.3B là bước kế tiếp, trong khi P7C.7C.3 vẫn blocked. Chưa có scientific execution hoặc scientific evidence. Kết quả Sprint 2 chỉ đánh giá scope đến Phase 7 và không suy diễn completion từ công việc roadmap ở Phase sau.
