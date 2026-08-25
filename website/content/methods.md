# Phương pháp dự kiến

Website hiện mô tả phương pháp ở mức kế hoạch, scientific contract và trạng thái nghiệm thu kỹ thuật. P7C.7A MLP scientific contract vẫn giữ digest `dceb064ccc61c21d1d80de8e2a48ccdf292c4c0a4ef1c34b6b40dc24001bbd5c`. P7C.7B.2 split authority và zero-compute task-plan v2 đã repository-freeze tại `c4b1579c513152895cfea1b7fc67a0b871c816e9`; downstream rebind của P7C.7C.1/P7C.7C.2 đã repository-freeze tại `c7c3e9007b82e3c6f50258e1e9afeee3b2360fde`, và P7C.7C.2A-R đã repository-freeze tại `0cc3920833327486407f3a51755d56c43a950590`. P7C.7B.1 là historical `VALIDATED_PRE_SPLIT_AUTHORITY_TASK_PLAN` và bị từ chối bởi current paths. P7C.7C.2A-M0 pre-materialization gate đang under review: gate chỉ kiểm tra provenance, exact designated environment, checksum byte của sáu dataset, zero-compute task-plan identity, topology dự kiến và output target create-only. Canonical P3C membership vẫn chưa materialize, membership evidence chưa tồn tại và real dataset chưa được parse/load; safe membership-only materializer, real-data adapter và separate P3C inner-validation scoring boundary vẫn pending, P7C.7C.3 blocked. Không có real-data model execution, scientific result, authorization hoặc submission trong milestone này.

## P7C.7B.2 split authority

- Sáu dataset bind exact repository-relative source, existing SHA-256, extracted registry semantics, target mapping, identifier/ignored columns và reader configuration.
- Loader contract bind source digest và giữ parser-emission row order. Split member là zero-based integer row position, chỉ consume bằng `.iloc`; sorting, filtering và deduplication bị cấm.
- Outer protocol là repeated stratified 2-fold với repeats 10/10/5/10/5/5, root seed 42 và `shuffle = true`; inner protocol là stratified 5-fold với `shuffle = true` trên outer-train positions.
- `P7_CANONICAL_SPLIT_SEED_V1` và `P7_CANONICAL_STRATIFIED_ROUND_ROBIN_V1` freeze exact seed/hash/RNG/allocation/member-order semantics; synthetic CPython 3.11 shuffle conformance vectors are part of that scientific authority. CPython 3.11.15 plus pandas/xlrd versions are separately locked designated Linux materialization provenance, not scientific identity; PyYAML is validation tooling provenance.
- Refrozen plan giữ 90 outer partitions, 54,000 inner logical fits, 270 deferred outer slots và 0 executable outer refits. Tất cả logical-fit ID đổi do new authority binding; candidate/model fields và training seed bundles không đổi.
- Milestone này explicitly không load dataset rows và không tạo outer/inner membership arrays.

## Replication core

- Sử dụng 6 dataset công khai đã được xác minh ở Phase 0.
- Dùng dataset registry và loader thống nhất; target được chuẩn hóa về `0 = non-default` và `1 = default`.
- Tạo stratified deterministic split có dataset checksum, config hash và split hash.
- Giữ nguyên nguyên tắc partial replication và không tuyên bố full replication.
- Tách rõ preprocessing, split, model fitting và metric để tránh leakage; preprocessing chỉ được fit trên train, test chỉ được transform bằng state đã học từ train.
- Lưu experiment artifacts và Git provenance để hỗ trợ tái tạo.
- So sánh các baseline chính, XGBoost và MLP theo độ sâu trong các phase sau.

## Nền tảng Phase 2

- Smoke runner đã chạy thành công với Logistic Regression và XGBoost để kiểm tra end-to-end pipeline.
- Smoke preprocessing chỉ dùng để nghiệm thu runner, gồm imputation tối thiểu, one-hot encoding và scaling cho Logistic Regression khi cần.
- Smoke metrics chỉ xác nhận artifact và prediction probability hợp lệ; không dùng để so sánh mô hình hoặc kết luận nghiên cứu.

## Nền tảng Phase 3

- P3A đã hoàn thành train-only numeric mean imputation, train-only categorical mode imputation, deterministic mode tie-break, unseen-category handling, immutable fitted preprocessing metadata và transform diagnostics tách khỏi fitted state.
- P3B đã hoàn thành WOE cho categorical features, numeric passthrough sau imputation vì paper không đặc tả numeric binning, WOE smoothing mặc định `0.5`, unknown WOE fallback `0.0`, iterative VIF threshold mặc định `10.0`, zero-variance filtering trước VIF và optional train-only standard scaling.
- P3C đã hoàn thành deterministic repeated stratified two-fold outer CV, stratified inner CV, deterministic seed derivation, fold hashes, nested CV hash, fresh preprocessing pipeline cho từng fold, outer-test isolation và tuning chỉ dựa trên inner validation.
- P3C artifacts là non-publishable preprocessing-validation artifacts; chúng không phải scientific results.

## Bước tiếp theo

- Bước kế tiếp là Linux validation cho receipt gate P7C.7C.2A-M0. M0 phải trả về READY trên designated environment và được human review; READY không phải materialization acceptance hoặc execution authorization.
- Repository hiện chưa có safe canonical membership-only materializer. Stage 3 được ghi rõ NOT YET AUTHORIZED / DO NOT RUN; không dùng `scripts/create_nested_cv_artifact.py` vì script đó gọi preprocessing-validation.
- P7C.7C.2A-M0 tests dùng synthetic fixture-controlled bytes và zero-compute task-plan regeneration; không parse real dataset, không tạo membership, và không tạo publishable/scientific result. Separate P3C inner-validation scoring boundary và real-data adapter vẫn là prerequisites riêng.
- Sau runner validation mới thu thập timing RMSProp/full-refit phù hợp, kiểm tra overhead event-envelope, tạo projection/plan mới và refreeze execution RC. Historical timing/plan vẫn có giá trị provenance nhưng không trực tiếp áp dụng cho contract mới.
- Core replication chỉ được bắt đầu sau P7C.7 readiness gate và một approval/authorization riêng. Không có pilot, smoke, timing hoặc preflight metric nào được dùng làm scientific result.

## P7C.4B.2c outer-refit/overhead preflight

- Implementation đã hoàn thành ở mức code/contract: population 270 outer refit được suy ra từ 90 outer partitions × ba MLP; sampling phân tầng theo dataset, model, candidate proxy và CPU mode.
- Execution core dùng process spawn, tách warmup khỏi measured phase, instrument canonical preprocessing/refit path, ghi artifact atomic, resume sample hợp lệ và quarantine state hỏng.
- Synthetic validation chỉ kiểm tra lifecycle bằng fixture cực nhỏ và luôn là non-scientific evidence. Historical outer P1 target attempt trên source `aac4504...` đã fail-closed sau 9 AC task vì environment chỉ bind AC/GMC; failed evidence được giữ nguyên, không có valid projection result và 9 sample không được dùng cho projection. Runtime/cost đó chỉ là failure evidence non-publishable; canonical mode vẫn unknown và execution plan vẫn fail closed.

## P7C.4B.2d target authorization readiness

- Stage 0 static contract giữ AC/GMC cho canary, đồng thời outer projection dùng versioned closed-world binding đúng ordered `AC, GC, TH02, HMEQ, TC, GMC`, full locked-input digest, plan/source/mode/output/resource policy và cross-binding qua proposal/effective authorization. Missing/extra/wrong/case-variant binding bị chặn trước authorization và trước runner output/dispatch.
- Fresh target canary `p7c4b2d-target-rerun-01` đã có target environment, price/budget scope, effective authorization và 4/4 task `target_preflight` completed ở `cpu_parallel_2`; closeout xác nhận identity/digest/telemetry/completion evidence hợp lệ.
- Đây chỉ là acceptance vận hành cho canary. Nó không tạo scientific result, không làm scientific projection eligible và không authorize canonical scientific execution; full target compute/outer-refit preflight và canonical execution vẫn NO-GO.

## P7C.4B.2e controlled target-canary operations

- Runbook và CLI vận hành đã hoàn tất và qua fixture tests: launch record bất biến, submission receipt một lần qua systemd, monitor-only, resume precheck và final artifact validation.
- Outer operations dùng typed submission-result bind saved `systemd-run` stdout/stderr, exit code, exact unit và parsed 32-hex Invocation ID. Receipt có thể recover khi `--collect` đã unload unit hoặc snapshot attempt rỗng, nhưng chỉ chứng minh submission outcome, không chứng minh compute success.
- Fresh run đã có target operation, effective authorization và submission receipt trong scope canary; 4/4 authorized task completed và `target_canary_acceptance.accepted` là true.

## P7C.4B.2b target inner-preflight execution integrity

- B2b giữ nguyên policy riêng: 1.800 giây/fit, 12 giờ accumulated runtime, 16 GiB free disk, 11,5 GiB aggregate process-tree RSS, 2 GiB available-RAM reserve, 2 GiB artifact ceiling, một transient retry và worker P1/P2 = 1/2 với hai thread mỗi worker; không áp USD 5 hoặc zero-failure policy của outer preflight.
- Target runtime dùng append-only generation ledger có manifest head mirror và per-task attempt-event chain. Resume kiểm tra toàn chain, khôi phục attempt count và không reset runtime/expiry/resource accounting.
- Worker artifact chỉ được promotion từ unique temporary attempt namespace sau khi parent recheck authorization, runtime, timeout, RSS/RAM, disk, projected size, control-file hash, attempt identity, ledger và physical output identity. Failed attempt vẫn audit được nhưng không làm successful retry trở thành active failed canonical task.
- Operations helper dùng closed typed mapping cho canary và `target-inner-preflight`; launch record/receipt chỉ chứng minh preparation/submission, không chứng minh workload hoặc scientific result. Target inner workload chưa chạy và canonical scientific execution vẫn NO-GO.
- Đây vẫn chỉ là canary vận hành, không phải full scientific execution: `scientific_coverage.valid` là false với `incomplete_required_stratum` và `insufficient_repetitions`; scientific projection và canonical execution vẫn không eligible/chưa authorized.
- Bước kỹ thuật kế tiếp trong P7C.4B.2 là tạo lại fresh post-merge common-SHA target inner-fit B2b cho cả hai CPU mode và hai self-contained outer-refit scope 162 task; failed outer evidence cũ không được resume/promote. Mỗi outer run bind riêng 12 giờ/USD 5, timeout task 20 phút, aggregate RSS 12 GiB, zero failure và tối đa hai task in-flight; các giới hạn này không áp dụng cho B2b hoặc canonical execution. Canary/evidence cũ không được dùng làm residual vì khác source SHA. Combined projection yêu cầu exact 324 task, closed inner/outer identity, reviewed typed overhead/price và luôn giữ canonical scientific authorization là false.

## Modern reassessment

- CatBoost là phần Must của Phase 8 để có minimum evidence cho RQ3.
- TabNet và FT-Transformer là mở rộng có điều kiện theo resource checkpoint.
- Protocol A và Protocol B phải được báo cáo riêng, không trộn kết quả.

## Công bố kết quả

- Chỉ công bố artifact đã tổng hợp, kiểm chứng và sanitize.
- Không công bố raw data, processed data nội bộ, prediction cấp bản ghi, local path, secret hoặc log nhạy cảm.
