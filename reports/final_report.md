# Samsung WaferGuard - Final Review Candidate

Synthetic semiconductor-data research prototype.
Submission does not imply mentor acceptance or industrial validation.

## Week 1 - Data preparation

- 172,950 labelled wafers.
- 27 polar features and 48 sensor features.
- 1,015 zero-day wafers.
- Recorded Week 1 measured gates passed.
- Memory saving: 63.21%.

## Week 2 - Vision model

Serving model: v016.
Selected using validation macro-F1.
Previous v014 checkpoint retained.
v015 showed no validation improvement.

| Metric | Target | Result | Status |
|---|---|---|---|
| Test macro-F1 | >=85% | 84.31% | FAIL |
| Scratch recall | >=85% | 79.72% | FAIL |
| Donut recall | >=85% | 94.94% | PASS |
| Novelty AUROC | >=90% | 98.59% | PASS |
| Normal false alarm | <=2% | 1.21% | PASS |
| Severity MAE | <=4 percentage points | 0.69 | PASS |
| Grad-CAM localization | >=85% | 78% | FAIL |

Validation macro-F1: 86.04%.
Known-class novelty false alarm: 3.28%.
Zero-day recall: 73.60%.
Observed novelty FDR: 59.18%.

The calibration candidate was not adopted.
Repeated test evaluation is regression evidence,
not independent holdout validation.

## Week 3 - Evidence-based agent

Original evaluation: 8/9 gates passed.

Final v016 regression evaluation:

- 60 investigations and 60 dossiers.
- Top-1 accuracy: 81.67%.
- Top-3 accuracy: 96.67%.
- Falsification: 9/60 (15%); target unmet.
- Valid citations: 100%.
- Tool-call validity: 100%.
- Downstream blame: 0%.
- Unauthorized actions: 0.
- P95 triage: 19.14 seconds.

Separate experimental monitor results are not counted
as official acceptance gate passes.

Insufficient evidence blocks approval.
The agent uses deterministic LangGraph orchestration
and synthetic SOP/8D retrieval, without an external LLM.

## Week 4 - Service performance

Benchmark:
artifacts/week4/benchmark-12513307859/perf.json

| Metric | Result |
|---|---|
| Investigations completed | 20/20 |
| Vision P95 without Grad-CAM | 33.26 ms |
| Vision P95 with Grad-CAM | 55.56 ms |
| Cohort P95 | 135.45 ms |
| End-to-end client P95 | 23.22 seconds |
| Serial execution | 21.70 seconds |
| Concurrent execution | 24.07 seconds |
| Concurrent speedup | 0.90x |
| Peak sampled parent RSS | 1844.99 MiB |

Six of eight measured service gates passed. Full vision remains above the 30 ms
target with and without Grad-CAM; sampled full-scoring RSS remains above 1 GiB.

- Circuit breaker, fallback and recovery: PASS.
- Audit verification and tamper detection: PASS.
- Unauthorized approval blocked: HTTP 401.
- Parallel cohort/RAG probe: PASS.

Concurrency did not improve total throughput in this run.
Benchmark uses in-process ASGI requests and reused cases.

## Software quality and deployment

- Ruff lint: PASS.
- Ruff formatting: PASS.
- Strict mypy: PASS, 67 source files.
- Pytest: 140 passed, zero failures.
- Test coverage: 80.71%.
- Candidate image `samsung-waferguard:advanced-cam-candidate`: rebuilt and CAM
  equivalence smoke-tested; not deployed.
- Existing Docker container health: healthy; still serving v016.
- Host health endpoint: verified.
- Active deployed model: v016.
- Audit verified: true.
- Simulation only: true.
- Engineer authentication: not configured in verified deployment.

## Limitations and future work

- Improve macro-F1, Scratch recall and Grad-CAM localization.
- Improve evidence-based falsification without weakening safety gates.
- Investigate novelty false discoveries and concurrent throughput.
- Obtain independent fab measurements and fresh evaluation cases.
- Verify clean-clone reproduction with external data and model artifacts.
- Complete mentor review and authenticated Docker approval demonstration.

No real equipment is controlled by this prototype.
The circuit breaker protects the ranking dependency,
not an external LLM service.

See reports/perf.md, reports/week3_followup_limitations.md,
reports/adr_week4.md and WEEK4_RUN.md.


## Final improvement studies

- Combined Grad-CAM: 86% validation, 90% reused test.
- Original Block 3 localization remains 78%.
- Best experimental Scratch validation recall: 84.66%.
- Active classification model remains v016.
- Week 3 falsification remains 9/60.
- Earlier Week 4 integration benchmark: 6/8 service gates passed; full-CAM
  P95 was 55.56 ms and non-CAM vision P95 was 33.26 ms.
- Corrected matched full-CAM one-wafer request P95 is 166.76 ms against the
  <30 ms target; this remains a failure.
- Latest complete quality suite: 140 tests passed, 80.71% coverage.
- Existing `samsung-waferguard-waferguard-1` remains healthy and serving v016;
  candidate image was not deployed.

See reports/week2_v016_followup.md.

Submission is a working research prototype with documented
limitations, not a claim that every original target passed.

## Advanced sprint — measured outcome and traceability

The CAM service path now computes one inference batch for a full lot batch
instead of separate normal-wafer and CAM-wafer CNN passes. A regression test
checks single feature-encoder execution and prediction parity. The final-layer
CAM uses the exact classifier gradient for the model's global-average-pooling
plus linear head. The preview's separate Block 2 gradient path now takes its
class index from the autograd-tracked logits, avoiding use of an inference
tensor in backward computation.

The grouped validation-only stacked classifier combined saved frozen v016
logits and polar features with fold-local standardization and logistic
regression. It improved Scratch recall from 79.55% to 82.39%, but reduced macro
F1 from 86.04% to 73.39% and Donut recall from 91.67% to 83.33%. The candidate
was rejected; the test split was not accessed.

A separate three-fold lot-held-out validation-only joint FAR study recomputed
frozen v016 novelty scores for all 24,723 validation wafers. With defect
classification unchanged, normal-wafer combined FAR was 1.844% at the existing
BH q=0.05 and 1.643% at q=0.025; defect recalls were unchanged. The q=0.025
result is only a validation candidate: its observed novelty FAR fell to 0.009%,
and zero-day novelty recall was intentionally not measured or tuned. No
threshold was changed in the serving model, and the saved official test FAR
remains 2.8383%.

| Requirement | Target | Latest verified result | Status |
|---|---:|---:|---|
| Week 1 labelled wafers / polar / sensor features / zero-day | 172,950 / 27 / 48 / 1,015 | Existing Week 1 report records all four; lot split and telemetry gates passed | PASS |
| Week 1 data-prep memory reduction | >=60% | 63.21% | PASS |
| Full scoring memory | <1 GiB | 1,844.99 MiB sampled parent RSS in latest 256-wafer scoring run | FAIL |
| Test macro F1 | >=85% | 84.31% (saved v016 evaluation; no new test tuning) | FAIL |
| Scratch recall | >=85% | 79.72% (saved v016 evaluation) | FAIL |
| Donut recall | >=85% | 94.94% (saved v016 evaluation) | PASS |
| Novelty AUROC | >=90% | 98.59% (saved v016 evaluation) | PASS |
| Severity MAE | <=4 pp | 0.69 pp (saved v016 evaluation) | PASS |
| Original final Block 3 Grad-CAM localization | >=85% | 78% | FAIL |
| Combined false alarm rate | <=2% | 2.8383% (saved v016 evaluation) | FAIL |
| Investigation dossiers | 60/60 | 60/60 (saved unchanged official evaluation) | PASS |
| Root-cause Top-1 / Top-3 | >=80% / >=95% | 81.67% / 96.67% | PASS |
| Numerical falsification | 100% | 9/60 (15%) | FAIL |
| Downstream blame / valid citations / tool validity / unauthorized actions | 0% / 100% / >=95% / 0 | 0% / 100% / 100% / 0 | PASS |
| Full CPU vision with Grad-CAM | <30 ms P95 | 166.76 ms (195 actual one-wafer requests; all calls included) | FAIL |
| Vision without Grad-CAM reference | 21.62 ms reference | 33.26 ms P95 in latest run | REFERENCE REGRESSION |
| Batch of 256 wafers | <1.5 s | Previously measured 1.10 s; not re-measured by this benchmark | PASS (prior verified run) |
| Cohort / RAG / investigation latency | <400 ms / <150 ms / <180 s | 135.45 ms cohort P95; 27.31 ms RAG P95 in prior verified run; latest client P95 23.22 s | PASS |
| Week 4 safety gates | Pass | 20/20 investigations; circuit breaker/fallback/recovery, audit tamper detection, and unauthenticated approval denial passed | PASS |
| Automated quality | Ruff / format / strict mypy / tests >=80% | PASS / PASS / PASS / 140 passed, 80.71% | PASS |
| Docker candidate build / existing deployment | Build / healthy | Candidate image built; existing v016 container healthy and unchanged | PASS |
| Clean-clone reproducibility and formal review score | Evidence and rubric required | Not verified; no original scoring rubric found in the repository | UNVERIFIED |

The earlier 20-repeat selected-case benchmark showed a lower full-CAM median
but higher P95. The correctly paired 195-call single-wafer benchmark instead
shows both a lower median (68.67 ms versus 76.25 ms) and lower P95 (166.76 ms
versus 181.92 ms) for the candidate, while both remain far above 30 ms. The
earlier 60-case values divided multi-wafer request times by wafer count and
must not be treated as single-request latency. The original Block 3
localization, combined false-alarm definition, falsification rules,
thresholds, answer files, and active model were not changed. The 90/100 score
is not estimable from the repository because no grading rubric was found.

## Matched benchmark and frozen q=0.025 evaluation update

The earlier 60-case report
([reports/gradcam_matched_benchmark.json](./gradcam_matched_benchmark.json))
normalized multi-wafer case latency by requested wafer count; it is historical
and not a valid single-request SLA result. The corrected benchmark
([reports/gradcam_matched_single_wafer.json](./gradcam_matched_single_wafer.json))
times 195 actual one-wafer requests, including the complete lot-wide novelty
path. Candidate P50/P95/max were 68.67/166.76/255.28 ms versus baseline
76.25/181.92/216.69 ms. All timed observations were retained. Classification
probabilities and novelty/severity values were equivalent; no predicted class
or novelty flags changed. Ten Grad-CAM peak coordinates differed among these
service outputs.

On the original fixed 100-wafer localization sample, the retained autograd
reference reproduced the saved 78 hits; analytic CAM also scored 78/100.
All 100 reference hit decisions matched the saved CSV, and there were zero
peak-coordinate or hit-decision changes on that sample. The original
Block 3 localization metric remains 78%, so the >=85% target still fails.
Separate cProfile runs show convolution work remains dominant: 22 convolution
calls over two encodes in baseline versus 11 calls over one encode in
candidate. They do not establish the cause of the timed maxima.

The frozen q=0.025 candidate was replayed once from the original saved
evaluation arrays. Combined normal FAR fell from 2.8383% to 2.2554%, still
above the 2% requirement. Zero-day novelty recall fell from 73.60% to 67.78%;
AUROC remained 98.5931%, classification recalls were unchanged, and observed
FDR fell from 59.18% to 46.33%. The candidate was rejected; q=0.05 remains the
serving configuration. See
[reports/week2_bh_q025_candidate.md](./week2_bh_q025_candidate.md) and
[reports/gradcam_matched_benchmark.json](./gradcam_matched_benchmark.json).
