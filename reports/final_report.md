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
artifacts/week4/benchmark-1721590775/perf.json

| Metric | Result |
|---|---|
| Investigations completed | 20/20 |
| Vision P95 | 21.62 ms |
| Cohort P95 | 71.21 ms |
| Investigation P95 | 18.94 seconds |
| Serial execution | 18.31 seconds |
| Concurrent execution | 19.68 seconds |
| Concurrent speedup | 0.93x |
| Peak sampled parent RSS | 1921.43 MiB |

All seven measured service benchmark gates passed.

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
- Pytest: 137 passed, zero failures.
- Test coverage: 80.61%.
- Docker image build: PASS.
- Docker container health: healthy.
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
- Week 4 performance benchmark: all 7 measured gates passed.
- Full quality suite before the visualization update:
  137 tests passed, 80.61% coverage.
- Docker deployment verified healthy with v016.

See reports/week2_v016_followup.md.

Submission is a working research prototype with documented
limitations, not a claim that every original target passed.
