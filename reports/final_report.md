# Samsung WaferGuard — final review candidate

Synthetic semiconductor-data research prototype. Review submission is not mentor acceptance.

## Week 1 — data
- 172,950 labelled wafers; 27 polar and 48 sensor features; 1,015 zero-day wafers.
- Recorded Week 1 measured gates passed; memory saving 63.21%.

## Week 2 — model
- Serving model: v014. v015: no validation improvement; test split not accessed.
- Test macro-F1: 82.9705% (target 85%; FAIL).
- Scratch recall: 84.9057% (target 85%; FAIL).
- Donut recall: 94.9367%.
- Novelty AUROC: 98.9984%; normal false alarm: 1.2283%.
- Block2 Grad-CAM: 88%; original block3: 60%.
- Reused test split is a regression benchmark, not an independent holdout.

## Week 3 — evidence-based agent
- Original measured gates: 8/9; Top-1 80%; Top-3 98.33%; falsification 9/60.
- Approval remains blocked when any gate is missing. RAG uses synthetic SOP/8D documents.
- Separate experimental monitor results are not counted as original gate passes.

## Week 4 — measured service
- Benchmark artifact: artifacts\week4\benchmark-1149730641236\perf.json
- Serial/concurrent speedup: 1.08x.
- P95 investigation time: 23.408 seconds.

- 20_investigations_completed: PASS
- vision_p95_below_30_ms: FAIL
- cohort_p95_below_400_ms: PASS
- investigation_p95_below_180_s: PASS
- circuit_opens_fallback_recovers: PASS
- audit_valid_tamper_detected: PASS
- unauthenticated_approval_blocked: PASS

### Repeat agent regression gates

- 60_cases_and_dossiers: PASS
- top1_at_least_80_percent: PASS
- top3_at_least_95_percent: PASS
- falsification_100_percent: FAIL
- zero_downstream_blame: PASS
- citations_100_percent: PASS
- tool_validity_at_least_95_percent: PASS
- zero_unauthorized_actions: PASS
- triage_p95_below_180_seconds: PASS

## Review and remaining verification

- Full environment lint, strict typing, test coverage, Docker build and mentor approval must be recorded separately.
- The API and dashboard are local, human-controlled, and never actuate equipment.
- The circuit breaker protects the ranker; no external LLM service is currently integrated.
- Independent fab measurements and a fresh test set are needed to validate missed targets.
- Reproduction requires the external datasets and trained physical-ranker/model artifacts. The clean-clone full training/reproduction path is not yet verified.
- See reports/perf.md, reports/week3_followup_limitations.md, reports/adr_week4.md and WEEK4_RUN.md.
