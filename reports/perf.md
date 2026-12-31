# Week 4 measured performance

Run artifacts: artifacts\week4\benchmark-1149730641236

## Performance

- 20 serial investigations: 26.40 s
- 20 concurrent investigations: 24.39 s
- Speedup: 1.08x
- Client latency P50/P95: 15.061/23.408 s
- Vision P95 per requested wafer: 77.034 ms
- Cohort P95: 81.262 ms
- Parent process RSS initial/peak sampled: 1411.61/1837.99 MiB

## Gates

- 20_investigations_completed: PASS
- vision_p95_below_30_ms: FAIL
- cohort_p95_below_400_ms: PASS
- investigation_p95_below_180_s: PASS
- circuit_opens_fallback_recovers: PASS
- audit_valid_tamper_detected: PASS
- unauthenticated_approval_blocked: PASS

## Limitations

- In-process ASGI load test; excludes external network latency.
- Native worker timeouts discard late results, but cannot forcibly stop threads.
- Sampled parent RSS excludes child-process peaks; no flat-RSS claim.
- Failure injection targets the real ranker adapter, not a deployed external LLM.
- Model and Week 3 evidence thresholds are unchanged.
