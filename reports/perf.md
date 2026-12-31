# Week 4 measured performance

Run artifacts: artifacts\week4\benchmark-1721590775

## Performance

- 20 serial investigations: 18.31 s
- 20 concurrent investigations: 19.68 s
- Speedup: 0.93x
- Client latency P50/P95: 12.133/18.936 s
- Vision P95 per requested wafer: 21.617 ms
- Cohort P95: 71.208 ms
- Parent process RSS initial/peak sampled: 1413.69/1921.43 MiB

## Gates

- 20_investigations_completed: PASS
- vision_p95_below_30_ms: PASS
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
