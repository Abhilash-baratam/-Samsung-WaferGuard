# Week 4 measured performance

Run artifacts: artifacts\week4\benchmark-12513307859

## Performance

- 20 serial investigations: 21.70 s
- 20 concurrent investigations: 24.07 s
- Speedup: 0.90x
- Client latency P50/P95: 15.468/23.217 s
- Vision P95 per requested wafer: 33.262 ms
- Vision with Grad-CAM P95 per requested wafer: 55.562 ms
- Cohort P95: 135.452 ms
- Parent process RSS initial/peak sampled: 1390.00/1844.99 MiB

## Gates

- 20_investigations_completed: PASS
- vision_p95_below_30_ms: FAIL
- vision_with_gradcam_p95_below_30_ms: FAIL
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

## Historical matched multi-wafer benchmark (not a single-request SLA)

The figures below divide multi-wafer case-request time by the number of
requested wafers. They are retained as historical measurements, but are not
valid evidence for the single-wafer request latency target.

Reproduction:
`python -m scripts.benchmark_gradcam_matched --baseline-ref 21708542dd164b450f035cb3846208392970ea86 --output reports/gradcam_matched_benchmark.json`

The pre-sprint baseline source at `21708542dd164b450f035cb3846208392970ea86`
uses the original model forward plus autograd Grad-CAM pass. The candidate uses
the current analytic CAM and one full-lot-batch forward. Both ran sequentially
on the same v016 service instance and all 60 original case inputs; baseline-
first and candidate-first order alternated by case. No warmup measurements were
excluded. Every timed call is retained in the JSON report.

| Per-requested-wafer latency | Baseline | Candidate |
|---|---:|---:|
| Count | 60 | 60 |
| Mean | 22.95 ms | 14.07 ms |
| P50 | 21.21 ms | 14.11 ms |
| P95 | 33.87 ms | 23.31 ms |
| Maximum | 131.46 ms | 27.82 ms |

The matched run therefore shows both lower median and lower P95 for the
candidate. This contrasts with the earlier 20-repeat selected-case run
(candidate P50 24.11 ms, P95 55.56 ms); that run's small, repeated-case
distribution did not reproduce in this 60-case paired run. The current
Week 4 integration gate result remains separately recorded above; performance
is not promoted based on selecting the favorable protocol.

The slowest timed baseline call was CASE-001 at 131.46 ms, and it was retained
in the P95/max calculations. A subsequent cProfile pass on that case took
30 ms and showed two feature encodes / 22 convolution calls in baseline versus
one feature encode / 11 convolution calls in the candidate profile. Since the
131 ms observation was not reproduced during profiling, its specific tail
cause is not proven; cold-start or OS scheduling effects are plausible.

Output comparison covered 195 requested wafers: class probabilities and
novelty/severity values had zero measured delta, with no class-prediction or
novelty-flag changes. Six Grad-CAM peak coordinates differed. For the 26
wafers in the two affected cases, heatmap maximum absolute delta was at most
2.39e-7 (mean absolute delta 1.61e-8); the affected top-peak margins were at
most 1.20e-7, indicating float32 near-ties. The analytic gradient is
mathematically exact for this model's global-average-pooling plus linear
classifier, but exact `argmax` peak coordinates are not stable for these ties.

## Corrected matched single-wafer request benchmark

Reproduction:
`python -m scripts.benchmark_gradcam_matched --baseline-ref 21708542dd164b450f035cb3846208392970ea86 --output reports/gradcam_matched_single_wafer_reproduction.json`

This run made 195 unique `VisionService.analyze` calls with exactly one
requested wafer per call. Each request included classification, reconstruction,
novelty scoring and lot-wide BH correction, and Grad-CAM for the requested
wafer. The entire lot remained in the scoring batch. Baseline and candidate
calls used the same CPU service/model instance; order alternated within each
pair, with PyTorch configured for four CPU threads. No timed call or warmup was
excluded.

| Actual one-wafer request latency | Baseline | Candidate |
|---|---:|---:|
| Count | 195 | 195 |
| Mean | 87.84 ms | 78.32 ms |
| P50 | 76.25 ms | 68.67 ms |
| P95 | 181.92 ms | 166.76 ms |
| Maximum | 216.69 ms | 255.28 ms |

The candidate improves P50 by 7.57 ms and P95 by 15.16 ms, but its P95 remains
over the required 30 ms. Its observed maximum is also higher. The previous
20-repeat run's median improvement with a P95 increase was not reproduced in
this larger paired run: both P50 and P95 improved here. The old tail result
therefore remains protocol-sensitive; profiling identifies full-lot
convolutions as the dominant work but does not prove a specific cause for
individual timing outliers.

The slowest timed candidate request was CASE-031 / `lot2499-W01` at 255.28 ms
(24 wafers in its lot); the slowest baseline was CASE-034 /
`lot11970-W10` at 216.69 ms (25 wafers). Separate cProfile passes showed
22 convolution calls across two feature encodes for baseline and 11 calls
across one encode for candidate. This verifies the intended redundant-encode
removal, not the wall-clock cause of the maxima.

Across 195 compared outputs, class probabilities and novelty/severity values
had zero measured delta, with no class-prediction or novelty-flag changes.
Ten returned Grad-CAM peak coordinates differed on these service requests.
The original fixed 100-wafer localization sample was separately recomputed
with the retained autograd reference and analytic implementation: both
reproduced the saved 78/100 hits, all 100 autograd hit decisions matched the
saved CSV, and no peak coordinates or hit decisions changed. The original
Block 3 localization result therefore remains 78%, below its 85% target.
The raw timed observations and slow-request profiles are in
`reports/gradcam_matched_single_wafer.json`.
