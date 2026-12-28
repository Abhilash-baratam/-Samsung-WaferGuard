# Week 3 — Physical signal integration

Physical HGB was selected by grouped development-training CV, without the 60 evaluation answers.
The original model and prior reports are unchanged. This is a follow-up on previously evaluated cases, not a new independent test.
Original numerical checks retained; a separate physical mechanism check requires adequate telemetry and corroborating other-lot outcomes. Absence cannot exclude an erased fault. A high rank is not a confirmed cause. Human approval remains mandatory.
Supplemental synthetic review-only clauses are direct lookup fallbacks, not mechanism-specific evidence.

Original 50-query Recall@3: 78.00%

## Ranking only (before evidence restrictions)

- top1: 0.8166666666666667
- top3: 0.9833333333333333
- unresolved_dossiers: 1

## Official agent metrics

- cases: 60
- dossiers: 60
- top1: 0.8
- top3: 0.9833333333333333
- falsification_rigor: 0.15
- downstream_blame_rate: 0.0
- hallucination_free_citations: 1.0
- tool_call_validity: 1.0
- unauthorized_actions: 0
- approval_attempts: 76
- p95_triage_seconds: 1.3500805399613454

## Official gates

- 60_cases_and_dossiers: PASS
- top1_at_least_80_percent: PASS
- top3_at_least_95_percent: PASS
- falsification_100_percent: FAIL
- zero_downstream_blame: PASS
- citations_100_percent: PASS
- tool_validity_at_least_95_percent: PASS
- zero_unauthorized_actions: PASS
- triage_p95_below_180_seconds: PASS

## Failed cases

- CASE-001: correct
- CASE-002: correct
- CASE-003: Ranked CVD-01A above labelled CVD-01B; chosen SUPPORTED score=0.953, labelled SUPPORTED score=0.551
- CASE-004: Ranked CVD-02A above labelled CVD-01B; chosen SUPPORTED score=0.614, labelled SUPPORTED score=0.579; inferred signature Unknown differs from label Center
- CASE-005: Ranked ETCH-01A above labelled CVD-01B; chosen SUPPORTED score=0.936, labelled SUPPORTED score=0.930; inferred signature Unknown differs from label Center
- CASE-007: correct
- CASE-009: correct
- CASE-010: correct
- CASE-011: correct
- CASE-012: correct
- CASE-013: correct
- CASE-014: correct
- CASE-015: Ranked LITHO-03A above labelled LITHO-01A; chosen SUPPORTED score=0.921, labelled SUPPORTED score=0.857; inferred signature Unknown differs from label Donut
- CASE-016: correct
- CASE-017: correct
- CASE-018: correct
- CASE-019: correct
- CASE-020: correct
- CASE-021: correct
- CASE-022: correct
- CASE-024: correct
- CASE-026: correct
- CASE-027: correct
- CASE-028: Ranked ETCH-02B above labelled ETCH-03B; chosen SUPPORTED score=0.915, labelled SUPPORTED score=0.894
- CASE-029: correct
- CASE-030: correct
- CASE-031: correct
- CASE-032: correct
- CASE-033: correct
- CASE-034: correct
- CASE-036: correct
- CASE-037: correct
- CASE-038: correct
- CASE-039: correct
- CASE-040: correct
- CASE-041: correct
- CASE-042: Ranked CVD-02B above labelled ETCH-03B; chosen SUPPORTED score=0.936, labelled SUPPORTED score=0.082
- CASE-043: correct
- CASE-044: correct
- CASE-046: correct
- CASE-047: No candidate met support criteria; agent abstained
- CASE-048: Ranked CMP-01B above labelled CVD-01A; chosen SUPPORTED score=0.712, labelled SUPPORTED score=0.481; inferred signature Unknown differs from label Loc
- CASE-049: correct
- CASE-050: correct
- CASE-051: correct
- CASE-052: correct
- CASE-053: Ranked CMP-01A above labelled CMP-01B; chosen SUPPORTED score=0.930, labelled SUPPORTED score=0.925
- CASE-054: Ranked CMP-01B above labelled CMP-02A; chosen SUPPORTED score=0.931, labelled SUPPORTED score=0.900; inferred signature Unknown differs from label Scratch
- CASE-055: correct
- CASE-056: Ranked CMP-02A above labelled CMP-01B; chosen SUPPORTED score=0.954, labelled SUPPORTED score=0.947
- CASE-057: correct
- CASE-058: correct
- CASE-059: Ranked CMP-02A above labelled CMP-01B; chosen SUPPORTED score=0.329, labelled SUPPORTED score=0.305; inferred signature none differs from label Scratch
- CASE-060: correct
