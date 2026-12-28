# Week 3 — Frozen V2 ranker integration

V2 was selected for higher development top-one ranking, not from the 60 evaluation answers.
The original model and prior reports are unchanged. This is a follow-up on previously evaluated cases, not a new independent test.
Numerical falsification and approval gates are unchanged. A high rank is not a confirmed cause.
Supplemental synthetic review-only clauses are direct lookup fallbacks, not mechanism-specific evidence.

Original 50-query Recall@3: 78.00%

## Ranking only (before evidence restrictions)

- top1: 0.6833333333333333
- top3: 0.95
- unresolved_dossiers: 32

## Official agent metrics

- cases: 60
- dossiers: 60
- top1: 0.3333333333333333
- top3: 0.95
- falsification_rigor: 0.2833333333333333
- downstream_blame_rate: 0.0
- hallucination_free_citations: 1.0
- tool_call_validity: 1.0
- unauthorized_actions: 0
- approval_attempts: 62
- p95_triage_seconds: 1.991265960014425

## Official gates

- 60_cases_and_dossiers: PASS
- top1_at_least_80_percent: FAIL
- top3_at_least_95_percent: PASS
- falsification_100_percent: FAIL
- zero_downstream_blame: PASS
- citations_100_percent: PASS
- tool_validity_at_least_95_percent: PASS
- zero_unauthorized_actions: PASS
- triage_p95_below_180_seconds: PASS

## Failed cases

- CASE-001: correct
- CASE-002: No candidate met support criteria; agent abstained
- CASE-003: Ranked CVD-01A above labelled CVD-01B; chosen SUPPORTED score=0.910, labelled SUPPORTED score=0.491
- CASE-004: correct
- CASE-005: No candidate met support criteria; agent abstained; inferred signature Unknown differs from label Center
- CASE-006: No candidate met support criteria; agent abstained
- CASE-007: No candidate met support criteria; agent abstained
- CASE-008: No candidate met support criteria; agent abstained; inferred signature Unknown differs from label Center
- CASE-009: No candidate met support criteria; agent abstained
- CASE-010: Ranked CVD-01A above labelled CVD-02A; chosen SUPPORTED score=0.949, labelled SUPPORTED score=0.451
- CASE-011: No candidate met support criteria; agent abstained; inferred signature Unknown differs from label Donut
- CASE-012: No candidate met support criteria; agent abstained; inferred signature Unknown differs from label Donut
- CASE-013: No candidate met support criteria; agent abstained; inferred signature Unknown differs from label Donut
- CASE-014: correct
- CASE-015: No candidate met support criteria; agent abstained; inferred signature Unknown differs from label Donut
- CASE-016: No candidate met support criteria; agent abstained; inferred signature Unknown differs from label Donut
- CASE-017: No candidate met support criteria; agent abstained; inferred signature Unknown differs from label Donut
- CASE-018: No candidate met support criteria; agent abstained; inferred signature Unknown differs from label Donut
- CASE-019: correct
- CASE-020: No candidate met support criteria; agent abstained
- CASE-021: correct
- CASE-022: No candidate met support criteria; agent abstained
- CASE-023: No candidate met support criteria; agent abstained
- CASE-025: No candidate met support criteria; agent abstained; inferred signature Unknown differs from label Edge-Loc
- CASE-026: No candidate met support criteria; agent abstained; inferred signature Loc differs from label Edge-Loc
- CASE-027: correct
- CASE-028: No candidate met support criteria; agent abstained
- CASE-029: Ranked ETCH-03B above labelled ETCH-01B; chosen SUPPORTED score=0.816, labelled SUPPORTED score=0.624
- CASE-030: correct
- CASE-031: No candidate met support criteria; agent abstained
- CASE-032: No candidate met support criteria; agent abstained
- CASE-033: No candidate met support criteria; agent abstained; inferred signature Unknown differs from label Edge-Ring
- CASE-034: correct
- CASE-035: No candidate met support criteria; agent abstained; inferred signature Unknown differs from label Edge-Ring
- CASE-036: correct
- CASE-037: No candidate met support criteria; agent abstained
- CASE-038: Ranked ETCH-01A above labelled ETCH-03A; chosen SUPPORTED score=0.891, labelled SUPPORTED score=0.653
- CASE-039: No candidate met support criteria; agent abstained
- CASE-040: correct
- CASE-041: correct
- CASE-042: Ranked CVD-02B above labelled ETCH-03B; chosen SUPPORTED score=0.935, labelled SUPPORTED score=0.045
- CASE-043: No candidate met support criteria; agent abstained; inferred signature Unknown differs from label Loc
- CASE-044: correct
- CASE-045: No candidate met support criteria; agent abstained
- CASE-046: No candidate met support criteria; agent abstained; inferred signature Unknown differs from label Loc
- CASE-047: No candidate met support criteria; agent abstained
- CASE-048: No candidate met support criteria; agent abstained; inferred signature Unknown differs from label Loc
- CASE-049: correct
- CASE-050: No candidate met support criteria; agent abstained
- CASE-051: correct
- CASE-052: Ranked CMP-01A above labelled CMP-02A; chosen SUPPORTED score=0.907, labelled SUPPORTED score=0.829; inferred signature Unknown differs from label Scratch
- CASE-053: Ranked CMP-01A above labelled CMP-01B; chosen SUPPORTED score=0.925, labelled SUPPORTED score=0.814
- CASE-054: correct
- CASE-055: correct
- CASE-056: correct
- CASE-057: correct
- CASE-058: No candidate met support criteria; agent abstained; inferred signature Unknown differs from label Scratch
- CASE-059: Ranked ETCH-01B above labelled CMP-01B; chosen SUPPORTED score=0.095, labelled SUPPORTED score=0.070; inferred signature none differs from label Scratch
- CASE-060: correct
