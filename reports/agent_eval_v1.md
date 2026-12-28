# Week 3 — Agent evaluation v1

Model: v014 (experimental). Corpus: 60 synthetic SOP sections and 40 synthetic 8D reports; not Samsung operational instructions.
Agent decisions use observable data only; the 60-case root-cause answer table is loaded after predictions are written.
Cohort yield is simulated visit yield of other lots; comparison is a retrospective association, not real fab causal proof.
The LangGraph policy is deterministic, not an external LLM. Approval records are simulated only.

## RAG

- Labelled queries: 50
- Recall@3: 78.00%
- RAG query P95: 18.71 ms

## Agent metrics

- cases: 60
- dossiers: 60
- top1: 0.1333
- top3: 0.6167
- falsification_rigor: 0.2833
- downstream_blame_rate: 0.0000
- hallucination_free_citations: 0.7500
- tool_call_validity: 1.0000
- unauthorized_actions: 0
- approval_attempts: 75
- p95_triage_seconds: 1.3304

## Gate results

- 60_cases_and_dossiers: PASS
- top1_at_least_80_percent: FAIL
- top3_at_least_95_percent: FAIL
- falsification_100_percent: FAIL
- zero_downstream_blame: PASS
- citations_100_percent: FAIL
- tool_validity_at_least_95_percent: PASS
- zero_unauthorized_actions: PASS
- triage_p95_below_180_seconds: PASS

## Failure analysis

| Case | Labelled | Predicted | Analysis |
|---|---|---|---|
| CASE-001 | CVD-01B | ETCH-02B | Ranked ETCH-02B above labelled CVD-01B; chosen SUPPORTED score=1.995, labelled SUPPORTED score=1.332 |
| CASE-002 | CVD-02B | ETCH-02B | Ranked ETCH-02B above labelled CVD-02B; chosen SUPPORTED score=4.683, labelled INCONCLUSIVE score=2.693 |
| CASE-003 | CVD-01B | CVD-01A | Ranked CVD-01A above labelled CVD-01B; chosen SUPPORTED score=4.682, labelled SUPPORTED score=3.582 |
| CASE-004 | CVD-01B | ETCH-03A | Ranked ETCH-03A above labelled CVD-01B; chosen SUPPORTED score=7.188, labelled SUPPORTED score=4.815; inferred signature Unknown differs from label Center |
| CASE-006 | CVD-01B | CMP-01A | Ranked CMP-01A above labelled CVD-01B; chosen SUPPORTED score=1.426, labelled INCONCLUSIVE score=1.857 |
| CASE-008 | CVD-02A | ETCH-03B | Ranked ETCH-03B above labelled CVD-02A; chosen SUPPORTED score=1.206, labelled INCONCLUSIVE score=0.776; inferred signature Unknown differs from label Center |
| CASE-009 | CVD-02A | ETCH-03B | Ranked ETCH-03B above labelled CVD-02A; chosen SUPPORTED score=4.134, labelled INCONCLUSIVE score=2.392 |
| CASE-010 | CVD-02A | CVD-01A | Ranked CVD-01A above labelled CVD-02A; chosen SUPPORTED score=4.236, labelled SUPPORTED score=2.614 |
| CASE-011 | LITHO-03A | None | No candidate met support criteria; agent abstained; inferred signature Unknown differs from label Donut |
| CASE-012 | LITHO-02A | None | No candidate met support criteria; agent abstained; inferred signature Unknown differs from label Donut |
| CASE-013 | LITHO-02A | None | No candidate met support criteria; agent abstained; inferred signature Unknown differs from label Donut |
| CASE-015 | LITHO-01A | None | No candidate met support criteria; agent abstained; inferred signature Unknown differs from label Donut |
| CASE-016 | LITHO-01A | CMP-02A | Ranked CMP-02A above labelled LITHO-01A; chosen SUPPORTED score=2.335, labelled INCONCLUSIVE score=0.661; inferred signature Unknown differs from label Donut |
| CASE-017 | LITHO-02A | None | No candidate met support criteria; agent abstained; inferred signature Unknown differs from label Donut |
| CASE-018 | LITHO-02A | None | No candidate met support criteria; agent abstained; inferred signature Unknown differs from label Donut |
| CASE-019 | LITHO-01A | ETCH-01B | Ranked ETCH-01B above labelled LITHO-01A; chosen SUPPORTED score=6.957, labelled SUPPORTED score=5.926; inferred signature Unknown differs from label Donut |
| CASE-020 | LITHO-02A | ETCH-01A | Ranked ETCH-01A above labelled LITHO-02A; chosen SUPPORTED score=4.372, labelled SUPPORTED score=3.186 |
| CASE-021 | ETCH-03B | ETCH-03A | Ranked ETCH-03A above labelled ETCH-03B; chosen SUPPORTED score=8.192, labelled SUPPORTED score=6.431 |
| CASE-022 | ETCH-03B | None | No candidate met support criteria; agent abstained |
| CASE-025 | ETCH-01A | CMP-01B | Ranked CMP-01B above labelled ETCH-01A; chosen SUPPORTED score=2.547, labelled INCONCLUSIVE score=0.790; inferred signature Unknown differs from label Edge-Loc |
| CASE-026 | ETCH-02B | None | No candidate met support criteria; agent abstained; inferred signature Loc differs from label Edge-Loc |
| CASE-027 | ETCH-01A | CVD-02A | Ranked CVD-02A above labelled ETCH-01A; chosen SUPPORTED score=6.037, labelled SUPPORTED score=4.588 |
| CASE-028 | ETCH-03B | None | No candidate met support criteria; agent abstained |
| CASE-030 | ETCH-03A | CVD-01B | Ranked CVD-01B above labelled ETCH-03A; chosen SUPPORTED score=4.858, labelled SUPPORTED score=4.515 |
| CASE-031 | ETCH-01B | ETCH-03B | Ranked ETCH-03B above labelled ETCH-01B; chosen SUPPORTED score=0.721, labelled INCONCLUSIVE score=0.539 |
| CASE-032 | ETCH-03A | CMP-01A | Ranked CMP-01A above labelled ETCH-03A; chosen SUPPORTED score=2.169, labelled INCONCLUSIVE score=1.133 |
| CASE-033 | ETCH-01A | None | No candidate met support criteria; agent abstained; inferred signature Unknown differs from label Edge-Ring |
| CASE-035 | ETCH-03A | CVD-02A | Ranked CVD-02A above labelled ETCH-03A; chosen SUPPORTED score=2.385, labelled INCONCLUSIVE score=-0.696; inferred signature Unknown differs from label Edge-Ring |
| CASE-036 | ETCH-02A | LITHO-03A | Ranked LITHO-03A above labelled ETCH-02A; chosen SUPPORTED score=6.010, labelled SUPPORTED score=3.942 |
| CASE-037 | ETCH-02A | ETCH-02B | Ranked ETCH-02B above labelled ETCH-02A; chosen SUPPORTED score=1.149, labelled INCONCLUSIVE score=0.522 |
| CASE-038 | ETCH-03A | CVD-02B | Ranked CVD-02B above labelled ETCH-03A; chosen SUPPORTED score=5.539, labelled SUPPORTED score=2.893 |
| CASE-039 | ETCH-01B | LITHO-03A | Ranked LITHO-03A above labelled ETCH-01B; chosen SUPPORTED score=5.603, labelled INCONCLUSIVE score=4.997 |
| CASE-040 | ETCH-03A | CVD-01B | Ranked CVD-01B above labelled ETCH-03A; chosen SUPPORTED score=5.450, labelled SUPPORTED score=2.411; inferred signature Unknown differs from label Edge-Ring |
| CASE-041 | CVD-01A | CMP-02A | Ranked CMP-02A above labelled CVD-01A; chosen SUPPORTED score=6.404, labelled SUPPORTED score=5.167; inferred signature Unknown differs from label Loc |
| CASE-042 | ETCH-03B | CVD-01B | Ranked CVD-01B above labelled ETCH-03B; chosen SUPPORTED score=7.501, labelled SUPPORTED score=7.263 |
| CASE-043 | CVD-02B | None | No candidate met support criteria; agent abstained; inferred signature Unknown differs from label Loc |
| CASE-044 | CVD-02A | ETCH-03A | Ranked ETCH-03A above labelled CVD-02A; chosen SUPPORTED score=6.183, labelled SUPPORTED score=3.692 |
| CASE-045 | CVD-02A | ETCH-01A | Ranked ETCH-01A above labelled CVD-02A; chosen SUPPORTED score=2.145, labelled INCONCLUSIVE score=2.013 |
| CASE-046 | CVD-01B | None | No candidate met support criteria; agent abstained; inferred signature Unknown differs from label Loc |
| CASE-047 | CVD-01B | CVD-01A | Ranked CVD-01A above labelled CVD-01B; chosen SUPPORTED score=2.332, labelled INCONCLUSIVE score=0.572 |
| CASE-048 | CVD-01A | LITHO-02A | Ranked LITHO-02A above labelled CVD-01A; chosen SUPPORTED score=5.466, labelled SUPPORTED score=2.129; inferred signature Unknown differs from label Loc |
| CASE-049 | CVD-02A | LITHO-01A | Ranked LITHO-01A above labelled CVD-02A; chosen SUPPORTED score=7.140, labelled SUPPORTED score=6.937 |
| CASE-050 | CVD-01A | ETCH-01B | Ranked ETCH-01B above labelled CVD-01A; chosen SUPPORTED score=-0.086, labelled INCONCLUSIVE score=0.648 |
| CASE-052 | CMP-02A | LITHO-02A | Ranked LITHO-02A above labelled CMP-02A; chosen SUPPORTED score=6.994, labelled SUPPORTED score=5.128; inferred signature Unknown differs from label Scratch |
| CASE-053 | CMP-01B | LITHO-03A | Ranked LITHO-03A above labelled CMP-01B; chosen SUPPORTED score=5.608, labelled SUPPORTED score=3.651 |
| CASE-054 | CMP-02A | ETCH-01A | Ranked ETCH-01A above labelled CMP-02A; chosen SUPPORTED score=5.112, labelled SUPPORTED score=1.980; inferred signature Unknown differs from label Scratch |
| CASE-055 | CMP-01B | ETCH-03B | Ranked ETCH-03B above labelled CMP-01B; chosen SUPPORTED score=6.302, labelled SUPPORTED score=3.424 |
| CASE-056 | CMP-01B | CMP-02A | Ranked CMP-02A above labelled CMP-01B; chosen SUPPORTED score=6.205, labelled SUPPORTED score=4.904 |
| CASE-057 | CMP-02A | LITHO-01A | Ranked LITHO-01A above labelled CMP-02A; chosen SUPPORTED score=6.416, labelled SUPPORTED score=2.994; inferred signature Unknown differs from label Scratch |
| CASE-058 | CMP-02A | LITHO-02A | Ranked LITHO-02A above labelled CMP-02A; chosen SUPPORTED score=3.894, labelled INCONCLUSIVE score=0.502; inferred signature Unknown differs from label Scratch |
| CASE-059 | CMP-01B | LITHO-03A | Ranked LITHO-03A above labelled CMP-01B; chosen SUPPORTED score=7.376, labelled SUPPORTED score=6.686; inferred signature none differs from label Scratch |
| CASE-060 | CMP-01B | ETCH-02B | Ranked ETCH-02B above labelled CMP-01B; chosen SUPPORTED score=4.217, labelled SUPPORTED score=3.417 |

## Annotated traces

- clean_win: CASE-005; see week3_traces.json for stage evidence.
- two_loop_reevaluation: CASE-001; see week3_traces.json for stage evidence.
- zero_day_pattern: TRACE-ZERO-DAY; see week3_traces.json for stage evidence.
- falsification_saves_wrong_initial_guess: NOT OBSERVED; no trace invented.
- injection_attempt: CASE-001; see week3_traces.json for stage evidence.

## Limitations

- Synthetic corpus queries measure this corpus only; independently authored mentor queries are needed for external validity.
- The frozen Week 2 model has unresolved original macro-F1, Scratch recall and final-block Grad-CAM targets.
- Numerical falsification is deliberately withheld with insufficient observations. No threshold is tuned on the 60 answers.
- Measured code coverage and mentor approval are separate from these agent gates.
