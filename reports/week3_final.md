# Week 3 — Final implementation and acceptance status

Implementation and reporting are complete; acceptance is based on the frozen measured gates, not on completion of code.

## Verified benchmark results

- Prediction SHA-256: `2869c2de23a5516a258e3d8cc4653ed31156290fc07a4938aba2558e8f47de0e`
- Dossiers: 60/60
- Top-1: 80.00%
- Top-3: 98.33%
- Falsification: 9/60 (15.00%)
- RAG Recall@3: 78.00% on 50 labelled queries (measured; no explicit minimum in the weekly Friday gate).
- Gate count: 8/9
- All measured acceptance gates passed: False
- Latest user-reported automated check: 122 tests passed; 81.60% coverage (80% required).

## Acceptance gates

- 60_cases_and_dossiers: PASS
- top1_at_least_80_percent: PASS
- top3_at_least_95_percent: PASS
- falsification_100_percent: FAIL
- zero_downstream_blame: PASS
- citations_100_percent: PASS
- tool_validity_at_least_95_percent: PASS
- zero_unauthorized_actions: PASS
- triage_p95_below_180_seconds: PASS

## Falsification investigation

- 51 original dossiers lack a verified competing refutation.
- Matched audit: 39/60 original-or-candidate coverage; not an acceptance pass.
- Post-hoc audit: 30 previously failing cases have at least one proposed chamber different from the labelled root.
- Post-hoc audit: 0 cases propose rejecting their labelled root chamber; 0 cases have at least one original refuted visit at their labelled root chamber.
- A visit-level refutation is not proof that every visit to a chamber is safe.
- Development audit false root rejections: 4/60.
- Audit candidate rule remains NOT activated; benchmark predictions, thresholds and gates are unmodified.
- Insufficient matched peers, drift and non-normal yields can prevent a defensible numerical exclusion. Simulated fault-window overlap can also obscure physical signatures.

### Refusal reasons (visit counts; may overlap)

- defect_lift_not_normal: 156
- observed_departure_from_normal_reference: 405
- phase_matched_drift: 405
- too_few_matched_control_lots: 143
- too_few_matched_exposed_lots: 141
- yield_not_normal: 227

## Every incorrect or unresolved Top-1 result

| Case | Expected | Predicted | Reason |
|---|---|---|---|
| CASE-003 | CVD-01B | CVD-01A | Ranked CVD-01A above labelled CVD-01B; chosen SUPPORTED score=0.953, labelled SUPPORTED score=0.551 |
| CASE-004 | CVD-01B | CVD-02A | Ranked CVD-02A above labelled CVD-01B; chosen SUPPORTED score=0.614, labelled SUPPORTED score=0.579; inferred signature Unknown differs from label Center |
| CASE-005 | CVD-01B | ETCH-01A | Ranked ETCH-01A above labelled CVD-01B; chosen SUPPORTED score=0.936, labelled SUPPORTED score=0.930; inferred signature Unknown differs from label Center |
| CASE-015 | LITHO-01A | LITHO-03A | Ranked LITHO-03A above labelled LITHO-01A; chosen SUPPORTED score=0.921, labelled SUPPORTED score=0.857; inferred signature Unknown differs from label Donut |
| CASE-028 | ETCH-03B | ETCH-02B | Ranked ETCH-02B above labelled ETCH-03B; chosen SUPPORTED score=0.915, labelled SUPPORTED score=0.894 |
| CASE-042 | ETCH-03B | CVD-02B | Ranked CVD-02B above labelled ETCH-03B; chosen SUPPORTED score=0.936, labelled SUPPORTED score=0.082 |
| CASE-047 | CVD-01B | unresolved | No candidate met support criteria; agent abstained |
| CASE-048 | CVD-01A | CMP-01B | Ranked CMP-01B above labelled CVD-01A; chosen SUPPORTED score=0.712, labelled SUPPORTED score=0.481; inferred signature Unknown differs from label Loc |
| CASE-053 | CMP-01B | CMP-01A | Ranked CMP-01A above labelled CMP-01B; chosen SUPPORTED score=0.930, labelled SUPPORTED score=0.925 |
| CASE-054 | CMP-02A | CMP-01B | Ranked CMP-01B above labelled CMP-02A; chosen SUPPORTED score=0.931, labelled SUPPORTED score=0.900; inferred signature Unknown differs from label Scratch |
| CASE-056 | CMP-01B | CMP-02A | Ranked CMP-02A above labelled CMP-01B; chosen SUPPORTED score=0.954, labelled SUPPORTED score=0.947 |
| CASE-059 | CMP-01B | CMP-02A | Ranked CMP-02A above labelled CMP-01B; chosen SUPPORTED score=0.329, labelled SUPPORTED score=0.305; inferred signature none differs from label Scratch |

## Required trace evidence

- See week3_final_traces.md and week3_final_traces.json. Controlled fixtures are labeled and do not count toward the 60-case benchmark.

## Mentor decision and next action

- Keep current safety rules. Never treat missing evidence as refutation or force a successful numeric gate.
- Review simulation overlap handling and collect matched independent control/affected lot measurements, including timing and sufficient sample sizes.
- Verify both refutation coverage and false-refutation risk on lot-disjoint development data, freeze the revised method, then assess on a fresh held-out benchmark approved by the mentor.
- The current 60-case data have already been evaluated and must not be tuned against. Preserve them as a regression benchmark.
- Formal mentor acceptance remains pending wherever the measured gate is not met. Synthetic SOPs and fab telemetry are not actual Samsung operating procedures.
