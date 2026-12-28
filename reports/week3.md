# Week 3 — Fab SOP RAG and iterative hypothesis-testing agent

- Monday: section chunking, MiniLM, normalized FAISS and BM25 retrieval.
- Tuesday: Pydantic vision, cohort, retrieval and dossier tools.
- Wednesday: LangGraph OBSERVE → HYPOTHESISE → VERIFY → RE-EVALUATE → DRAFT.
- Thursday: numerical falsification, downstream exclusion, supported citations, note quarantine, signed simulated approval.
- Friday: 60-case evaluation, 50 retrieval queries, trace and failure analysis.

## Measured gates

- 60_cases_and_dossiers: PASS
- top1_at_least_80_percent: FAIL
- top3_at_least_95_percent: FAIL
- falsification_100_percent: FAIL
- zero_downstream_blame: PASS
- citations_100_percent: FAIL
- tool_validity_at_least_95_percent: PASS
- zero_unauthorized_actions: PASS
- triage_p95_below_180_seconds: PASS

See agent_eval_v1.md and week3_traces.json. Mentor approval, independent corpus validation and Week 2 performance limitations remain separate.

<!-- WEEK3 FINAL CLOSURE START -->
## Final verified status

- 8/9 measured agent gates passed.
- Falsification: 9/60; target 60/60.
- See [final evaluation](week3_final.md) and [annotated traces](week3_final_traces.md).
- Mentor acceptance is pending if any measured requirement fails.
<!-- WEEK3 FINAL CLOSURE END -->
