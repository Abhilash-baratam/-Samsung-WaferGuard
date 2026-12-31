# Week 4 architecture decisions

## ADR 1 — Keep the frozen v014 and baseline rules

v015 refitting produced no validation improvement. No test data were accessed in that follow-up. Keep v014 and the physical ranker; do not promote an unvalidated model or change Week 3 evidence thresholds. The live graph is deterministic LangGraph, not an external LLM.

## ADR 2 — Local, bounded service

FastAPI lifespan owns the vision model, read-only memory map, fab tables, hybrid index and two-process polar pool. Four investigation workers are allowed concurrently. Model and shared RAG encoder access are serialized to avoid unsafe concurrent gradient/encoder operations. The existing graph uses threaded cohort checks. Independent cohort/RAG probes use asyncio TaskGroup; timeout discards the result and keeps the running native thread bounded until it exits. Jobs are memory-resident; audit events persist.

## ADR 3 — Fail closed

The ranker circuit opens after three consecutive failures and permits one recovery probe. Fallback preserves cohort scores and evidence statuses, rather than manufacturing support. Authenticated engineer requests may perform one simulated approval only after every original gate passes; no real equipment adapter exists. Audit SQLite records are HMAC chained, update/delete guarded, and checked at startup and before approval. This is tamper-evident, not physically immutable against a privileged rollback of the entire database.

## ADR 4 — Deployment and metrics

A single worker avoids duplicating the heavy model and in-memory job store. Docker mounts data and models read-only. Docker image build, service benchmarks, full quality gates and final acceptance must be verified in the user's real environment. ASGI benchmark is in-process; sampled RSS excludes child-process peaks. Synthetic procedures and outcomes are not independently observed manufacturing results.
