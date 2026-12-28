# WaferGuard Week 3

This package adds source code and tests only. No earlier source, processed data,
checkpoint or threshold is overwritten by the installer.

## Run from the Samsung-WaferGuard project root with the existing .venv activated

    python -m pip install -r requirements-week3.txt
    python -m pip check
    python -m pytest tests/test_week3.py tests/test_week3_vision.py -q
    python -m waferguard.evaluation.agent_eval
    python -m ruff check .
    python -m ruff format --check .
    python -m mypy --strict waferguard
    python -m pytest --cov=waferguard --cov-report=term-missing --cov-fail-under=80

The first RAG run downloads the public all-MiniLM-L6-v2 embedding model;
internet access is needed on that first run. No LLM API key or cloud GPU is
required. The LangGraph agent has a deterministic evidence-ranking policy.
Actual v014 model weights and all Week 1 data remain local. There is no training.

The RAG corpus contains 60 synthetic SOP sections and 40 synthetic illustrative
8D documents (80 sections), 50 labelled query examples. They are not actual
Samsung procedures. The queries are authored against the synthetic clauses and
do not certify retrieval of real operational procedures.

The evaluation writes predictions for all 60 cases before accessing the hidden
answer parquet. It reports failures, does not tune on the answer set, and
does not fake missing evidence. For rare zero-day / adversarial traces, separate
demonstrations are clearly labelled. A missing trace is explicitly reported.

## Outputs

- data/sop/fab_8d_manuals.json (synthetic)
- eval_sets/sop_queries.jsonl and attacks.jsonl
- artifacts/week3/rag/sections.faiss and manifest.json
- artifacts/week3/rag_metrics.json
- artifacts/week3/predictions.jsonl and metrics.json
- reports/agent_eval_v1.md
- reports/week3.md and week3_traces.json

Never connect this demo to actual equipment. ApprovalGate only creates a local
SQLite simulated approval audit record. A human must hold the signing secret.
