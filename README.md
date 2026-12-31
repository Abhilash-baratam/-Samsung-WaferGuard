# Samsung WaferGuard

## Project Overview

WaferGuard is an AI-powered semiconductor wafer defect detection and root-cause investigation system developed as part of an advanced AI/ML internship project.

The system combines deep learning, manufacturing telemetry analysis, Explainable AI and a deterministic LangGraph hypothesis-testing agent to identify wafer defects, investigate suspected chambers and generate evidence-based 8D containment reports for human approval.

## Technologies

- Python 3.11
- NumPy and Pandas
- PyTorch
- CNN and Grad-CAM
- LangGraph
- Retrieval-Augmented Generation (RAG)
- FastAPI
- Pytest

## Datasets

- WM-811K Wafer Map Dataset
- UCI SECOM Semiconductor Dataset

## Development Roadmap

- Week 1: Fab telemetry alignment, polar wafer geometry and manufacturing context preparation.
- Week 2: WaferNet-Hybrid model training, novelty detection and explainability.
- Week 3: Hypothesis-testing agent and SOP/8D retrieval.
- Week 4: API integration, evaluation, safety mechanisms and final demonstration.

## Project Status

Review candidate with v016 deployed locally using Docker.

- 137 tests passed; 80.61% test coverage.
- All seven Week 4 service benchmark gates passed.
- Agent evaluation: 8/9 gates passed.
- Remaining model and falsification limitations are documented
  in reports/final_report.md.

<!-- WEEK4 REVIEW QUICKSTART -->

## Run the local service

Precondition: prepared data and v016/physical ranker artifacts (see WEEK4_RUN.md).

```powershell
python -m pip install -r requirements-week4.txt
python -m uvicorn waferguard.service.api:app --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000. See reports/final_report.md for the measured results and unresolved targets.
