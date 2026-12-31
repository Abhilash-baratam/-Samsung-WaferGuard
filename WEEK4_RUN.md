# Week 4 quick start (Windows PowerShell, project root)

1. `python -m pip install -r requirements-week4.txt`
2. `python -m pytest tests/test_week4.py -q`
3. `python -m waferguard.service.benchmark --all`
4. `$env:WAFERGUARD_ENGINEER_TOKEN = [guid]::NewGuid().ToString("N")`
5. `python -m uvicorn waferguard.service.api:app --host 127.0.0.1 --port 8000`

Open http://127.0.0.1:8000. The dashboard loads the real 60-case input list.
Copy the engineer token from the terminal using `$env:WAFERGUARD_ENGINEER_TOKEN` only if you need to test authenticated approval. Keep it private. A blocked dossier cannot be approved even with valid authentication. Approval is SIMULATED_ONLY.

Use a second PowerShell terminal or stop the server with Ctrl+C before running quality checks:
```powershell
python -m ruff check waferguard/service tests/test_week4.py --fix
python -m ruff format waferguard/service tests/test_week4.py
python -m mypy --strict waferguard
python -m pytest --cov=waferguard --cov-report=term-missing --cov-fail-under=80
git diff --check
git status --short
```

The real benchmark writes `reports/perf.md` and a unique directory under
`artifacts/week4/benchmark-*/` with prediction traces, measured JSON and
audit export. `--all` repeats all 60 cases after the 20-concurrent load test;
omit it for the quick 20-case performance benchmark. This does not change the
original 60-case report. The service loads v016 and the existing physical ranker.
v014 is retained as a historical checkpoint.
The benchmark reports vision P95 both without Grad-CAM and with the default
Grad-CAM path; the latter is the relevant full-vision latency gate.

Docker (optional if Docker Desktop is installed):
```powershell
docker compose up --build
```
Open the same URL. First start can download the MiniLM model. Local persistent
runtime data stay in artifacts/week4; never commit audit.key or approval databases.
Docker build and container health were verified locally with v016.
Wait until docker compose ps reports healthy before requesting /health.
Engineer authentication was not configured in the verified deployment.

Current limits: local synthetic demo, not production equipment; original numerical
falsification remains unresolved. Do not report all gates passed unless the new
measurements show it. The original benchmark has been used repeatedly, so a fresh
mentor-approved holdout is required for independent validation. Actual LLM
failure cannot be demonstrated because the current agent has no external LLM.
