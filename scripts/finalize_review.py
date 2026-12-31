"""Generate a measured review report and a checkpoint registry, not false passes."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    root = Path.cwd()
    reports = root / "reports"
    model = root / "artifacts/models/v014"
    results = read(reports / "week2_final_evaluation.json")
    perf_files = sorted(
        (root / "artifacts/week4").glob("benchmark-*/perf.json"),
        key=lambda p: p.stat().st_mtime,
    )
    if not perf_files:
        raise FileNotFoundError("Run the Week 4 benchmark first")
    perf = read(perf_files[-1])
    test = results["test"]
    recall = test["recall"]
    files = (
        "best.pt",
        "sensor_scaler.json",
        "novelty_reference.npz",
        "thresholds.yaml",
    )
    manifest = {
        "serving_model": "v014",
        "selection": "v015 validation refit did not improve; retain v014",
        "note": "Experimental serving version, does not meet every original gate.",
        "files": {
            f: {
                "sha256": hashlib.sha256((model / f).read_bytes()).hexdigest(),
                "size_bytes": (model / f).stat().st_size,
            }
            for f in files
        },
    }
    (reports / "model_registry_v014.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    lines = [
        "# Samsung WaferGuard — final review candidate",
        "",
        "Synthetic semiconductor-data research prototype. Review submission is not mentor acceptance.",
        "",
        "## Week 1 — data",
        "- 172,950 labelled wafers; 27 polar and 48 sensor features; 1,015 zero-day wafers.",
        "- Recorded Week 1 measured gates passed; memory saving 63.21%.",
        "",
        "## Week 2 — model",
        "- Serving model: v014. v015: no validation improvement; test split not accessed.",
        f"- Test macro-F1: {test['macro_f1']:.4%} (target 85%; {'PASS' if test['macro_f1'] >= 0.85 else 'FAIL'}).",
        f"- Scratch recall: {recall['Scratch']:.4%} (target 85%; {'PASS' if recall['Scratch'] >= 0.85 else 'FAIL'}).",
        f"- Donut recall: {recall['Donut']:.4%}.",
        f"- Novelty AUROC: {results['novelty']['auroc']:.4%}; normal false alarm: {results['novelty']['false_alarm_none']:.4%}.",
        f"- Block2 Grad-CAM: {results['block2_gradcam_test']['localization_rate']:.0%}; original block3: {results['original_gradcam_test']['localization_rate']:.0%}.",
        "- Reused test split is a regression benchmark, not an independent holdout.",
        "",
        "## Week 3 — evidence-based agent",
        "- Original measured gates: 8/9; Top-1 80%; Top-3 98.33%; falsification 9/60.",
        "- Approval remains blocked when any gate is missing. RAG uses synthetic SOP/8D documents.",
        "- Separate experimental monitor results are not counted as original gate passes.",
        "",
        "## Week 4 — measured service",
        f"- Benchmark artifact: {perf_files[-1].relative_to(root)}",
        f"- Serial/concurrent speedup: {perf['load']['speedup']:.2f}x.",
        f"- P95 investigation time: {perf['load']['client_latency_seconds']['p95']:.3f} seconds.",
        "",
    ]
    lines.extend(f"- {k}: {'PASS' if v else 'FAIL'}" for k, v in perf["gates"].items())
    if perf["agent_evaluation"]:
        lines.extend(["", "### Repeat agent regression gates", ""])
        lines.extend(
            f"- {k}: {'PASS' if v else 'FAIL'}"
            for k, v in perf["agent_evaluation"]["gates"].items()
        )
    else:
        lines.append("- Full 60-case service regression not run.")
    lines.extend(
        [
            "",
            "## Review and remaining verification",
            "",
            "- Full environment lint, strict typing, test coverage, Docker build and mentor approval must be recorded separately.",
            "- The API and dashboard are local, human-controlled, and never actuate equipment.",
            "- The circuit breaker protects the ranker; no external LLM service is currently integrated.",
            "- Independent fab measurements and a fresh test set are needed to validate missed targets.",
            "- Reproduction requires the external datasets and trained physical-ranker/model artifacts. The clean-clone full training/reproduction path is not yet verified.",
            "- See reports/perf.md, reports/week3_followup_limitations.md, reports/adr_week4.md and WEEK4_RUN.md.",
        ]
    )
    (reports / "final_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    readme = root / "README.md"
    text = readme.read_text(encoding="utf-8")
    text = text.replace(
        "an LLM-based hypothesis-testing agent",
        "a deterministic LangGraph hypothesis-testing agent",
    )
    text = text.replace(
        "Under development.",
        "Review candidate; measured limitations are listed in reports/final_report.md.",
    )
    marker = "<!-- WEEK4 REVIEW QUICKSTART -->"
    if marker not in text:
        text += "\n\n" + marker + "\n\n## Run the local service\n\n"
        text += "Precondition: prepared data and v014/physical ranker artifacts (see WEEK4_RUN.md).\n\n"
        text += "```powershell\npython -m pip install -r requirements-week4.txt\npython -m uvicorn waferguard.service.api:app --host 127.0.0.1 --port 8000\n```\n\n"
        text += "Open http://127.0.0.1:8000. See reports/final_report.md for the measured results and unresolved targets.\n"
    readme.write_text(text.rstrip() + "\n", encoding="utf-8")
    print("Review report and registry written. No model or original gates changed.")


if __name__ == "__main__":
    main()
