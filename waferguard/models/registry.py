import json
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from waferguard.models.dataset import CLASSES


def write_registry(
    root: Path,
    results: list[dict[str, Any]],
    winner: str,
    gradcam: dict[str, Any],
    overfit: dict[str, Any],
) -> dict[str, bool]:
    baseline_path = root / "artifacts/models/baseline/metrics.json"
    baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
    best = next(r for r in results if r["version"] == winner)
    test = best["test"]
    novelty = best["novelty"]
    baseline_f1 = float(baseline["results"]["test"]["macro_f1"])
    gates = {
        "12_experiments": len(results) >= 12,
        "macro_f1_at_least_085": test["macro_f1"] >= 0.85,
        "beats_baseline": test["macro_f1"] > baseline_f1,
        "scratch_recall_at_least_085": test["recall"]["Scratch"] >= 0.85,
        "donut_recall_at_least_085": test["recall"]["Donut"] >= 0.85,
        "zero_day_auroc_at_least_090": novelty["auroc"] >= 0.90,
        "none_false_alarm_at_most_002": novelty["false_alarm_none"] <= 0.02,
        "gradcam_100_maps": gradcam["checked"] >= 100,
        "gradcam_localization_at_least_085": gradcam["localization_rate"] >= 0.85,
        "one_batch_overfit": overfit["accuracy"] >= 0.99
        and overfit["final_loss"] < 0.1,
    }
    paths = root / "artifacts/models"
    registry = {
        "selected_version": winner,
        "selection": "validation macro-F1, then CWR",
        "baseline_test_macro_f1": baseline_f1,
        "runs": results,
        "gradcam": gradcam,
        "one_batch_overfit": overfit,
        "gates": gates,
    }
    (paths / "week2_registry.json").write_text(
        json.dumps(registry, indent=2), encoding="utf-8"
    )
    configs = root / "configs"
    chosen = paths / winner / "thresholds.yaml"
    configuration = yaml.safe_load(chosen.read_text(encoding="utf-8"))
    configuration["model_version"] = winner
    (configs / "thresholds.yaml").write_text(
        yaml.safe_dump(configuration), encoding="utf-8"
    )
    rows = []
    for result in results:
        row = {
            "version": result["version"],
            **result["experiment"],
            "val_macro_f1": result["validation"]["macro_f1"],
            "test_macro_f1": result["test"]["macro_f1"],
            "test_cwr": result["test"]["cwr"],
            "auroc": result["novelty"]["auroc"],
            "false_alarm_none": result["novelty"]["false_alarm_none"],
            "severity_mae_pp": result["severity_mae_percentage_points"],
        }
        row.update({f"recall_{c}": result["test"]["recall"][c] for c in CLASSES})
        rows.append(row)
    report_dir = root / "reports"
    report_dir.mkdir(exist_ok=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(report_dir / "week2_experiments.csv", index=False)
    lines = [
        "<!-- WEEK2 GENERATED RESULTS -->",
        "",
        "## WaferNet-Hybrid results",
        "",
        f"- Selected checkpoint: {winner} (validation macro-F1, then CWR).",
        f"- Baseline test macro-F1: {baseline_f1:.4f}.",
        f"- Selected CNN test macro-F1: {test['macro_f1']:.4f}.",
        f"- Cost-weighted recall: {test['cwr']:.4f}.",
        f"- Zero-day AUROC: {novelty['auroc']:.4f}.",
        f"- Normal-wafer false alarm rate: {novelty['false_alarm_none']:.2%}.",
        f"- Zero-day detection recall: {novelty['zero_day_recall']:.2%}.",
        f"- Observed false discovery rate: {novelty['observed_fdr']:.2%}.",
        f"- Severity MAE: {best['severity_mae_percentage_points']:.3f} percentage points.",
        f"- Grad-CAM: {gradcam['peak_hits']}/{gradcam['checked']} peaks on failing dies.",
        "",
        "### Test recall by class",
        "",
    ]
    lines.extend(f"- {c}: {test['recall'][c]:.4f}" for c in CLASSES)
    lines.extend(
        [
            "",
            "### Experiment results",
            "",
            "| Experiment | Gamma | Attention | Augmentation | Lambda-r | Val F1 | Test F1 | CWR | AUROC | FAR (none) |",
            "|---|---:|---|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in rows:
        lines.append(
            f"| {row['name']} | {row['gamma']} | {row['attention']} | "
            f"{row['augmentation']} | {row['lambda_r']} | {row['val_macro_f1']:.4f} | "
            f"{row['test_macro_f1']:.4f} | {row['test_cwr']:.4f} | "
            f"{row['auroc']:.4f} | {row['false_alarm_none']:.2%} |"
        )
    lines.extend(
        [
            "",
            "Full per-class results: week2_experiments.csv.",
            "",
            "### Method and limitations",
            "",
            "- Focal loss uses inverse-square-root frequency weights and compares gamma 0, 1, 2 and 3.",
            "- Masked reconstruction excludes pixels outside the wafer. Augmented inputs and clean reconstruction targets share geometry.",
            "- Severity uses die failure ratio as a yield-loss proxy, not independently observed fab excursion severity.",
            "- Sensor data are the Week 1 SECOM-based simulated fab context; scaling is fitted on training only.",
            "- Thresholds are fitted on known validation wafers. Mahalanobis uses training embeddings with ridge 0.001.",
            (
                "- Final novelty combines empirical ranks and applies BH per lot with q=0.05. "
                "Correlated wafers and discrete scores can affect FDR; observed FDR is reported, not guaranteed."
            ),
            "- Zero-day and test results are not used to choose the CNN checkpoint.",
            "- AMP is enabled on CUDA only; CPU runs use float32.",
            "",
            "### Threshold comparison (selected model)",
            "",
            "| Rule | Threshold | Normal false alarms | Zero-day recall |",
            "|---|---:|---:|---:|",
        ]
    )
    for name, values in novelty["threshold_comparison"].items():
        lines.append(
            f"| {name} | {values['threshold']:.6g} | "
            f"{values['false_alarm_none']:.2%} | {values['zero_day_recall']:.2%} |"
        )
    lines.extend(["", "### Mentor gate-check", ""])
    lines.extend(
        f"- {key}: {'PASS' if value else 'FAIL'}" for key, value in gates.items()
    )
    lines.extend(
        [
            "",
            "Automated correctness tests, overall code coverage, human understanding and mentor approval must be verified separately.",
            "Week 1 memory-saving gate remains unresolved unless independently revalidated.",
            "",
        ]
    )
    report = report_dir / "week2.md"
    existing = report.read_text(encoding="utf-8") if report.exists() else "# Week 2"
    prefix = existing.split("<!-- WEEK2 GENERATED RESULTS -->")[0].rstrip()
    report.write_text(prefix + "\n\n" + "\n".join(lines) + "\n", encoding="utf-8")
    return gates
