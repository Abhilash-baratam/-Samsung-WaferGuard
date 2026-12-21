import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from torch.utils.data import DataLoader

from waferguard.evaluation.novelty_eval import evaluate_scores
from waferguard.models.dataset import CLASSES
from waferguard.models.gradcam import gradcam, peak_hits
from waferguard.models.losses import masked_recon_mse
from waferguard.models.network import WaferNetHybrid, WaferOutput
from waferguard.models.novelty import (
    combined_score,
    mahalanobis,
)
from waferguard.models.trainer import (
    FusionDataset,
    classification_metrics,
    load_checkpoint,
)


@torch.no_grad()
def fit_latent(
    model: WaferNetHybrid, loader: DataLoader[Any], device: torch.device
) -> tuple[Any, Any]:
    model.eval()
    n = 0
    totals = np.zeros(256, dtype=np.float64)
    second = np.zeros((256, 256), dtype=np.float64)
    for x, _, _, _, _, _, _ in loader:
        z = model.encode(x.to(device)).mean((2, 3)).cpu().numpy().astype(np.float64)
        n += len(z)
        totals += z.sum(axis=0)
        second += z.T @ z
    if n < 2:
        raise ValueError("At least two training wafers required")
    mean = totals / n
    covariance = (second - n * np.outer(mean, mean)) / (n - 1)
    precision = np.linalg.inv(covariance + 1e-3 * np.eye(256))
    return mean, precision


@torch.no_grad()
def collect(
    model: WaferNetHybrid,
    loader: DataLoader[Any],
    device: torch.device,
    mean: Any,
    precision: Any,
) -> dict[str, Any]:
    keys = ("labels", "probs", "mse", "distance", "severity", "target")
    values: dict[str, list[Any]] = {key: [] for key in keys}
    ids: list[str] = []
    model.eval()
    for x, sensors, y, severity, target, mask, wafer_ids in loader:
        out: WaferOutput = model(x.to(device), sensors.to(device))
        mse = masked_recon_mse(out.recon, target.to(device), mask.to(device))
        z = out.z.cpu().numpy().astype(np.float64)
        batch_values = (
            y.numpy(),
            out.logits.softmax(1).cpu().numpy(),
            mse.cpu().numpy(),
            mahalanobis(z, mean, precision),
            out.severity.cpu().numpy(),
            severity.numpy(),
        )
        for key, value in zip(keys, batch_values, strict=True):
            values[key].append(value)
        ids.extend(wafer_ids)
    result = {key: np.concatenate(parts) for key, parts in values.items()}
    result["ids"] = np.asarray(ids, dtype=str)
    return result


def evaluate_run(
    directory: Path,
    device: torch.device,
    train: DataLoader[Any],
    val: DataLoader[Any],
    test: DataLoader[Any],
    zero: DataLoader[Any],
    index: pd.DataFrame,
    scaler: dict[str, Any],
) -> dict[str, Any]:
    state = load_checkpoint(directory / "best.pt", device)
    model = WaferNetHybrid(bool(state["experiment"]["attention"])).to(device)
    model.load_state_dict(state["model"])
    mean, precision = fit_latent(model, train, device)
    v = collect(model, val, device, mean, precision)
    t = collect(model, test, device, mean, precision)
    u = collect(model, zero, device, mean, precision)
    novelty, settings, arrays = evaluate_scores(v, t, u, index)
    metrics = {
        "experiment": state["experiment"],
        "epoch": state["epoch"],
        "validation": classification_metrics(v["labels"], v["probs"].argmax(axis=1)),
        "test": classification_metrics(t["labels"], t["probs"].argmax(axis=1)),
        "severity_mae_percentage_points": float(
            100 * np.abs(t["severity"] - t["target"]).mean()
        ),
        "novelty": novelty,
    }
    settings["severity_target"] = "wafer fail_ratio (yield-loss proxy)"
    (directory / "thresholds.yaml").write_text(
        yaml.safe_dump(settings), encoding="utf-8"
    )
    (directory / "sensor_scaler.json").write_text(
        json.dumps(scaler, indent=2), encoding="utf-8"
    )
    np.savez_compressed(
        directory / "novelty_reference.npz",
        mean=mean,
        precision=precision,
        ref_mse=v["mse"],
        ref_distance=v["distance"],
        ref_combined=combined_score(v["mse"], v["distance"], v["mse"], v["distance"]),
    )
    np.savez_compressed(
        directory / "evaluation.npz",
        **arrays,
        test_labels=t["labels"],
        test_probs=t["probs"],
    )
    marker = directory / "metrics.tmp"
    marker.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    marker.replace(directory / "metrics.json")
    return metrics


def savefig(fig: Any, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def performance_figures(directory: Path, figures: Path) -> None:
    figures.mkdir(parents=True, exist_ok=True)
    with np.load(directory / "evaluation.npz", allow_pickle=False) as data:
        labels, probs = data["test_labels"], data["test_probs"]
        truth, scores, mse = data["truth"], data["score"], data["mse"]
    fig, ax = plt.subplots(figsize=(9, 7))
    ConfusionMatrixDisplay.from_predictions(
        labels,
        probs.argmax(1),
        labels=list(range(len(CLASSES))),
        display_labels=list(CLASSES),
        xticks_rotation=45,
        ax=ax,
        cmap="Blues",
    )
    savefig(fig, figures / "week2_confusion_matrix.png")
    fig, ax = plt.subplots(figsize=(8, 6))
    for i, name in enumerate(CLASSES):
        precision, recall, _ = precision_recall_curve(labels == i, probs[:, i])
        ap = average_precision_score(labels == i, probs[:, i])
        ax.plot(recall, precision, label=f"{name} AP={ap:.3f}")
    ax.set(xlabel="Recall", ylabel="Precision")
    ax.legend()
    savefig(fig, figures / "week2_precision_recall.png")
    fig, ax = plt.subplots()
    bins = np.histogram_bin_edges(mse, bins=60).tolist()
    ax.hist(mse[truth == 0], bins=bins, density=True, alpha=0.6, label="Known")
    ax.hist(mse[truth == 1], bins=bins, density=True, alpha=0.6, label="Zero-day")
    ax.set(xlabel="Masked reconstruction MSE", ylabel="Density")
    ax.legend()
    savefig(fig, figures / "week2_mse_histogram.png")
    fig, ax = plt.subplots()
    fpr, tpr, _ = roc_curve(truth, scores)
    ax.plot(fpr, tpr, label=f"AUROC={roc_auc_score(truth, scores):.3f}")
    ax.plot([0, 1], [0, 1], "--")
    ax.set(xlabel="False positive rate", ylabel="True positive rate")
    ax.legend()
    savefig(fig, figures / "week2_roc.png")


def explainability(
    directory: Path,
    figures: Path,
    dataset: FusionDataset,
    device: torch.device,
    sample_count: int = 100,
) -> dict[str, Any]:
    state = load_checkpoint(directory / "best.pt", device)
    model = WaferNetHybrid(bool(state["experiment"]["attention"])).to(device)
    model.load_state_dict(state["model"])
    model.eval()
    rng = np.random.default_rng(2026)
    labels = dataset.base.labels
    # Random seeded, approximately balanced sample of six known defect classes.
    pools = [
        rng.permutation(np.flatnonzero(labels == i)).tolist()
        for i, c in enumerate(CLASSES)
        if c != "none"
    ]
    selected: list[int] = []
    while len(selected) < sample_count and any(pools):
        for pool in pools:
            if pool and len(selected) < sample_count:
                selected.append(int(pool.pop()))
    hits: list[bool] = []
    rows: list[dict[str, Any]] = []
    for pos in selected:
        x, _, label, _, target, _, wafer_id = dataset[pos]
        if not target[1].any():
            rows.append(
                {
                    "wafer_id": wafer_id,
                    "actual": CLASSES[label],
                    "predicted": "",
                    "hit": False,
                    "note": "no failing pixel",
                }
            )
            hits.append(False)
            continue
        cam, predicted = gradcam(model, x[None].to(device))
        hit = bool(peak_hits(cam.cpu(), target[1][None])[0])
        hits.append(hit)
        rows.append(
            {
                "wafer_id": wafer_id,
                "actual": CLASSES[label],
                "predicted": CLASSES[int(predicted.item())],
                "hit": hit,
                "note": "",
            }
        )
    figures.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(directory / "gradcam_localization.csv", index=False)
    fig, axes = plt.subplots(len(CLASSES), 4, figsize=(9, 15))
    recon_fig, recon_axes = plt.subplots(len(CLASSES), 2, figsize=(5, 15))
    for i, name in enumerate(CLASSES):
        positions = np.flatnonzero(labels == i)[:2]
        for j, pos in enumerate(positions):
            x, sensors, _, _, target, _, _ = dataset[int(pos)]
            cam, prediction = gradcam(model, x[None].to(device))
            with torch.no_grad():
                out: WaferOutput = model(x[None].to(device), sensors[None].to(device))
            display = target[0].numpy() + 2 * target[1].numpy()
            axes[i, 2 * j].imshow(display, cmap="viridis", vmin=0, vmax=2)
            axes[i, 2 * j].set_title(name)
            axes[i, 2 * j + 1].imshow(display, cmap="gray", vmin=0, vmax=2)
            axes[i, 2 * j + 1].imshow(
                cam[0].cpu().numpy(), cmap="jet", alpha=0.5, vmin=0, vmax=1
            )
            axes[i, 2 * j + 1].set_title(CLASSES[int(prediction.item())])
            if j == 0:
                recon = out.recon[0].cpu().numpy()
                recon_axes[i, 0].imshow(display, cmap="viridis", vmin=0, vmax=2)
                recon_axes[i, 0].set_title(name)
                recon_axes[i, 1].imshow(
                    recon[0] + 2 * recon[1], cmap="viridis", vmin=0, vmax=2
                )
                recon_axes[i, 1].set_title("Reconstruction")
    for ax in list(axes.flat) + list(recon_axes.flat):
        ax.axis("off")
    savefig(fig, figures / "week2_gradcam_grid.png")
    savefig(recon_fig, figures / "week2_reconstruction.png")
    results = {
        "checked": len(hits),
        "peak_hits": sum(hits),
        "localization_rate": float(np.mean(hits)) if hits else 0.0,
    }
    (directory / "gradcam_metrics.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8"
    )
    return results
