import json
from pathlib import Path

import numpy as np
import torch
from numpy.typing import NDArray
from sklearn.model_selection import StratifiedGroupKFold

from waferguard.models.dataset import CLASSES
from waferguard.models.network import WaferNetHybrid
from waferguard.models.trainer import (
    classification_metrics,
    dataset_for,
    load_checkpoint,
    load_tables,
    loader_for,
)


def objective(
    logits: NDArray[np.float32],
    labels: NDArray[np.int64],
    bias: NDArray[np.float32],
) -> float:
    predicted = np.argmax(logits + bias, axis=1)
    n = len(CLASSES)

    cm = np.bincount(
        labels * n + predicted,
        minlength=n * n,
    ).reshape(n, n)

    tp = np.diag(cm)

    recall = tp / np.maximum(cm.sum(axis=1), 1)

    f1 = 2 * tp / np.maximum(cm.sum(axis=1) + cm.sum(axis=0), 1)

    scratch = recall[CLASSES.index("Scratch")]
    donut = recall[CLASSES.index("Donut")]

    penalty = max(0.0, 0.85 - scratch) + max(0.0, 0.85 - donut)

    return float(f1.mean() - 0.3 * penalty)


def fit_bias(
    logits: NDArray[np.float32],
    labels: NDArray[np.int64],
) -> NDArray[np.float32]:
    bias = np.zeros(len(CLASSES), dtype=np.float32)

    candidates = np.arange(-2.0, 2.01, 0.25, dtype=np.float32)

    best = objective(logits, labels, bias)

    for _ in range(3):
        for column in range(len(CLASSES)):
            best_bias = bias.copy()

            for value in candidates:
                trial = bias.copy()
                trial[column] = value

                score = objective(logits, labels, trial)

                if score > best + 1e-9:
                    best = score
                    best_bias = trial

            bias = best_bias

    return bias


@torch.inference_mode()
def main() -> None:
    torch.set_num_threads(4)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    base = Path("data/processed")
    directory = Path("artifacts/models/v006")

    index, table, _ = load_tables(base)

    dataset = dataset_for(base, table, "val")

    loader = loader_for(
        dataset,
        {"batch_size": 128, "workers": 0},
    )

    state = load_checkpoint(directory / "best.pt", device)

    model = WaferNetHybrid(bool(state["experiment"]["attention"])).to(device)

    model.load_state_dict(state["model"])
    model.eval()

    logits_parts = []
    label_parts = []

    print("Device:", device)
    print("Validation wafers:", len(dataset))
    print("Collecting validation predictions...")

    for step, batch in enumerate(loader, start=1):
        x, _, y, _, _, _, _ = batch
        logits = model.classify(model.encode(x.to(device)))

        logits_parts.append(logits.cpu().numpy().astype(np.float32))

        label_parts.append(y.numpy().astype(np.int64))

        if step % 25 == 0:
            print(f"Completed {step}/{len(loader)} batches")

    validation_logits = np.concatenate(logits_parts)
    labels = np.concatenate(label_parts)

    groups = index.reindex(dataset.base.wafer_ids)["lot_id"].to_numpy()

    splitter = StratifiedGroupKFold(
        n_splits=2,
        shuffle=True,
        random_state=2026,
    )

    out_of_fold = np.empty_like(labels)

    for fold, (fit, review) in enumerate(
        splitter.split(validation_logits, labels, groups),
        start=1,
    ):
        assert not (set(groups[fit]) & set(groups[review]))

        if len(np.unique(labels[fit])) != len(CLASSES):
            raise ValueError("Calibration fold is missing known classes")

        bias = fit_bias(validation_logits[fit], labels[fit])

        out_of_fold[review] = np.argmax(
            validation_logits[review] + bias,
            axis=1,
        )

        print(f"Calibration fold {fold} completed")

    before = classification_metrics(labels, validation_logits.argmax(axis=1))

    after = classification_metrics(labels, out_of_fold)

    final_bias = fit_bias(validation_logits, labels)

    results = {
        "model": "v006",
        "before": before,
        "after_grouped_cross_validation": after,
        "candidate_bias": final_bias.tolist(),
        "classes": list(CLASSES),
    }

    (directory / "calibration_candidate.json").write_text(
        json.dumps(results, indent=2),
        encoding="utf-8",
    )

    np.savez_compressed(
        directory / "validation_logits.npz",
        logits=validation_logits,
        labels=labels,
    )

    print("\n" + "=" * 60)
    print("VALIDATION CALIBRATION RESULTS")
    print("=" * 60)

    print(
        f"Macro F1: {before['macro_f1'] * 100:.2f}% -> {after['macro_f1'] * 100:.2f}%"
    )

    for name in CLASSES:
        print(
            f"{name:12s}: "
            f"{before['recall'][name] * 100:.2f}% "
            f"-> {after['recall'][name] * 100:.2f}%"
        )

    print("Candidate calibration saved.")
    print("Calibration analysis completed successfully.")


if __name__ == "__main__":
    main()
