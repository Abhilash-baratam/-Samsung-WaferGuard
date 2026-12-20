import json
from pathlib import Path
from time import perf_counter

import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    f1_score,
)
from sklearn.utils.class_weight import compute_sample_weight

from waferguard.models.dataset import CLASSES

FEATURE_COLUMNS = [
    *[f"radial_{i:02d}" for i in range(10)],
    *[f"angular_{i:02d}" for i in range(16)],
    "line_ness",
]


def main() -> None:
    start = perf_counter()

    base = Path("data/processed")
    output = Path("artifacts/models/baseline")
    figures = Path("reports/figures")

    output.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)

    index = pd.read_parquet(base / "wafer_maps_index.parquet")

    polar = pd.read_parquet(base / "polar_features.parquet")

    data = index[["wafer_id", "lot_id", "failure_type", "split"]].merge(
        polar,
        on="wafer_id",
        validate="one_to_one",
    )

    assert len(data) == len(index)

    data["split"] = data["split"].astype(str)
    data["failure_type"] = data["failure_type"].astype(str)

    train = data.loc[data["split"] == "train"]
    val = data.loc[data["split"] == "val"]
    test = data.loc[data["split"] == "test"]

    assert not (set(train["lot_id"]) & set(val["lot_id"]))
    assert not (set(train["lot_id"]) & set(test["lot_id"]))
    assert not (set(val["lot_id"]) & set(test["lot_id"]))

    for frame in (train, val, test):
        assert frame["failure_type"].isin(CLASSES).all()

    x_train = train[FEATURE_COLUMNS].to_numpy(dtype=np.float32)

    y_train = train["failure_type"].to_numpy()

    weights = compute_sample_weight(
        class_weight="balanced",
        y=y_train,
    )

    assert np.isfinite(x_train).all()

    model = HistGradientBoostingClassifier(
        max_iter=100,
        learning_rate=0.1,
        max_leaf_nodes=31,
        random_state=2026,
        early_stopping=False,
    )

    print("Training gradient boosting baseline...")
    print("Training wafers:", len(train))
    print("Input features:", len(FEATURE_COLUMNS))

    train_start = perf_counter()

    model.fit(
        x_train,
        y_train,
        sample_weight=weights,
    )

    train_seconds = perf_counter() - train_start

    results = {}

    for split, frame in (("val", val), ("test", test)):
        x = frame[FEATURE_COLUMNS].to_numpy(dtype=np.float32)
        y = frame["failure_type"].to_numpy()

        assert np.isfinite(x).all()

        predictions = model.predict(x)

        report = classification_report(
            y,
            predictions,
            labels=list(CLASSES),
            output_dict=True,
            zero_division=0,
        )

        results[split] = {
            "accuracy": float(accuracy_score(y, predictions)),
            "macro_f1": float(
                f1_score(
                    y,
                    predictions,
                    labels=list(CLASSES),
                    average="macro",
                    zero_division=0,
                )
            ),
            "classification_report": report,
        }

        print(f"\n{split.upper()} RESULTS")

        print(
            classification_report(
                y,
                predictions,
                labels=list(CLASSES),
                zero_division=0,
            )
        )

        print(
            "Macro-F1:",
            results[split]["macro_f1"],
        )

        if split == "test":
            fig, ax = plt.subplots(figsize=(10, 8))

            ConfusionMatrixDisplay.from_predictions(
                y,
                predictions,
                labels=list(CLASSES),
                xticks_rotation=45,
                cmap="Blues",
                ax=ax,
            )

            ax.set_title("Polar Feature Gradient Boosting Baseline")

            fig.tight_layout()

            fig.savefig(
                figures / "baseline_confusion_matrix.png",
                dpi=150,
            )

            plt.close(fig)

    joblib.dump(
        model,
        output / "gradient_boosting.joblib",
    )

    metrics = {
        "model": "HistGradientBoostingClassifier",
        "features": FEATURE_COLUMNS,
        "training_samples": len(train),
        "validation_samples": len(val),
        "test_samples": len(test),
        "training_seconds": train_seconds,
        "total_seconds": perf_counter() - start,
        "results": results,
    }

    (output / "metrics.json").write_text(
        json.dumps(metrics, indent=2),
        encoding="utf-8",
    )

    print("\nTraining time:", round(train_seconds, 2))
    print("Model saved:", output)
    print("Baseline completed successfully")


if __name__ == "__main__":
    main()
