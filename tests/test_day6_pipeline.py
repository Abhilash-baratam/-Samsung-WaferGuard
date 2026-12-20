import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from threadpoolctl import threadpool_limits

from waferguard.models import baseline, check_dataset
from waferguard.models.dataset import CLASSES


@pytest.fixture
def prepared_data(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> Path:
    monkeypatch.chdir(tmp_path)

    base = tmp_path / "data" / "processed"
    base.mkdir(parents=True)

    rng = np.random.default_rng(2026)

    records = []
    features = []
    images = []

    split_counts = {
        "train": 20,
        "val": 3,
        "test": 3,
    }

    for split, count in split_counts.items():
        for class_id, name in enumerate(CLASSES):
            for i in range(count):
                row = len(records)
                wafer_id = f"W-{row:05d}"

                records.append(
                    {
                        "row": row,
                        "wafer_id": wafer_id,
                        "lot_id": f"{split}-{class_id}",
                        "failure_type": name,
                        "split": split,
                        "die_count": 100,
                        "fail_ratio": 0.0,
                        "orig_h": 64,
                        "orig_w": 64,
                    }
                )

                values = rng.normal(
                    class_id / len(CLASSES),
                    0.01,
                    len(baseline.FEATURE_COLUMNS),
                )

                features.append(
                    {
                        "wafer_id": wafer_id,
                        **dict(
                            zip(
                                baseline.FEATURE_COLUMNS,
                                values,
                                strict=True,
                            )
                        ),
                    }
                )

                image = np.zeros(
                    (3, 64, 64),
                    dtype=np.uint8,
                )

                image[0, 16:48, 16:48] = 1

                images.append(image)

    for name in ("Random", "Near-full"):
        row = len(records)
        wafer_id = f"W-{row:05d}"

        records.append(
            {
                "row": row,
                "wafer_id": wafer_id,
                "lot_id": f"zero-day-{name}",
                "failure_type": name,
                "split": "zero_day",
                "die_count": 100,
                "fail_ratio": 0.1,
                "orig_h": 64,
                "orig_w": 64,
            }
        )

        features.append(
            {
                "wafer_id": wafer_id,
                **{column: 0.1 for column in baseline.FEATURE_COLUMNS},
            }
        )

        image = np.zeros(
            (3, 64, 64),
            dtype=np.uint8,
        )

        image[1, 16:48, 16:48] = 1
        images.append(image)

    pd.DataFrame(records).to_parquet(
        base / "wafer_maps_index.parquet",
        index=False,
    )

    pd.DataFrame(features).to_parquet(
        base / "polar_features.parquet",
        index=False,
    )

    np.save(
        base / "wafer_maps.npy",
        np.stack(images),
    )

    return base


def test_check_dataset_pipeline(
    prepared_data: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert prepared_data.exists()

    check_dataset.main()

    output = capsys.readouterr().out

    assert "Dataset verification PASSED" in output
    assert "(64, 3, 64, 64)" in output
    assert "Balanced sampler distribution:" in output


def test_gradient_boosting_pipeline(
    prepared_data: Path,
    tmp_path: Path,
) -> None:
    assert prepared_data.exists()

    with threadpool_limits(limits=1):
        baseline.main()

    output = tmp_path / "artifacts/models/baseline"

    model_path = output / "gradient_boosting.joblib"
    metrics_path = output / "metrics.json"

    assert model_path.exists()
    assert metrics_path.exists()

    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))

    assert metrics["training_samples"] == 140
    assert metrics["validation_samples"] == 21
    assert metrics["test_samples"] == 21

    assert len(metrics["features"]) == 27

    for split in ("val", "test"):
        result = metrics["results"][split]

        assert 0.0 <= result["accuracy"] <= 1.0
        assert 0.0 <= result["macro_f1"] <= 1.0

        for name in CLASSES:
            assert name in result["classification_report"]

    model = joblib.load(model_path)

    assert set(model.classes_) == set(CLASSES)

    figure = tmp_path / "reports" / "figures" / "baseline_confusion_matrix.png"

    assert figure.exists()
    assert figure.stat().st_size > 0


def test_baseline_rejects_lot_leakage(
    prepared_data: Path,
) -> None:
    path = prepared_data / "wafer_maps_index.parquet"

    index = pd.read_parquet(path)

    train_lot = index.loc[index["split"] == "train", "lot_id"].iloc[0]

    index.loc[index["split"] == "val", "lot_id"] = train_lot

    index.to_parquet(path, index=False)

    with pytest.raises(AssertionError):
        baseline.main()


def test_baseline_rejects_missing_features(
    prepared_data: Path,
) -> None:
    path = prepared_data / "polar_features.parquet"

    polar = pd.read_parquet(path)

    polar.iloc[1:].to_parquet(
        path,
        index=False,
    )

    with pytest.raises(AssertionError):
        baseline.main()
