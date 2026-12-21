import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import torch
from threadpoolctl import threadpool_limits

from waferguard.evaluation.vision_eval import (
    evaluate_run,
    explainability,
    performance_figures,
)
from waferguard.models import run_week2
from waferguard.models.dataset import CLASSES
from waferguard.models.trainer import (
    Experiment,
    dataset_for,
    load_tables,
    loader_for,
    one_batch_overfit,
    train_experiment,
)

CONFIG: dict[str, Any] = {
    "seed": 2026,
    "epochs": 1,
    "patience": 1,
    "batch_size": 7,
    "learning_rate": 0.001,
    "lambda_s": 0.5,
    "lambda_r": 0.5,
    "workers": 0,
    "cpu_threads": 1,
}


@pytest.fixture
def toy_fab(tmp_path: Path) -> Path:
    base = tmp_path / "data/processed"
    base.mkdir(parents=True)
    index = []
    sensors = []
    maps = []
    for split in ("train", "val", "test", "zero_day"):
        names = CLASSES if split != "zero_day" else ("Random", "Near-full")
        for cls, name in enumerate(names):
            for _ in range(2):
                row = len(index)
                wid = f"W-{row}"
                lot = f"{split}-{cls}"
                image = np.zeros((3, 64, 64), dtype=np.uint8)
                image[0, 8:56, 8:56] = 1
                if name != "none":
                    start = 8 + 5 * cls
                    image[0, start : start + 4, 20:40] = 0
                    image[1, start : start + 4, 20:40] = 1
                image[2, 8:56, 8:56] = 100
                maps.append(image)
                index.append(
                    {
                        "wafer_id": wid,
                        "lot_id": lot,
                        "row": row,
                        "failure_type": name,
                        "split": split,
                        "fail_ratio": float(image[1].sum() / 2304),
                    }
                )
                sensors.append(
                    {
                        "wafer_id": wid,
                        "lot_id": lot,
                        **{f"sensor_{s}": float(row + s) for s in range(48)},
                    }
                )
    pd.DataFrame(index).to_parquet(base / "wafer_maps_index.parquet")
    pd.DataFrame(sensors).to_parquet(base / "wafer_sensor_summary.parquet")
    np.save(base / "wafer_maps.npy", np.stack(maps))
    baseline = tmp_path / "artifacts/models/baseline"
    baseline.mkdir(parents=True)
    (baseline / "metrics.json").write_text(
        json.dumps({"results": {"test": {"macro_f1": 0.5}}}), encoding="utf-8"
    )
    (tmp_path / "configs").mkdir()
    return tmp_path


def test_data_validation(toy_fab: Path) -> None:
    base = toy_fab / "data/processed"
    _, table, scaler = load_tables(base)
    train = dataset_for(base, table, "train", augment=True)
    x, sensor, y, target, clean, mask, _ = train[0]
    assert x.shape == (3, 64, 64)
    assert sensor.shape == (48,)
    assert y >= 0 and 0 <= target <= 1
    assert (clean.sum(0) == mask).all()
    assert len(scaler["columns"]) == 48
    assert np.allclose(train.sensors.mean(0), 0, atol=1e-6)
    path = base / "wafer_sensor_summary.parquet"
    raw = pd.read_parquet(path)
    raw.loc[0, "lot_id"] = "bad"
    raw.to_parquet(path)
    with pytest.raises(ValueError, match="lot IDs"):
        load_tables(base)


def test_train_evaluate_and_resume(toy_fab: Path) -> None:
    torch.set_num_threads(1)
    device = torch.device("cpu")
    base = toy_fab / "data/processed"
    index, table, scaler = load_tables(base)
    train = dataset_for(base, table, "train")
    val = dataset_for(base, table, "val")
    test = dataset_for(base, table, "test")
    zero = dataset_for(base, table, "zero_day")
    run = toy_fab / "artifacts/models/v001"
    exp = Experiment("test")
    overfit = one_batch_overfit(train, device, steps=2)
    assert np.isfinite(overfit["final_loss"])
    state = train_experiment(exp, CONFIG, train, val, run, device)
    assert state["done"]
    assert train_experiment(exp, CONFIG, train, val, run, device)["done"]
    with pytest.raises(ValueError, match="Configuration changed"):
        train_experiment(exp, {**CONFIG, "epochs": 2}, train, val, run, device)
    with threadpool_limits(limits=1):
        result = evaluate_run(
            run,
            device,
            loader_for(train, CONFIG),
            loader_for(val, CONFIG),
            loader_for(test, CONFIG),
            loader_for(zero, CONFIG),
            index,
            scaler,
        )
    assert 0 <= result["novelty"]["auroc"] <= 1
    assert set(result["test"]["recall"]) == set(CLASSES)
    figures = toy_fab / "reports/figures"
    performance_figures(run, figures)
    explanation = explainability(run, figures, test, device, sample_count=6)
    assert explanation["checked"] == 6
    assert (figures / "week2_gradcam_grid.png").exists()


def test_runner_report_and_preflight(
    toy_fab: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Avoid twelve trainings in unit tests. Full CLI always runs twelve.
    monkeypatch.setattr(run_week2, "experiment_plan", lambda: [Experiment("test")])
    # Deliberately inject a known passing overfit record for orchestration test only.
    monkeypatch.setattr(
        run_week2,
        "one_batch_overfit",
        lambda *_: {"initial_loss": 2.0, "final_loss": 0.02, "accuracy": 1.0},
    )
    run_week2.run(toy_fab, CONFIG, check_only=True)
    with threadpool_limits(limits=1):
        run_week2.run(toy_fab, CONFIG)
        run_week2.run(toy_fab, CONFIG)
    report = (toy_fab / "reports/week2.md").read_text(encoding="utf-8")
    assert "12_experiments: FAIL" in report
    assert report.count("WEEK2 GENERATED RESULTS") == 1
    assert (toy_fab / "configs/thresholds.yaml").exists()
    assert (toy_fab / "reports/week2_experiments.csv").exists()
