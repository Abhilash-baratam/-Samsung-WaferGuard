import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from tests.test_week2_training import toy_fab  # noqa: F401
from waferguard.models import (
    calibrate_week2,
    fine_tune_v014,
    fine_tune_week2,
)
from waferguard.models.dataset import CLASSES
from waferguard.models.network import WaferNetHybrid


def create_checkpoint(root, version):
    directory = root / "artifacts/models" / version
    directory.mkdir(parents=True, exist_ok=True)

    model = WaferNetHybrid(attention=True)

    torch.save(
        {
            "model": model.state_dict(),
            "experiment": {"attention": True},
            "epoch": 1,
        },
        directory / "best.pt",
    )


@pytest.mark.parametrize(
    "module,parent,version",
    [
        (fine_tune_week2, "v006", "v013"),
        (fine_tune_v014, "v013", "v014"),
    ],
)
def test_followup_training(
    toy_fab: Path,  # noqa: F811  # noqa: F811
    monkeypatch,
    module,
    parent,
    version,
):
    monkeypatch.chdir(toy_fab)

    monkeypatch.setattr(
        torch.cuda,
        "is_available",
        lambda: False,
    )

    create_checkpoint(toy_fab, parent)

    output = toy_fab / "artifacts/models" / version

    # Verify preflight without creating a trained checkpoint.
    monkeypatch.setattr(sys, "argv", ["fine_tune", "--check"])

    module.main()

    assert not (output / "best.pt").exists()

    # Train on the small synthetic dataset.
    monkeypatch.setattr(sys, "argv", ["fine_tune"])

    module.main()

    assert (output / "best.pt").exists()
    assert (output / "last.pt").exists()
    assert (output / "validation_metrics.json").exists()

    metrics = json.loads((output / "validation_metrics.json").read_text())

    assert 0 <= metrics["macro_f1"] <= 1
    assert set(metrics["recall"]) == set(CLASSES)

    state = torch.load(
        output / "last.pt",
        map_location="cpu",
        weights_only=True,
    )

    assert state["done"]

    # Verify that a completed training run is not repeated.
    module.main()


def test_calibration_pipeline(
    toy_fab: Path,  # noqa: F811  # noqa: F811
    monkeypatch,
):
    monkeypatch.chdir(toy_fab)

    monkeypatch.setattr(
        torch.cuda,
        "is_available",
        lambda: False,
    )

    base = toy_fab / "data/processed"

    index_path = base / "wafer_maps_index.parquet"
    sensor_path = base / "wafer_sensor_summary.parquet"

    index = pd.read_parquet(index_path)
    sensors = pd.read_parquet(sensor_path)

    # Give each validation example its own synthetic lot.
    mask = index["split"] == "val"

    index.loc[mask, "lot_id"] = "VAL-LOT-" + index.loc[mask, "wafer_id"]

    mapping = index.set_index("wafer_id")["lot_id"]

    sensors["lot_id"] = sensors["wafer_id"].map(mapping)

    index.to_parquet(index_path, index=False)
    sensors.to_parquet(sensor_path, index=False)

    create_checkpoint(toy_fab, "v006")

    calibrate_week2.main()

    output = toy_fab / "artifacts/models/v006"

    assert (output / "validation_logits.npz").exists()

    result = json.loads((output / "calibration_candidate.json").read_text())

    assert len(result["candidate_bias"]) == len(CLASSES)

    assert 0 <= result["before"]["macro_f1"] <= 1

    assert 0 <= result["after_grouped_cross_validation"]["macro_f1"] <= 1


def test_calibration_perfect_predictions():
    labels = np.arange(len(CLASSES), dtype=np.int64)

    logits = (
        np.eye(
            len(CLASSES),
            dtype=np.float32,
        )
        * 10
    )

    bias = np.zeros(len(CLASSES), dtype=np.float32)

    score = calibrate_week2.objective(logits, labels, bias)

    assert score == pytest.approx(1.0)

    fitted = calibrate_week2.fit_bias(logits, labels)

    assert np.array_equal(
        (logits + fitted).argmax(axis=1),
        labels,
    )


@pytest.mark.parametrize(
    "module",
    [fine_tune_week2, fine_tune_v014],
)
def test_localization_without_defects(module):
    maps = torch.randn(
        2,
        256,
        8,
        8,
        requires_grad=True,
    )

    weights = torch.randn(len(CLASSES), 256)

    labels = torch.tensor([0, 1])

    targets = torch.zeros(2, 2, 64, 64)

    loss = module.localization_loss(maps, weights, labels, targets)

    assert torch.isfinite(loss)
    assert loss.item() == 0.0

    loss.backward()

    assert maps.grad is not None


def test_block2_alignment_backward():
    maps = torch.randn(
        2,
        128,
        16,
        16,
        requires_grad=True,
    )

    logits = maps.mean(dim=(2, 3))[:, :7]

    labels = torch.tensor([0, 1])

    target = torch.zeros(2, 2, 64, 64)
    target[:, 1, 20:30, 20:30] = 1

    loss = fine_tune_v014.block2_alignment_loss(maps, logits, labels, target)

    assert torch.isfinite(loss)

    loss.backward()

    assert maps.grad is not None
    assert torch.isfinite(maps.grad).all()
