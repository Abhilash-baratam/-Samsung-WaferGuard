"""A real model-adapter smoke test using a tiny temporary checkpoint, not v014."""

import json
from importlib import import_module

import numpy as np
import pandas as pd
import pytest

from waferguard.agent.state import VisionInput
from waferguard.agent.vision import VisionService


def test_vision_adapter(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    network = import_module("waferguard.models.network")
    base = tmp_path / "data"
    model_dir = tmp_path / "vfixture"
    base.mkdir()
    model_dir.mkdir()
    model = network.WaferNetHybrid(True)
    torch.save(
        {"model": model.state_dict(), "experiment": {"attention": True}},
        model_dir / "best.pt",
    )
    ids = ["W1", "W2", "W3"]
    pd.DataFrame(
        {"wafer_id": ids, "row": [0, 1, 2], "lot_id": ["L1", "L1", "L1"]}
    ).to_parquet(base / "wafer_maps_index.parquet", index=False)
    cols = [f"sensor_{i}" for i in range(48)]
    sensors = pd.DataFrame(np.zeros((3, 48), dtype=np.float32), columns=cols)
    sensors.insert(0, "wafer_id", ids)
    sensors.to_parquet(base / "wafer_sensor_summary.parquet", index=False)
    polar = pd.DataFrame({f"radial_{i:02d}": [0.1, 0.1, 0.1] for i in range(10)})
    polar["line_ness"] = [0.2, 0.3, 0.4]
    polar["wafer_id"] = ids
    polar.to_parquet(base / "polar_features.parquet", index=False)
    (model_dir / "sensor_scaler.json").write_text(
        json.dumps({"columns": cols, "mean": [0] * 48, "scale": [1] * 48})
    )
    np.savez(
        model_dir / "novelty_reference.npz",
        mean=np.zeros(256),
        precision=np.eye(256),
        ref_mse=np.linspace(0, 3, 100),
        ref_distance=np.linspace(0, 20, 100),
        ref_combined=np.linspace(0, 1, 100),
    )
    maps = np.zeros((3, 3, 64, 64), dtype=np.uint8)
    maps[:, 0] = 1
    maps[:, 0, 10:14, 10:14] = 0
    maps[:, 1, 10:14, 10:14] = 1
    maps[:, 2] = 240
    np.save(base / "wafer_maps.npy", maps)
    service = VisionService(base, model_dir)
    encode_calls = 0
    original_encode = service.model.encode

    def count_encode(x):
        nonlocal encode_calls
        encode_calls += 1
        return original_encode(x)

    monkeypatch.setattr(service.model, "encode", count_encode)
    result = service.analyze(VisionInput(wafer_ids=["W1"], return_gradcam=True))
    assert encode_calls == 1
    assert len(result.results) == 1
    assert result.results[0].wafer_id == "W1"
    assert len(result.results[0].class_probs) == 7
    assert abs(sum(result.results[0].class_probs.values()) - 1) < 1e-5
    assert result.results[0].edge_ratio == 1.0
    assert result.model_version == "vfixture"
    no_cam = service.analyze(VisionInput(wafer_ids=["W2"], return_gradcam=False))
    assert no_cam.results[0].gradcam_peak is None
    no_cam_w1 = service.analyze(VisionInput(wafer_ids=["W1"], return_gradcam=False))
    assert result.results[0].class_probs == pytest.approx(
        no_cam_w1.results[0].class_probs
    )
    assert result.results[0].novelty.recon_mse == pytest.approx(
        no_cam_w1.results[0].novelty.recon_mse
    )
    assert result.results[0].severity_yield_loss_pct == pytest.approx(
        no_cam_w1.results[0].severity_yield_loss_pct
    )
    with pytest.raises(ValueError):
        service.analyze(VisionInput(wafer_ids=["W1", "W1"]))
    with pytest.raises(ValueError):
        service.analyze(VisionInput(wafer_ids=["UNKNOWN"]))
