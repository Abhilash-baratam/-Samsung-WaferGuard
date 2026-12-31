"""Inference-only adapter to the selected checkpoint (no retraining)."""

from __future__ import annotations

import json
from importlib import import_module
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from waferguard.agent.state import Novelty, VisionInput, VisionOutput, WaferResult


class VisionService:
    def __init__(self, base: Path, model_dir: Path) -> None:
        torch = import_module("torch")
        WaferNetHybrid = import_module("waferguard.models.network").WaferNetHybrid
        load_checkpoint = import_module("waferguard.models.trainer").load_checkpoint

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if self.device.type == "cpu":
            torch.set_num_threads(min(torch.get_num_threads(), 4))
        checkpoint = load_checkpoint(model_dir / "best.pt", self.device)
        self.model = WaferNetHybrid(bool(checkpoint["experiment"]["attention"])).to(
            self.device
        )
        self.model.load_state_dict(checkpoint["model"], strict=True)
        self.model.eval()
        self.version = model_dir.name
        # Only inference fields: target labels, failure ratio and split not loaded.
        self.index = pd.read_parquet(
            base / "wafer_maps_index.parquet", columns=["wafer_id", "row", "lot_id"]
        )
        self.index["wafer_id"] = self.index["wafer_id"].astype(str)
        self.index["lot_id"] = self.index["lot_id"].astype(str)
        self.index = self.index.set_index("wafer_id", verify_integrity=True)
        self._lot_positions = {
            str(lot): np.asarray(rows, dtype=np.intp)
            for lot, rows in self.index.groupby("lot_id", sort=False).indices.items()
        }
        polar = pd.read_parquet(base / "polar_features.parquet")
        polar["wafer_id"] = polar["wafer_id"].astype(str)
        self.polar = polar.set_index("wafer_id", verify_integrity=True)
        scaler = json.loads(
            (model_dir / "sensor_scaler.json").read_text(encoding="utf-8")
        )
        self.columns = list(scaler["columns"])
        if len(self.columns) != 48:
            raise ValueError("Expected 48 saved scaler features")
        sensors = pd.read_parquet(
            base / "wafer_sensor_summary.parquet", columns=["wafer_id", *self.columns]
        )
        sensors["wafer_id"] = sensors["wafer_id"].astype(str)
        sensors = sensors.set_index("wafer_id", verify_integrity=True)
        values = sensors.loc[:, self.columns].to_numpy(dtype=np.float64)
        scale = np.asarray(scaler["scale"], dtype=np.float64)
        mean = np.asarray(scaler["mean"], dtype=np.float64)
        if (
            not np.isfinite(values).all()
            or not np.isfinite(mean).all()
            or not np.isfinite(scale).all()
            or (scale <= 0).any()
        ):
            raise ValueError("Invalid saved scaler or sensor feature values")
        self.sensors = pd.DataFrame(
            ((values - mean) / scale).astype(np.float32), index=sensors.index
        )
        self.maps = np.load(base / "wafer_maps.npy", mmap_mode="r", allow_pickle=False)
        if self.maps.shape[1:] != (3, 64, 64):
            raise ValueError("Unexpected wafer memmap dimensions")
        with np.load(
            model_dir / "novelty_reference.npz", allow_pickle=False
        ) as values_npz:
            self.reference = {
                k: values_npz[k]
                for k in (
                    "mean",
                    "precision",
                    "ref_mse",
                    "ref_distance",
                    "ref_combined",
                )
            }

        for name in ("ref_mse", "ref_distance", "ref_combined"):
            self.reference[name] = np.sort(self.reference[name])

    def analyze(self, request: VisionInput) -> VisionOutput:
        torch = import_module("torch")
        CLASSES = import_module("waferguard.models.dataset").CLASSES
        forward_with_gradcam = import_module(
            "waferguard.models.gradcam"
        ).forward_with_gradcam
        masked_recon_mse = import_module("waferguard.models.losses").masked_recon_mse
        novelty = import_module("waferguard.models.novelty")
        bh_mask = novelty.bh_mask
        mahalanobis = novelty.mahalanobis

        requested = list(dict.fromkeys(request.wafer_ids))
        if len(requested) != len(request.wafer_ids):
            raise ValueError("Duplicate wafer IDs")
        # BH multiple-testing correction is applied to the entire available lot,
        # not just the suspicious wafers that happen to have been requested.
        if not all(wafer_id in self.index.index for wafer_id in requested):
            raise ValueError("Unknown wafer ID")
        lots = self.index["lot_id"].reindex(pd.Index(requested)).unique()
        selected_positions = np.sort(
            np.concatenate([self._lot_positions[str(lot)] for lot in lots])
        )
        selected = self.index.iloc[selected_positions]
        ids = selected.index.astype(str).tolist()
        positions = {wafer_id: i for i, wafer_id in enumerate(ids)}
        parts: dict[str, list[Any]] = {
            k: [] for k in ("probs", "mse", "distance", "severity", "edge_ratio")
        }
        peaks: dict[str, tuple[int, int] | None] = {}
        for start in range(0, len(ids), 64):
            batch_ids = ids[start : start + 64]
            rows = selected["row"].reindex(pd.Index(batch_ids)).to_numpy(dtype=np.int64)
            arr = np.array(self.maps[rows], dtype=np.float32, copy=True)
            arr[:, 2] /= 255.0
            x = torch.from_numpy(arr).to(self.device)
            s = torch.from_numpy(
                self.sensors.reindex(pd.Index(batch_ids)).to_numpy(dtype=np.float32)
            ).to(self.device)
            cam_ids = (
                [i for i, wafer_id in enumerate(batch_ids) if wafer_id in requested]
                if request.return_gradcam
                else []
            )
            if request.return_gradcam and cam_ids:
                with torch.inference_mode():
                    out, maps, _ = forward_with_gradcam(
                        self.model,
                        x,
                        s,
                        torch.tensor(cam_ids, device=self.device),
                    )
                heatmaps = maps.detach().cpu().numpy()
                for idx, heatmap in zip(cam_ids, heatmaps, strict=True):
                    y, col = np.unravel_index(int(heatmap.argmax()), heatmap.shape)
                    peaks[batch_ids[idx]] = (
                        (int(y), int(col)) if float(heatmap.max()) > 0 else None
                    )
            else:
                with torch.inference_mode():
                    out = self.model(x, s)
            with torch.inference_mode():
                mse = masked_recon_mse(out.recon, x[:, :2], x[:, :2].sum(dim=1) > 0)
                parts["probs"].append(out.logits.softmax(1).cpu().numpy())
                parts["mse"].append(mse.cpu().numpy())
                parts["distance"].append(
                    mahalanobis(
                        out.z.cpu().numpy().astype(np.float64),
                        self.reference["mean"],
                        self.reference["precision"],
                    )
                )
                parts["severity"].append(out.severity.cpu().numpy())
            failed = arr[:, 1] > 0
            outer = (arr[:, 2] >= 0.85) & failed
            parts["edge_ratio"].append(
                outer.sum(axis=(1, 2)) / np.maximum(failed.sum(axis=(1, 2)), 1)
            )
        data = {k: np.concatenate(v, axis=0) for k, v in parts.items()}
        mse_values = data["mse"].astype(np.float64)
        ref_mse = self.reference["ref_mse"]
        ref_distance = self.reference["ref_distance"]
        ref_combined = self.reference["ref_combined"]

        mse_rank = np.searchsorted(ref_mse, mse_values, side="right") / len(ref_mse)

        distance_rank = np.searchsorted(
            ref_distance, data["distance"], side="right"
        ) / len(ref_distance)

        score = (mse_rank + distance_rank) / 2

        exceed = len(ref_combined) - np.searchsorted(ref_combined, score, side="left")

        p = np.asarray(
            (1 + exceed) / (len(ref_combined) + 1),
            dtype=np.float64,
        )
        flags = np.zeros(len(ids), dtype=bool)
        for lot in lots:
            group = np.flatnonzero(selected["lot_id"].to_numpy() == lot)
            flags[group] = bh_mask(p[group], q=0.05)
        result = []
        for wafer_id in requested:
            i = positions[wafer_id]
            row = self.polar.loc[wafer_id]
            result.append(
                WaferResult(
                    wafer_id=wafer_id,
                    class_probs={
                        name: float(prob)
                        for name, prob in zip(CLASSES, data["probs"][i], strict=True)
                    },
                    novelty=Novelty(
                        recon_mse=float(mse_values[i]),
                        mahalanobis=float(data["distance"][i]),
                        score=float(score[i]),
                        p_value=float(p[i]),
                        is_novel=bool(flags[i]),
                    ),
                    radial_profile=[float(row[f"radial_{j:02d}"]) for j in range(10)],
                    edge_ratio=float(data["edge_ratio"][i]),
                    lineness=float(row["line_ness"]),
                    gradcam_peak=peaks.get(wafer_id),
                    severity_yield_loss_pct=float(
                        np.clip(100 * data["severity"][i], 0, 100)
                    ),
                )
            )
        return VisionOutput(
            results=result,
            model_version=self.version,
            novelty_scope="BH q=0.05 per entire available lot",
        )


def analyze_wafer_vision_signature(
    service: VisionService, request: VisionInput
) -> VisionOutput:
    return service.analyze(request)
