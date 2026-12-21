import os
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score, recall_score
from torch import Tensor
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from waferguard.models.dataset import (
    CLASSES,
    MemmapWaferDataset,
    augment_wafer,
    make_balanced_sampler,
)
from waferguard.models.losses import FocalLoss, masked_recon_mse
from waferguard.models.network import WaferNetHybrid, WaferOutput

COSTS = np.array([3, 4, 2, 3, 2, 5, 1], dtype=np.float64)
Batch = tuple[Tensor, Tensor, int, float, Tensor, Tensor, str]


@dataclass(frozen=True)
class Experiment:
    name: str
    gamma: float = 2.0
    attention: bool = True
    augmentation: bool = True
    lambda_r: float = 0.5


def experiment_plan() -> list[Experiment]:
    return [
        Experiment("gamma2"),
        Experiment("gamma0", gamma=0),
        Experiment("gamma1", gamma=1),
        Experiment("gamma3", gamma=3),
        Experiment("no_attention", attention=False),
        Experiment("no_augmentation", augmentation=False),
        Experiment("no_attention_no_aug", attention=False, augmentation=False),
        Experiment("recon0", lambda_r=0),
        Experiment("recon01", lambda_r=0.1),
        Experiment("recon025", lambda_r=0.25),
        Experiment("recon1", lambda_r=1),
        Experiment("recon2", lambda_r=2),
    ]


class FusionDataset(Dataset[Batch]):
    def __init__(
        self, base: MemmapWaferDataset, table: pd.DataFrame, augment: bool
    ) -> None:
        self.base = base
        self.augment = augment
        ordered = table.loc[base.wafer_ids]
        self.sensors = torch.from_numpy(
            ordered.drop(columns=["fail_ratio"]).to_numpy(dtype=np.float32)
        )
        self.targets = ordered["fail_ratio"].to_numpy(dtype=np.float32)

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, index: int) -> Batch:
        x, label, wafer_id = self.base[index]
        target = x[:2].clone()
        if self.augment:
            # Apply the same rotations and flips to input and clean target.
            # Existing augment_wafer drops pixels ONLY from channel zero.
            joint = augment_wafer(torch.cat((x, target), dim=0))
            x, target = joint[:3], joint[3:]
        mask = target.sum(dim=0) > 0
        return (
            x,
            self.sensors[index],
            label,
            float(self.targets[index]),
            target,
            mask,
            wafer_id,
        )


def load_tables(
    base: Path,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    index = pd.read_parquet(base / "wafer_maps_index.parquet")
    sensors = pd.read_parquet(base / "wafer_sensor_summary.parquet")
    for frame in (index, sensors):
        frame["wafer_id"] = frame["wafer_id"].astype(str)
        frame["lot_id"] = frame["lot_id"].astype(str)
    index["split"] = index["split"].astype(str)
    if index["wafer_id"].duplicated().any() or sensors["wafer_id"].duplicated().any():
        raise ValueError("Duplicate wafer IDs")
    index = index.set_index("wafer_id")
    sensors = sensors.set_index("wafer_id").reindex(index.index)
    if not sensors["lot_id"].eq(index["lot_id"]).all():
        raise ValueError("Sensor IDs or lot IDs do not match wafer index")
    columns = [str(c) for c in sensors.columns if c != "lot_id"]
    if len(columns) != 48:
        raise ValueError("Expected exactly 48 sensor features")
    x = sensors[columns].astype(np.float64)
    if not np.isfinite(x.to_numpy()).all():
        raise ValueError("Missing or nonfinite sensor features")
    # Train statistics only; never fit scaler on validation/test/zero-day.
    train = x.loc[index["split"] == "train"]
    mean = train.mean()
    scale = train.std(ddof=0).replace(0, 1)
    table = ((x - mean) / scale).astype(np.float32)
    target = index["fail_ratio"].astype(float)
    if not target.between(0, 1).all():
        raise ValueError("Invalid yield-loss targets")
    table["fail_ratio"] = target
    groups = {
        s: set(index.loc[index["split"] == s, "lot_id"])
        for s in ("train", "val", "test", "zero_day")
    }
    for a, b in (
        ("train", "val"),
        ("train", "test"),
        ("train", "zero_day"),
        ("val", "test"),
        ("val", "zero_day"),
    ):
        if groups[a] & groups[b]:
            raise ValueError(f"Lot leakage: {a} / {b}")
    scaler = {"columns": columns, "mean": mean.tolist(), "scale": scale.tolist()}
    return index, table, scaler


def dataset_for(
    base: Path, table: pd.DataFrame, split: str, augment: bool = False
) -> FusionDataset:
    raw = MemmapWaferDataset(
        base / "wafer_maps.npy",
        base / "wafer_maps_index.parquet",
        split=split,
        augment=False,
    )
    return FusionDataset(raw, table, augment)


def loader_for(
    dataset: FusionDataset, config: dict[str, Any], seed: int | None = None
) -> DataLoader[Any]:
    sampler: WeightedRandomSampler | None = (
        make_balanced_sampler(dataset.base, seed) if seed is not None else None
    )
    return DataLoader(
        dataset,
        batch_size=int(config["batch_size"]),
        sampler=sampler,
        num_workers=int(config["workers"]),
        pin_memory=torch.cuda.is_available(),
    )


def classification_metrics(y: Any, pred: Any) -> dict[str, Any]:
    ids = list(range(len(CLASSES)))
    recalls = recall_score(y, pred, labels=ids, average=None, zero_division=0)
    return {
        "macro_f1": float(
            f1_score(y, pred, labels=ids, average="macro", zero_division=0)
        ),
        "cwr": float(np.dot(recalls, COSTS) / COSTS.sum()),
        "recall": {name: float(r) for name, r in zip(CLASSES, recalls, strict=True)},
    }


def focal_for(
    dataset: FusionDataset, exp: Experiment, device: torch.device
) -> FocalLoss:
    counts = np.bincount(dataset.base.labels, minlength=len(CLASSES))
    if (counts == 0).any():
        raise ValueError("Training split must contain all seven known classes")
    weights = 1 / np.sqrt(counts)
    alpha = torch.tensor(weights / weights.mean(), dtype=torch.float32, device=device)
    return FocalLoss(exp.gamma, alpha)


def atomic_save(payload: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)


def load_checkpoint(path: Path, device: torch.device) -> dict[str, Any]:
    # Only load checkpoints produced by this local project.
    state: dict[str, Any] = torch.load(path, map_location=device, weights_only=True)
    return state


def one_batch_overfit(
    dataset: FusionDataset, device: torch.device, steps: int = 80
) -> dict[str, float]:
    torch.manual_seed(2026)
    model = WaferNetHybrid().to(device)
    # Select more than one class when the index is class-sorted.
    choices = [
        int(np.flatnonzero(dataset.base.labels == i)[0]) for i in range(len(CLASSES))
    ]
    items = [dataset[i] for i in choices]
    x = torch.stack([item[0] for item in items]).to(device)
    y = torch.tensor([item[2] for item in items], device=device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.003)
    model.train()
    first = 0.0
    for step in range(steps):
        optimizer.zero_grad(set_to_none=True)
        logits = model.classify(model.encode(x))
        loss = F.cross_entropy(logits, y)
        if step == 0:
            first = float(loss.detach())
        loss.backward()  # type: ignore[no-untyped-call]
        optimizer.step()
    with torch.no_grad():
        logits = model.classify(model.encode(x))
        final = float(F.cross_entropy(logits, y))
        acc = float((logits.argmax(1) == y).float().mean())
    return {"initial_loss": first, "final_loss": final, "accuracy": acc}


@torch.no_grad()
def validate_classifier(
    model: WaferNetHybrid, loader: DataLoader[Any], device: torch.device
) -> dict[str, Any]:
    model.eval()
    ys: list[Any] = []
    predictions: list[Any] = []
    for x, _, y, _, _, _, _ in loader:
        logits = model.classify(model.encode(x.to(device)))
        ys.append(y.numpy())
        predictions.append(logits.argmax(1).cpu().numpy())
    return classification_metrics(np.concatenate(ys), np.concatenate(predictions))


def train_experiment(
    exp: Experiment,
    config: dict[str, Any],
    train: FusionDataset,
    val: FusionDataset,
    directory: Path,
    device: torch.device,
) -> dict[str, Any]:
    directory.mkdir(parents=True, exist_ok=True)
    seed = int(config["seed"])
    torch.manual_seed(seed)
    model = WaferNetHybrid(exp.attention).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(config["learning_rate"]))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=int(config["epochs"])
    )
    amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    focal = focal_for(train, exp, device)
    best: tuple[float, float] = (-1.0, -1.0)
    history: list[dict[str, Any]] = []
    stale = 0
    start_epoch = 0
    last = directory / "last.pt"
    if last.exists():
        state = load_checkpoint(last, device)
        if state["experiment"] != asdict(exp) or state["config"] != config:
            raise ValueError(f"Configuration changed for existing run: {directory}")
        if state["done"]:
            print(f"{exp.name}: already trained", flush=True)
            return state
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        start_epoch = int(state["epoch"]) + 1
        history = state["history"]
        best = (float(state["best"][0]), float(state["best"][1]))
        stale = int(state["stale"])
    val_loader = loader_for(val, config)
    for epoch in range(start_epoch, int(config["epochs"])):
        started = perf_counter()
        torch.manual_seed(seed + epoch)
        train_loader = loader_for(train, config, seed + epoch)
        model.train()
        total = 0.0
        count = 0
        for step, (x, sensors, y, severity, target, mask, _) in enumerate(train_loader):
            x, sensors, y, target, mask = (
                a.to(device) for a in (x, sensors, y, target, mask)
            )
            severity = severity.to(device, dtype=torch.float32)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=amp):
                output: WaferOutput = model(x, sensors)
                loss_cls: Tensor = focal(output.logits, y)
                loss_rec = masked_recon_mse(output.recon, target, mask).mean()
                loss_sev = F.huber_loss(output.severity.float(), severity)
                loss = (
                    loss_cls
                    + exp.lambda_r * loss_rec
                    + float(config["lambda_s"]) * loss_sev
                )
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite training loss")
            scaler.scale(loss).backward()  # type: ignore[no-untyped-call]
            scaler.step(optimizer)
            scaler.update()
            total += float(loss.detach()) * len(y)
            count += len(y)
            if (step + 1) % 200 == 0:
                print(
                    f"{exp.name} epoch {epoch + 1} batch {step + 1}/{len(train_loader)} "
                    f"loss={total / count:.4f}",
                    flush=True,
                )
        metrics = validate_classifier(model, val_loader, device)
        scheduler.step()
        score = (metrics["macro_f1"], metrics["cwr"])
        history.append(
            {
                "epoch": epoch + 1,
                "loss": total / count,
                "seconds": perf_counter() - started,
                "val": metrics,
            }
        )
        if score > best:
            best = score
            stale = 0
            atomic_save(
                {
                    "model": model.state_dict(),
                    "experiment": asdict(exp),
                    "validation": metrics,
                    "epoch": epoch + 1,
                },
                directory / "best.pt",
            )
        else:
            stale += 1
        done = stale >= int(config["patience"]) or epoch + 1 == int(config["epochs"])
        state = {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "scaler": scaler.state_dict(),
            "experiment": asdict(exp),
            "config": config,
            "epoch": epoch,
            "best": list(best),
            "stale": stale,
            "history": history,
            "done": done,
        }
        atomic_save(state, last)
        print(
            f"{exp.name} epoch={epoch + 1} val_macro_f1={score[0]:.4f} "
            f"cwr={score[1]:.4f} sec={history[-1]['seconds']:.1f}",
            flush=True,
        )
        if done:
            return state
    raise RuntimeError("No epoch executed; check run configuration")
