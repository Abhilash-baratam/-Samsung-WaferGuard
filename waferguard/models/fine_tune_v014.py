import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import Tensor
from torch.nn import functional as F
from torch.utils.data import DataLoader, WeightedRandomSampler

from waferguard.models.dataset import CLASSES
from waferguard.models.losses import FocalLoss, masked_recon_mse
from waferguard.models.network import WaferNetHybrid
from waferguard.models.trainer import (
    Batch,
    FusionDataset,
    atomic_save,
    dataset_for,
    load_checkpoint,
    load_tables,
    loader_for,
    validate_classifier,
)


class SafeFusionDataset(FusionDataset):
    def __getitem__(self, index: int) -> Batch:
        x, sensors, label, severity, _, _, wafer_id = super().__getitem__(index)

        k = int(torch.randint(0, 4, (1,)).item())
        x = torch.rot90(x, k, dims=(1, 2))

        if torch.rand(1).item() < 0.5:
            x = torch.flip(x, dims=(1,))

        if torch.rand(1).item() < 0.5:
            x = torch.flip(x, dims=(2,))

        target = x[:2].clone()
        mask = target.sum(dim=0) > 0

        return (
            x.contiguous(),
            sensors,
            label,
            severity,
            target,
            mask,
            wafer_id,
        )


def localization_loss(
    maps: Tensor,
    class_weights: Tensor,
    labels: Tensor,
    target: Tensor,
) -> Tensor:
    weights = class_weights[labels].float()

    scores = (maps.float() * weights[:, :, None, None]).sum(dim=1)

    positive = (
        F.adaptive_max_pool2d(
            target[:, 1:2].float(),
            scores.shape[-2:],
        ).squeeze(1)
        > 0
    )

    flat_mask = positive.flatten(1)
    valid = flat_mask.any(dim=1)

    if not bool(valid.any()):
        return scores.sum() * 0.0

    flat_scores = scores.flatten(1)[valid]
    flat_mask = flat_mask[valid]

    positive_scores = flat_scores.masked_fill(~flat_mask, float("-inf"))

    return (
        torch.logsumexp(flat_scores, dim=1) - torch.logsumexp(positive_scores, dim=1)
    ).mean()


def block2_alignment_loss(
    maps: Tensor,
    logits: Tensor,
    labels: Tensor,
    target: Tensor,
) -> Tensor:
    selected = logits.float().gather(1, labels[:, None]).sum()

    gradients = torch.autograd.grad(
        selected,
        maps,
        retain_graph=True,
    )[0].detach()

    weights = gradients.float().mean(dim=(2, 3), keepdim=True)

    scores = (maps.float() * weights).sum(dim=1, keepdim=True)

    scores = scores * maps.shape[2] * maps.shape[3]

    scores = F.interpolate(
        scores,
        size=target.shape[-2:],
        mode="bilinear",
        align_corners=False,
    ).squeeze(1)

    defects = target[:, 1] > 0

    valid = defects.flatten(1).any(dim=1) & (~defects).flatten(1).any(dim=1)

    if not bool(valid.any()):
        return scores.sum() * 0.0

    values = scores.flatten(1)[valid]
    mask = defects.flatten(1)[valid]

    inside = values.masked_fill(~mask, float("-inf")).amax(dim=1)

    outside = values.masked_fill(mask, float("-inf")).amax(dim=1)

    return F.softplus(outside - inside + 0.25).mean() + F.relu(0.1 - inside).mean()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()

    torch.set_num_threads(4)
    torch.manual_seed(2026)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    base = Path("data/processed")
    parent = Path("artifacts/models/v013/best.pt")
    output = Path("artifacts/models/v014")

    epochs = 4

    config = {
        "batch_size": 128,
        "workers": 0,
        "seed": 2026,
        "learning_rate": 0.0001,
        "epochs": epochs,
        "parent": "v013",
        "sampler_power": 0.75,
        "scratch_boost": 1.8,
        "lambda_localization": 0.10,
        "lambda_block2": 0.05,
    }

    experiment = {
        "name": "targeted_fine_tune_stage2",
        "gamma": 1.0,
        "attention": True,
        "augmentation": True,
        "lambda_r": 0.25,
    }

    _, table, _ = load_tables(base)

    original_train = dataset_for(base, table, "train")

    train = SafeFusionDataset(original_train.base, table, False)

    val = dataset_for(base, table, "val")

    labels = train.base.labels

    counts = np.bincount(labels, minlength=len(CLASSES))

    if (counts == 0).any():
        raise ValueError("Missing training classes")

    weights = counts[labels].astype(np.float64) ** -0.75

    weights[labels == CLASSES.index("Scratch")] *= 1.8

    generator = torch.Generator()
    generator.manual_seed(2026)

    sampler = WeightedRandomSampler(
        weights=weights.tolist(),
        num_samples=len(train),
        replacement=True,
        generator=generator,
    )

    train_loader = DataLoader(
        train,
        batch_size=128,
        sampler=sampler,
        num_workers=0,
        pin_memory=device.type == "cuda",
    )

    val_loader = loader_for(val, config)

    state = load_checkpoint(parent, device)

    model = WaferNetHybrid(bool(state["experiment"]["attention"])).to(device)

    model.load_state_dict(state["model"])

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=0.0001,
        weight_decay=0.01,
    )

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=epochs,
    )

    focal = FocalLoss(gamma=1.0).to(device)

    amp = device.type == "cuda"

    scaler = torch.amp.GradScaler("cuda", enabled=amp)

    best_score = -1.0
    start_epoch = 0
    stale = 0

    output.mkdir(parents=True, exist_ok=True)

    last = output / "last.pt"

    if last.exists() and not args.check:
        previous = load_checkpoint(last, device)

        if previous["config"] != config:
            raise ValueError("Existing v014 configuration differs")

        model.load_state_dict(previous["model"])
        optimizer.load_state_dict(previous["optimizer"])
        scheduler.load_state_dict(previous["scheduler"])
        scaler.load_state_dict(previous["scaler"])

        start_epoch = int(previous["epoch"])
        best_score = float(previous["best_score"])
        stale = int(previous["stale"])

        if previous["done"]:
            print("v014 already completed.")
            return

    print("Device:", device)
    print("Training wafers:", len(train))
    print("Validation wafers:", len(val))
    print("Starting from v013 checkpoint")

    for epoch in range(start_epoch, epochs):
        start = perf_counter()

        model.train()
        total_loss = 0.0
        seen = 0

        for step, batch in enumerate(train_loader, 1):
            x, sensors, y, severity, target, mask, _ = batch

            x = x.to(device)
            sensors = sensors.to(device)
            y = y.to(device)
            target = target.to(device)
            mask = mask.to(device)

            severity = severity.to(device, dtype=torch.float32)

            optimizer.zero_grad(set_to_none=True)

            with torch.autocast(
                device_type=device.type,
                enabled=amp,
            ):
                stem = model.stem(x)
                block1 = model.block1(stem)
                block2 = model.block2(block1)
                attention = model.attention(block2)
                maps = model.block3(attention)
                logits = model.classify(maps)

                recon: Tensor = model.decoder(maps)

                z = maps.mean(dim=(2, 3))

                predicted_severity: Tensor = model.fusion(
                    torch.cat((z, sensors), dim=1)
                ).squeeze(1)

                loss_cls = focal(logits, y)

                loss_rec = masked_recon_mse(recon, target, mask).mean()

                loss_sev = F.huber_loss(predicted_severity.float(), severity)

                loss_loc = localization_loss(
                    maps,
                    model.classifier.weight,
                    y,
                    target,
                )

                loss_block2 = block2_alignment_loss(block2, logits, y, target)

                loss = (
                    loss_cls
                    + 0.25 * loss_rec
                    + 0.5 * loss_sev
                    + 0.10 * loss_loc
                    + 0.05 * loss_block2
                )

            if not bool(torch.isfinite(loss)):
                raise RuntimeError("Nonfinite loss")

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            total_loss += float(loss.detach()) * len(y)
            seen += len(y)

            if args.check:
                print(
                    "Classification loss:",
                    float(loss_cls.detach()),
                )
                print(
                    "Localization loss:",
                    float(loss_loc.detach()),
                )
                print("Forward and backward pass: PASS")
                print("Fine-tuning preflight passed.")
                return

            if step % 100 == 0:
                print(
                    f"Epoch {epoch + 1}/{epochs} "
                    f"Batch {step}/{len(train_loader)} "
                    f"Loss {total_loss / seen:.4f}",
                    flush=True,
                )

        metrics = validate_classifier(model, val_loader, device)

        scheduler.step()

        f1 = float(metrics["macro_f1"])
        scratch = float(metrics["recall"]["Scratch"])
        donut = float(metrics["recall"]["Donut"])

        score = f1 - 0.3 * (max(0.0, 0.85 - scratch) + max(0.0, 0.85 - donut))

        print(f"\nEpoch {epoch + 1}")
        print(f"Validation F1: {f1:.4f}")
        print(f"Scratch recall: {scratch:.4f}")
        print(f"Donut recall: {donut:.4f}")
        print(f"Seconds: {perf_counter() - start:.2f}")

        if score > best_score:
            best_score = score
            stale = 0

            atomic_save(
                {
                    "model": model.state_dict(),
                    "experiment": experiment,
                    "validation": metrics,
                    "epoch": epoch + 1,
                },
                output / "best.pt",
            )

            (output / "validation_metrics.json").write_text(
                json.dumps(metrics, indent=2),
                encoding="utf-8",
            )

        else:
            stale += 1

        done = stale >= 3 or epoch + 1 == epochs

        atomic_save(
            {
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "scaler": scaler.state_dict(),
                "epoch": epoch + 1,
                "best_score": best_score,
                "stale": stale,
                "config": config,
                "done": done,
            },
            last,
        )

        if done:
            break

    print("\nTargeted fine-tuning completed.")
    print("Best candidate:", output / "best.pt")


if __name__ == "__main__":
    main()
