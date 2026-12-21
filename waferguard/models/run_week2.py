import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import matplotlib
import torch
import yaml
from threadpoolctl import threadpool_limits  # type: ignore[import-untyped]

from waferguard.evaluation.vision_eval import (
    evaluate_run,
    explainability,
    performance_figures,
)
from waferguard.models.registry import write_registry
from waferguard.models.trainer import (
    dataset_for,
    experiment_plan,
    load_tables,
    loader_for,
    one_batch_overfit,
    train_experiment,
)


def data_fingerprint(base: Path) -> str:
    digest = hashlib.sha256()
    for name in (
        "wafer_maps_index.parquet",
        "wafer_sensor_summary.parquet",
        "wafer_maps.npy",
    ):
        path = base / name
        with path.open("rb") as handle:
            while chunk := handle.read(8 * 1024 * 1024):
                digest.update(chunk)
    return digest.hexdigest()


def run(root: Path, config: dict[str, Any], check_only: bool = False) -> None:
    matplotlib.use("Agg")
    torch.set_num_threads(int(config["cpu_threads"]))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device, flush=True)
    base = root / "data/processed"
    index, table, scaler = load_tables(base)
    for split in ("train", "val", "test", "zero_day"):
        print(split, int((index["split"] == split).sum()), flush=True)
    train = dataset_for(base, table, "train")
    artifact = root / "artifacts/models"
    artifact.mkdir(parents=True, exist_ok=True)
    fingerprint = data_fingerprint(base)
    record = artifact / "week2_overfit.json"
    if record.exists():
        previous = json.loads(record.read_text(encoding="utf-8"))
        overfit = (
            previous["metrics"] if previous["data_fingerprint"] == fingerprint else None
        )
    else:
        overfit = None
    if overfit is None:
        overfit = one_batch_overfit(train, device)
        record.write_text(
            json.dumps({"data_fingerprint": fingerprint, "metrics": overfit}, indent=2),
            encoding="utf-8",
        )
    print("One-batch overfit:", overfit, flush=True)
    if overfit["accuracy"] < 0.99 or overfit["final_loss"] >= 0.1:
        raise RuntimeError(
            "One-batch overfit gate failed; investigate before full training"
        )
    if check_only:
        print("Week 2 preflight passed", flush=True)
        return
    if not (artifact / "baseline/metrics.json").is_file():
        raise FileNotFoundError("Run the Monday baseline first")
    config = {**config, "data_fingerprint": fingerprint}
    val = dataset_for(base, table, "val")
    test = dataset_for(base, table, "test")
    zero = dataset_for(base, table, "zero_day")
    results = []
    plan = experiment_plan()
    for number, exp in enumerate(plan, 1):
        version = f"v{number:03d}"
        directory = artifact / version
        print(f"Experiment {number}/{len(plan)}: {exp.name}", flush=True)
        augmented = dataset_for(base, table, "train", exp.augmentation)
        train_experiment(exp, config, augmented, val, directory, device)
        metrics_path = directory / "metrics.json"
        required = (
            "metrics.json",
            "evaluation.npz",
            "novelty_reference.npz",
            "thresholds.yaml",
            "sensor_scaler.json",
        )
        if all((directory / name).is_file() for name in required):
            metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        else:
            with threadpool_limits(limits=int(config["cpu_threads"])):
                metrics = evaluate_run(
                    directory,
                    device,
                    loader_for(train, config),
                    loader_for(val, config),
                    loader_for(test, config),
                    loader_for(zero, config),
                    index,
                    scaler,
                )
        results.append({"version": version, **metrics})
        (artifact / "week2_progress.json").write_text(
            json.dumps(results, indent=2), encoding="utf-8"
        )
        print(f"{version} evaluation finished", flush=True)
    winner = max(
        results, key=lambda r: (r["validation"]["macro_f1"], r["validation"]["cwr"])
    )
    directory = artifact / winner["version"]
    figures = root / "reports/figures"
    performance_figures(directory, figures)
    gradcam = explainability(directory, figures, test, device)
    gates = write_registry(root, results, winner["version"], gradcam, overfit)
    for gate, passed in gates.items():
        print(f"{gate}: {'PASS' if passed else 'FAIL'}")
    print("Week 2 experiment execution finished.")
    print("All measured gates passed:", all(gates.values()))
    print("Review reports/week2.md and run the quality checks.")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--check", action="store_true", help="Run actual data preflight only"
    )
    args = parser.parse_args()
    root = Path.cwd()
    config = yaml.safe_load((root / "configs/train.yaml").read_text(encoding="utf-8"))
    run(root, config, check_only=args.check)


if __name__ == "__main__":
    main()
