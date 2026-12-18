from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path("data/processed")


def main() -> None:
    index = pd.read_parquet(BASE / "wafer_maps_index.parquet")

    polar = pd.read_parquet(BASE / "polar_features.parquet")

    sensors = pd.read_parquet(BASE / "wafer_sensor_summary.parquet")

    memory = pd.read_csv(BASE / "memory_report.csv")

    runtime = float((BASE / "polar_runtime.txt").read_text(encoding="utf-8"))

    rss = int((BASE / "streaming_rss.txt").read_text(encoding="utf-8"))

    before = int(memory["before_bytes"].sum())
    after = int(memory["after_bytes"].sum())

    saving = 100 * (before - after) / max(before, 1)

    assert len(index) == 172950
    assert polar.shape == (172950, 28)
    assert sensors.shape == (172950, 50)

    assert index["wafer_id"].is_unique
    assert polar["wafer_id"].is_unique
    assert sensors["wafer_id"].is_unique

    assert set(index["wafer_id"]) == set(polar["wafer_id"])
    assert set(index["wafer_id"]) == set(sensors["wafer_id"])

    assert np.isfinite(polar.drop(columns="wafer_id").to_numpy()).all()

    unknown = index["failure_type"].isin(["Near-full", "Random"])

    assert (index.loc[unknown, "split"] == "zero_day").all()

    assert not (index.loc[~unknown, "split"] == "zero_day").any()

    train = set(index.loc[index["split"] == "train", "lot_id"])

    val = set(index.loc[index["split"] == "val", "lot_id"])

    test = set(
        index.loc[
            index["split"].isin(["test", "zero_day"]),
            "lot_id",
        ]
    )

    assert not train.intersection(val)
    assert not train.intersection(test)
    assert not val.intersection(test)

    radial_columns = [f"radial_{i:02d}" for i in range(10)]

    combined = index[["wafer_id", "failure_type"]].merge(
        polar,
        on="wafer_id",
        validate="one_to_one",
    )

    profiles = combined.groupby(
        "failure_type",
        observed=True,
    )[radial_columns].mean()

    center = int(np.argmax(profiles.loc["Center"].to_numpy()))

    donut = int(np.argmax(profiles.loc["Donut"].to_numpy()))

    edge = int(np.argmax(profiles.loc["Edge-Ring"].to_numpy()))

    radial_pass = center < donut < edge

    gates = {
        "Polar runtime below 120 seconds": runtime < 120,
        "Memory savings at least 60 percent": saving >= 60,
        "Peak RSS below 1 GB": rss < 1_000_000_000,
        "Radial peak ordering": radial_pass,
    }

    print("=" * 60)
    print("WEEK 1 FINAL VALIDATION")
    print("=" * 60)

    print("Total wafers:", len(index))
    print("Polar features:", 27)
    print("Sensor features:", 48)
    print("Zero-day wafers:", int(unknown.sum()))
    print("Lot leakage: NONE")
    print(f"Polar runtime: {runtime:.2f} seconds")
    print(f"Memory saving: {saving:.2f}%")
    print(f"Peak RSS: {rss / 1024**2:.2f} MB")

    print("\nRadial peak bins:")
    print("Center:", center + 1)
    print("Donut:", donut + 1)
    print("Edge-Ring:", edge + 1)

    for name, passed in gates.items():
        print(name, "PASS" if passed else "FAIL")

    report = Path("reports/week1.md")

    existing = report.read_text(encoding="utf-8-sig")

    marker_start = "<!-- DAY5_START -->"
    marker_end = "<!-- DAY5_END -->"

    if marker_start in existing:
        first, rest = existing.split(marker_start, 1)
        _, last = rest.split(marker_end, 1)
        existing = first + last

    lines = [
        marker_start,
        "## Day 5 - Memory, Polar Features and EDA",
        "",
        "| Metric | Result |",
        "|---|---:|",
        f"| Wafers | {len(index)} |",
        "| Polar features | 27 |",
        "| Sensor features | 48 |",
        f"| Original memory MB | {before / 1024**2:.2f} |",
        f"| Optimized memory MB | {after / 1024**2:.2f} |",
        f"| Memory savings | {saving:.2f}% |",
        f"| Polar extraction seconds | {runtime:.2f} |",
        f"| Peak streaming RSS MB | {rss / 1024**2:.2f} |",
        f"| Center radial peak | {center + 1} |",
        f"| Donut radial peak | {donut + 1} |",
        f"| Edge-Ring radial peak | {edge + 1} |",
        "| Lot leakage | None |",
        "",
        "### Gate results",
        "",
    ]

    for name, passed in gates.items():
        status = "PASS" if passed else "FAIL"
        lines.append(f"- {name}: {status}")

    lines.extend(
        [
            "",
            "### Limitations",
            "",
            "- Fab context and fault signatures are simulated.",
            "- Memory comparison measures existing DataFrames.",
            "- Streaming benchmark does not include CNN inference.",
            "- Radial peak ordering requires visual EDA review.",
            (
                "- SOP and 8D corpus will be generated in Week 3 "
                "using the example permitted by Internmo support."
            ),
            "- Generated SOPs will be labelled synthetic.",
            "",
            marker_end,
        ]
    )

    report.write_text(
        existing.rstrip() + "\n\n" + "\n".join(lines) + "\n",
        encoding="utf-8",
    )

    print("\nWeek 1 report updated.")

    if not all(gates.values()):
        print("Some Week 1 gates require further work.")
    else:
        print("Day 5 measured gates passed.")


if __name__ == "__main__":
    main()
