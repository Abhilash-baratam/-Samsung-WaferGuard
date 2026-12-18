from pathlib import Path

import nbformat as nbf

notebook = nbf.v4.new_notebook()

notebook.cells = [
    nbf.v4.new_markdown_cell(
        "# WaferGuard - Week 1 EDA\n"
        "Exploratory analysis of wafer maps and simulated fab data."
    ),
    nbf.v4.new_code_cell("""
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

BASE = Path("data/processed")

if not BASE.exists():
    BASE = Path("../data/processed")

FIGURES = BASE.parent.parent / "reports" / "figures"
FIGURES.mkdir(parents=True, exist_ok=True)

index = pd.read_parquet(BASE / "wafer_maps_index.parquet")
polar = pd.read_parquet(BASE / "polar_features.parquet")
maps = np.load(BASE / "wafer_maps.npy", mmap_mode="r")

print("Total wafers:", len(index))
print("Polar features:", polar.shape)
"""),
    nbf.v4.new_markdown_cell("## 1. Defect class distribution"),
    nbf.v4.new_code_cell("""
counts = index["failure_type"].value_counts()

ax = counts.plot(
    kind="bar",
    figsize=(10, 5),
    color="steelblue"
)

ax.set_title("Wafer defect distribution")
ax.set_ylabel("Number of wafers")
ax.set_yscale("log")

plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig(FIGURES / "class_distribution.png", dpi=150)
plt.show()

display(counts)
"""),
    nbf.v4.new_markdown_cell("## 2. Example wafer maps for every class"),
    nbf.v4.new_code_cell("""
from matplotlib.colors import ListedColormap

classes = sorted(index["failure_type"].astype(str).unique())

fig, axes = plt.subplots(3, 3, figsize=(12, 12))

cmap = ListedColormap(["black", "lightgray", "red"])

for ax, name in zip(axes.flat, classes):
    sample = index[
        index["failure_type"].astype(str) == name
    ].sample(1, random_state=2026)

    row = int(sample["row"].iloc[0])
    image = maps[row, 0] + 2 * maps[row, 1]

    ax.imshow(image, cmap=cmap, vmin=0, vmax=2)
    ax.set_title(name)
    ax.axis("off")

plt.tight_layout()
plt.savefig(FIGURES / "wafer_examples.png", dpi=150)
plt.show()
"""),
    nbf.v4.new_markdown_cell("## 3. Radial defect profiles"),
    nbf.v4.new_code_cell("""
combined = index[
    ["wafer_id", "failure_type", "split"]
].merge(
    polar,
    on="wafer_id",
    validate="one_to_one"
)

radial_columns = [
    f"radial_{i:02d}" for i in range(10)
]

radial_means = combined.groupby(
    "failure_type",
    observed=True
)[radial_columns].mean()

plt.figure(figsize=(10, 5))

for name in ["Center", "Donut", "Edge-Ring"]:
    plt.plot(
        np.arange(1, 11),
        radial_means.loc[name].to_numpy(),
        marker="o",
        label=name
    )

plt.xlabel("Radial bin: center to edge")
plt.ylabel("Failed die density")
plt.title("Radial profile comparison")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(FIGURES / "radial_profiles.png", dpi=150)
plt.show()

display(radial_means)

for name in ["Center", "Donut", "Edge-Ring"]:
    peak = np.argmax(radial_means.loc[name].to_numpy())
    print(name, "peak radial bin:", peak + 1)
"""),
    nbf.v4.new_markdown_cell("## 4. Angular profiles"),
    nbf.v4.new_code_cell("""
angular_columns = [
    f"angular_{i:02d}" for i in range(16)
]

angular_means = combined.groupby(
    "failure_type",
    observed=True
)[angular_columns].mean()

angles = np.linspace(
    -np.pi, np.pi, 16, endpoint=False
) + np.pi / 16

fig, axes = plt.subplots(
    3, 3,
    figsize=(12, 12),
    subplot_kw={"projection": "polar"}
)

for ax, name in zip(axes.flat, classes):
    values = angular_means.loc[name].to_numpy()

    ax.bar(
        angles,
        values,
        width=2 * np.pi / 16,
        alpha=0.7
    )

    ax.set_title(name)

plt.tight_layout()
plt.savefig(FIGURES / "angular_profiles.png", dpi=150)
plt.show()
"""),
    nbf.v4.new_markdown_cell("## 5. Clock offset estimates"),
    nbf.v4.new_code_cell("""
offsets = pd.read_parquet(
    BASE / "estimated_clock_offsets.parquet"
)

ax = offsets.set_index("chamber_id")[
    "estimated_offset_seconds"
].plot(
    kind="bar",
    figsize=(12, 5)
)

ax.axhline(0, color="black")
ax.set_ylabel("Estimated offset (seconds)")
ax.set_title("Machine clock offsets")

plt.xticks(rotation=60)
plt.tight_layout()
plt.savefig(FIGURES / "clock_offsets.png", dpi=150)
plt.show()

display(offsets)
"""),
    nbf.v4.new_markdown_cell("## 6. Sensor drift and defect lots"),
    nbf.v4.new_code_cell("""
routes = pd.read_parquet(
    BASE / "corrected_routing_steps.parquet"
)

investigation = pd.read_parquet(
    BASE / "route_investigation_features.parquet"
)

lots = pd.read_parquet(
    BASE / "wafer_lots.parquet"
)

evidence = investigation.merge(
    lots[["lot_id", "dominant_pattern", "lot_yield"]],
    on="lot_id",
    validate="many_to_one"
)

etch = evidence[
    evidence["module"] == "ETCH"
].copy()

comparison = etch.groupby(
    "dominant_pattern",
    observed=True
)["rf_stability_15min"].mean()

comparison.plot(
    kind="bar",
    figsize=(10, 5),
    color="darkorange"
)

plt.ylabel("Mean RF instability")
plt.title("RF instability by lot defect pattern")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig(FIGURES / "rf_by_defect.png", dpi=150)
plt.show()
"""),
    nbf.v4.new_code_cell("""
candidates = etch[
    etch["dominant_pattern"].isin(
        ["Edge-Ring", "Edge-Loc"]
    )
].dropna(subset=["rf_stability_15min"])

example = candidates.sort_values(
    "rf_stability_15min",
    ascending=False
).iloc[0]

chamber = str(example["chamber_id"])
lot = str(example["lot_id"])

visit = routes[
    (routes["lot_id"].astype(str) == lot)
    & (routes["chamber_id"].astype(str) == chamber)
    & (routes["step_seq"] == example["step_seq"])
].iloc[0]

entry = pd.Timestamp(visit["track_in_ts"])
exit_time = pd.Timestamp(visit["track_out_ts"])

offset = int(
    offsets.loc[
        offsets["chamber_id"].astype(str) == chamber,
        "estimated_offset_seconds"
    ].iloc[0]
)

telemetry = pd.read_parquet(
    BASE / "chamber_telemetry"
    / f"chamber_id={chamber}"
    / "part-000.parquet",
    columns=["ts", "RF_FWD_PWR_W", "CHMBR_PRESS_mTorr"]
)

telemetry["ts"] = (
    pd.to_datetime(telemetry["ts"])
    - pd.Timedelta(seconds=offset)
)

window = telemetry[
    telemetry["ts"].between(
        entry - pd.Timedelta(hours=2),
        exit_time + pd.Timedelta(hours=2)
    )
]

fig, axes = plt.subplots(
    2, 1,
    figsize=(12, 7),
    sharex=True
)

for ax, sensor in zip(
    axes,
    ["RF_FWD_PWR_W", "CHMBR_PRESS_mTorr"]
):
    ax.plot(window["ts"], window[sensor])
    ax.axvspan(entry, exit_time, alpha=0.2, color="red")
    ax.set_ylabel(sensor)

fig.suptitle(f"Sensor window: {lot} / {chamber}")
plt.tight_layout()
plt.savefig(FIGURES / "sensor_drift_window.png", dpi=150)
plt.show()

display(
    routes[routes["lot_id"].astype(str) == lot]
    .sort_values("step_seq")[
        ["step_seq", "step_name", "module", "chamber_id"]
    ]
)
"""),
    nbf.v4.new_markdown_cell(
        "## Interpretation\n"
        "- The sensor plots are simulated factory evidence.\n"
        "- Association does not prove root cause.\n"
        "- Inspection and test machines detect defects; "
        "upstream machines must be investigated.\n"
        "- Near-full and Random remain excluded from "
        "known-class model training."
    ),
]

notebook.metadata["kernelspec"] = {
    "display_name": "Python 3",
    "language": "python",
    "name": "python3",
}

path = Path("notebooks/01_eda.ipynb")

nbf.write(notebook, path)

print("Created:", path)
