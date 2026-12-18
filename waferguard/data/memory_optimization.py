from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path("data/processed")


def optimize_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    result = df.copy()

    for column in result.columns:
        series = result[column]

        if pd.api.types.is_integer_dtype(series):
            result[column] = pd.to_numeric(series, downcast="integer")

        elif pd.api.types.is_float_dtype(series):
            candidate = series.astype("float32")

            if np.allclose(
                series.to_numpy(),
                candidate.to_numpy(),
                rtol=1e-6,
                atol=1e-8,
                equal_nan=True,
            ):
                result[column] = candidate

        elif pd.api.types.is_object_dtype(series) or pd.api.types.is_string_dtype(
            series
        ):
            ratio = series.nunique() / max(len(series), 1)

            if ratio < 0.5:
                result[column] = series.astype("category")
            else:
                result[column] = series.astype("string[pyarrow]")

    return result


def memory_bytes(df: pd.DataFrame) -> int:
    return int(df.memory_usage(deep=True).sum())


def main() -> None:
    tables = [
        "wafer_maps_index",
        "wafer_lots",
        "tool_routing_steps",
        "pm_maintenance_logs",
        "corrected_routing_steps",
        "route_investigation_features",
        "wafer_sensor_summary",
    ]

    records = []

    print("=" * 60)
    print("DAY 5 - MEMORY OPTIMIZATION")
    print("=" * 60)

    for name in tables:
        path = BASE / f"{name}.parquet"

        original = pd.read_parquet(path)
        optimized = optimize_dataframe(original)

        pd.testing.assert_frame_equal(
            original,
            optimized,
            check_dtype=False,
            check_categorical=False,
            check_exact=False,
            rtol=1e-6,
            atol=1e-8,
        )

        before = memory_bytes(original)
        after = memory_bytes(optimized)
        saving = 100 * (before - after) / max(before, 1)

        records.append(
            {
                "table": name,
                "rows": len(original),
                "before_bytes": before,
                "after_bytes": after,
                "saving_percent": saving,
            }
        )

        print(
            f"{name}: "
            f"{before / 1024**2:.2f} MB -> "
            f"{after / 1024**2:.2f} MB | "
            f"Saving: {saving:.2f}%"
        )

    report = pd.DataFrame(records)

    before_total = int(report["before_bytes"].sum())
    after_total = int(report["after_bytes"].sum())

    saving_total = 100 * (before_total - after_total) / max(before_total, 1)

    report.to_csv(
        BASE / "memory_report.csv",
        index=False,
    )

    print("\nTotal original MB:", before_total / 1024**2)
    print("Total optimized MB:", after_total / 1024**2)
    print(f"Total memory saving: {saving_total:.2f}%")
    print("Memory gate passed:", saving_total >= 60)


if __name__ == "__main__":
    main()
