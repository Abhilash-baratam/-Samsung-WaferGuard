from pathlib import Path

import pyarrow.parquet as pq


def main() -> None:
    base = Path("data/processed")

    files = [
        "wafer_maps_index.parquet",
        "wafer_lots.parquet",
        "tool_routing_steps.parquet",
        "pm_maintenance_logs.parquet",
        "lot_cohort_effects.parquet",
    ]

    print("=" * 60)
    print("WAFERGUARD - DAY 4 DATASET INSPECTION")
    print("=" * 60)

    for filename in files:
        path = base / filename

        print(f"\nFILE: {filename}")

        if not path.exists():
            print("FILE NOT FOUND")
            continue

        parquet = pq.ParquetFile(path)

        print("Rows:", parquet.metadata.num_rows)
        print("Columns:", parquet.schema_arrow.names)

    telemetry_path = base / "chamber_telemetry"

    partitions = sorted(telemetry_path.rglob("*.parquet"))

    print("\nCHAMBER TELEMETRY")
    print("Parquet files:", len(partitions))

    total_rows = 0

    for path in partitions:
        parquet = pq.ParquetFile(path)
        total_rows += parquet.metadata.num_rows

    print("Total telemetry rows:", total_rows)

    if partitions:
        sample = pq.ParquetFile(partitions[0])

        print("Sample partition:", partitions[0])
        print("Sensor columns:", sample.schema_arrow.names)

    print("\nDataset inspection completed.")


if __name__ == "__main__":
    main()
