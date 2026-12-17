from pathlib import Path

import pandas as pd


def main() -> None:
    base = Path("data/processed")

    estimated = pd.read_parquet(base / "estimated_clock_offsets.parquet")

    reference_files = list((base / "fab_eval").rglob("*clock*offset*.parquet"))

    if len(reference_files) != 1:
        raise RuntimeError(f"Expected one reference file, found: {reference_files}")

    reference = pd.read_parquet(reference_files[0])

    estimated["chamber_id"] = estimated["chamber_id"].astype(str)

    reference["chamber_id"] = reference["chamber_id"].astype(str)

    result = estimated.merge(
        reference[["chamber_id", "true_offset_seconds"]],
        on="chamber_id",
        how="outer",
        validate="one_to_one",
    )

    if len(result) != 20 or result.isna().any().any():
        raise ValueError("Incomplete chamber offset comparison")

    result["absolute_error_seconds"] = (
        result["estimated_offset_seconds"] - result["true_offset_seconds"]
    ).abs()

    result["passed"] = result["absolute_error_seconds"] <= 10

    print("=" * 60)
    print("WAFERGUARD - CLOCK OFFSET VALIDATION")
    print("=" * 60)

    print(result.to_string(index=False))

    passed = int(result["passed"].sum())
    failed = len(result) - passed

    print("\nTotal chambers:", len(result))
    print("Passed:", passed)
    print("Failed:", failed)

    print(
        "Mean absolute error:",
        result["absolute_error_seconds"].mean(),
        "seconds",
    )

    print(
        "Maximum error:",
        result["absolute_error_seconds"].max(),
        "seconds",
    )

    if failed:
        print("\nCLOCK VALIDATION FAILED")
    else:
        print("\nCLOCK VALIDATION PASSED")


if __name__ == "__main__":
    main()
