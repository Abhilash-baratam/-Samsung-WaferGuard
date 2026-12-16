import pandas as pd


def select_sensors() -> None:

    df = pd.read_csv(
        "data/raw/secom.data",
        sep=r"\s+",
        header=None,
    )

    print("Dataset shape:", df.shape)

    missing_ratio = df.isna().mean()

    unique_values = df.nunique()

    std = df.std()

    summary = pd.DataFrame(
        {
            "missing_ratio": missing_ratio,
            "unique_values": unique_values,
            "std": std,
        }
    )

    suitable = summary[
        (summary["missing_ratio"] <= 0.05)
        & (summary["unique_values"] > 1)
        & (summary["std"] > 0)
    ]

    suitable = suitable.sort_values(
        ["missing_ratio", "unique_values"],
        ascending=[True, False],
    )

    selected = suitable.head(14)

    print("\nSuitable columns:", len(suitable))

    print("\nSelected sensor columns:")
    print(selected)

    print("\nSelected column IDs:")
    print(selected.index.tolist())


if __name__ == "__main__":
    select_sensors()
