from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

RAW_DIR = Path("data/raw")


def extract_label(value: Any) -> str:
    values = np.asarray(value).ravel()

    if values.size == 0:
        return "Unlabelled"

    if pd.isna(values[0]):
        return "Unlabelled"

    return str(values[0])


def profile_wafer_dataset() -> None:

    print("\n===== WM-811K DATASET =====")

    df = pd.read_pickle(RAW_DIR / "LSWMD.pkl")

    print("\nDataset shape:")
    print(df.shape)

    print("\nColumn names:")
    print(df.columns.tolist())

    print("\nTotal wafer maps:")
    print(len(df))

    print("\nTotal manufacturing lots:")
    print(df["lotName"].nunique())

    labels = df["failureType"].map(extract_label)

    print("\nDefect class counts:")
    print(labels.value_counts())

    sizes = df["waferMap"].map(lambda x: x.shape)

    print("\nMost common wafer map sizes:")
    print(sizes.value_counts().head(10))

    print("\nFirst wafer map:")
    print(df["waferMap"].iloc[0])

    print("\nMemory usage in MB:")
    print(df.memory_usage(deep=True).sum() / 1024**2)


def profile_secom_dataset() -> None:

    print("\n===== SECOM DATASET =====")

    sensors = pd.read_csv(RAW_DIR / "secom.data", sep=r"\s+", header=None)

    labels = pd.read_csv(RAW_DIR / "secom_labels.data", sep=r"\s+", header=None)

    print("\nSensor dataset shape:")
    print(sensors.shape)

    print("\nTotal manufacturing observations:")
    print(len(sensors))

    print("\nTotal sensor columns:")
    print(sensors.shape[1])

    print("\nPass and fail counts:")
    print(labels[0].value_counts())

    print("\nTotal missing values:")
    print(sensors.isna().sum().sum())

    print("\nMissing values percentage:")
    print(sensors.isna().to_numpy().mean() * 100)

    constant_columns = sensors.columns[sensors.nunique(dropna=True) == 1]

    print("\nNumber of constant sensor columns:")
    print(len(constant_columns))

    print("\nConstant sensor column IDs:")
    print(constant_columns.tolist())

    print("\nTop 10 columns with missing values:")
    print(sensors.isna().sum().sort_values(ascending=False).head(10))


if __name__ == "__main__":
    profile_wafer_dataset()
    profile_secom_dataset()
