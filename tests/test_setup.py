import numpy as np
import pandas as pd


def test_numpy():
    arr = np.array([1, 2, 3])
    assert arr.sum() == 6


def test_pandas():
    df = pd.DataFrame({"values": [10, 20, 30]})
    assert df["values"].sum() == 60
