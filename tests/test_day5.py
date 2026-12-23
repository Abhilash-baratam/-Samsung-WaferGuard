import numpy as np
import pandas as pd
import pyarrow as pa
import pytest

from waferguard.data.memory_optimization import (
    memory_bytes,
    optimize_dataframe,
    validate_optimization,
)
from waferguard.data.memory_streaming import (
    iter_wafer_batches,
)
from waferguard.features.polar_parallel import (
    extract_polar_parallel,
    extract_span,
)


@pytest.fixture
def small_memmap(tmp_path):
    path = tmp_path / "wafer_maps.npy"

    maps = np.zeros(
        (5, 3, 64, 64),
        dtype=np.uint8,
    )

    maps[:, 0] = 1

    maps[1, 0, 30:34, 30:34] = 0
    maps[1, 1, 30:34, 30:34] = 1

    maps[2, 0, 32, :] = 0
    maps[2, 1, 32, :] = 1

    maps[:, 2] = 255

    np.save(path, maps)

    return path


def test_memory_optimization():
    original = pd.DataFrame(
        {
            "chamber": ["ETCH-01A"] * 1000,
            "count": np.arange(1000, dtype=np.int64),
            "pressure": np.full(1000, 50.5),
        }
    )

    optimized = optimize_dataframe(original)

    assert memory_bytes(optimized) < memory_bytes(original)
    assert str(optimized["chamber"].dtype) == "category"
    assert optimized["count"].dtype == np.int16
    dtype = optimized["pressure"].dtype
    assert isinstance(dtype, pd.ArrowDtype)
    assert pa.types.is_dictionary(dtype.pyarrow_dtype)
    assert dtype.pyarrow_dtype.value_type == pa.float32()

    validate_optimization(original, optimized)


def test_unique_string_optimization():
    original = pd.DataFrame(
        {
            "wafer_id": [f"WAFER-{i}" for i in range(100)],
        }
    )

    optimized = optimize_dataframe(original)

    assert optimized["wafer_id"].tolist() == (original["wafer_id"].tolist())


def test_extract_span(small_memmap):
    result = extract_span((small_memmap, 0, 5))

    assert result.shape == (5, 27)
    assert np.isfinite(result).all()
    assert np.all(result[0] == 0)
    assert result[2, -1] > 0.9


def test_parallel_matches_serial(small_memmap):
    serial = extract_span((small_memmap, 0, 5))

    parallel = extract_polar_parallel(
        small_memmap,
        n=5,
        chunk=2,
        workers=2,
    )

    assert parallel.shape == (5, 27)

    np.testing.assert_allclose(
        serial,
        parallel.to_numpy(),
    )


def test_invalid_parallel_size(small_memmap):
    with pytest.raises(ValueError):
        extract_polar_parallel(
            small_memmap,
            n=0,
        )

    with pytest.raises(ValueError):
        extract_polar_parallel(
            small_memmap,
            n=6,
        )


def test_memmap_streaming(small_memmap):
    index = pd.DataFrame(
        {
            "row": np.arange(5),
            "failure_type": ["none"] * 5,
            "wafer_id": [f"W-{i}" for i in range(5)],
        }
    )

    batches = list(
        iter_wafer_batches(
            index,
            batch_size=2,
            memmap_path=small_memmap,
        )
    )

    assert len(batches) == 3
    assert [len(b[0]) for b in batches] == [2, 2, 1]

    images, labels, ids = batches[0]

    assert images.dtype == np.float32
    assert images.shape == (2, 3, 64, 64)
    assert np.all(images[:, 2] == 1.0)
    assert labels == ["none", "none"]
    assert ids == ["W-0", "W-1"]


def test_invalid_batch_size(small_memmap):
    with pytest.raises(ValueError):
        list(
            iter_wafer_batches(
                pd.DataFrame(),
                batch_size=0,
                memmap_path=small_memmap,
            )
        )


def test_dictionary_timestamp_roundtrip():
    original = pd.DataFrame(
        {"timestamp": pd.to_datetime(["2026-01-01", "2026-01-02", None] * 1000)}
    )

    optimized = optimize_dataframe(original)

    assert memory_bytes(optimized) < memory_bytes(original)
    assert isinstance(optimized["timestamp"].dtype, pd.ArrowDtype)

    validate_optimization(original, optimized)
