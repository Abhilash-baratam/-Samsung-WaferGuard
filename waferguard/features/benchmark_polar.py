import json
import os
from time import perf_counter

import numpy as np
import pandas as pd

from waferguard.features.polar_parallel import (
    BASE,
    FEATURE_COLUMNS,
    extract_polar_parallel,
    extract_span,
)


def main() -> None:
    path = BASE / "wafer_maps.npy"

    maps = np.load(path, mmap_mode="r")
    n = len(maps)
    del maps

    chunk = 4096
    workers = min(os.cpu_count() or 1, 8)

    assert n == 172950

    print("=" * 60)
    print("SERIAL VS PARALLEL BENCHMARK")
    print("=" * 60)

    print("Total wafers:", n)
    print("Parallel workers:", workers)

    print("\nStarting serial processing...")

    start = perf_counter()

    parts = [extract_span((path, i, min(i + chunk, n))) for i in range(0, n, chunk)]

    serial = pd.DataFrame(
        np.concatenate(parts, axis=0),
        columns=FEATURE_COLUMNS,
    )

    serial_time = perf_counter() - start
    del parts

    print(f"Serial time: {serial_time:.2f} seconds")

    print("\nStarting parallel processing...")

    start = perf_counter()

    parallel = extract_polar_parallel(
        path,
        n,
        chunk=chunk,
        workers=workers,
    )

    parallel_time = perf_counter() - start

    np.testing.assert_array_equal(
        serial.to_numpy(),
        parallel.to_numpy(),
    )

    assert serial.shape == parallel.shape == (n, 27)
    assert np.isfinite(serial.to_numpy()).all()

    speedup = serial_time / parallel_time

    results = {
        "total_wafers": n,
        "features": 27,
        "workers": workers,
        "serial_seconds": serial_time,
        "parallel_seconds": parallel_time,
        "speedup": speedup,
        "identical_results": True,
        "parallel_faster": parallel_time < serial_time,
    }

    (BASE / "polar_benchmark.json").write_text(
        json.dumps(results, indent=2),
        encoding="utf-8",
    )

    print("\n" + "=" * 60)
    print("FINAL BENCHMARK RESULTS")
    print("=" * 60)

    print(f"Serial time: {serial_time:.2f} seconds")
    print(f"Parallel time: {parallel_time:.2f} seconds")
    print(f"Speed improvement: {speedup:.2f}x")
    print("Identical results: PASS")
    print("Parallel faster:", parallel_time < serial_time)
    print("Benchmark completed successfully")


if __name__ == "__main__":
    main()
