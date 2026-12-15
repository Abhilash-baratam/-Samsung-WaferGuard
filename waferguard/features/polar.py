import numpy as np
from numpy.typing import NDArray


def polar_coordinates(
    wafer_map: NDArray[np.uint8],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:

    height, width = wafer_map.shape

    cy = (height - 1) / 2
    cx = (width - 1) / 2

    rows, cols = np.indices(wafer_map.shape)

    x = cols - cx
    y = cy - rows

    radius = np.sqrt(x**2 + y**2)

    theta = np.arctan2(y, x)

    theta = np.where(theta == -np.pi, np.pi, theta)
    theta = np.where(radius == 0, 0.0, theta)

    mask = wafer_map > 0

    normalized_radius = np.zeros_like(radius, dtype=np.float64)

    if mask.any():
        max_radius = radius[mask].max()

        if max_radius > 0:
            normalized_radius = radius / max_radius

    normalized_radius[~mask] = 0

    return (
        np.asarray(normalized_radius, dtype=np.float64),
        np.asarray(theta, dtype=np.float64),
    )


def radial_histogram(
    wafer_map: NDArray[np.uint8],
) -> NDArray[np.float64]:

    radius, _ = polar_coordinates(wafer_map)

    valid = wafer_map > 0
    failed = wafer_map == 2

    bins = np.linspace(0, 1, 11)

    total_counts = np.histogram(radius[valid], bins=bins)[0]

    failed_counts = np.histogram(radius[failed], bins=bins)[0]

    result = np.divide(
        failed_counts,
        total_counts,
        out=np.zeros(10, dtype=np.float64),
        where=total_counts > 0,
    )

    return np.asarray(result, dtype=np.float64)


def angular_histogram(
    wafer_map: NDArray[np.uint8],
) -> NDArray[np.float64]:

    _, theta = polar_coordinates(wafer_map)

    failed = wafer_map == 2

    bins = np.linspace(-np.pi, np.pi, 17)

    counts = np.histogram(theta[failed], bins=bins)[0]

    if counts.sum() == 0:
        return np.zeros(16, dtype=np.float64)

    return np.asarray(
        counts / counts.sum(),
        dtype=np.float64,
    )


def line_ness(
    wafer_map: NDArray[np.uint8],
) -> float:

    rows, cols = np.where(wafer_map == 2)

    if len(rows) < 2:
        return 0.0

    points = np.column_stack((cols, -rows))

    covariance = np.cov(points, rowvar=False)

    eigenvalues = np.linalg.eigvalsh(covariance)

    total = eigenvalues.sum()

    if total <= 0:
        return 0.0

    return float(eigenvalues[-1] / total)


def extract_polar_features(
    wafer_map: NDArray[np.uint8],
) -> dict[str, NDArray[np.float64] | float]:

    return {
        "radial": radial_histogram(wafer_map),
        "angular": angular_histogram(wafer_map),
        "line_ness": line_ness(wafer_map),
    }
