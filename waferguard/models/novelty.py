import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.float64]


def mahalanobis(z: Array, mean: Array, precision: Array) -> Array:
    d = z - mean
    values: Array = np.einsum("ni,ij,nj->n", d, precision, d)
    result: Array = np.maximum(values, 0.0)
    return result


def rank_normalize(values: Array, reference: Array) -> Array:
    ordered = np.sort(reference)
    ranks = np.searchsorted(ordered, values, side="right")
    return np.asarray(ranks / len(ordered), dtype=np.float64)


def combined_score(
    mse: Array, distance: Array, ref_mse: Array, ref_distance: Array
) -> Array:
    return (rank_normalize(mse, ref_mse) + rank_normalize(distance, ref_distance)) / 2


def empirical_p(values: Array, reference: Array) -> Array:
    ordered = np.sort(reference)
    exceed = len(ordered) - np.searchsorted(ordered, values, side="left")
    return np.asarray((1 + exceed) / (len(ordered) + 1), dtype=np.float64)


def bh_mask(p_values: Array, q: float = 0.05) -> NDArray[np.bool_]:
    if not 0 < q < 1:
        raise ValueError("q must be between zero and one")
    if len(p_values) == 0:
        return np.zeros(0, dtype=np.bool_)
    ordered = np.sort(p_values)
    accepted = np.flatnonzero(
        ordered <= q * np.arange(1, len(ordered) + 1) / len(ordered)
    )
    if len(accepted) == 0:
        return np.zeros(len(p_values), dtype=np.bool_)
    result: NDArray[np.bool_] = p_values <= ordered[accepted[-1]]
    return result


def thresholds(reference: Array) -> dict[str, float]:
    values = {
        f"sigma_{k}": float(reference.mean() + k * reference.std()) for k in (2, 3, 4)
    }
    values.update(
        {f"percentile_{p}": float(np.percentile(reference, p)) for p in (98, 99, 99.5)}
    )
    return values
