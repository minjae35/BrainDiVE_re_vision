"""Voxel-wise encoding scores.

R² here is squared Pearson correlation across test images, the usual
encoding-model summary. It is not the OLS coefficient of determination,
which can be negative.
"""

from __future__ import annotations

import numpy as np


def _pair(predicted: np.ndarray, observed: np.ndarray) -> None:
    if predicted.shape != observed.shape or predicted.ndim != 2:
        raise ValueError(f"expected matching (images, voxels) arrays, got {predicted.shape} and {observed.shape}")


def voxel_correlation(predicted: np.ndarray, observed: np.ndarray) -> np.ndarray:
    """Signed Pearson r across images, one value per voxel."""
    _pair(predicted, observed)
    pred = predicted - predicted.mean(axis=0, keepdims=True)
    obs = observed - observed.mean(axis=0, keepdims=True)
    numer = (pred * obs).sum(axis=0)
    denom = np.sqrt((pred ** 2).sum(axis=0) * (obs ** 2).sum(axis=0))
    return np.divide(numer, denom, out=np.full(numer.shape, np.nan), where=denom > 0)


def voxel_r2(predicted: np.ndarray, observed: np.ndarray) -> np.ndarray:
    """Squared Pearson r. Affine rescaling of the prediction does not change it."""
    return voxel_correlation(predicted, observed) ** 2


def voxel_ols_r2(predicted: np.ndarray, observed: np.ndarray) -> np.ndarray:
    """Coefficient of determination of these predictions, not squared correlation.

    No slope or intercept is refit. A correlated but mis-scaled prediction
    can have a negative value here while Pearson r² stays high.
    """
    _pair(predicted, observed)
    ss_res = ((observed - predicted) ** 2).sum(axis=0)
    centered = observed - observed.mean(axis=0, keepdims=True)
    ss_tot = (centered ** 2).sum(axis=0)
    return np.divide(ss_tot - ss_res, ss_tot, out=np.full(ss_tot.shape, np.nan), where=ss_tot > 0)


def summarize_r2(r2: np.ndarray) -> dict[str, float | int]:
    finite = r2[np.isfinite(r2)]
    if finite.size == 0:
        raise ValueError("R² has no finite voxels")
    return {
        "mean_r2": float(finite.mean()),
        "median_r2": float(np.median(finite)),
        "n_finite": int(finite.size),
        "n_voxels": int(r2.size),
    }
