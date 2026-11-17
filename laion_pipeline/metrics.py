"""Voxel-wise encoding scores.

R² here is squared Pearson correlation across test images, the usual
encoding-model summary. It is not the OLS coefficient of determination,
which can be negative.
"""

from __future__ import annotations

import numpy as np


def voxel_r2(predicted: np.ndarray, observed: np.ndarray) -> np.ndarray:
    if predicted.shape != observed.shape or predicted.ndim != 2:
        raise ValueError(f"expected matching (images, voxels) arrays, got {predicted.shape} and {observed.shape}")
    pred = predicted - predicted.mean(axis=0, keepdims=True)
    obs = observed - observed.mean(axis=0, keepdims=True)
    numer = (pred * obs).sum(axis=0)
    denom = np.sqrt((pred ** 2).sum(axis=0) * (obs ** 2).sum(axis=0))
    correlation = np.divide(numer, denom, out=np.full(numer.shape, np.nan), where=denom > 0)
    return correlation ** 2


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
