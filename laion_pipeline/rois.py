"""Map a volumetric ROI onto the higher-visual encoder outputs.

The encoder's 9,248 columns are the True voxels of
``higher_visual_mask``, in that order. An ROI voxel outside that mask
is not an encoder output and cannot be guided by this readout.
"""

from __future__ import annotations

import numpy as np

REPORT_ROIS = (
    "FFA1",
    "FFA2",
    "OFA",
    "PPA",
    "OPA",
    "MPA",
    "EBA",
    "FBA",
    "VWFA1",
    "VWFA2",
)


def encoder_indices(higher, roi) -> dict:
    higher = np.asarray(higher, dtype=bool)
    roi = np.asarray(roi, dtype=bool)
    if higher.shape != roi.shape or higher.ndim != 1:
        raise ValueError(f"masks must be 1-d and aligned, got {higher.shape} and {roi.shape}")
    n_roi = int(roi.sum())
    indices = np.flatnonzero(roi[higher])
    return {
        "n_roi": n_roi,
        "n_in_encoder": int(indices.size),
        "n_outside_encoder": n_roi - int(indices.size),
        "indices": indices,
    }


def roi_placement(higher, general, early, roi) -> dict:
    """Split an ROI into encoder outputs, EVC, and voxels outside laiongeneral."""
    higher = np.asarray(higher, dtype=bool)
    general = np.asarray(general, dtype=bool)
    early = np.asarray(early, dtype=bool)
    roi = np.asarray(roi, dtype=bool)
    if not (higher.shape == general.shape == early.shape == roi.shape):
        raise ValueError("ROI placement masks are not on the same axis")
    mapped = encoder_indices(higher, roi)
    mapped["n_in_evc"] = int((roi & early).sum())
    mapped["n_outside_laiongeneral"] = int((roi & ~general).sum())
    return mapped
