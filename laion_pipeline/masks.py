"""Voxel masks on the same axis as ``get_betas(mask_source='rsquare')``.

``get_betas`` defaults to ``mask_source='anatomical'``. That mask is not in
this download. The rsquare mask is the subject-level mean R² map, restricted
to finite non-zero voxels, and it shares the 1.8 mm grid with the betas and
the volumetric ROIs.
"""

from __future__ import annotations

import numpy as np

MASK_SOURCE = "rsquare"
HIGHER_VISUAL_ROI = "laiongeneral"
EARLY_VISUAL_ROI = "EVC"


def rsquare_brain_mask(subject) -> np.ndarray:
    """Full-volume boolean mask.

    The default anatomical mask is not in this download, so every beta and
    ROI index uses ``mask_source='rsquare'``.
    """
    return subject.get_brain_mask(source=MASK_SOURCE)


def higher_visual_mask(subject) -> np.ndarray:
    """``laiongeneral`` voxels that are not retinotopic EVC.

    The returned vector is indexed like ``get_betas(..., mask=this)``.
    ``laionEVC`` is a different parcel and is not the early-visual cut.
    """
    brain = rsquare_brain_mask(subject)
    general = subject.get_roi_mask(HIGHER_VISUAL_ROI, mask_source=MASK_SOURCE)
    early = subject.get_roi_mask(EARLY_VISUAL_ROI, mask_source=MASK_SOURCE)
    if general.shape != brain[brain].shape or early.shape != general.shape:
        raise RuntimeError("ROI masks are not on the rsquare voxel axis")
    higher = general & ~early
    if int(higher.sum()) == 0:
        raise RuntimeError("higher-visual mask is empty")
    return higher
