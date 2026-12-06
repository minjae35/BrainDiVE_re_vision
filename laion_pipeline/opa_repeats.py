"""Recover repeat-specific OPA betas from the session GLMsingle bundles."""

from pathlib import Path

import h5py
import nibabel as nib
import numpy as np

from laion_pipeline.masks import higher_visual_mask, rsquare_brain_mask
from laion_pipeline.preprocess import zscore_session


def session_betas(sub, columns):
    brain = rsquare_brain_mask(sub)
    voxels = np.flatnonzero(brain)[higher_visual_mask(sub)][columns]
    root = Path(sub._data_dir) / "derivatives/glmsingle-tedana" / sub.subject_id
    for session, table in sub.metadata.groupby("session", sort=True):
        folder = root / session / "func"
        ids = table.image_name.to_numpy()
        # Establish the bundle's C-order voxel mapping against two released volumes.
        r2 = np.asarray(nib.load(next(folder.glob("*desc-R2_statmap.nii.gz"))).dataobj).ravel()
        hrf = np.asarray(nib.load(next(folder.glob("*HRFindex_dseg.nii.gz"))).dataobj).ravel()
        positions = np.flatnonzero((r2 != 0) | (hrf != 0))
        with h5py.File(next(folder.glob("*model.h5"))) as f:
            np.testing.assert_array_equal(r2[positions], f["R2"][:, 0, 0])
            np.testing.assert_array_equal(hrf[positions], f["HRFindex"][:, 0, 0])
            present = np.isin(voxels, positions)
            rows = np.searchsorted(positions, voxels[present])
            ordered, inverse = np.unique(rows, return_inverse=True)
            data = f["betasmd"]
            if len(ids) != data.shape[-1]:
                raise ValueError("trial count differs from the beta bundle")
            raw = np.zeros((len(ids), len(voxels)), np.float32)
            raw[:, present] = data[ordered, 0, 0, :][inverse].T
        trial0 = nib.load(next(folder.glob("*SingletrialBetas_statmap.nii.gz"))).dataobj[..., 0]
        np.testing.assert_allclose(raw[0], trial0.ravel()[voxels], atol=1e-6, equal_nan=True)
        yield ids, raw


def repeat_betas(sub, columns, train, names, expected, repeats):
    image_row = {name: i for i, name in enumerate(names)}
    counts = np.zeros(len(names), dtype=int)
    repeats = np.asarray(repeats)
    if (len(image_row) != len(names) or repeats.shape != (len(names),)
            or repeats.dtype.kind not in "iu" or not len(names) or np.any(repeats < 1)):
        raise ValueError("Expected unique image names and positive integer repeat counts")
    shape = (len(names), int(repeats.max()), len(columns))
    blocks = {key: np.full(shape, np.nan, np.float32) for key in ("z", "centered", "raw")}
    for ids, raw in session_betas(sub, columns):
        training = np.flatnonzero(np.isin(ids, list(train)))
        take = np.flatnonzero(np.isin(ids, names))
        norm, _ = zscore_session(raw, training)
        centered = raw[take] - np.nanmean(raw[training], axis=0)
        for k, t in enumerate(take):
            i = image_row[ids[t]]
            rep = counts[i]
            if rep >= repeats[i]:
                raise ValueError(f"{ids[t]} has more trials than its registered repeat count")
            blocks["z"][i, rep] = norm[t]
            blocks["raw"][i, rep] = raw[t]
            blocks["centered"][i, rep] = centered[k]
            counts[i] += 1
    np.testing.assert_array_equal(counts, repeats)
    np.testing.assert_allclose(np.nanmean(blocks["z"], axis=1), expected, atol=2e-5, rtol=2e-5)
    return blocks
