"""Trial-table to beta-volume checks.

The shipped TSV column ``beta_index`` restarts at 0 on every run. The 4D
beta volume index is the row order of that TSV within the session. The
``laion_fmri`` trial table calls this row order ``session_trial``.
"""

from __future__ import annotations

import nibabel as nib
import numpy as np
import pandas as pd

from laion_fmri._paths import betas_path


def volume_index(trials: pd.DataFrame) -> np.ndarray:
    """Map each TSV row to a 4D volume index.

    Rows must already be in file order for one session. Within each run,
    ``beta_index`` is ``0 .. n_run-1``. The volume index is the sum of the
    lengths of the preceding runs plus that within-run index.
    """
    if "run" not in trials.columns or "beta_index" not in trials.columns:
        raise ValueError("trials need run and beta_index columns")
    trials = trials.reset_index(drop=True)
    if not trials["run"].is_monotonic_increasing:
        raise ValueError("runs are interleaved; TSV row order is not acquisition order")

    volume = np.empty(len(trials), dtype=np.int64)
    offset = 0
    for _, run_rows in trials.groupby("run", sort=False):
        beta_index = run_rows["beta_index"].to_numpy()
        expected = np.arange(len(run_rows))
        if not np.array_equal(beta_index, expected):
            raise ValueError(
                "beta_index is not 0..n-1 in run order; "
                "it cannot be added to the run offset"
            )
        positions = run_rows.index.to_numpy()
        volume[positions] = offset + beta_index
        offset += len(run_rows)
    if not np.array_equal(volume, np.arange(len(trials))):
        raise ValueError("volume index is not the TSV row number")
    return volume


def assert_session_index(subject, session: str) -> dict:
    """Check one session's TSV, ``session_trial``, and NIfTI volume count.

    Returns a small summary. Raises if the run-boundary identity fails or
    the NIfTI fourth dimension disagrees with the TSV.
    """
    trials = subject.get_trial_info(session).reset_index(drop=True)
    volume = volume_index(trials)
    table = subject.metadata
    table = table.loc[table["session"] == session].reset_index(drop=True)
    if not np.array_equal(volume, table["session_trial"].to_numpy()):
        raise AssertionError(f"{session}: session_trial is not the TSV row number")
    if not np.array_equal(trials["label"].astype(str).to_numpy(), table["image_name"].to_numpy()):
        raise AssertionError(f"{session}: label does not match image_name")
    if table["stim_idx"].isna().any():
        raise AssertionError(f"{session}: a trial label is missing from the stimulus metadata")

    path = betas_path(subject._data_dir, subject.subject_id, session)
    n_volumes = int(nib.load(str(path)).shape[3])
    if n_volumes != len(trials):
        raise AssertionError(
            f"{session}: NIfTI has {n_volumes} volumes, TSV has {len(trials)} rows"
        )

    boundaries = []
    offset = 0
    for run, run_rows in trials.groupby("run", sort=False):
        boundaries.append(
            {
                "run": int(run),
                "tsv_row": int(offset),
                "beta_index": int(run_rows["beta_index"].iloc[0]),
                "volume_index": int(volume[offset]),
                "image_name": str(run_rows["label"].iloc[0]),
            }
        )
        offset += len(run_rows)
    return {
        "session": session,
        "n_volumes": n_volumes,
        "n_runs": int(trials["run"].nunique()),
        "boundaries": boundaries,
    }
