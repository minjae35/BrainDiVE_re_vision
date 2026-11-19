"""Compare the two fLoc threshold orders on the same held-out measured betas."""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import laion_fmri
import nibabel as nib
import numpy as np
import pandas as pd
import torch
from nibabel.processing import resample_from_to

from laion_pipeline.generalize import generalization_cache, generalization_dir
from laion_pipeline.masks import MASK_SOURCE, higher_visual_mask
from laion_pipeline.opa_methods import PROJECT, SUBJECTS, agreement
from laion_pipeline.preprocess import official_image_sets
from laion_pipeline.replication import ROOT, opa_split
from laion_pipeline.roi_generalization import effect
from laion_pipeline.sub03_score import checkpoint_file
from laion_pipeline.train import cache_path

REF = PROJECT / "references"
SPLITS = ("primary", "ood", "tau", *(f"cluster_k5_{i}" for i in range(5)))


def native_columns(sub, higher):
    s = sub.subject_id
    func = Path(sub._data_dir) / "derivatives/localizers" / s / "ses-4BarScreenfLoc/func"
    prefix = f"{s}_ses-4BarScreenfLoc_task-floc_space-T1w_res-"
    suffix = "_contrast-placeVsOthers_stat-z_statmap.nii.gz"
    native, grid = [nib.load(func / (prefix + res + suffix)) for res in ("1pt5", "1pt8")]
    binary = nib.Nifti1Image((np.asarray(native.dataobj) > 2).astype(np.uint8), native.affine)
    # Use the beta reference affine, as in the mask-only audit.
    glm = Path(sub._data_dir) / "derivatives/glmsingle-tedana" / s
    ref = nib.load(next(glm.glob("*desc-R2mean_statmap.nii.gz")))
    assert grid.shape == ref.shape
    np.testing.assert_allclose(grid.affine, ref.affine, atol=.0001, rtol=0)
    sampled = np.asarray(resample_from_to(binary, (ref.shape, ref.affine), order=0).dataobj) > 0
    brain = sub.get_brain_mask(source=MASK_SOURCE)
    parcel = sub.get_roi_mask("OPA", mask_source=MASK_SOURCE)
    return np.flatnonzero((sampled.ravel()[brain] & parcel)[higher])


def contrasts(beta, columns, post, inside, nature):
    if min(inside.sum(), nature.sum()) < 5:
        return np.full(3, np.nan)
    cells = []
    for subset in (columns[post], columns[~post]):
        response = beta[:, subset].mean(axis=1, dtype=np.float64)
        cells.append(response[inside].mean() - response[nature].mean())
    return np.array([*cells, cells[0] - cells[1]])


def analyze(out):
    if out.exists():
        raise FileExistsError(out)
    source = REF / "opa_methods/results"
    masks = pd.read_csv(source / "masks.csv.gz")
    counts = pd.read_csv(source / "folds.csv")
    hashes = pd.read_csv(source / "stability.csv").set_index(["subject", "split"])
    index = pd.read_csv(source / "test_index.csv.gz").set_index(["subject", "split", "image_name"]).sort_index()
    primary = pd.read_csv(REF / "submission_audit/results/participants.csv").query(
        "source == 'OOD' and hypothesis == 'H3'").set_index("subject")
    audit = pd.read_csv(REF / "precision_mapping_audit/mask_overlap.csv").query("roi == 'OPA'").set_index("subject")
    plans = json.loads((ROOT / "targets.json").read_text())
    rows, clusters = [], []
    for s in SUBJECTS:
        sub = laion_fmri.load_subject(s)
        higher = higher_visual_mask(sub)
        xyz = sub.get_voxel_coordinates(mask=higher, mask_source=MASK_SOURCE)
        alt = native_columns(sub, higher)
        base = masks[masks.subject.eq(s)].sort_values("column")
        old = base.column.to_numpy()
        np.testing.assert_array_equal(old, np.flatnonzero(sub.get_roi_mask("OPA", mask_source=MASK_SOURCE, z_threshold=2)[higher]))
        np.testing.assert_allclose(xyz[old], base[["x", "y", "z"]], rtol=0, atol=1e-6)
        common, i, j = np.intersect1d(old, alt, return_indices=True)
        record = audit.loc[s]
        assert (len(old), len(alt), len(old)-len(common), len(alt)-len(common)) == (
            record.existing, record.threshold_first, record.existing_only, record.threshold_first_only)
        for mode in SPLITS:
            split = "ood" if mode == "primary" else mode
            if mode == "primary":
                ckpt = checkpoint_file(s)
                digest = plans[s]["checkpoint_sha256"]
                old_post = base.replication.to_numpy()
                np.testing.assert_array_equal(old[old_post], plans[s]["columns"]["posterior"])
            else:
                ckpt = generalization_dir(s, split) / "real/00100.chkpt"
                digest = hashes.loc[(s, split), "checkpoint_sha256"]
                old_post = base[split].to_numpy()
            assert hashlib.sha256(ckpt.read_bytes()).hexdigest() == digest
            weights = torch.load(ckpt, map_location="cpu", weights_only=True)["network"]["final_1_higher.weight"]
            assert weights.shape == (higher.sum(), 512)
            labels, _ = opa_split(weights[alt].double().numpy())
            y = xyz[alt, 1]
            gap = y[labels == 1].mean() - y[labels == 0].mean()
            if not np.isfinite(gap) or gap == 0:
                raise ValueError(f"unresolved posterior centroid: {s} {mode}")
            post = labels == (0 if gap > 0 else 1)
            stats = agreement(old_post[i], post[j])
            clusters.append(dict(subject=s, model=mode, old=len(old), alternative=len(alt), common=len(common),
                                 old_post=old_post.sum(), alt_post=post.sum(), within_common_switched=(old_post[i]!=post[j]).sum(),
                                 centroid_gap_mm=abs(gap), **stats))
            train, test = official_image_sets(split, s)
            with np.load(generalization_cache(s, split)) as a:
                names = a["test_image"]
                assert set(names) == test and len(names) == len(test) and set(a["train_image"]) == train and not train & test
                if mode == "primary":
                    with np.load(cache_path(s)) as rep:
                        assert not test.intersection(rep["train_image"])
                table = index.loc[(s, split)].loc[names]
                assert table.index.is_unique and len(table) == len(names)
                beta = a["test_beta"]
                assert beta.shape == (len(names), higher.sum())
            for cell in counts.query("subject == @s and split == @split").itertuples():
                use = table.shared if cell.scope == "shared" else np.ones(len(table), bool)
                inside, nature = use & table.cue.eq("indoor"), use & table.cue.eq("nature")
                assert (inside.sum(), nature.sum()) == (cell.indoor, cell.nature)
                expected = ([cell.posterior, cell.anterior, cell.h3] if mode != "primary" else
                            primary.loc[s, ["left_effect", "right_effect", "interaction"]].to_numpy(dtype=float))
                original = contrasts(beta, old, old_post, inside, nature)
                other = contrasts(beta, alt, post, inside, nature)
                np.testing.assert_allclose(original, expected, rtol=0, atol=1e-7, equal_nan=True)
                assert np.isfinite(other).all() == cell.eligible
                rows.append(dict(subject=s, model=mode, scope=cell.scope, indoor=cell.indoor, nature=cell.nature,
                                 primary_roi=original[2], threshold_first=other[2], change=other[2]-original[2],
                                 alt_posterior=other[0], alt_anterior=other[1]))
        print(s, flush=True)
    cells = pd.DataFrame(rows)
    summaries = []
    for (mode, scope), g in cells.assign(family=cells.model.str.replace(r"cluster_k5_\d", "cluster", regex=True)).groupby(["family","scope"]):
        complete = g.groupby("subject").filter(lambda x: x.change.count() == (5 if mode == "cluster" else 1))
        people = complete.groupby("subject")[["primary_roi", "threshold_first", "change"]].mean()
        for measure in people.columns:
            stats = effect(people[measure].to_numpy()) if len(people) == len(SUBJECTS) else {}
            summaries.append(dict(model=mode, scope=scope, measure=measure, eligible_cells=g.change.count(),
                                  total_cells=len(g), complete_people=len(people),
                                  **{k:v for k,v in stats.items() if k != "p_exact"}))
    with TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp)/"results"
        stage.mkdir()
        for name, frame in (("clusters", pd.DataFrame(clusters)), ("effects", cells), ("group", pd.DataFrame(summaries))):
            frame.to_csv(stage / (name+".csv"), index=False)
        stage.rename(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    analyze(parser.parse_args().output)
