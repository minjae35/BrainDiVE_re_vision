"""Check frozen image IDs and ROI axes; write mask-overlap counts to stdout."""

import csv
import json
import sys
from itertools import product
from pathlib import Path

import laion_fmri
import nibabel as nib
import numpy as np
import pandas as pd
import torch
from laion_fmri.splits import get_train_test_ids
from nibabel.processing import resample_from_to

from laion_pipeline.indexing import assert_session_index

PROJECT = Path(__file__).resolve().parents[2]
SPLITS = ["tau", "ood", *(f"{family}_{i}" for family in ("random", "cluster_k5") for i in range(5))]


def compare_subject(subject, plan, face_plan):
    data = Path(subject._data_dir)
    s = subject.subject_id
    derivatives = data / "derivatives"
    glm = derivatives / "glmsingle-tedana" / s
    ref = nib.load(next(glm.glob("*desc-R2mean_statmap.nii.gz")))
    corners = np.array(list(product(*[(0, n - 1) for n in ref.shape])))
    reference_corners = nib.affines.apply_affine(ref.affine, corners)
    offsets = []

    def check_grid(image):
        assert image.shape[:3] == ref.shape
        offset = nib.affines.apply_affine(image.affine, corners) - reference_corners
        offsets.append(np.linalg.norm(offset, axis=1).max())
        assert offsets[-1] < 0.001, (s, image.get_filename(), offsets[-1])

    def parcel(category, label):
        image = nib.load(derivatives / "rois" / s / category / f"{s}_space-T1w_res-1pt8_label-{label}_mask.nii.gz")
        check_grid(image)
        return np.asarray(image.dataobj) != 0

    rsquare = np.asarray(ref.dataobj)
    higher = np.isfinite(rsquare) & (rsquare != 0) & parcel("laion", "laiongeneral") & ~parcel("retinotopy", "EVC")
    width = int(higher.sum())
    assert width == plan["width"] == face_plan["width"]
    xyz = nib.affines.apply_affine(ref.affine, np.argwhere(higher))
    for part in ("posterior", "anterior"):
        np.testing.assert_allclose(xyz[plan["columns"][part]], plan["opa_xyz"][part], rtol=0, atol=1e-6)

    meta = subject.metadata
    catalog = pd.read_csv(data / "stimuli/task-images_metadata.csv")
    assert catalog.image_name.is_unique
    np.testing.assert_array_equal(catalog.image_name.to_numpy()[meta.stim_idx.to_numpy(dtype=int)], meta.image_name)
    sessions = sorted(glm.glob("ses-*"))
    assert len(sessions) == 30
    for session in sessions:
        assert_session_index(subject, session.name)
        check_grid(nib.load(next(session.glob("func/*SingletrialBetas_statmap.nii.gz"))))
    for split in SPLITS:
        train, test = get_train_test_ids(split, s)
        assert not set(train).intersection(test)
        checkpoint = PROJECT / "runs" / s / "generalization" / split / "real/00100.chkpt"
        state = torch.load(checkpoint, map_location="meta", weights_only=True, mmap=True)
        assert state["network"]["final_1_higher.weight"].shape == (width, 512)
        with np.load(PROJECT / "cache" / f"{s}_generalization_{split}.npz") as saved:
            assert int(saved["n_higher_voxels"]) == width
            for names, key in ((train, "train_image"), (test, "test_image")):
                assert len(names) == len(set(names)) == len(saved[key])
                assert set(names) == set(saved[key])

    parcels = {"FFA": parcel("face", "FFA1") | parcel("face", "FFA2"),
               "OFA": parcel("face", "OFA"), "OPA": parcel("place", "OPA")}
    expected = dict(face_plan["columns"])
    expected["OPA"] = sorted(plan["columns"]["posterior"] + plan["columns"]["anterior"])
    loc = derivatives / "localizers" / s / "ses-4BarScreenfLoc" / "func"
    rows = []
    for contrast, names in (("faceVsOthers", ("FFA", "OFA")), ("placeVsOthers", ("OPA",))):
        native, beta = [nib.load(loc / f"{s}_ses-4BarScreenfLoc_task-floc_space-T1w_res-{res}_contrast-{contrast}_stat-z_statmap.nii.gz")
                        for res in ("1pt5", "1pt8")]
        check_grid(beta)
        old = np.asarray(beta.dataobj) > 2
        binary = nib.Nifti1Image((np.asarray(native.dataobj) > 2).astype(np.uint8), native.affine)
        alternative = np.asarray(resample_from_to(binary, (ref.shape, ref.affine), order=0).dataobj) > 0
        for name in names:
            a = (old & parcels[name])[higher]
            b = (alternative & parcels[name])[higher]
            np.testing.assert_array_equal(np.flatnonzero(a), expected[name])
            rows.append((s, name, width, a.sum(), b.sum(), (a & ~b).sum(), (b & ~a).sum(),
                         f"{2 * (a & b).sum() / (a.sum() + b.sum()):.4f}"))
    print(f"{s} trials={len(meta)} sessions={len(sessions)} splits={len(SPLITS)} max_corner_mm={max(offsets):.8f}",
          file=sys.stderr)
    return rows


if __name__ == "__main__":
    runs = PROJECT / "runs/replication"
    plans = json.loads((runs / "targets.json").read_text())
    faces = json.loads((runs / "ffa_ofa_transfer/targets.json").read_text())
    assert set(plans) == set(faces) == set(laion_fmri.get_subjects())
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow(("subject", "roi", "encoder_width", "existing", "threshold_first", "existing_only", "threshold_first_only", "dice"))
    for subject_id in laion_fmri.get_subjects():
        out.writerows(compare_subject(laion_fmri.load_subject(subject_id), plans[subject_id], faces[subject_id]))
