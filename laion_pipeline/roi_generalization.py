"""ROI means of held-out voxel scores and OOD response calibration."""

import argparse
import hashlib
import json
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory

import laion_fmri
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from laion_fmri.stimuli import load_stimuli
from scipy.stats import t
from torch.utils.data import DataLoader
from tqdm import tqdm

from laion_pipeline.dataset import HigherVisualDataset
from laion_pipeline.ffa_union import holm_adjust
from laion_pipeline.generalization_analysis import FAMILIES, LABELS, NAMES, score_components
from laion_pipeline.generalization_queue import METRICS, SPLITS, SUBJECTS, completed
from laion_pipeline.generalize import generalization_cache, generalization_dir
from laion_pipeline.masks import MASK_SOURCE, higher_visual_mask
from laion_pipeline.metrics import voxel_correlation, voxel_ols_r2
from laion_pipeline.preprocess import ReplicationArrays, official_image_sets
from laion_pipeline.replication import CATEGORIES, OPA, ROOT
from laion_pipeline.replication_report import subject_effect
from laion_pipeline.rois import REPORT_ROIS, encoder_indices
from laion_pipeline.sub03_score import face_columns, load_readout
from laion_pipeline.train import BATCH_SIZE, cache_path, make_backbone, predict

PRIMARY = ("FFA", "OFA", "OPA")
REF = Path(__file__).resolve().parents[1] / "references/generalization"


def roi_columns(sub, plan, faces):
    higher = higher_visual_mask(sub)
    width = int(higher.sum())
    if plan["width"] != width or faces["width"] != width:
        raise ValueError("replication encoder width mismatch")
    columns = {"higher": np.arange(width)}
    ids = face_columns(sub)
    for k in PRIMARY[:2]:
        np.testing.assert_array_equal(ids[k + "_z"], faces["columns"][k])
        columns[k] = ids[k + "_z"]
    for k, query in {**CATEGORIES, "OPA": "OPA"}.items():
        mask = sub.get_roi_mask(query, mask_source=MASK_SOURCE, z_threshold=2)
        columns[k] = encoder_indices(higher, mask)["indices"]
        if k in CATEGORIES:
            np.testing.assert_array_equal(columns[k], plan["columns"][k])
    for k in REPORT_ROIS:
        mask = sub.get_roi_mask(k, mask_source=MASK_SOURCE)
        columns["parcel_" + k] = encoder_indices(higher, mask)["indices"]
    xyz = sub.get_voxel_coordinates(mask=higher, mask_source=MASK_SOURCE)
    for k in OPA:
        columns[k] = np.asarray(plan["columns"][k])
        np.testing.assert_allclose(xyz[columns[k]], plan["opa_xyz"][k], atol=1e-6, rtol=0)
    np.testing.assert_array_equal(np.sort(np.r_[columns[OPA[0]], columns[OPA[1]]]), columns["OPA"])
    return columns


def split_scores(subject, columns, split, rep_train, reference):
    train, test = official_image_sets(split, subject)
    root = generalization_dir(subject, split)
    width = len(columns["higher"])
    with np.load(generalization_cache(subject, split)) as a:
        if (str(a["subject_id"]) != subject or int(a["n_higher_voxels"]) != width
            or set(a["train_image"]) != train or len(a["train_image"]) != len(train)
            or set(a["test_image"]) != test or len(a["test_image"]) != len(test)):
            raise ValueError(f"{root}: official IDs or output axis differ")
    result = completed(dict(subject=subject, split=split, n_train=len(train), n_test=len(test)))
    state = torch.load(root / "real/00100.chkpt", map_location="cpu", weights_only=True)["network"]
    if state["final_1_higher.weight"].shape != (width, 512):
        raise ValueError(f"{root}: checkpoint axis differs")
    vectors = {m: np.load(root / "real" / file) for m, file in
               zip(METRICS, ("voxel_r2.npy", "voxel_ols_r2.npy"))}
    for m, vec in vectors.items():
        if not np.isfinite(vec).all() or vec.shape != (width,):
            raise ValueError(f"{root}: invalid voxel scores")
        np.testing.assert_allclose(vec.mean(), [result[m], reference[m]], atol=1e-6, rtol=0)
    overlap = len(test & rep_train)
    return [dict(subject=subject, split=split, family=split.rsplit("_", 1)[0], roi=k, voxels=len(ix),
                 train_images=len(train), test_images=len(test), rep_train_in_test=overlap,
                 **{m: vec[ix].mean(dtype=np.float64) for m, vec in vectors.items()})
            for k, ix in columns.items() if len(ix) and not (k in OPA and overlap)]


def ood_calibration(subjects, mappings):
    device = torch.device("cuda:0")
    torch.backends.cudnn.benchmark = True
    backbone = make_backbone(device)
    stimuli = load_stimuli(subjects[0]._data_dir)
    saved = pd.read_csv(REF / "ood_types.csv").query("subtype == 'pooled'").set_index("subject")
    resized, names = None, None
    rows, contrasts = [], []
    for sub in subjects:
        s = sub.subject_id
        a = ReplicationArrays.load(generalization_cache(s, "ood"))
        if names is not None:
            np.testing.assert_array_equal(names, a.test_image)
        names = a.test_image
        dataset = HigherVisualDataset(a, "test", stimuli, resized=resized)
        if resized is None:
            dataset.preload()
            resized = dataset.resized
        root = generalization_dir(s, "ood") / "real"
        head = load_readout(root / "00100.chkpt", a.n_higher_voxels, device)
        p, y = predict(head, backbone, DataLoader(dataset, batch_size=BATCH_SIZE), device)
        for scores, file in ((voxel_correlation(p, y)**2, "voxel_r2"), (voxel_ols_r2(p, y), "voxel_ols_r2")):
            np.testing.assert_allclose(scores, np.load(root / (file + ".npy")), atol=2e-5, rtol=2e-5)
        for k, ix in mappings[s].items():
            if not len(ix):
                continue
            pred, obs = p[:, ix], y[:, ix]
            parts = score_components(pred, obs)
            if k == "higher":
                for m, v in parts.items():
                    np.testing.assert_allclose(v, saved.loc[s, m], atol=2e-5, rtol=0)
            mean_error = (pred - obs).mean(axis=0, dtype=np.float64)
            rows.append(dict(subject=s, roi=k, signed_error=mean_error.mean(),
                             signed_standardized_error=np.mean(mean_error / obs.std(axis=0, dtype=np.float64)),
                             **parts))
        post, ant = [mappings[s][k] for k in OPA]
        dp, dy = (z[:, post].mean(axis=1) - z[:, ant].mean(axis=1) for z in (p, y))
        contrasts.append(dict(subject=s, images=len(y), **score_components(dp[:, None], dy[:, None])))
    return pd.DataFrame(rows), pd.DataFrame(contrasts)


def effect(values):
    if len(values) != 5 or not np.isfinite(values).all():
        raise ValueError("expected five complete paired participant effects")
    z = subject_effect(values)
    radius = t.ppf(.975, 4) * z["sd"] / np.sqrt(5)
    return dict(delta=z["mean"], ci_low=z["mean"]-radius, ci_high=z["mean"]+radius,
                n_positive=z["positive"], n_negative=int((values < 0).sum()), p_exact=z["p"])


def inference(subjects, calibration):
    rows = []

    def add(group, metric, split, left, right, values):
        rows.append(dict(test_family=group, metric=metric, condition=split, left=left, right=right,
                         **effect(values)))

    for m in METRICS:
        w = subjects.pivot(index="subject", columns=["roi", "family"], values=m)
        for roi in subjects.roi.unique():
            if roi in (*OPA, "higher"):
                continue
            for split in FAMILIES[1:]:
                delta = w[roi, split] - w[roi, "random"]
                group = "primary_split" if roi in PRIMARY else "secondary_split"
                add(group, m, split, roi, "Random", delta)
        for a, b in combinations(PRIMARY, 2):
            diff = w[a] - w[b]
            for split in FAMILIES:
                add("primary_ranking", m, split, a, b, diff[split])
            add("cluster_interaction", m, "cluster_k5 - random", a, b, diff.cluster_k5 - diff.random)
    bias = calibration.pivot(index="subject", columns="roi", values="offset_penalty")
    for a, b in combinations(PRIMARY, 2):
        add("ood_offset", "offset_penalty", "ood", a, b, bias[a] - bias[b])
    stats = pd.DataFrame(rows)
    stats["p_holm"] = stats.groupby("test_family").p_exact.transform(lambda p: holm_adjust(list(p)))
    return stats


def figure(subjects, calibration, out):
    fig, axes = plt.subplots(2, 2, figsize=(8, 5.8), layout="constrained")
    colors = ("#146D79", "#AD523A", "#615A91")
    for ax, m, title in zip(axes[0], METRICS, LABELS):
        for k, c in zip(PRIMARY, colors):
            w = subjects[subjects.roi == k].pivot(index="subject", columns="family", values=m)[list(FAMILIES)]
            ax.plot(NAMES, w.mean(), "o-", color=c, label=k)
        ax.set_title(title)
        ax.set_ylabel("Mean voxel score")
        ax.legend(fontsize=8)
    ax = axes[1, 0]
    for j, m in enumerate(METRICS):
        w = subjects[subjects.roi.isin(PRIMARY)].pivot(index="subject", columns=["roi", "family"], values=m)
        for i, k in enumerate(PRIMARY):
            d = w[k, "cluster_k5"] - w[k, "random"]
            x = i + (j-.5)*.22
            c = ("#156776", "#955231")[j]
            ax.scatter(x + np.linspace(-.035,.035,5), d, color=c, s=12, alpha=.65)
            ax.scatter(x, d.mean(), marker="D", color=c, label=LABELS[j] if i == 0 else None)
    ax.set_xticks(range(3), PRIMARY)
    ax.axhline(0, color=".5", lw=.8)
    ax.set_ylabel("Cluster minus Random")
    ax.legend(fontsize=8)
    ax = axes[1, 1]
    for i, k in enumerate(PRIMARY):
        v = calibration[calibration.roi == k].offset_penalty
        ax.scatter(i + np.linspace(-.08,.08,5), v, color=colors[i], s=16)
        ax.scatter(i, v.mean(), marker="D", color="black", s=27)
    ax.set_xticks(range(3), PRIMARY)
    ax.set_ylabel("OOD squared mean offset / variance")
    for ax in axes.flat:
        ax.spines[["top","right"]].set_visible(False)
        ax.grid(axis="y", color=".92")
        ax.set_axisbelow(True)
    fig.savefig(out / "roi_generalization.pdf")
    fig.savefig(out / "roi_generalization.png", dpi=300)
    plt.close(fig)


def all_roi_figure(group, out):
    parcels = ["parcel_" + k for k in REPORT_ROIS if "parcel_" + k in set(group.roi)]
    keys = [*PRIMARY, *CATEGORIES, *parcels, *OPA]
    labels = [*PRIMARY, "Face", "Place", "Body", "Text",
              *[k.removeprefix("parcel_") + " parcel" for k in parcels], "OPA posterior", "OPA anterior"]
    fig, axes = plt.subplots(1, 2, figsize=(7, 7), sharey=True, layout="constrained")
    scores = group.set_index(["roi", "family"])
    limit = group[list(METRICS)].to_numpy().max()
    for ax, metric, title in zip(axes, METRICS, LABELS):
        cells = scores[metric].unstack().reindex(index=keys, columns=FAMILIES).to_numpy()
        ax.imshow(cells, vmin=0, vmax=limit, cmap="Blues", aspect="auto", interpolation="nearest")
        for (row, col), value in np.ndenumerate(cells):
            ax.text(col, row, f"{value:.3f}" if np.isfinite(value) else "—", ha="center",
                    va="center", fontsize=8, color="white" if value > limit * .62 else "#182A3A")
        for end in (len(PRIMARY), len(PRIMARY) + len(CATEGORIES), len(keys) - len(OPA)):
            ax.axhline(end - .5, color="#888888", lw=.7)
        ax.set_xticks(range(len(NAMES)), NAMES)
        ax.set_yticks(range(len(labels)), labels)
        ax.tick_params(length=0, labelsize=8)
        ax.xaxis.tick_top()
        ax.set_title(title, fontsize=11, pad=9)
    fig.savefig(out / "all_rois.pdf")
    fig.savefig(out / "all_rois.png", dpi=300)
    plt.close(fig)


def main(out):
    if out.exists():
        raise FileExistsError(out)
    path = ROOT / "targets.json"
    if hashlib.sha256(path.read_bytes()).hexdigest() != "3008d72cb8a5e54eee03d478acfdcbd9242529c7ee178047773161042a577fdf":
        raise ValueError("unexpected frozen replication manifest")
    plans = json.loads(path.read_text())
    faces = json.loads((ROOT / "ffa_ofa_transfer/targets.json").read_text())
    reference = pd.read_csv(REF / "folds.csv").set_index(["subject", "split"])
    subjects = [laion_fmri.load_subject(s) for s in SUBJECTS]
    folds, sizes, mappings = [], [], {}
    for sub in tqdm(subjects, desc="ROI alignment and official splits"):
        s = sub.subject_id
        cols = roi_columns(sub, plans[s], faces[s])
        mappings[s] = cols
        sizes.extend(dict(subject=s, roi=k, voxels=len(v)) for k, v in cols.items())
        with np.load(cache_path(s)) as rep:
            rep_train = set(rep["train_image"])
        for split in SPLITS:
            group = split_scores(s, cols, split, rep_train, reference.loc[s, split])
            if split == "ood" and group[0]["rep_train_in_test"]:
                raise ValueError("OOD stimuli used in subdivision fit")
            folds.extend(group)
    folds = pd.DataFrame(folds)
    values = folds.groupby(["subject", "roi", "family"], as_index=False)[list(METRICS)].mean()
    calibration, opa = ood_calibration(subjects, mappings)
    index = ["subject", "roi"]
    np.testing.assert_allclose(calibration.set_index(index)[list(METRICS)].sort_index(),
                               values.query("family == 'ood'").set_index(index)[list(METRICS)].sort_index(), atol=2e-5)
    stats = inference(values, calibration)
    group = values.groupby(["roi", "family"], as_index=False)[list(METRICS)].mean()
    with TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp) / out.name
        stage.mkdir()
        for name, table in (("sizes", pd.DataFrame(sizes)), ("folds", folds), ("participants", values),
                            ("group", group),
                            ("ood_calibration", calibration), ("opa_contrast", opa), ("contrasts", stats)):
            table.to_csv(stage / (name + ".csv"), index=False)
        figure(values, calibration, stage)
        all_roi_figure(group, stage)
        stage.rename(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    main(parser.parse_args().output)
