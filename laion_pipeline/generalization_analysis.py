"""Audit the 60 saved runs, summarize participant contrasts and recover OOD test scores."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import h5py
import laion_fmri
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from laion_fmri.splits import get_train_test_ids, list_ood_types
from laion_fmri.stimuli import load_stimuli
from scipy.stats import t
from tqdm import tqdm

from laion_pipeline.dataset import READOUT_KEY, clip_normalize
from laion_pipeline.ffa_union import holm_adjust
from laion_pipeline.generalization_queue import METRICS, SPLITS, SUBJECTS, completed
from laion_pipeline.generalize import generalization_cache, generalization_dir
from laion_pipeline.metrics import voxel_correlation, voxel_ols_r2
from laion_pipeline.preprocess import official_image_sets
from laion_pipeline.replication_report import subject_effect
from laion_pipeline.sub03_score import load_readout
from laion_pipeline.train import BATCH_SIZE, RUNS, embedding_of, make_backbone

FAMILIES = ("random", "tau", "cluster_k5", "ood")
NAMES = ("Random", "Tau", "Cluster", "OOD")
LABELS = ("Pearson r²", "OLS R²")
COLORS = ("#336180", "#AD563F", "#327B68", "#896095", "#886A1D")


def audit(stimuli):
    path = Path(stimuli.data_dir) / "stimuli/task-images_desc-CLIP_embeddings.h5"
    with h5py.File(path) as h:
        ids = pd.Index(h["image_ids"].asstr()[:])
        features = h["embedding"][:].astype(np.float32)
        if not ids.is_unique or not h["valid"][:].all():
            raise ValueError("invalid CLIP feature index")
    features /= np.linalg.norm(features, axis=1, keepdims=True)
    rows = []
    for subject in tqdm(SUBJECTS, desc="audit splits"):
        for split in SPLITS:
            root = generalization_dir(subject, split)
            train, test = official_image_sets(split, subject)
            scores = completed(dict(subject=subject, split=split, n_train=len(train), n_test=len(test)))
            with np.load(generalization_cache(subject, split)) as a:
                tx, vx = a["train_image"], a["test_image"]
                if (str(a["subject_id"]) != subject or len(tx) != len(train) or len(vx) != len(test)
                    or set(tx) != train or set(vx) != test):
                    raise ValueError(f"{root}: official IDs and cache differ")
                response_var = a["test_beta"].var(axis=0, dtype=np.float64).mean()
            data = json.loads((root / "metrics.json").read_text())
            config = json.loads((root / "config.json").read_text())
            if config != data["config"] or not np.isfinite([r["train_loss"] for r in data["history"]]).all():
                raise ValueError(f"{root}: inconsistent config or loss")
            cp = torch.load(root / "real/00100.chkpt", map_location="cpu", weights_only=True)["network"]
            if (cp["final_1_higher.weight"].shape != (config["n_voxels"], 512)
                or not all(torch.isfinite(w).all() for w in cp.values())):
                raise ValueError(f"{root}: invalid checkpoint parameters")
            ix, jx = ids.get_indexer(tx), ids.get_indexer(vx)
            if min(ix.min(), jx.min()) < 0:
                raise ValueError("missing stimulus features")
            nearest = (features[jx] @ features[ix].T).max(axis=1)
            rows.append(dict(subject=subject, split=split, family=split.rsplit("_", 1)[0],
                             n_train=len(tx), n_test=len(vx), nn_cosine_mean=nearest.mean(),
                             observed_variance=response_var, **scores))
    folds = pd.DataFrame(rows)
    saved = pd.read_csv(RUNS / "generalization_five_subjects/report/folds.csv")
    keys = ["subject", "split"]
    pd.testing.assert_frame_equal(folds.set_index(keys)[list(METRICS)].sort_index(),
                                  saved.set_index(keys)[list(METRICS)].sort_index())
    return folds


def contrasts(subjects):
    rows = []
    for metric in METRICS:
        table = subjects.pivot(index="subject", columns="family", values=metric)
        for family in FAMILIES[1:]:
            diff = (table[family] - table.random).to_numpy()
            result = subject_effect(diff)
            radius = t.ppf(.975, len(diff) - 1) * result["sd"] / np.sqrt(len(diff))
            rows.append(dict(metric=metric, family=family, delta=result["mean"],
                             ci_low=result["mean"] - radius, ci_high=result["mean"] + radius,
                             n_higher=result["positive"], p_exact=result["p"]))
    frame = pd.DataFrame(rows)
    frame["p_holm"] = holm_adjust(frame.p_exact)
    return frame


def score_components(p, y):
    p, y = p.astype(np.float64), y.astype(np.float64)
    r = voxel_correlation(p, y)
    sy = y.std(axis=0)
    bias = ((p.mean(axis=0) - y.mean(axis=0)) / sy) ** 2
    scale = (p.std(axis=0) / sy - r) ** 2
    ols = voxel_ols_r2(p, y)
    np.testing.assert_allclose(r**2 - ols, bias + scale, atol=1e-10)
    return dict(pearson_r2=np.nanmean(r**2), ols_r2=np.nanmean(ols), signed_r=np.nanmean(r),
                offset_penalty=np.nanmean(bias), scale_penalty=np.nanmean(scale))


@torch.inference_mode()
def ood_scores(stimuli):
    device = torch.device("cuda:0")
    torch.backends.cudnn.benchmark = True
    backbone = make_backbone(device)
    with np.load(generalization_cache(SUBJECTS[0], "ood")) as cache:
        names = cache["test_image"]
    feats = []
    for i in tqdm(range(0, len(names), BATCH_SIZE), desc="frozen OOD features"):
        x = np.stack([clip_normalize(np.asarray(stimuli.images.get(str(k), as_displayed=True)))
                      for k in names[i:i + BATCH_SIZE]])
        with torch.autocast("cuda"):
            feats.append(embedding_of(backbone, torch.from_numpy(np.ascontiguousarray(x)).to(device)))
    rows = []
    for subject in SUBJECTS:
        root = generalization_dir(subject, "ood") / "real"
        with np.load(generalization_cache(subject, "ood")) as a:
            np.testing.assert_array_equal(a["test_image"], names)
            y = a["test_beta"]
        head = load_readout(root / "00100.chkpt", y.shape[1], device)
        p = torch.cat([head.forward_higher(f, f, f, [READOUT_KEY]) for f in feats]).cpu().numpy()
        for file, scores in (("voxel_r2", voxel_correlation(p, y)**2), ("voxel_ols_r2", voxel_ols_r2(p, y))):
            np.testing.assert_allclose(scores, np.load(root / (file + ".npy")), atol=2e-5, rtol=2e-5)
        types = {k: np.isin(names, get_train_test_ids("ood", subject, ood_types=k)[1]) for k in list_ood_types()}
        if not (np.stack(list(types.values())).sum(axis=0) == 1).all():
            raise ValueError("OOD types do not partition test IDs")
        for label, take in {"pooled": np.ones(len(names), bool), **types}.items():
            rows.append(dict(subject=subject, subtype=label, n_images=int(take.sum()),
                             **score_components(p[take], y[take])))
    return pd.DataFrame(rows)


def figures(subjects, contrasts_, ood, out):
    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.axisbelow": True})
    fig, axes = plt.subplots(2, 2, figsize=(7.4, 5.3), layout="constrained", sharey="row")
    for i, (metric, title) in enumerate(zip(METRICS, LABELS)):
        ax, dx = axes[:, i]
        wide = subjects.pivot(index="subject", columns="family", values=metric)[list(FAMILIES)]
        for (s, row), color in zip(wide.iterrows(), COLORS):
            ax.plot(NAMES, row, "o-", color=color, lw=.9, ms=3, label=s)
        ax.plot(NAMES, wide.mean(), "D--", color="#222222", ms=4, lw=1.5, label="Mean")
        ax.set_title(title)
        ax.grid(axis="y", color=".9")
        values = contrasts_[contrasts_.metric == metric].set_index("family").loc[list(FAMILIES[1:])]
        dx.axhline(0, linewidth=.8, color=".4")
        dx.errorbar(NAMES[1:], values.delta, yerr=[values.delta-values.ci_low, values.ci_high-values.delta],
                    fmt="D", color="#253E51", capsize=4)
        dx.grid(axis="y", color=".9")
        dx.margins(x=.23)
    axes[0, 0].set_ylabel("Mean voxel score")
    axes[1, 0].set_ylabel("Difference from Random")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside lower center", ncol=6, frameon=False)
    fig.savefig(out / "generalization.pdf")
    fig.savefig(out / "generalization.png", dpi=300)
    plt.close(fig)

    types = list_ood_types()
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.8), layout="constrained", sharey=True)
    for ax, metric, title in zip(axes, METRICS, LABELS):
        wide = ood[ood.subtype != "pooled"].pivot(index="subtype", columns="subject", values=metric).loc[types]
        pos = np.arange(len(types))
        for j, (s, color) in enumerate(zip(SUBJECTS, COLORS)):
            ax.scatter(wide[s], pos + (j-2)*.065, s=12, c=color, label=s)
        ax.scatter(wide.mean(axis=1), pos, s=22, marker="D", c="#222222", label="Mean")
        ax.axvline(0, color=".6", lw=.8)
        ax.grid(axis="y", color=".9")
        ax.set_xlabel(title)
    counts = ood.groupby("subtype").n_images.first()
    axes[0].set_yticks(pos, [f"{k}  ({counts[k]})" for k in types])
    axes[0].invert_yaxis()
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=6, frameon=False)
    fig.savefig(out / "ood_types.pdf")
    fig.savefig(out / "ood_types.png", dpi=300)
    plt.close(fig)


def main(out):
    if out.exists():
        raise FileExistsError(out)
    stimuli = load_stimuli(laion_fmri.load_subject(SUBJECTS[0])._data_dir)
    folds = audit(stimuli)
    subjects = folds.groupby(["subject", "family"], as_index=False)[
        [*METRICS, "nn_cosine_mean", "observed_variance"]].mean()
    effects = contrasts(subjects)
    ood = ood_scores(stimuli)
    with TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp) / out.name
        stage.mkdir()
        for name, table in (("folds", folds), ("participants", subjects), ("contrasts", effects), ("ood_types", ood)):
            table.to_csv(stage / (name + ".csv"), index=False)
        figures(subjects, effects, ood, stage)
        stage.rename(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    main(parser.parse_args().output)
