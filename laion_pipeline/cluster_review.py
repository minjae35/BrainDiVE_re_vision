"""Descriptive review of the archived Cluster H3 contrasts."""
import argparse
import hashlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import laion_fmri
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from laion_pipeline.generalize import generalization_cache
from laion_pipeline.opa_repeats import session_betas
from laion_pipeline.preprocess import zscore_session
from laion_pipeline.semantic_audit import CAPTION_HASH, WORDS

ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "references/opa_methods/results"
KEY = ["subject", "split"]


def repeat_summary(images, eligible):
    # Odd/even presentation means are paired within each image before averaging by cue.
    half = images[["odd", "even"]]
    result = dict(half_r=half.odd.corr(half.even), min_repeats=images.reps.min(),
                  max_repeats=images.reps.max(), uneven_repeats=(images.reps % 2).sum())
    if eligible:
        means = half.groupby(images.cue).mean()
        result.update((means.loc["indoor"] - means.loc["nature"]).add_prefix("h3_"))
    return result


def repeat_check(subject, masks, index, folds):
    sub = laion_fmri.load_subject(subject)
    columns = masks.column.to_numpy()
    train, series = {}, {}
    for row in folds.itertuples():
        split = row.split
        table = index[index.split.eq(split)].set_index("image_name")
        table = table[table.cue.isin(["indoor", "nature"])].copy()
        post = masks[split].to_numpy()
        with np.load(generalization_cache(subject, split)) as cache:
            train[split] = cache["train_image"]
            pos = pd.Index(cache["test_image"]).get_indexer(table.index)
            if min(pos) < 0 or set(table.index) & set(train[split]):
                raise ValueError("test image mismatch")
            beta = cache["test_beta"][pos][:, columns]
            table["cache_gap"] = beta[:, post].mean(1, dtype=float) - beta[:, ~post].mean(1, dtype=float)
            table["reps"] = cache["test_reps"][pos]
        series[split] = table
    trials = []
    for names, raw in session_betas(sub, columns):
        for split, table in series.items():
            keep = np.isin(names, table.index)
            if not keep.any():
                continue
            z, _ = zscore_session(raw, np.flatnonzero(np.isin(names, train[split])))
            z = z[keep]
            post = masks[split].to_numpy()
            gap = z[:, post].mean(1, dtype=float) - z[:, ~post].mean(1, dtype=float)
            trials.append(pd.DataFrame(dict(split=split, image_name=names[keep], gap=gap)))
    rows = []
    for split, t in pd.concat(trials).groupby("split"):
        table = series[split]
        by_image = t.groupby("image_name")
        np.testing.assert_array_equal(by_image.size().loc[table.index], table.reps)
        np.testing.assert_allclose(by_image.gap.mean().loc[table.index], table.cache_gap, atol=2e-5, rtol=2e-5)
        even = by_image.cumcount() % 2 == 1
        for half, use in (("odd", ~even), ("even", even)):
            table[half] = t.loc[use].groupby("image_name").gap.mean()
        if table[["odd", "even"]].isna().any().any():
            raise ValueError("missing repeat half")
        source = folds.set_index("split").loc[split]
        if source.eligible:
            m = table.groupby("cue").cache_gap.mean()
            np.testing.assert_allclose(m.indoor - m.nature, source.h3, atol=2e-5)
        rows.append(dict(subject=subject, split=split, **repeat_summary(table, source.eligible)))
    return pd.DataFrame(rows)


def composition(index):
    path = ROOT / "cache/submission_audit/stimuli/task-images_desc-captions.csv"
    if hashlib.sha256(path.read_bytes()).hexdigest() != CAPTION_HASH:
        raise ValueError("unexpected caption release")
    cap = pd.read_csv(path, usecols=["source", "image_name", "caption"])
    labels = pd.read_csv(INPUT / "caption_index.csv.gz").set_index("image_name")
    table = index[index.cue.isin(["indoor", "nature"])].join(labels.dataset, on="image_name")
    cap = cap[cap.source.eq("human") & cap.image_name.isin(table.image_name)]
    terms = []
    # Each dictionary term can occur in several captions. Count each image once per term.
    for cue, key in (("indoor", "I"), ("nature", "N")):
        part = table[table.cue.eq(cue)]
        for term in WORDS[key].split():
            mention = cap.caption.str.contains(r"\b" + term + r"\b", case=False)
            names = set(cap.loc[mention, "image_name"])
            count = part.assign(mentioned=part.image_name.isin(names)).groupby(KEY).mentioned.sum()
            terms.append(count.rename("images").reset_index().assign(cue=cue, term=term))
    mix = table.groupby(KEY + ["cue", "dataset", "shared"]).size().rename("images").reset_index()
    return mix, pd.concat(terms, ignore_index=True)


def category_figure(out):
    cells = pd.read_csv(ROOT / "references/submission_audit/results/table1.csv")
    order = ["face", "scene", "body", "text"]
    grid = cells.pivot(index="target", columns="subject", values="primary").loc[order] * 100
    fig, ax = plt.subplots(figsize=(6.6, 3.2), layout="constrained")
    for j, subject in enumerate(grid):
        ax.scatter(np.arange(4) + (j - 2) * .08, grid[subject], color="#6594a9", s=22)
    ax.scatter(np.arange(4), grid.mean(axis=1), marker="D", s=45, color="#163e52", label="Five-person mean")
    ax.axhline(0, color="0.5", lw=.8)
    ax.set(xticks=np.arange(4), xticklabels=["Face", "Place", "Body", "Word"],
           ylabel="Generated − natural accuracy (pp)")
    ax.spines[["right", "top"]].set_visible(False)
    ax.legend(frameon=False, fontsize=8)
    for ext in ("pdf", "png"):
        fig.savefig(out / f"category_specificity.{ext}", dpi=220)
    plt.close(fig)


def figure(folds, out):
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.1), layout="constrained")
    colors = {"positive": "#216788", "negative": "#a44119", "unavailable": "#888888"}
    for direction, group in folds.groupby("direction"):
        color = colors[direction]
        axes[0].scatter(group.anterior, group.posterior, s=35, color=color)
        axes[1].scatter(group.indoor, group.nature, s=38, color=color,
                        marker="x" if direction == "unavailable" else "o",
                        label=f"{direction.capitalize()} ({len(group)})")
    axes[0].axline((0, 0), slope=1, color="0.55", linestyle="--", lw=1)
    axes[0].axhline(0, lw=.6, color="0.75")
    axes[0].axvline(0, lw=.6, color="0.75")
    axes[0].set(xlim=(-.08,.48), ylim=(-.08,.48), aspect="equal",
                xlabel="Anterior OPA", ylabel="Posterior OPA", title="Indoor minus outdoor-nature beta")
    axes[1].axvline(5, color="0.6", ls="--", lw=1)
    axes[1].axhline(5, color="0.6", ls="--", lw=1)
    axes[1].set(xlabel="Indoor-cue images", ylabel="Outdoor-nature-cue images", title="Held-out stimulus counts")
    axes[1].legend(frameon=False, fontsize=8)
    for ax in axes:
        ax.spines[["right", "top"]].set_visible(False)
    for ext in ("pdf", "png"):
        fig.savefig(out / f"cluster_diagnostics.{ext}", dpi=220)
    plt.close(fig)


def main(out):
    if out.exists():
        raise FileExistsError(out)
    folds = pd.read_csv(INPUT / "folds.csv").query("family == 'cluster_k5' and scope == 'all'")
    stable = pd.read_csv(INPUT / "stability.csv")
    folds = folds.merge(stable[KEY + ["ari", "dice_post", "dice_ant"]], on=KEY, validate="one_to_one")
    index = pd.read_csv(INPUT / "test_index.csv.gz")
    index = index[index.split.isin(folds.split)]
    masks = pd.read_csv(INPUT / "masks.csv.gz")
    with ProcessPoolExecutor(max_workers=5) as pool:
        jobs = [pool.submit(repeat_check, s, masks[masks.subject.eq(s)], index[index.subject.eq(s)], g)
                for s, g in folds.groupby("subject")]
        repeats = pd.concat(j.result() for j in jobs)
    folds = folds.merge(repeats, on=KEY, validate="one_to_one")
    if len(folds) != 25 or (folds.h3.dropna() == 0).any():
        raise ValueError("unexpected archived fold grid")
    folds["direction"] = np.select([folds.h3.gt(0), folds.h3.lt(0)], ["positive", "negative"], default="unavailable")
    mix, terms = composition(index)
    with TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp) / "results"
        stage.mkdir()
        for name, table in (("cluster", folds), ("source_mix", mix), ("cue_terms", terms)):
            table.to_csv(stage / (name + ".csv"), index=False)
        figure(folds, stage)
        category_figure(stage)
        stage.rename(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    main(parser.parse_args().output)
