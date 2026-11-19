"""Compare released pRF measurements across the frozen replication OPA clusters."""

import argparse
import hashlib
import json
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

import laion_fmri
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

from laion_pipeline.ffa_union import holm_adjust
from laion_pipeline.masks import MASK_SOURCE, higher_visual_mask
from laion_pipeline.replication import ROOT, SUBJECTS
from laion_pipeline.roi_generalization import effect

PROJECT = ROOT.parents[1]
PARAMS = ("ecc", "sd", "angle", "r2", "r2cv")
ENDPOINTS = ("ecc", "sd", "lower", "r2cv", "coverage")
COORDS = ["x", "y", "z"]
PARADIGMS = ("standard", "foveal", "corners")


def load_voxels(s, frozen, plan):
    sub = laion_fmri.load_subject(s)
    data = Path(sub._data_dir)
    ref = nib.load(next((data / "derivatives/glmsingle-tedana" / s).glob("*desc-R2mean_statmap.nii.gz")))
    brain = sub.get_brain_mask(source=MASK_SOURCE)
    higher = higher_visual_mask(sub)
    columns = np.flatnonzero(sub.get_roi_mask("OPA", mask_source=MASK_SOURCE, z_threshold=2)[higher])
    np.testing.assert_array_equal(columns, frozen.column)
    ijk = np.column_stack(np.unravel_index(np.flatnonzero(brain)[higher][columns], ref.shape))
    xyz = nib.affines.apply_affine(ref.affine, ijk)
    np.testing.assert_allclose(xyz, frozen[COORDS], rtol=0, atol=1e-6)
    for part, mask in (("posterior", frozen.replication), ("anterior", ~frozen.replication)):
        np.testing.assert_array_equal(columns[mask], plan["columns"][part])
        np.testing.assert_allclose(xyz[mask], plan["opa_xyz"][part], rtol=0, atol=1e-6)
    if np.any(xyz[:, 0] == 0):
        raise ValueError("OPA voxel on midline")
    v = frozen[["column", *COORDS]].copy()
    v["cluster"] = np.where(frozen.replication, "posterior", "anterior")
    v["hemi"] = np.where(xyz[:, 0] < 0, "L", "R")
    corners = np.array(list(product(*[(0, n - 1) for n in ref.shape])))
    ret = data / "derivatives/retinotopy"
    sources = []

    def read(paradigm, suffix):
        path = ret / s / "func" / f"{s}_paradigm-{paradigm}_space-T1w_res-1pt8_{suffix}.nii.gz"
        image = nib.load(path)
        distance = nib.affines.apply_affine(image.affine, corners) - nib.affines.apply_affine(ref.affine, corners)
        offset = np.linalg.norm(distance, axis=1).max()
        if image.shape != ref.shape or offset >= .001:
            raise ValueError(f"pRF grid mismatch: {path}")
        sources.append(dict(subject=s, file=path.relative_to(data), sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                            corner_mm=offset))
        return np.asarray(image.dataobj)[tuple(ijk.T)]

    for key in PARAMS:
        v[key] = read("best", f"param-{key}_model-dnhrf_desc-filtered_statmap")
    codes = pd.read_csv(ret / "seg-winner_dseg.tsv", sep="\t").set_index("index").name.to_dict()
    v["winner"] = pd.Series(read("best", "model-dnhrf_seg-winner_desc-filtered_dseg"), index=v.index).map(codes)
    raw = read("best", "model-dnhrf_seg-winner_dseg")
    if v.winner.isna().any() or not np.isin(raw, list(codes)).all():
        raise ValueError("unexpected paradigm code")
    v["fit"] = raw != 0
    v["passes_filter"] = v.winner.ne("none")
    v["valid"] = v.passes_filter & np.isfinite(v[list(PARAMS)]).all(axis=1) & v.sd.gt(0)
    if ((v.passes_filter & ~v.fit).any() or (v.loc[v.valid, "r2cv"] < .15 - 1e-6).any()
            or not v.loc[v.valid, "angle"].between(0, 360).all()):
        raise ValueError("unexpected filtered pRF values")
    for key, suffix in (("half_cv", "param-r2cv_model-dnhrf_desc-half_statmap"), ("nc", "param-nc_desc-half_statmap")):
        v[key] = np.nan
        for paradigm in PARADIGMS:
            chosen = v.winner.eq(paradigm)
            v.loc[chosen, key] = read(paradigm, suffix)[chosen]
    theta = np.deg2rad(v.angle.astype(float))
    v["lower"] = -np.sin(theta)
    v["horiz"] = np.cos(theta)
    v["contra"] = np.where(v.hemi.eq("L"), v.horiz, -v.horiz)
    return v, sources


def describe(g):
    ok = g[g.valid]
    row = dict(n=len(g), no_fit=(~g.fit).sum(), filtered_out=(g.fit & ~g.passes_filter).sum(),
               incomplete=(g.passes_filter & ~g.valid).sum(), valid=len(ok), coverage=len(ok)/len(g))
    for k in COORDS:
        row["centroid_" + k] = g[k].mean()
        row["valid_centroid_" + k] = ok[k].mean()
    for k in ("ecc", "sd", "r2", "r2cv", "half_cv", "nc"):
        row[k] = ok[k].median()
    for k in ("half_cv", "nc"):
        row[k + "_n"] = ok[k].notna().sum()
    for k in PARADIGMS:
        row[k] = ok.winner.eq(k).sum()
    lower, horizontal = ok.lower.mean(), ok.horiz.mean()
    length = np.hypot(lower, horizontal)
    row.update(lower=lower, contra=ok.contra.mean(), resultant=length,
               angle_deg=np.rad2deg(np.arctan2(-lower, horizontal)) % 360 if length > 1e-10 else np.nan)
    return row


def matched(a, b, quality):
    distances = cdist(a[COORDS], b[COORDS])
    allow = distances <= 3 * 1.778
    if quality:
        allow &= a.winner.to_numpy()[:, None] == b.winner.to_numpy()
        allow &= np.abs(a.r2cv.to_numpy()[:, None] - b.r2cv.to_numpy()) <= .05
    i, j = np.where(allow)
    selected_a, selected_b = [], []
    used_a, used_b = set(), set()
    for at in np.lexsort((j, i, distances[i, j])):
        left, right = i[at], j[at]
        if left not in used_a and right not in used_b:
            selected_a.append(left)
            selected_b.append(right)
            used_a.add(left)
            used_b.add(right)
    return a.iloc[selected_a], b.iloc[selected_b], distances[selected_a, selected_b]


def differences(a, b):
    # Columns are eccentricity, SD, lower-field component and r2cv.
    delta = np.median(a, axis=0) - np.median(b, axis=0)
    delta[2] = a[:, 2].mean() - b[:, 2].mean()
    return delta


def compare(s, hemi, g, rng):
    rows, contrasts = [], []
    for cluster in ("posterior", "anterior"):
        rows.append(dict(subject=s, hemi=hemi, cluster=cluster, **describe(g[g.cluster.eq(cluster)])))
    a, b = [g[g.valid & g.cluster.eq(cluster)] for cluster in ("posterior", "anterior")]
    keys = list(ENDPOINTS[:-1])
    left, right = a[keys].to_numpy(), b[keys].to_numpy()
    n = min(len(a), len(b))
    for method in ("observed", "equal_size", "spatial", "spatial_quality"):
        count = n
        pair_mm = gap_cv = gap_y = np.nan
        delta = np.full(4, np.nan)
        if method.startswith("spatial"):
            ma, mb, distances = matched(a, b, method == "spatial_quality")
            count = len(ma)
            if count:
                pair_mm = np.mean(distances)
                gap_cv = np.mean(np.abs(ma.r2cv.to_numpy() - mb.r2cv.to_numpy()))
                gap_y = ma.y.mean() - mb.y.mean()
            if count >= 5:
                delta = differences(ma[keys].to_numpy(), mb[keys].to_numpy())
        elif n >= 5:
            if method == "observed":
                delta = differences(left, right)
            else:
                delta = np.mean([differences(left[rng.choice(len(a), n, replace=False)],
                                             right[rng.choice(len(b), n, replace=False)]) for _ in range(500)], axis=0)
        contrasts.append(dict(subject=s, hemi=hemi, method=method, smaller_n_or_pairs=count,
                              mean_pair_mm=pair_mm, mean_abs_pair_cv=gap_cv, mean_pair_delta_y=gap_y,
                              coverage=rows[0]["coverage"] - rows[1]["coverage"] if method == "observed" else np.nan,
                              **dict(zip(keys, delta))))
    return rows, contrasts


def summarize(contrasts):
    grouped = contrasts.groupby(["subject", "method"])[list(ENDPOINTS)]
    people = grouped.mean().where(grouped.count().eq(2)).reset_index()
    rows = []
    for method, g in people.groupby("method"):
        for key in ENDPOINTS if method == "observed" else ENDPOINTS[:-1]:
            values = g[key].dropna().to_numpy()
            row = dict(method=method, metric=key, n_subjects=len(values))
            if len(values) == 5:
                row.update(effect(values))
            rows.append(row)
    group = pd.DataFrame(rows)
    observed = group.method.eq("observed")
    group.loc[observed, "p_holm"] = holm_adjust(group.loc[observed, "p_exact"].fillna(1))
    group.loc[group.n_subjects.ne(5), "p_holm"] = np.nan
    group.loc[~observed, "p_exact"] = np.nan
    return people, group


def plot(contrasts, people, cells, out):
    fig, axes = plt.subplots(2, 3, figsize=(11, 6.7), constrained_layout=True)
    observed = contrasts[contrasts.method.eq("observed")]
    paired = people[people.method.eq("observed")].set_index("subject").loc[list(SUBJECTS)]
    idx = np.arange(5)
    titles = ("Eccentricity (°)", "Excitatory centre SD (°)", "Lower-field component",
              "Extrapolated fit R²cv", "Valid fraction")
    for ax, key, title in zip(axes.flat, ENDPOINTS, titles):
        ax.axhline(0, color=".55", lw=.8)
        sides = observed.pivot(index="subject", columns="hemi", values=key).loc[list(SUBJECTS)]
        for i, (left, right) in enumerate(sides[["L", "R"]].values):
            ax.plot([i-.13, i+.13], [left, right], c=".75", lw=1)
        ax.scatter(idx-.13, sides.L, c="#1c7293", label="Left")
        ax.scatter(idx+.13, sides.R, c="#cc681e", marker="s", label="Right")
        ax.scatter(idx, paired[key], c="black", s=18, marker="D", label="Equal-hemi mean")
        ax.set(xticks=idx, xticklabels=[s[-2:] for s in SUBJECTS], title=title, xlabel="Participant")
        ax.spines[["top","right"]].set_visible(False)
    axes.flat[5].axis("off")
    axes.flat[5].legend(*axes.flat[0].get_legend_handles_labels(), loc="center", frameon=False)
    fig.suptitle("Posterior minus anterior OPA on independent retinotopy maps")
    fig.savefig(out/"contrasts.png", dpi=200)
    fig.savefig(out/"contrasts.pdf")
    plt.close(fig)
    fig, axes = plt.subplots(1, 5, figsize=(12, 3.2), subplot_kw={"projection":"polar"})
    fig.subplots_adjust(left=.045, right=.96, top=.75, bottom=.23, wspace=.55)
    for ax, s in zip(axes, SUBJECTS):
        for cell in cells[cells.subject.eq(s)].itertuples():
            angle = np.deg2rad(cell.angle_deg)
            ax.plot([angle, angle], [0, cell.resultant], c="#1c7293" if cell.hemi=="L" else "#cc681e",
                    ls="-" if cell.cluster=="posterior" else "--", marker="o" if cell.cluster=="posterior" else "s",
                    markevery=[1], ms=4, label=f"{cell.hemi} {cell.cluster}")
        ax.set(ylim=(0,1), yticks=[.5,1], yticklabels=[".5",""], title=s,
               xticks=np.arange(4)*np.pi/2, xticklabels=["0°","90°","180°","270°"])
        ax.tick_params(labelsize=8)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=4, frameon=False)
    fig.suptitle("Visual-field direction and resultant length by cluster")
    fig.savefig(out/"polar.png", dpi=200)
    fig.savefig(out/"polar.pdf")
    plt.close(fig)


def run(out):
    if out.exists():
        raise FileExistsError(out)
    target = ROOT/"targets.json"
    if hashlib.sha256(target.read_bytes()).hexdigest() != "3008d72cb8a5e54eee03d478acfdcbd9242529c7ee178047773161042a577fdf":
        raise ValueError("unexpected replication mask release")
    plans = json.loads(target.read_text())
    masks = pd.read_csv(PROJECT/"references/opa_methods/results/masks.csv.gz")
    rng = np.random.default_rng(0)
    rows, comparisons, sources = [], [], []
    for s in SUBJECTS:
        voxels, maps = load_voxels(s, masks[masks.subject.eq(s)].sort_values("column"), plans[s])
        sources.extend(maps)
        for hemi in ("L", "R"):
            cells, contrasts = compare(s, hemi, voxels[voxels.hemi.eq(hemi)], rng)
            rows.extend(cells)
            comparisons.extend(contrasts)
    cells, contrasts = pd.DataFrame(rows), pd.DataFrame(comparisons)
    people, group = summarize(contrasts)
    with TemporaryDirectory(dir=out.parent) as temp:
        stage = Path(temp)/"results"
        stage.mkdir()
        for name, table in (("hemispheres", cells), ("comparisons", contrasts), ("participants", people),
                            ("group", group), ("inputs", pd.DataFrame(sources))):
            table.to_csv(stage/(name+".csv"), index=False)
        plot(contrasts, people, cells, stage)
        stage.rename(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    run(parser.parse_args().output)
