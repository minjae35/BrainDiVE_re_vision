"""Read released NIfTI/HDF5 inputs and audit voxel-set sensitivity."""
import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import h5py
import laion_fmri
import nibabel as nib
import numpy as np
import pandas as pd
import torch
from laion_fmri._paths import betas_path, r2mean_path
from scipy.sparse import csr_matrix

from laion_pipeline.generalization_queue import SPLITS, SUBJECTS
from laion_pipeline.generalize import generalization_cache, generalization_dir
from laion_pipeline.masks import higher_visual_mask
from laion_pipeline.opa_methods import agreement
from laion_pipeline.preprocess import official_image_sets
from laion_pipeline.replication import ROOT, opa_split
from laion_pipeline.rois import REPORT_ROIS
from laion_pipeline.train import cache_path

SITE = Path(__file__).resolve().parent
PROJECT = SITE.parents[1]
OPA_DIR = PROJECT / "references/opa_methods/results"
CATEGORY = {"face": "face", "scene": "place", "body": "body", "text": "character"}
NARROW = dict(zip(REPORT_ROIS, ("face", "face", "face", "place", "place", "place",
                               "body", "body", "character", "character")))
RUNS = ("replication", *SPLITS)


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def epoch(subject, split):
    root = ROOT.parent / subject / "full100" if split == "replication" else generalization_dir(subject, split)
    return root / "real/00100.chkpt"


def trial_matrix(values, row, n_rows):
    index = np.arange(len(row))
    take = row >= 0
    selector = csr_matrix((np.ones(take.sum(), dtype=np.float32), (row[take], index[take])),
                          shape=(n_rows, len(row)))
    if np.isfinite(values).all():
        denom = np.asarray(selector.sum(1))
        with np.errstate(invalid="ignore", divide="ignore"):
            return (selector @ values) / denom
    finite = np.isfinite(values)
    denom = selector @ finite.astype(np.float32)
    with np.errstate(invalid="ignore", divide="ignore"):
        return (selector @ np.where(finite, values, 0)) / denom


def reliability(z, ids, half, n, good):
    a, b = [trial_matrix(z, np.where(half == d, ids, -1), n) for d in (0, 1)]
    finite = np.isfinite(a) & np.isfinite(b)
    den = finite.sum(0)
    a[~finite] = 0
    b[~finite] = 0
    with np.errstate(invalid="ignore", divide="ignore"):
        a = np.where(finite, a - a.sum(0, dtype=float) / den, 0)
        b = np.where(finite, b - b.sum(0, dtype=float) / den, 0)
        r = (a*b).sum(0) / np.sqrt((a*a).sum(0)*(b*b).sum(0))
    return good & (den >= 30) & (r >= .20)


def read_geometry(sub, plan, face_plan):
    s = sub.subject_id
    base = Path(sub._data_dir)
    ref = nib.load(r2mean_path(base, s))
    shape = ref.shape

    def volume(path):
        im = nib.load(path)
        assert im.shape == shape
        np.testing.assert_allclose(im.affine, ref.affine, rtol=0, atol=.0001)
        return np.asanyarray(im.dataobj).ravel(order="C")

    d = base / "derivatives/rois" / s
    loc = base / "derivatives/localizers" / s / "ses-4BarScreenfLoc/func"
    parcels, cuts = {}, {}
    for kind in CATEGORY.values():
        group = {}
        for path in sorted((d / kind).glob("*res-1pt8_label-*_mask.nii.gz")):
            key = path.name.split("_label-")[1].split("_mask")[0]
            group[key] = volume(path) > 0
        parcels[kind] = group
        z = next(loc.glob(f"*res-1pt8_contrast-{kind}VsOthers_stat-z_statmap.nii.gz"))
        cuts[kind] = volume(z) > 2
    def named(folder, name):
        return volume(next((d / folder).glob(f"*res-1pt8_label-{name}_mask.nii.gz"))) > 0

    evc = named("retinotopy", "EVC")
    general = named("laion", "laiongeneral")
    r2 = np.asanyarray(ref.dataobj).ravel()
    fit = np.isfinite(r2) & (r2 != 0)
    m = fit & general & ~evc
    np.testing.assert_array_equal(m[fit], higher_visual_mask(sub))
    assert m.sum() == plan["width"] == face_plan["width"]
    candidates = {}
    for key, category in CATEGORY.items():
        candidates[key] = np.logical_or.reduce(list(parcels[category].values())) & cuts[category]
    for key, category in NARROW.items():
        candidates[key] = parcels[category].get(key, np.zeros_like(m)) & cuts[category]
    candidates["FFA"] = candidates["FFA1"] | candidates["FFA2"]
    candidates = {k: x & ~evc for k, x in candidates.items()}
    union = np.logical_or.reduce([candidates[k] for k in CATEGORY])
    candidates = {"fLoc_union": union, **candidates}
    all_idx = np.flatnonzero(m | union)
    model = m[all_idx]
    masks = {"higher": model, **{k: a[all_idx] for k, a in candidates.items()}}
    for k in CATEGORY:
        np.testing.assert_array_equal(np.flatnonzero(masks[k][model]), plan["columns"][k])
    for k in ("FFA", "OFA"):
        np.testing.assert_array_equal(np.flatnonzero(masks[k][model]), face_plan["columns"][k])
    opa = (masks["OPA"] & model)
    np.testing.assert_array_equal(np.flatnonzero(opa[model]), sorted(plan["columns"]["posterior"] + plan["columns"]["anterior"]))
    independent_xyz = nib.affines.apply_affine(ref.affine, np.array(np.unravel_index(all_idx, shape)).T)
    sources = json.loads(r2mean_path(base, s).with_name(r2mean_path(base, s).name.replace(".nii.gz",".json")).read_text())
    source_sessions = {p.split("/ses-")[1].split("/")[0] for p in sources["Sources"]}
    return all_idx, model, masks, independent_xyz, m, union, general, fit, source_sessions, volume


def read_sessions(sub, idx, volume, source_sessions):
    """HDF5 fitted rows are verified by the session R2 volume on the C-order grid."""
    table = sub.metadata
    betas = np.zeros((len(table), len(idx)), dtype=np.float32)
    coverage = np.ones(len(idx), bool)
    support_sum = None
    support_n = None
    blocks = []
    for ses, trials in table.groupby("session", sort=True):
        loc = trials.index.to_numpy()
        assert np.array_equal(loc, np.arange(loc[0], loc[-1] + 1)) and ses[4:] in source_sessions
        directory = Path(betas_path(sub._data_dir, sub.subject_id, ses)).parent
        r2 = volume(next(directory.glob("*rsquare_desc-R2_statmap.nii.gz")))
        rows = np.flatnonzero(r2 != 0)
        if support_sum is None:
            support_sum = np.zeros_like(r2, dtype=float)
            support_n = np.zeros_like(r2, dtype=np.uint8)
        finite = np.isfinite(r2)
        support_sum[finite] += r2[finite]
        support_n += finite
        at = np.searchsorted(rows, idx)
        present = (at < len(rows)) & (rows[np.minimum(at, len(rows) - 1)] == idx)
        coverage &= present
        at = at[present]
        target = np.flatnonzero(present)
        with h5py.File(next(directory.glob("*GLMsingle_model.h5")), "r") as file:
            ds = file["betasmd"]
            assert ds.shape == (len(rows), 1, 1, len(loc))
            np.testing.assert_array_equal(file["R2"][:, 0, 0], r2[rows])
            for g in np.split(np.arange(len(at)), np.flatnonzero(np.diff(at) > 16) + 1):
                a = at[g]
                if a.size:
                    values = ds[a[0]:a[-1]+1, 0, 0, :][a-a[0]]
                    betas[loc[0]:loc[-1]+1, target[g]] = values.T
        blocks.append(slice(loc[0], loc[-1]+1))
    return betas, blocks, coverage, (support_n > 0) & (support_sum != 0)


def z_train(raw, blocks, train):
    z = np.empty_like(raw)
    good = np.ones(raw.shape[1], bool)
    for sl in blocks:
        b = raw[sl]
        fit = b[train[sl]]
        if len(fit) < 2:
            raise ValueError("session lacks training trials")
        mean = np.nanmean(fit, axis=0)
        std = np.nanstd(fit, axis=0)
        good &= np.isfinite(mean) & np.isfinite(std) & (std > 1e-6)
        z[sl] = (b - mean) / (std + 1e-6)
    return z, good


def h3(beta, post, ant, inside, nature):
    if min(inside.sum(), nature.sum()) < 5 or not post.any() or not ant.any():
        return np.nan
    d = beta[:, post].mean(1, dtype=float) - beta[:, ant].mean(1, dtype=float)
    if not np.isfinite(d[inside | nature]).all():
        return np.nan
    return d[inside].mean() - d[nature].mean()


def analyze_subject(s):
    sub = laion_fmri.load_subject(s)
    plan = json.loads((ROOT / "targets.json").read_text())[s]
    face_plan = json.loads((ROOT / "ffa_ofa_transfer/targets.json").read_text())[s]
    idx, model, masks, xyz, m, union, general, fit, src, volume = read_geometry(sub, plan, face_plan)
    raw, blocks, acquisition, local_fit = read_sessions(sub, idx, volume, src)
    print(s, "loaded raw voxels", raw.shape, flush=True)
    trial = sub.metadata
    names = trial.image_name.to_numpy()
    half = trial.groupby("image_name", sort=False).cumcount().to_numpy() % 2
    coverage, sources, selected, h3_rows, stability, natural = [], [], [], [], [], []
    model_at = np.flatnonzero(model)
    old = pd.read_csv(OPA_DIR / "masks.csv.gz").query("subject == @s").sort_values("column")
    o = masks["OPA"]
    op_ix = np.flatnonzero(o)
    base_opa = o & model
    base_at = np.flatnonzero(base_opa)
    np.testing.assert_array_equal(old.column, np.flatnonzero(o[model]))
    np.testing.assert_allclose(xyz[base_at], old[["x", "y", "z"]], atol=1e-6, rtol=0)
    spatial_post = np.zeros(len(idx), bool)
    for hemi in (xyz[:,0] < 0, xyz[:,0] > 0):
        side = o & hemi
        spatial_post[side] = xyz[side,1] < np.median(xyz[side,1])
    opa_test = pd.read_csv(OPA_DIR / "test_index.csv.gz").query("subject == @s")
    opa_old = pd.read_csv(OPA_DIR / "folds.csv").query("subject == @s")
    ref_h3 = pd.read_csv(PROJECT / "references/submission_audit/results/participants.csv").query(
        "source == 'OOD' and hypothesis == 'H3' and subject == @s").interaction.item()
    hashes = pd.read_csv(OPA_DIR / "stability.csv").query("subject == @s").set_index("split")
    for k, a in masks.items():
        full = idx[a]
        coverage.append(dict(subject=s,roi=k,full=len(full),in_checkpoint=int((a&model).sum()),
                             without_laion_general=int((~general[full]).sum()),
                             no_r2_fit=int((~fit[full]).sum()),in_all_main_session_fit=int((a&acquisition).sum()),
                             support_change_if_30_only=int((fit[full]!=local_fit[full]).sum())))
    for split in RUNS:
        cache = cache_path(s) if split == "replication" else generalization_cache(s, split)
        with np.load(cache) as a:
            train, test, stored = a["train_image"], a["test_image"], a["test_beta"]
            assert len(train)==len(set(train)) and len(test)==len(set(test)) and not set(train)&set(test)
            if split != "replication":
                tr, te = official_image_sets(split, s)
                assert (set(tr),set(te)) == (set(train),set(test))
        sids = pd.Index(train).get_indexer(names)
        z, good = z_train(raw, blocks, sids>=0)
        chosen = reliability(z, sids, half, len(train), good)
        selected.append(chosen)
        sources.append(dict(subject=s,split=split,source_sessions=len(src),main_used=len(blocks),
                            listed_missing_locally=" ".join(sorted(src-set(trial.session.str[4:]))),
                            test_trials=int(np.isin(names,test).sum()),
                            source_sessions_with_test=int(trial.loc[np.isin(names,test),"session"].nunique()),
                            altered_model_columns_if_30_only=int((m & ~local_fit).sum()),
                            additional_if_30_only=int((~m & local_fit & general & ~named_evc(sub,volume)).sum())))
        old_cols = np.linspace(0, len(model_at)-1, 24, dtype=int)
        yy = trial_matrix(z[:,model_at[old_cols]], pd.Index(test).get_indexer(names), len(test))
        np.testing.assert_allclose(yy, stored[:,old_cols], atol=8e-6, rtol=0)

        if split == "replication":
            roi_means = {}
            both = np.r_[train, test]
            for k in CATEGORY:
                a = masks[k]
                c = a & good
                subset = a & model & chosen
                original = a & model
                response = trial_matrix(z[:, a], pd.Index(both).get_indexer(names), len(both))
                for mode, choose in (("original",original),("train_reliable",subset),("full_fLoc",c)):
                    col = response[:, choose[a]]
                    roi_means[k + "_" + mode] = col.mean(1, dtype=float) if col.size and np.isfinite(col).all() else np.nan
                coverage.append(dict(subject=s,roi=k+"_natural",full=int(a.sum()),in_checkpoint=int(original.sum()),
                                     norm_train_eligible=int(c.sum()),train_reliable=int(subset.sum())))
            natural.append(pd.DataFrame(dict(subject=s,image=both,**roi_means)))
            h3_mode = "primary"
            with np.load(generalization_cache(s,"ood")) as a:
                hnames = a["test_image"]
                hfit = a["train_image"]
                y_existing = a["test_beta"]
            assert not set(hnames) & set(train)
            hz, hgood = z_train(raw[:,o], blocks, np.isin(names,hfit))
            opabeta = trial_matrix(hz, pd.Index(hnames).get_indexer(names), len(hnames))
            parent = o & model
            old_post = old["replication"].to_numpy()
            meta = opa_test[opa_test.split.eq("ood")].set_index("image_name").loc[hnames]
            cells = opa_old[opa_old.split.eq("ood")]
            include = hgood
            expected = [ref_h3]
            dig = plan["checkpoint_sha256"]
        else:
            h3_mode = split
            hnames = test
            y_existing = stored
            opabeta = trial_matrix(z[:,o], pd.Index(hnames).get_indexer(names), len(hnames))
            parent = o & model
            old_post = old[split].to_numpy()
            meta = opa_test[opa_test.split.eq(split)].set_index("image_name").loc[hnames]
            cells = opa_old[opa_old.split.eq(split)]
            include = good[o]
            expected = cells.h3.to_numpy()
            dig = hashes.loc[split,"checkpoint_sha256"]
        original_post = np.zeros(len(idx), bool)
        original_post[parent] = old_post
        keep_opa = parent & chosen
        replabel = np.zeros(len(idx), bool)
        if keep_opa.sum() >= 2:
            path = epoch(s, split)
            assert digest(path) == dig
            w = torch.load(path, map_location="cpu", weights_only=True)["network"]["final_1_higher.weight"]
            assert w.shape == (model.sum(), 512)
            labels, _ = opa_split(w[keep_opa[model]].double().numpy())
            y = xyz[keep_opa,1]
            replabel[keep_opa] = labels == int(y[labels==1].mean() < y[labels==0].mean())
            stat = agreement(original_post[keep_opa],replabel[keep_opa])
            stability.append(dict(subject=s,mode=h3_mode,opa=int(parent.sum()),retained=int(keep_opa.sum()),**stat))
        np.testing.assert_allclose(opabeta[:,parent[o]], y_existing[:,parent[model]], atol=8e-6,rtol=0)
        for cell, check in zip(cells.itertuples(), expected):
            scope = meta.shared if cell.scope == "shared" else np.ones(len(hnames),bool)
            a = np.asarray(scope & meta.cue.eq("indoor"))
            b = np.asarray(scope & meta.cue.eq("nature"))
            assert (a.sum(),b.sum()) == (cell.indoor,cell.nature)
            f = spatial_post[o]
            common = parent[o] & include
            baseline = h3(opabeta, original_post[o], (parent & ~original_post)[o], a, b)
            np.testing.assert_allclose(baseline,check,atol=1e-7,rtol=0,equal_nan=True)
            h3_rows.append(dict(subject=s,mode=h3_mode,scope=cell.scope,indoor=a.sum(),nature=b.sum(),
                                original=baseline,
                                train_reliable_fixed=h3(opabeta,(keep_opa&original_post)[o],(keep_opa&~original_post)[o],a,b),
                                train_reliable_refit_clusters=h3(opabeta,(keep_opa&replabel)[o],(keep_opa&~replabel)[o],a,b),
                                spatial_covered=h3(opabeta,f&common,~f&common,a,b),
                                spatial_full=h3(opabeta,f&include,~f&include,a,b),
                                full_voxels=len(op_ix), full_train_eligible=int(include.sum()),
                                covered_train_eligible=int(common.sum())))
        print(s,split,int(chosen[model].sum()),flush=True)
    np.savez_compressed(SITE/f"{s}_selection.npz", model=model, chosen=np.stack(selected),
                        **{k:a for k,a in masks.items()})
    return tuple(pd.DataFrame(x) if not isinstance(x[0],pd.DataFrame) else pd.concat(x)
                 for x in (coverage,sources,h3_rows,stability,natural))


def named_evc(sub, volume):
    p=Path(sub._data_dir) / "derivatives/rois" / sub.subject_id / "retinotopy"
    return volume(next(p.glob("*res-1pt8_label-EVC_mask.nii.gz"))) > 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers",type=int,default=3)
    args = parser.parse_args()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        frames = list(pool.map(analyze_subject,SUBJECTS))
    for name, parts in zip(("coverage","provenance","opa","opa_stability","natural"),zip(*frames)):
        pd.concat(parts).to_csv(SITE/(name+(".csv.gz" if name=="natural" else ".csv")),index=False)
