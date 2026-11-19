"""Exploratory sensitivity of the frozen measured OPA contrast."""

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
from laion_fmri.splits import get_train_test_ids, list_ood_types
from laion_fmri.stimuli import load_stimuli
from PIL import Image
from scipy import stats
from tqdm import tqdm

from laion_pipeline.generalize import generalization_cache
from laion_pipeline.opa_repeats import repeat_betas
from laion_pipeline.preprocess import official_image_sets, replication_image_sets
from laion_pipeline.replication import OPA, ROOT, SUBJECTS, opa_split
from laion_pipeline.roi_generalization import roi_columns
from laion_pipeline.semantic_audit import CAPTION_HASH, WORDS, caption_flags
from laion_pipeline.sub03_score import checkpoint_file
from laion_pipeline.train import cache_path

AUDIT = Path(__file__).resolve().parents[1] / "references/submission_audit/results"
SEED = 20261119
CONTROLS = ["distance", "luminance", "contrast", "edge"]


def groups(frame, n):
    inside, nature = frame.I >= n, frame.N >= n
    return inside & ~nature, nature & ~inside


def delta(y, a, b):
    return y[a].mean(axis=0) - y[b].mean(axis=0)


def closed_holm(p):
    adjusted = np.zeros(len(p))
    for size in range(1, len(p) + 1):
        for subset in combinations(range(len(p)), size):
            idx = list(subset)
            adjusted[idx] = np.maximum(adjusted[idx], min(1, size * min(p[idx])))
    return adjusted


def audit_tests():
    original = pd.read_csv(AUDIT / "contrasts.csv")
    people = pd.read_csv(AUDIT / "participants.csv")
    for _, family in original.groupby(original.source.eq("OOD")):
        raw = []
        for row in family.itertuples():
            if not row.eligible:
                raw.append(1.)
                continue
            x = people.query("source == @row.source and hypothesis == @row.hypothesis").interaction.to_numpy()
            null = [abs(x.sum() - 2 * sum(v)) for k in range(6) for v in combinations(x, k)]
            p = np.mean(np.asarray(null) >= abs(x.sum()) - 1e-12)
            lo, hi = stats.t.interval(.95, 4, loc=x.mean(), scale=stats.sem(x))
            np.testing.assert_allclose([p, lo, hi], [row.p_exact, row.ci_low, row.ci_high])
            raw.append(p)
        mask = family.eligible.to_numpy()
        np.testing.assert_allclose(closed_holm(np.array(raw))[mask], family.p_holm[mask])


def labels(stim, path):
    if hashlib.sha256(path.read_bytes()).hexdigest() != CAPTION_HASH:
        raise ValueError("caption release differs")
    meta = stim.metadata.query("unique_or_shared == 'shared'").set_index("image_name")
    caps = pd.read_csv(path, usecols=["image_name", "source", "caption", "caption_idx"])
    flags = caption_flags(caps, meta.index)
    c = caps[caps.image_name.isin(meta.index) & caps.source.eq("human")].copy()
    vocabulary = dict(I=WORDS["I"], N=WORDS["N"], distance="distant distance far horizon panoramic panorama",
                      natural_words="natural nature wilderness wild", built_words="manmade artificial urban")
    for key, words in vocabulary.items():
        c[key] = c.caption.str.contains(r"\b(?:" + "|".join(words.split()) + r")\b", case=False)
    count = c.groupby("image_name")[list(vocabulary)].sum()
    np.testing.assert_array_equal(count[["I", "N"]].ge(2), flags[["I", "N"]])
    frame = count.join(meta[["dataset"]])
    for key in ["distance", "natural_words", "built_words"]:
        frame[key] /= 5
    for subtype in list_ood_types():
        ids = get_train_test_ids("ood", SUBJECTS[0], ood_types=subtype)[1]
        frame.loc[ids, "subtype"] = subtype
    a, b = groups(frame, 2)
    for name in frame.index[(a | b) & frame.dataset.eq("OOD")]:
        img = np.asarray(stim.images.get(name, as_displayed=True).convert("L").resize(
            (128, 128), Image.Resampling.BILINEAR), dtype=float) / 255
        edge = (np.abs(np.diff(img, axis=0)).mean() + np.abs(np.diff(img, axis=1)).mean()) / 2
        frame.loc[name, ["luminance", "contrast", "edge"]] = img.mean(), img.std(), edge
    return frame


def extract(frame, result, metadata):
    manifest = ROOT / "targets.json"
    if hashlib.sha256(manifest.read_bytes()).hexdigest() != "3008d72cb8a5e54eee03d478acfdcbd9242529c7ee178047773161042a577fdf":
        raise ValueError("changed replication targets")
    plans = json.loads(manifest.read_text())
    faces = json.loads((ROOT / "ffa_ofa_transfer/targets.json").read_text())
    responses = pd.DataFrame(index=frame.index, columns=SUBJECTS, dtype=float)
    rng = np.random.default_rng(SEED)
    for s in tqdm(SUBJECTS, desc="OPA weights, betas and repeat halves"):
        sub = laion_fmri.load_subject(s)
        plan = plans[s]
        cols = roi_columns(sub, plan, faces[s])
        ix = np.concatenate([cols[k] for k in OPA])
        post = np.arange(len(ix)) < len(cols[OPA[0]])
        x = np.concatenate([plan["opa_xyz"][k] for k in OPA])[:, 0]
        ckpt = checkpoint_file(s)
        digest = hashlib.sha256(ckpt.read_bytes()).hexdigest()
        if digest != plan["checkpoint_sha256"]:
            raise ValueError("changed clustering checkpoint")
        weights = torch.load(ckpt, map_location="cpu", weights_only=True)["network"]["final_1_higher.weight"]
        ordered = np.argsort(ix)
        assignments, _ = opa_split(weights[ix[ordered]].double().numpy())
        partition = post[ordered]
        if not any(np.array_equal(assignments == k, partition) for k in (0, 1)):
            raise ValueError("recomputed weight partition differs")
        with np.load(cache_path(s)) as rep:
            train_rep = set(rep["train_image"])
        expected_train, _ = replication_image_sets(metadata, s)
        if train_rep != expected_train:
            raise ValueError("replication training pool differs from released metadata")
        indices = sub.metadata[["image_name", "stim_idx"]].drop_duplicates().set_index("image_name")
        ids = indices.loc[frame.index, "stim_idx"]
        if not ids.is_unique or ("stim_idx" in frame and not ids.equals(frame.stim_idx)):
            raise ValueError("inconsistent shared stimulus index")
        frame["stim_idx"] = ids
        overlap = train_rep.intersection(frame.index)
        if overlap:
            raise ValueError("mask fitting stimuli in shared test set")
        result["masks"].append(dict(subject=s, checkpoint_sha256=digest, mask_train=len(train_rep),
                                    shared_overlap=len(overlap), weights_partition_exact=True,
                                    post_left=sum(post & (x < 0)), post_right=sum(post & (x > 0)),
                                    ant_left=sum(~post & (x < 0)), ant_right=sum(~post & (x > 0))))
        for split in [*(f"random_{i}" for i in range(5)), "ood"]:
            train, test = official_image_sets(split, s)
            with np.load(generalization_cache(s, split)) as ar:
                names = ar["test_image"]
                if set(names) != test or set(ar["train_image"]) != train:
                    raise ValueError("cache differs from official split")
                keep = np.isin(names, frame.index)
                repeats = ar["test_reps"][keep]
                names, beta = names[keep], ar["test_beta"][keep][:, ix]
            if responses.loc[names, s].notna().any():
                raise ValueError("duplicate measured image")
            responses.loc[names, s] = beta[:, post].mean(1, dtype=float) - beta[:, ~post].mean(1, dtype=float)
            if split != "ood":
                continue
            a, b = groups(frame.loc[names], 2)
            d = delta(beta.astype(float), a, b)
            def record(method, value):
                result["variations"].append(dict(subject=s, method=method, effect=value))
            for hemi, side in (("left", x < 0), ("right", x > 0)):
                record(hemi, d[post & side].mean() - d[~post & side].mean())
            sides = result["variations"][-2:]
            record("hemispheres equal", np.mean([r["effect"] for r in sides]))
            size = min(post.sum(), (~post).sum())
            draws = np.array([rng.choice(d[post], size, replace=False).mean()
                              - rng.choice(d[~post], size, replace=False).mean() for _ in range(1000)])
            record("equal voxel count", draws.mean())
            result["voxel_draws"].append(dict(subject=s, count=size, mean=draws.mean(),
                                               q025=np.quantile(draws,.025), q975=np.quantile(draws,.975)))
            blocks = repeat_betas(sub, ix, train, names, beta, repeats)
            for name, count in zip(names[repeats != 4], repeats[repeats != 4]):
                result["repeat_exceptions"].append(dict(subject=s, image=name, repeats=count,
                                                       in_H3=bool((a | b).loc[name])))
            halves = []
            for key, array in (("odd repeats", blocks["z"][:, ::2]), ("even repeats", blocks["z"][:, 1::2]),
                               ("raw TYPED", blocks["raw"]), ("train centered", blocks["centered"])):
                avg = np.nanmean(array, axis=1)
                response = np.nanmean(avg[:, post], axis=1) - np.nanmean(avg[:, ~post], axis=1)
                if not np.isfinite(response).all():
                    raise ValueError("empty repeat-level ROI")
                record(key, delta(response, a, b))
                if key.endswith("repeats"):
                    halves.append(response)
            for pool, use in (("all", np.ones(len(names), bool)), ("selected", a | b)):
                result["reliability"].append(dict(subject=s, stimuli=pool, n=int(use.sum()),
                    half_r=stats.pearsonr(halves[0][use], halves[1][use]).statistic))
    if responses.isna().any().any():
        raise ValueError("incomplete measured grid")
    return responses


def sensitivity(frame, responses, result):
    archived = pd.read_csv(AUDIT / "participants.csv").query("hypothesis == 'H3'").set_index(["source","subject"])
    for source, subset in frame.groupby("dataset"):
        y = responses.loc[subset.index].to_numpy()
        for n in range(1, 6):
            a, b = groups(subset, n)
            values = delta(y, a, b) if min(a.sum(), b.sum()) >= 5 else np.full(5, np.nan)
            if n == 2:
                np.testing.assert_allclose(values, archived.loc[source].loc[list(SUBJECTS)].interaction, atol=1e-6)
            result["thresholds"].append(dict(source=source, mentions=n, indoor=a.sum(), nature=b.sum(),
                                             mean=values.mean(), **dict(zip(SUBJECTS, values))))
    ood = frame.query("dataset == 'OOD'")
    a, b = groups(ood, 2)
    subset = ood[a | b]
    y = responses.loc[subset.index].to_numpy()
    a = a[a | b].to_numpy()
    values = delta(y, a, ~a)
    for i,s in enumerate(SUBJECTS):
        result["leave_one"].append(dict(unit="subject", omitted=s, mean=np.delete(values,i).mean()))
    for i, name in enumerate(subset.index):
        use = np.arange(len(y)) != i
        v = delta(y, a & use, ~a & use)
        result["leave_one"].append(dict(unit="image", omitted=name, mean=v.mean(), **dict(zip(SUBJECTS,v))))
    rng = np.random.default_rng(SEED)
    pos = rng.choice(y[a], (10000, a.sum()), axis=0).mean(axis=1)
    neg = rng.choice(y[~a], (10000, (~a).sum()), axis=0).mean(axis=1)
    draws = pos - neg
    for s, v, boot in zip([*SUBJECTS,"fixed five"], [*values, values.mean()], [*draws.T, draws.mean(1)]):
        result["image_ci"].append(dict(subject=s, effect=v, low=np.quantile(boot,.025), high=np.quantile(boot,.975)))
    for key in CONTROLS + ["natural_words", "built_words"]:
        inside, nature = subset.loc[a,key], subset.loc[~a,key]
        result["covariates"].append(dict(measure=key, indoor_mean=inside.mean(), nature_mean=nature.mean(),
            indoor_min=inside.min(), indoor_max=inside.max(), nature_min=nature.min(), nature_max=nature.max()))
    z = subset[CONTROLS].to_numpy()
    if not np.isfinite(z).all():
        raise ValueError("missing covariates")
    varying = z.std(axis=0) > 0
    z = (z[:, varying] - z[:, varying].mean(0)) / z[:, varying].std(0)
    design = np.column_stack([np.ones(len(y)), a, z])
    coef, _, rank, sv = np.linalg.lstsq(design, y, rcond=None)
    if rank != design.shape[1]:
        raise ValueError("nonidentifiable continuous adjustment")
    nuisance = np.column_stack([np.ones(len(y)), z])
    residual = a - nuisance @ np.linalg.lstsq(nuisance, a, rcond=None)[0]
    result["design"].append(dict(n=len(y), rank=rank, condition_number=sv[0]/sv[-1],
                                 condition_vif=np.sum((a-a.mean())**2)/np.sum(residual**2)))
    within = []
    for k in list_ood_types():
        use = subset.subtype.eq(k).to_numpy()
        m, n = (a & use).sum(), (~a & use).sum()
        v = delta(y, a & use, ~a & use) if min(m,n) else np.full(5,np.nan)
        if min(m,n):
            within.append(v)
        result["subtypes"].append(dict(subtype=k, indoor=m, nature=n, mean=v.mean(), **dict(zip(SUBJECTS,v))))
    for key, vals in (("continuous controls", coef[1]),
                      ("within subtype", np.mean(within,axis=0) if within else np.full(5,np.nan))):
        result["variations"].extend(dict(subject=s, method=key, effect=v) for s,v in zip(SUBJECTS,vals))


def figures(result, out):
    plt.rcParams.update({"font.size":10, "pdf.fonttype":42, "axes.spines.top":False, "axes.spines.right":False})
    c = pd.DataFrame(result["image_ci"])
    fig, ax = plt.subplots(figsize=(6.7,3.5), layout="constrained")
    for j, r in c.iterrows():
        ax.plot([r.low, r.high], [j,j], color="#326775", lw=2)
        ax.scatter(r.effect,j,color="#1f4451",marker="D" if j == 5 else "o",zorder=3)
    ax.set_yticks(range(len(c)), c.subject)
    ax.invert_yaxis()
    ax.axvline(0, color="0.4", lw=.8)
    ax.set_xlabel("Indoor minus outdoor-nature effect on posterior − anterior OPA")
    ax.set_title("OOD participants · 95% intervals from resampling images")
    fig.savefig(out/"participants.pdf")
    fig.savefig(out/"participants.png",dpi=240)
    plt.close(fig)
    table = pd.DataFrame(result["thresholds"]).query("mentions == 2").set_index("source")
    fig, ax = plt.subplots(figsize=(6.9,3.5),layout="constrained")
    names = ["LAION","NSD","THINGSplus","OOD"]
    for j,k in enumerate(names):
        r = table.loc[k]
        vals = r[list(SUBJECTS)].to_numpy(float)
        if np.isfinite(vals).all():
            ax.scatter(j+np.linspace(-.12,.12,5), vals, color="#709da3", s=20)
            ax.errorbar(j, vals.mean(), yerr=stats.t.ppf(.975,4)*stats.sem(vals), color="#183f4b",
                        fmt="D", capsize=4)
        else:
            ax.text(j,.02,"Insufficient\nimages",ha="center",color="0.35",fontsize=9)
    ax.axhline(0,color="0.5",lw=.8)
    ax.set_xticks(range(4),[f"{k}\n{table.loc[k,'indoor']} / {table.loc[k,'nature']}" for k in names])
    ax.set_ylabel("ROI × stimulus interaction (normalized beta)")
    ax.set_title("Shared image sources · 95% intervals across participants")
    fig.savefig(out/"distributions.pdf")
    fig.savefig(out/"distributions.png",dpi=240)
    plt.close(fig)


def main(out):
    if out.exists():
        raise FileExistsError(out)
    audit_tests()
    result = {k: [] for k in ("masks","variations","voxel_draws","reliability","thresholds","leave_one",
                              "image_ci","covariates","design","subtypes","repeat_exceptions")}
    stim = load_stimuli(laion_fmri.load_subject(SUBJECTS[0])._data_dir)
    caps = AUDIT.parents[2] / "cache/submission_audit/stimuli/task-images_desc-captions.csv"
    frame = labels(stim,caps)
    responses = extract(frame,result,stim.metadata)
    sensitivity(frame,responses,result)
    with TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp)/"results"
        stage.mkdir()
        for k, rows in result.items():
            pd.DataFrame(rows).to_csv(stage/(k+".csv"), index=False)
        frame.join(responses).to_csv(stage/"image_index.csv")
        figures(result,stage)
        stage.rename(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output",type=Path)
    main(parser.parse_args().output)
