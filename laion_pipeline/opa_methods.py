"""Evaluate the OPA subdivision procedure on official held-out images."""

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory

import laion_fmri
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from laion_fmri.stimuli import load_stimuli

from laion_pipeline.ffa_union import holm_adjust
from laion_pipeline.generalization_queue import SPLITS, SUBJECTS, completed
from laion_pipeline.generalize import generalization_cache, generalization_dir
from laion_pipeline.masks import MASK_SOURCE, higher_visual_mask
from laion_pipeline.preprocess import official_image_sets
from laion_pipeline.replication import ROOT, opa_split
from laion_pipeline.roi_generalization import effect
from laion_pipeline.semantic_audit import CAPTION_HASH, WORDS
from laion_pipeline.train import cache_path

PROJECT = Path(__file__).resolve().parents[1]
AXES = {
    "indoor": r"indoors?|inside a building",
    "outdoor": r"outdoors?|open air",
    "natural": r"natural|nature|wilderness|wild landscape",
    "built": r"man[ -]?made|artificial|urban|cityscapes?",
    "near": r"close[ -]?up|at close range",
    "far": r"distant|in the distance|far away|panoramic|panorama",
}


def image_labels():
    path = PROJECT / "cache/submission_audit/stimuli/task-images_desc-captions.csv"
    if hashlib.sha256(path.read_bytes()).hexdigest() != CAPTION_HASH:
        raise ValueError("unexpected caption release")
    meta = load_stimuli(laion_fmri.load_subject(SUBJECTS[0])._data_dir).metadata.set_index("image_name")
    caps = pd.read_csv(path, usecols=["image_name","source","caption_idx","caption"]).query("source == 'human'").copy()
    if caps.duplicated(["image_name","caption_idx"]).any() or caps.caption.isna().any():
        raise ValueError("duplicate or missing human caption")
    for k in ("I","N"):
        caps[k] = caps.caption.str.contains(r"\b(?:" + "|".join(WORDS[k].split()) + r")\b", case=False)
    g = caps.groupby("image_name")
    labels = meta[["dataset","unique_or_shared"]].join(g[["I","N"]].sum()).assign(n_captions=g.size())
    expected = np.where(labels.unique_or_shared.eq("shared"),5,3)
    np.testing.assert_array_equal(labels.n_captions,expected)
    labels["cue"] = np.select([(labels.I>=2)&(labels.N<2),(labels.N>=2)&(labels.I<2),
                               (labels.I>=2)&(labels.N>=2)],["indoor","nature","both"],default="neither")
    old = pd.read_csv(PROJECT/"references/opa_robustness/results/image_index.csv").set_index("image_name")
    np.testing.assert_array_equal(labels.loc[old.index,["I","N"]],old[["I","N"]])
    ood = labels.query("dataset == 'OOD'")[["cue"]].copy()
    c = caps[caps.image_name.isin(ood.index)].copy()
    for pole, regex in AXES.items():
        mentions = c.caption.str.contains(r"\b(?:"+regex+r")\b",case=False)
        ood[pole] = mentions.groupby(c.image_name).sum()
    for axis,l,r in (("location","indoor","outdoor"),("environment","natural","built"),("depth","near","far")):
        a,b = ood[l]>=2,ood[r]>=2
        ood[axis] = np.select([a&~b,b&~a,a&b],[l,r,"conflict"],default="unknown")
    return labels,ood


def inventory(labels):
    rows = []
    for s in SUBJECTS:
        with np.load(cache_path(s)) as rep:
            rep_train = set(rep["train_image"])
        for split in SPLITS:
            train,test = official_image_sets(split,s)
            with np.load(generalization_cache(s,split)) as cache:
                for k, expected in (("train_image",train),("test_image",test)):
                    ids = cache[k]
                    if set(ids)!=expected or len(ids)!=len(expected) or str(cache["subject_id"])!=s:
                        raise ValueError(f"cache mismatch: {s}/{split}/{k}")
            images = labels.loc[sorted(test)]
            scopes = {"shared":images.query("unique_or_shared == 'shared'")}
            if split != "ood":
                scopes["all"] = images
            for scope, table in scopes.items():
                count = table.cue.value_counts().reindex(["indoor","nature","both","neither"], fill_value=0)
                rows.append(dict(subject=s,split=split,family=split.rsplit("_",1)[0],scope=scope,
                                 n_train=len(train),n_test=len(test),scope_n=len(table),
                                 old_fit_in_test=len(rep_train & test),eligible=min(count.indoor,count.nature)>=5,
                                 **count.to_dict()))
    return pd.DataFrame(rows)


def agreement(a,b):
    """Adjusted Rand for two nonempty binary partitions, plus oriented Dice."""
    counts = np.bincount(2*a.astype(int)+b.astype(int),minlength=4).reshape(2,2)
    def pairs(x):
        return (x*(x-1)/2).sum()
    same = pairs(counts)
    left,right = pairs(counts.sum(0)),pairs(counts.sum(1))
    chance = left*right/(len(a)*(len(a)-1)/2)
    dice = 2*counts.diagonal()/(counts.sum(0)+counts.sum(1))
    return dict(ari=(same-chance)/((left+right)/2-chance),dice_post=dice[1],dice_ant=dice[0])


def analyze_subject(s, labels, coverage, plan):
    sub = laion_fmri.load_subject(s)
    higher = higher_visual_mask(sub)
    opa = np.flatnonzero(sub.get_roi_mask("OPA",mask_source=MASK_SOURCE,z_threshold=2)[higher])
    xyz = sub.get_voxel_coordinates(mask=higher,mask_source=MASK_SOURCE)[opa]
    template = plan["columns"]
    np.testing.assert_array_equal(opa,np.sort(template["posterior"]+template["anterior"]))
    reference = np.isin(opa,template["posterior"])
    for k, use in (("posterior",reference),("anterior",~reference)):
        np.testing.assert_allclose(xyz[use],plan["opa_xyz"][k],atol=1e-6)
    masks = pd.DataFrame(dict(subject=s,column=opa,x=xyz[:,0],y=xyz[:,1],z=xyz[:,2],replication=reference))
    folds,stable,pairs = [],[],[]
    stimuli = sub.metadata[["stim_idx","image_name"]].drop_duplicates().set_index("image_name")
    selected = []
    for split in SPLITS:
        rows = coverage[coverage.split.eq(split)]
        info = rows.iloc[0]
        completed(dict(subject=s,split=split,n_train=info.n_train,n_test=info.n_test))
        checkpoint = generalization_dir(s,split)/"real/00100.chkpt"
        weights = torch.load(checkpoint,map_location="cpu",weights_only=True)["network"]["final_1_higher.weight"]
        if weights.shape!=(higher.sum(),512):
            raise ValueError("unexpected readout axis")
        assignment, cosine = opa_split(weights[opa].double().numpy())
        y = xyz[:,1]
        gap = y[assignment==1].mean()-y[assignment==0].mean()
        if gap==0:
            raise ValueError("centroid orientation unresolved")
        post = assignment==(0 if gap>0 else 1)
        masks[split] = post
        row = dict(subject=s,split=split,post=sum(post),ant=sum(~post),dy_mm=abs(gap),
                   weight_center_cosine=cosine,checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                   **agreement(post,reference))
        for hemi, h in (("left",xyz[:,0]<0),("right",xyz[:,0]>0)):
            row[f"dy_{hemi}_mm"] = y[h & ~post].mean()-y[h & post].mean() if (h&post).any() and (h&~post).any() else np.nan
        stable.append(row)
        with np.load(generalization_cache(s,split)) as cache:
            names = cache["test_image"]
            table = labels.loc[names]
            selected.append(pd.DataFrame(dict(subject=s,split=split,image_name=names,stim_idx=stimuli.loc[names].stim_idx.to_numpy(),
                                              cue=table.cue.to_numpy(),shared=table.unique_or_shared.eq("shared").to_numpy())))
            if not rows.eligible.any():
                continue
            beta = cache["test_beta"][:,opa]
        posterior = beta[:,post].mean(axis=1,dtype=float)
        anterior = beta[:,~post].mean(axis=1,dtype=float)
        for cell in rows[rows.eligible].itertuples():
            use = table.unique_or_shared.eq("shared") if cell.scope=="shared" else np.ones(len(table),bool)
            inside,nature = use & table.cue.eq("indoor"),use & table.cue.eq("nature")
            if (inside.sum(),nature.sum())!=(cell.indoor,cell.nature):
                raise ValueError("changed group counts")
            p = posterior[inside].mean()-posterior[nature].mean()
            a = anterior[inside].mean()-anterior[nature].mean()
            if not np.isfinite([p,a]).all():
                raise ValueError("missing measured ROI response")
            folds.append(dict(subject=s,split=split,scope=cell.scope,posterior=p,anterior=a,h3=p-a))
    for i,j in combinations(SPLITS,2):
        pairs.append(dict(subject=s,first=i,second=j,**agreement(masks[i].to_numpy(),masks[j].to_numpy())))
    return pd.DataFrame(folds),pd.DataFrame(stable),pd.DataFrame(pairs),masks,pd.concat(selected)


def summarize(folds):
    rows = []
    for (s,f,scope),g in folds.groupby(["subject","family","scope"]):
        expected = 5 if f in ("random","cluster_k5") else 1
        if len(g)!=expected or g.split.nunique()!=expected:
            raise ValueError("incomplete official fold grid")
        rows.append(dict(subject=s,family=f,scope=scope,eligible_folds=int(g.eligible.sum()),required=expected,
                         h3=g.h3.mean() if g.h3.notna().all() else np.nan))
    people = pd.DataFrame(rows)
    results = []
    for (f,scope),g in people.groupby(["family","scope"]):
        complete = g.h3.notna()
        stats = effect(g.h3) if complete.all() and len(g)==5 else {}
        results.append(dict(family=f,scope=scope,complete_people=sum(complete),**stats))
    group = pd.DataFrame(results)
    family = group.family.ne("random")
    group.loc[family,"p_holm"] = holm_adjust(group.loc[family,"p_exact"].fillna(1))
    group.loc[group.p_exact.isna(),"p_holm"] = np.nan
    return people,group


def coverage_figure(folds, out):
    splits = ["tau", *(f"cluster_k5_{i}" for i in range(5))]
    subset = folds[folds.split.isin(splits)]
    limit = subset.h3.abs().max()
    cmap = plt.get_cmap("RdBu").with_extremes(bad="#e9e9e9")
    fig, axes = plt.subplots(2, 1, figsize=(7.4, 6.4), layout="constrained")
    for ax, scope, title in zip(axes, ["shared", "all"], ["Shared images", "Shared and unique images"]):
        grid = subset[subset.scope.eq(scope)].set_index(["subject","split"])
        values = grid.h3.unstack().loc[list(SUBJECTS), splits]
        im = ax.imshow(values, cmap=cmap, vmin=-limit, vmax=limit, aspect="auto")
        for (i,j), value in np.ndenumerate(values.to_numpy()):
            cell = grid.loc[SUBJECTS[i], splits[j]]
            label = f"{value:+.2f}" if np.isfinite(value) else "—"
            ax.text(j, i, f"{label}\n{int(cell.indoor)} / {int(cell.nature)}", ha="center", va="center",
                    color="white" if abs(value) > .62 * limit else "#151515", fontsize=8)
        ax.set_xticks(range(6), ["Tau", *(f"Cluster {i}" for i in range(5))])
        ax.set_yticks(range(5), SUBJECTS)
        ax.set_title(title, loc="left", fontsize=11)
    fig.colorbar(im, ax=axes, label="Measured OPA interaction (normalized beta)", shrink=.85)
    fig.savefig(out / "fold_support.pdf")
    fig.savefig(out / "fold_support.png", dpi=220)
    plt.close(fig)


def main(out):
    if out.exists():
        raise FileExistsError(out)
    labels,ood = image_labels()
    coverage = inventory(labels)
    print(coverage.groupby(["family","scope"]).eligible.agg(["sum","count"]).to_string(),flush=True)
    path = ROOT/"targets.json"
    if hashlib.sha256(path.read_bytes()).hexdigest()!="3008d72cb8a5e54eee03d478acfdcbd9242529c7ee178047773161042a577fdf":
        raise ValueError("unexpected reference mask release")
    plans = json.loads(path.read_text())
    with ProcessPoolExecutor(max_workers=5) as pool:
        jobs = [pool.submit(analyze_subject,s,labels,coverage[coverage.subject==s],plans[s]) for s in SUBJECTS]
        effects,stability,pairs,masks,index = (pd.concat(t) for t in zip(*(j.result() for j in jobs)))
    folds = coverage.merge(effects,how="left",validate="one_to_one",on=["subject","split","scope"])
    np.testing.assert_array_equal(folds.eligible,folds.h3.notna())
    people,group = summarize(folds)
    with TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp)/"results"
        stage.mkdir()
        for name,table in (("folds",folds),("participants",people),("group",group),("stability",stability),
                           ("pairs",pairs),("masks.csv.gz",masks),("test_index.csv.gz",index)):
            table.to_csv(stage/(name if name.endswith(".gz") else name+".csv"),index=False)
        ood.to_csv(stage/"ood_support.csv")
        labels.to_csv(stage/"caption_index.csv.gz")
        coverage_figure(folds,stage)
        stage.rename(out)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("out",type=Path)
    main(parser.parse_args().out)
