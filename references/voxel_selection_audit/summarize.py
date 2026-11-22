"""Summarize paired voxel effects and recompute ranking sensitivities."""
import argparse
from pathlib import Path

import laion_fmri
import numpy as np
import pandas as pd
import torch
from scipy.stats import t

from audit import CATEGORY, ROOT, RUNS, SITE, SUBJECTS, epoch
from laion_pipeline.masks import higher_visual_mask
from laion_pipeline.rois import REPORT_ROIS

METRICS = ("pearson_r2","fixed_r2")
FAMILIES = ("replication","random","tau","cluster_k5","ood")
OPA_MEASURES = ("original", "train_reliable_fixed", "train_reliable_refit_clusters", "spatial_covered", "spatial_full")


def family(split):
    return split.rsplit("_",1)[0]


def interval(val):
    val = val.dropna()
    mean = val.mean()
    if len(val) != 5:
        return dict(n=len(val),mean=np.nan,lo=np.nan,hi=np.nan,positive=int((val>0).sum()))
    radius = t.ppf(.975,4)*val.std(ddof=1)/np.sqrt(5)
    return dict(n=5,mean=mean,lo=mean-radius,hi=mean+radius,positive=int((val>0).sum()))


def scores(rep, masks):
    rows = []
    original = pd.read_csv(SITE.parent/"generalization/folds.csv").set_index(["subject","split"])
    prior_roi = pd.read_csv(SITE.parent/"generalization/roi/folds.csv").set_index(["subject","split","roi"]).sort_index()
    for s in SUBJECTS:
        sub=laion_fmri.load_subject(s)
        higher=higher_visual_mask(sub)
        model=masks[s]["model"]
        keep=masks[s]["chosen"]
        regions={k:masks[s][k] for k in masks[s].files if k not in ("model","chosen")}
        for k in REPORT_ROIS:
            parcel=np.zeros_like(model)
            parcel[model]=sub.get_roi_mask(k,mask_source="rsquare")[higher]
            regions[f"parcel_{k}"]=parcel
        for i, split in enumerate(RUNS):
            if split=="replication":
                p,r=rep[s]
            else:
                path=epoch(s,split).parent
                p,r=(np.load(path/f"{m}.npy") for m in ("voxel_r2","voxel_ols_r2"))
                np.testing.assert_allclose([p.mean(),r.mean()],
                    original.loc[(s,split),["pearson_r2","ols_r2"]].to_numpy(float),atol=1e-6,rtol=0)
            assert len(p)==len(r)==model.sum() and np.isfinite([p,r]).all()
            for k, full in regions.items():
                region=full[model]
                selected_full=full & keep[i]
                selected=selected_full[model]
                for metric, vector in zip(METRICS,(p,r)):
                    initial=vector[region].mean(dtype=float) if region.any() else np.nan
                    changed=vector[selected].mean(dtype=float) if selected.any() else np.nan
                    if (s,split,k) in prior_roi.index:
                        np.testing.assert_allclose(initial,prior_roi.loc[(s,split,k),
                            "ols_r2" if metric=="fixed_r2" else metric],rtol=0,atol=1e-6)
                    rows.append(dict(subject=s,split=split,family=family(split),roi=k,metric=metric,
                                     full_n=full.sum(),selected_full_n=selected_full.sum(),
                                     original_n=region.sum(),selected_n=selected.sum(),original=initial,
                                     train_reliable=changed,delta=changed-initial))
    audit=pd.DataFrame(rows)
    values=("original","train_reliable","delta")
    people=[]
    for key,g in audit.groupby(["subject","family","roi","metric"]):
        person,fam,roi,metric=key
        expected=5 if fam in ("random","cluster_k5") else 1
        assert len(g)==expected
        people.append(dict(subject=person,family=fam,roi=roi,metric=metric,folds=expected,
                           full_n=g.full_n.mean(),selected_full_n=g.selected_full_n.mean(),
                           original_n=g.original_n.mean(),selected_n=g.selected_n.mean(),
                           **{k:g[k].mean() if g[k].notna().all() else np.nan for k in values}))
    people=pd.DataFrame(people)
    group=[]
    for (fam,roi,metric),g in people.groupby(["family","roi","metric"]):
        for k in values:
            group.append(dict(family=fam,roi=roi,metric=metric,measure=k,**interval(g[k])))
    contrasts=[]
    for (roi,metric),f in people.groupby(["roi","metric"]):
        for measure in ("original","train_reliable"):
            w=f.pivot(index="subject",columns="family",values=measure)
            for k in FAMILIES[2:]:
                contrasts.append(dict(roi=roi,metric=metric,measure=measure,
                    contrast=k+" - random",**interval(w[k]-w["random"])))
    return audit,people,pd.DataFrame(group),pd.DataFrame(contrasts)


def opa_summary():
    data=pd.read_csv(SITE/"opa.csv")
    data["family"]=data["mode"].map(family)
    group=[]
    for (fam, scope),g in data.groupby(["family","scope"]):
        expected = 5 if fam in ("random","cluster_k5") else 1
        by_subject = g.groupby("subject")
        assert set(by_subject.groups)==set(SUBJECTS) and by_subject.size().eq(expected).all()
        assert not g.duplicated(["subject","mode"]).any()
        for y in OPA_MEASURES:
            person = by_subject[y].agg(lambda x:x.mean() if x.notna().all() else np.nan)
            delta_ref = "spatial_covered" if y=="spatial_full" else "original"
            delta = g.assign(change=g[y]-g[delta_ref]).groupby("subject").change.agg(
                lambda x:x.mean() if x.notna().all() else np.nan)
            group.append(dict(family=fam,scope=scope,measure=y,folds_observed=g[y].count(),
                              folds_total=len(g),positive_folds=int((g[y]>0).sum()),
                              negative_folds=int((g[y]<0).sum()),delta_reference=delta_ref,
                              **{s:person[s] for s in SUBJECTS},
                              **{s+"_eligible_folds":int(by_subject[y].count()[s]) for s in SUBJECTS},
                              **interval(person),
                              **{"delta_"+k:v for k,v in interval(delta).items()}))
    return pd.DataFrame(group)


def rank_hit(table, by, label, n):
    return table.sort_values(by,ascending=[False,True]).head(n).label.eq(label).mean()


def table_one(features, masks, natural_path):
    data = pd.read_csv(ROOT.parent/"table1_20750/scored.csv.gz")
    natural = pd.read_csv(ROOT/"natural.csv")
    raw = pd.read_csv(natural_path)
    np.testing.assert_array_equal(data.image,features["image"])
    emb = features["features"]
    known = pd.read_csv(SITE.parent/"generation_audit/paper_scale/participants.csv").set_index(
        ["subject","target","family"]).delta_pp
    rows = []
    for s in SUBJECTS:
        support=masks[s]["model"]
        train=masks[s]["chosen"][0,support]
        state=torch.load(epoch(s,"replication"),map_location="cpu",weights_only=True)["network"]
        weights,bias=(state["final_1_higher."+p].numpy() for p in ("weight","bias"))
        assert weights.shape==(support.sum(),emb.shape[1])
        nt=natural[natural.subject.eq(s)].merge(raw[raw.subject.eq(s)],on=["subject","image"],validate="one_to_one")
        assert len(nt)==5353
        for k in CATEGORY:
            parent=masks[s][k][support]
            vox=parent&train
            # Match the raw-beta replay tolerance and verify the ranked endpoint exactly.
            np.testing.assert_allclose(nt[k+"_original"],nt[k],rtol=0,atol=8e-6)
            original_top=set(nt.sort_values([k,"image"],ascending=[False,True]).head(54).image)
            replay_top=set(nt.sort_values([k+"_original","image"],ascending=[False,True]).head(54).image)
            if original_top != replay_top:
                raise ValueError(f"{s}/{k}: natural top-54 membership changed on replay")
            group=data[data.subject.eq(s)&data.target.eq(k)].copy()
            assert tuple(group.gamma.value_counts().sort_index())==(100,1000)
            y=emb[group.index]@weights[parent].T+bias[parent]
            np.testing.assert_allclose(y.mean(1),group.score,rtol=0,atol=1e-5)
            group["alt"] = y[:,vox[parent]].mean(1) if vox.any() else np.nan
            for mode,score,natural_score in (("original","score",k),("train_reliable","alt",k+"_train_reliable"),
                                               ("full_fLoc_natural_only","score",k+"_full_fLoc")):
                nacc=rank_hit(nt,[natural_score,"image"],k,54) if nt[natural_score].notna().all() else np.nan
                if group[score].notna().all():
                    low=group[group.gamma==100]
                    high=group[group.gamma==130]
                    cuts=[rank_hit(d,[score,"seed"],k,n) for d,n in ((low,10),(high[high.seed<100],10),(high,100))]
                    a,b,c=cuts
                else:
                    a,b,c=np.nan,np.nan,np.nan
                for fam,diff in (("paper_scale",c-nacc),("guidance_at_100",b-a),("pool_at_130",c-b)):
                    if mode=="original":
                        np.testing.assert_allclose(100*diff,known.loc[(s,k,fam)],rtol=0,atol=1e-10)
                    rows.append(dict(subject=s,target=k,comparison=fam,mode=mode,delta_pp=100*diff,
                                     natural_hit=nacc,gamma130_full=c,original_voxels=parent.sum(),
                                     retained_voxels=vox.sum()))
    by=pd.DataFrame(rows)
    group=[]
    for (k,comp,mode),g in by.groupby(["target","comparison","mode"]):
        group.append(dict(target=k,comparison=comp,mode=mode,**interval(g.delta_pp)))
    return by,pd.DataFrame(group)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("replication",type=Path)
    parser.add_argument("generated",type=Path)
    args=parser.parse_args()
    masks={s:np.load(SITE/f"{s}_selection.npz") for s in SUBJECTS}
    with np.load(args.replication) as rep, np.load(args.generated) as feat:
        outcomes=(*scores(rep,masks),opa_summary(),*table_one(feat,masks,SITE/"natural.csv.gz"))
    for name,table in zip(("encoder_folds","encoder_participants","encoder_group","encoder_split_contrasts",
                           "opa_group","table1_participants","table1_group"),outcomes):
        table.to_csv(SITE/(name+".csv"),index=False,mode="x")
