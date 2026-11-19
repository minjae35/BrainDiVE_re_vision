"""Inspect the private generation records and saved independent face-encoder scores."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT/"runs/replication"


def inventory():
    frames = [pd.read_csv(path/"generated.csv") for path in (RUN, RUN/"body_text_100")]
    images = pd.concat(frames).query("target in ['face', 'scene', 'body', 'text', 'posterior', 'anterior']")
    faces = pd.read_csv(RUN/"ffa_ofa_transfer/report/coca_images.csv").rename(columns={"guide":"subject"})
    images = pd.concat([images,faces],ignore_index=True)
    assert not images.duplicated(["subject","target","seed"]).any() and images.image.is_unique
    latent, rows = {}, []
    broad_hash = hashlib.sha256()
    for row in images.sort_values(["subject", "target", "seed"]).itertuples():
        path = Path(row.image)
        record = path.with_name("record.json") if path.name == "image.png" else path.with_suffix(".json")
        info = json.loads(record.read_text())
        assert (info["seed"], info.get("target",info.get("guidance_roi")), info["steps"], info["clip_guidance_scale"],
                info["cfg_scale"], info["sag_scale"], info["prompt"], info["passed"]) == (row.seed,row.target,50,100,0,.75,"",True)
        assert latent.setdefault(row.seed,info["latent_sha256"]) == info["latent_sha256"]
        if row.target in ("face", "scene", "body", "text"):
            for asset in (path, record):
                broad_hash.update(asset.relative_to(ROOT).as_posix().encode()+b"\x00"+hashlib.sha256(asset.read_bytes()).digest())
        with Image.open(path) as image:
            assert image.size==(512,512) and image.mode=="RGB"
        rows.append(dict(subject=row.subject,target=row.target,seed=row.seed,sec=info["elapsed_sec"],
                         bytes=path.stat().st_size+record.stat().st_size))
    data = pd.DataFrame(rows)
    for (s,k), group in data.groupby(["subject","target"]):
        assert sorted(group.seed)==list(range(100 if k in ("body","text") else 25))
    broad = data.query("target in ['face','scene','body','text']")
    assert len(data)==1750 and len(broad)==1250
    assert broad_hash.hexdigest() == "3380bb72110e2bd1523323e5822dc9cbf1ba5b750e155de8d47e8e7dfc52453c"
    print(data.groupby("target")[["sec","bytes"]].agg(["count","mean"]).round(2))
    print("broad mean s, bytes:", broad[["sec","bytes"]].mean().to_dict())
    print("gamma 130 pilot mean s:", np.mean([r["elapsed_sec"] for p in (ROOT/"runs/sub-01/ffa1_scale_seeds").glob("seed*.json")
                                              for r in json.loads(p.read_text())["runs"] if r["clip_guidance_scale"]==130]))


def rank_transfer():
    directory = RUN/"ffa_ofa_transfer/report"
    own = pd.read_csv(directory/"top5_generated.csv")
    independent = pd.read_csv(directory/"encoder_images.csv")
    rows = []
    for (s,e,k), g in independent.groupby(["guide","evaluator","target"]):
        assert s!=e and len(g)==g.seed.nunique()==25
        top = own[own.guide.eq(s) & own.target.eq(k)].seed
        assert top.nunique()==len(top)==5
        ranked = g.sort_values([k,"seed"],ascending=[False,True]).head(5)
        rows.append(dict(guide=s,evaluator=e,target=k,overlap=len(set(top)&set(ranked.seed))))
    assert len(rows)==40
    return pd.DataFrame(rows)


if __name__=="__main__":
    inventory()
    overlap = rank_transfer()
    pd.testing.assert_frame_equal(overlap, pd.read_csv(Path(__file__).parent/"results/face_rank_overlap.csv"))
    print(overlap.groupby(["guide","target"]).overlap.mean().unstack())
