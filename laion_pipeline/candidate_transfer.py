"""Score archived broad-category images with the other four frozen readouts on CPU."""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import torch
from PIL import Image

from laion_pipeline.candidate_audit import REF, SUBJECTS, TARGETS
from laion_pipeline.dataset import READOUT_KEY
from laion_pipeline.guidance_n25 import _normalized_batch
from laion_pipeline.replication import ROOT
from laion_pipeline.sub03_score import checkpoint_file, load_readout
from laion_pipeline.train import embedding_of, make_backbone


@torch.inference_mode()
def evaluate(out):
    if out.exists():
        raise FileExistsError(out)
    pilot = pd.read_csv(ROOT/"generated.csv")
    baseline = pilot[pilot.target.eq("baseline")].drop_duplicates("seed").set_index("seed").sort_index()
    np.testing.assert_array_equal(baseline.index, np.arange(25))
    controls = pilot[pilot.target.eq("baseline")]
    assert controls.groupby("seed").image.nunique().eq(1).all()
    images = pd.concat([pilot,pd.read_csv(ROOT/"body_text_100/generated.csv")])
    images = images[images.target.isin(TARGETS)].reset_index(drop=True)
    paths = [*images.image,*baseline.image]
    assert len(paths) == len(set(paths)) == 1275
    cpu = torch.device("cpu")
    model = make_backbone(cpu)
    features = []
    for start in range(0,len(paths),16):
        batch = []
        for path in paths[start:start+16]:
            with Image.open(path) as im:
                batch.append(np.asarray(im.convert("RGB"),dtype=np.float32)/255)
        features.append(embedding_of(model,_normalized_batch(batch,cpu)))
    features = torch.cat(features)
    plans = json.loads((ROOT/"targets.json").read_text())
    natural = pd.read_csv(ROOT/"natural.csv").query("split=='test'")
    pairs, ranks = [], []
    for evaluator in SUBJECTS:
        ckpt = checkpoint_file(evaluator)
        plan = plans[evaluator]
        assert hashlib.sha256(ckpt.read_bytes()).hexdigest() == plan["checkpoint_sha256"]
        readout = load_readout(ckpt,plan["width"],cpu)
        pred = readout.forward_higher(features,features,features,[READOUT_KEY])
        responses = np.column_stack([pred[:,plan["columns"][k]].mean(1).numpy() for k in TARGETS])
        assert np.isfinite(responses).all()
        natural_subject = natural[natural.subject.eq(evaluator)]
        assert len(natural_subject) == 641
        sd = natural_subject[list(TARGETS)].std().to_numpy()
        assert np.all(sd>0)
        for (guide,target),g in images.groupby(["subject","target"]):
            g = g.sort_values("seed")
            pos = TARGETS.index(target)
            score = responses[g.index]
            if guide == evaluator:
                # Older extension rows carry body/text scores only.
                np.testing.assert_allclose(score[:,pos],g[target],rtol=0,atol=0.001)
                np.testing.assert_allclose(responses[-25:],controls[controls.subject.eq(evaluator)].sort_values("seed")[list(TARGETS)],
                                           rtol=0,atol=0.001)
                continue
            order = np.argsort(np.argsort(-score[:,pos],kind="stable"))
            ranks.append(pd.DataFrame(dict(subject=guide,target=target,seed=g.seed,evaluator=evaluator,rank=order)))
            np.testing.assert_array_equal(g.seed.iloc[:25],np.arange(25))
            gain = (score[:25]-responses[-25:]).mean(axis=0)
            standardized = gain/sd
            pairs.append(dict(subject=guide,evaluator=evaluator,target=target,gain=gain[pos],
                              relative=standardized[pos]-np.delete(standardized,pos).mean()))
    ranks = pd.concat(ranks)
    assert ranks.groupby(["subject","target","seed"]).evaluator.nunique().eq(4).all()
    consensus = ranks.groupby(["subject","target","seed"])["rank"].mean()
    rows = []
    ref = pd.read_csv(REF/"submission_audit/results/table1.csv").set_index(["subject","target"])
    for (s,k),g in images.groupby(["subject","target"]):
        n = (len(g)+9)//10
        independent = g.assign(rank=g.seed.map(consensus.loc[(s,k)])).sort_values(["rank","seed"]).iloc[:n]
        assert independent["rank"].notna().all()
        own = g.sort_values([k,"seed"],ascending=[False,True]).iloc[:n]
        acc = independent.label.eq(k).mean()
        np.testing.assert_allclose(own.label.eq(k).mean(),ref.loc[(s,k),"generated_10"])
        rows.append(dict(subject=s,target=k,n=n,overlap=len(set(own.seed)&set(independent.seed)),
                         own_acc=own.label.eq(k).mean(),other_acc=acc,gain=acc-ref.loc[(s,k),"natural_1"]))
    with TemporaryDirectory(dir=out.parent) as temp:
        stage = Path(temp)/"scores"
        stage.mkdir()
        pd.DataFrame(pairs).to_csv(stage/"pairs.csv",index=False)
        pd.DataFrame(rows).to_csv(stage/"rankings.csv",index=False)
        ranks.to_csv(stage/"ranks.csv.gz",index=False)
        stage.rename(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    evaluate(parser.parse_args().output)
