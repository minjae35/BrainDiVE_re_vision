"""Verify the complete prospective pool and score its PNGs with the frozen models."""

import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd
import torch
from PIL import Image
from tqdm import tqdm

from laion_pipeline import table1_generation as gen
from laion_pipeline.dataset import READOUT_KEY
from laion_pipeline.guidance_n25 import _normalized_batch
from laion_pipeline.replication_eval import ATTRIBUTES, LABELS, PAPER_CATEGORY_GROUPS, classify_cosines, coca_cosines
from laion_pipeline.sub03_score import checkpoint_file, load_readout
from laion_pipeline.train import embedding_of, make_backbone

SCORES = gen.OUT / "scored.csv.gz"


def verified_pool(plans, noise):
    gen.verify_sources(gen.PROJECT, gen.ORIGINAL_CODE)
    source = gen.sha(Path(gen.__file__))
    rows = []
    for worker in (0, 1):
        for subject, target, gamma, seeds in gen.grid(worker):
            for seed in seeds:
                folder = gen.OUT / f"gamma{gamma}" / subject / target / f"{seed:04d}"
                records = list(folder.glob("attempt-*/record.json"))
                if len(records) != 1:
                    raise ValueError(f"{folder}: expected one completed attempt, found {len(records)}")
                record = json.loads(records[0].read_text())
                started = json.loads(records[0].with_name("started.json").read_text())
                identity = dict(subject=subject, target=target, seed=seed, clip_guidance_scale=gamma,
                                checkpoint_sha256=plans[subject]["checkpoint_sha256"], latent_sha256=noise[seed],
                                protocol_sha256=gen.PROTOCOL_SHA256, worker_sha256=source)
                expected = gen.expected_identity(started, identity)
                if started != expected:
                    raise ValueError(f"attempt identity changed: {folder}")
                gen.check_record(record, expected)
                png = records[0].with_name("image.png")
                if gen.sha(png) != record["png_sha256"]:
                    raise ValueError(f"damaged image: {png}")
                gen.check_png(png)
                rows.append((subject, target, gamma, seed, str(png)))
    if len(rows) != 20750 or sum(1 for _ in gen.OUT.glob("gamma*/*/*/*/attempt-*/record.json")) != len(rows):
        raise ValueError("unexpected completed generation keys")
    return pd.DataFrame(rows, columns=["subject", "target", "gamma", "seed", "image"])


def open_rgb(path):
    with Image.open(path) as im:
        return im.convert("RGB")


@torch.inference_mode()
def score():
    if SCORES.exists():
        raise FileExistsError(SCORES)
    plans, noise = gen.preflight()
    new = verified_pool(plans, noise)
    keys = sorted(new.image)
    prompts = [p for _, group in PAPER_CATEGORY_GROUPS for p in group]
    prompts.extend(p for pair in ATTRIBUTES.values() for p in pair)
    cosines, _ = coca_cosines(keys, open_rgb, prompts)
    if not np.isfinite(cosines).all():
        raise ValueError("nonfinite CoCa cosine")
    labels = classify_cosines(cosines, keys)
    new = new.merge(labels[["image", "winner_prompt", "label"]], validate="one_to_one", on="image")

    archive = pd.concat([pd.read_csv(p / "generated.csv") for p in (gen.ROOT, gen.EXTENSION)])
    old = archive[archive.target.isin(gen.CATEGORIES)].copy()
    old["score"] = [getattr(r, r.target) for r in old.itertuples()]
    data = pd.concat([old[[*new.columns.drop("gamma"), "score"]].assign(gamma=100), new], ignore_index=True)
    if len(data) != 22000 or data.image.nunique() != len(data) or data.duplicated(["subject","target","gamma","seed"]).any():
        raise ValueError("invalid union of historical and new PNGs")
    if not np.array_equal(data.label, LABELS[data.winner_prompt.to_numpy(dtype=int)]):
        raise ValueError("label differs from winning CoCa prompt")

    device = torch.device("cuda:0")
    model = make_backbone(device)
    readouts = {s: load_readout(checkpoint_file(s), plans[s]["width"], device) for s in gen.SUBJECTS}
    for start in tqdm(range(0, len(data), 16), desc="frozen encoder scores"):
        batch = data.iloc[start:start+16]
        images = [np.asarray(open_rgb(p), dtype=np.float32) / 255 for p in batch.image]
        feat = embedding_of(model, _normalized_batch(images, device))
        for s, readout in readouts.items():
            pred = readout.forward_higher(feat, feat, feat, [READOUT_KEY])
            scores = torch.stack([pred[:, plans[s]["columns"][k]].mean(1) for k in gen.CATEGORIES], 1)
            ids = [list(gen.CATEGORIES).index(t) for t in batch.target]
            data.loc[batch.index, s] = scores[range(len(batch)), ids].cpu().numpy()
    if not np.isfinite(data[list(gen.SUBJECTS)]).all().all():
        raise ValueError("nonfinite encoder score")
    for s in gen.SUBJECTS:
        rows = data.subject.eq(s)
        reuse = rows & data.score.notna()
        np.testing.assert_allclose(data.loc[reuse, "score"], data.loc[reuse, s], rtol=0, atol=.001)
        fresh = rows & data.score.isna()
        data.loc[fresh, "score"] = data.loc[fresh, s]
    with NamedTemporaryFile(dir=gen.OUT) as tmp:
        data.to_csv(tmp.name, index=False, compression="gzip")
        os.link(tmp.name, SCORES)


if __name__ == "__main__":
    score()
