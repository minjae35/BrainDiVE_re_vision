"""Frozen caption contrasts on measured fMRI and a saved-label Table 1 audit."""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import laion_fmri
import numpy as np
import pandas as pd
from laion_fmri.stimuli import load_stimuli

from laion_pipeline.ffa_union import holm_adjust
from laion_pipeline.generalize import generalization_cache
from laion_pipeline.preprocess import official_image_sets
from laion_pipeline.replication import CATEGORIES, EXTENSION, ROOT, SUBJECTS
from laion_pipeline.replication_eval import LABELS
from laion_pipeline.roi_generalization import effect, roi_columns
from laion_pipeline.train import cache_path

WORDS = {
    "F": "face faces facial portrait portraits selfie selfies",
    "P": "scene scenes landscape landscapes room rooms street streets building buildings beach beaches forest forests mountain mountains cityscape cityscapes hallway hallways kitchen kitchens bedroom bedrooms",
    "A": "abstract geometric geometrical shape shapes pattern patterns lines stripes spiral spirals",
    "I": "indoor indoors interior interiors room rooms hallway hallways kitchen kitchens bedroom bedrooms office offices bathroom bathrooms",
    "N": "landscape landscapes mountain mountains forest forests beach beaches lake lakes river rivers valley valleys waterfall waterfalls",
}
PAIRS = {"H1": ("F", "P", "face", "scene"), "H2": ("F", "A", "FFA", "OFA"),
         "H3": ("I", "N", "posterior", "anterior")}
CAPTION_HASH = "5fda4794844380c2f52523594a3e8985a596ee9cfef7652b6da2cdfc41c5c204"


def caption_flags(captions, shared):
    c = captions[captions.image_name.isin(shared) & captions.source.eq("human")].copy()
    if (c.caption.isna().any() or c.duplicated(["image_name", "caption_idx"]).any()
            or set(c.image_name) != set(shared) or not c.groupby("image_name").size().eq(5).all()):
        raise ValueError("expected five human descriptions per shared image")
    for k, words in WORDS.items():
        c[k] = c.caption.str.contains(r"\b(?:" + "|".join(words.split()) + r")\b", case=False)
    return c.groupby("image_name")[list(WORDS)].sum().ge(2)


def measured(shared, plans, faces):
    rows = []
    for subject in SUBJECTS:
        sub = laion_fmri.load_subject(subject)
        cols = roi_columns(sub, plans[subject], faces[subject])
        with np.load(cache_path(subject)) as rep:
            if set(rep["train_image"]) & set(shared.index):
                raise ValueError("subdivision training images in shared test set")
        parts = []
        for split in [*(f"random_{i}" for i in range(5)), "ood"]:
            train, test = official_image_sets(split, subject)
            with np.load(generalization_cache(subject, split)) as a:
                names = a["test_image"]
                if (set(names) != test or set(a["train_image"]) != train or len(names) != len(test)
                        or str(a["subject_id"]) != subject):
                    raise ValueError("official split mismatch")
                keep = np.isin(names, shared.index)
                beta = a["test_beta"][keep]
                if beta.shape[1] != len(cols["higher"]):
                    raise ValueError("beta axis mismatch")
                table = pd.DataFrame({roi: beta[:, cols[roi]].mean(axis=1, dtype=np.float64)
                                      for _, _, left, right in PAIRS.values() for roi in (left, right)},
                                     index=names[keep])
                if not np.isfinite(table).all().all():
                    raise ValueError("nonfinite measured ROI response")
                parts.append(table)
        data = pd.concat(parts, verify_integrity=True)
        if set(data.index) != set(shared.index):
            raise ValueError("incomplete shared pool")
        for source, group in data.join(shared).groupby("dataset"):
            for h, (a, b, left, right) in PAIRS.items():
                pos = group[group[a] & ~group[b]]
                neg = group[group[b] & ~group[a]]
                delta = (pos[[left, right]].mean() - neg[[left, right]].mean()
                         if min(len(pos), len(neg)) >= 5 else pd.Series({left: np.nan, right: np.nan}))
                rows.append(dict(subject=subject, source=source, hypothesis=h, positive=len(pos),
                                 negative=len(neg), both=(group[a] & group[b]).sum(),
                                 neither=(~group[a] & ~group[b]).sum(), left_effect=delta[left],
                                 right_effect=delta[right], interaction=delta[left] - delta[right]))
    return pd.DataFrame(rows)


def summarize(people):
    rows = []
    for (source, h), g in people.groupby(["source", "hypothesis"]):
        if set(g.subject) != set(SUBJECTS) or len(g) != 5:
            raise ValueError("incomplete participant grid")
        counts = g[["positive", "negative", "both", "neither"]].drop_duplicates()
        if len(counts) != 1:
            raise ValueError("inconsistent image sets")
        eligible = min(g.positive.min(), g.negative.min()) >= 5
        stats = effect(g.interaction) if eligible else {}
        rows.append(dict(source=source, hypothesis=h, **counts.iloc[0].to_dict(),
                         eligible=eligible, **stats, left_effect=g.left_effect.mean(),
                         right_effect=g.right_effect.mean()))
    out = pd.DataFrame(rows)
    out["p_holm"] = out.groupby(out.source.eq("OOD")).p_exact.transform(lambda p: holm_adjust(p.fillna(1)))
    out.loc[~out.eligible, "p_holm"] = np.nan
    return out


def table_one():
    natural = pd.read_csv(ROOT / "natural.csv")
    gen = pd.concat([pd.read_csv(r / "generated.csv") for r in (ROOT, EXTENSION)])
    previous = pd.read_csv(ROOT / "report/category.csv")
    saved = pd.concat([previous[previous.target.isin(["face", "scene"])],
                       pd.read_csv(EXTENSION / "report/category.csv")]).set_index(["subject", "target"])
    for frame in (natural, gen):
        idx = frame.winner_prompt.to_numpy()
        if idx.min() < 0 or idx.max() >= len(LABELS):
            raise ValueError("invalid winning prompt")
        np.testing.assert_array_equal(frame.label, LABELS[idx])
    rows = []
    for s in SUBJECTS:
        n = natural[natural.subject.eq(s)]
        if len(n) != 5353 or n.image.duplicated().any():
            raise ValueError("incomplete natural ranking")
        for k in CATEGORIES:
            images = gen[gen.subject.eq(s) & gen.target.eq(k)]
            expected = 100 if k in ("body", "text") else 25
            if sorted(images.seed) != list(range(expected)):
                raise ValueError("incomplete seed set")
            row = dict(subject=s, target=k)
            for prefix, frame, tie, percentages in (("generated", images, "seed", [100, 10, 20]),
                                                     ("natural", n, "image", [100, 1, 2])):
                if not np.isfinite(frame[k]).all():
                    raise ValueError("nonfinite ranking score")
                ranked = frame.sort_values([k, tie], ascending=[False, True])
                for percent in percentages:
                    size = (len(frame) * percent + 99) // 100
                    key = f"{prefix}_{percent}"
                    row[key] = ranked.label.iloc[:size].eq(k).sum() / size
                    row[key + "_n"] = size
            row["primary"] = row["generated_10"] - row["natural_1"]
            row["secondary"] = row["generated_20"] - row["natural_2"]
            rows.append(row)
    result = pd.DataFrame(rows).set_index(["subject", "target"])
    pd.testing.assert_frame_equal(result.sort_index(), saved[result.columns].sort_index())
    return result.reset_index()


def main(captions, out):
    if out.exists():
        raise FileExistsError(out)
    if hashlib.sha256(captions.read_bytes()).hexdigest() != CAPTION_HASH:
        raise ValueError("caption release differs from the analyzed file")
    sub = laion_fmri.load_subject(SUBJECTS[0])
    meta = load_stimuli(sub._data_dir).metadata
    shared = meta.query("unique_or_shared == 'shared'").set_index("image_name").dataset
    if shared.value_counts().to_dict() != {"LAION": 641, "NSD": 240, "THINGSplus": 240, "OOD": 371}:
        raise ValueError("unexpected shared sources")
    c = pd.read_csv(captions, usecols=["image_name", "source", "caption_idx", "caption"])
    flags = caption_flags(c, shared.index)
    path = ROOT / "targets.json"
    if hashlib.sha256(path.read_bytes()).hexdigest() != "3008d72cb8a5e54eee03d478acfdcbd9242529c7ee178047773161042a577fdf":
        raise ValueError("changed subdivision manifest")
    people = measured(flags.join(shared), json.loads(path.read_text()),
                      json.loads((ROOT / "ffa_ofa_transfer/targets.json").read_text()))
    with TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp) / "results"
        stage.mkdir()
        for name, df in (("participants", people), ("contrasts", summarize(people)), ("table1", table_one())):
            df.to_csv(stage / (name + ".csv"), index=False)
        stage.rename(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("captions", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    main(args.captions, args.out)
