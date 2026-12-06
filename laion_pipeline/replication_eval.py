"""CoCa image classification, measured natural retrieval and generated-image scoring."""

import argparse
import json
import os
from tempfile import NamedTemporaryFile

import laion_fmri
import numpy as np
import pandas as pd
import torch
from laion_fmri.stimuli import load_stimuli
from PIL import Image
from tqdm import tqdm

from laion_pipeline.dataset import READOUT_KEY, clip_normalize
from laion_pipeline.ffa_ofa_eval import PAPER_CATEGORY_GROUPS
from laion_pipeline.ffa_union_guide import _baseline_path
from laion_pipeline.guidance_n25 import _normalized_batch
from laion_pipeline.guidance_seeds import initial_latents, latent_sha256
from laion_pipeline.replication import (
    EXTENSION, EXTENSION_SEEDS, EXTENSION_TARGETS, OPA, ROOT, SEEDS, SUBJECTS, TARGETS,
)
from laion_pipeline.sub03_score import checkpoint_file, face_columns, image_records, load_readout
from laion_pipeline.train import cache_path, embedding_of, make_backbone

MODEL = "coca_ViT-L-14"
WEIGHTS = "laion2b_s13b_b90k"
ATTRIBUTES = {
    "angular": ("a photo of angular geometric shapes", "a photo of rounded organic shapes"),
    "indoor": ("a photo of an indoor scene", "a photo of an outdoor scene"),
    "natural": ("a photo of a natural scene", "a photo of a man-made scene"),
    "distant": ("a photo of a distant scene", "a close-up photo of a scene"),
}
LABELS = np.array([category for category, prompts in PAPER_CATEGORY_GROUPS for _ in prompts])


def classify_cosines(cosine, keys):
    winner = cosine[:, :len(LABELS)].argmax(axis=1)
    frame = pd.DataFrame({"image": keys, "winner_prompt": winner, "label": LABELS[winner]})
    for i, key in enumerate(ATTRIBUTES):
        j = len(LABELS) + 2 * i
        frame[key] = cosine[:, j] - cosine[:, j + 1]
    return frame


def save_scores(scored, filename):
    with NamedTemporaryFile(dir=ROOT, mode="w") as tmp:
        scored.to_csv(tmp, index=False)
        tmp.flush()
        os.link(tmp.name, ROOT / filename)


@torch.inference_mode()
def coca_cosines(keys, get_image, prompts):
    import open_clip
    model, _, transform = open_clip.create_model_and_transforms(MODEL, pretrained=WEIGHTS, device="cuda")
    model.eval()
    tokens = open_clip.get_tokenizer(MODEL)(prompts).cuda()
    text = model.encode_text(tokens, normalize=True)
    batches = []
    for i in tqdm(range(0, len(keys), 16), desc="CoCa images"):
        images = torch.stack([transform(get_image(k)) for k in keys[i:i + 16]]).cuda()
        batches.append((model.encode_image(images, normalize=True) @ text.T).cpu().numpy())
    return np.concatenate(batches), model.logit_scale.exp().item()


def classify(keys, get_image):
    prompts = [p for _, group in PAPER_CATEGORY_GROUPS for p in group]
    prompts.extend(p for pair in ATTRIBUTES.values() for p in pair)
    cosine, _ = coca_cosines(keys, get_image, prompts)
    return classify_cosines(cosine, keys)


def natural(plans):
    frames = []
    for name in tqdm(SUBJECTS, desc="measured ROI means"):
        sub = laion_fmri.load_subject(name)
        cols = dict(plans[name]["columns"])
        face = face_columns(sub)
        cols.update(FFA=face["FFA_z"], OFA=face["OFA_z"])
        with np.load(cache_path(name)) as arrays:
            for split in ("train", "test"):
                beta = arrays[f"{split}_beta"]
                frame = pd.DataFrame({key: beta[:, idx].mean(axis=1) for key, idx in cols.items()})
                frame["image"] = arrays[f"{split}_image"]
                frames.append(frame.assign(subject=name, split=split))
    measured = pd.concat(frames)
    keys = sorted(measured.image.unique())
    stimuli = load_stimuli(sub._data_dir)
    labels = classify(keys, stimuli.images.get)
    scored = measured.merge(labels, on="image", validate="many_to_one")
    save_scores(scored, "natural.csv")


@torch.inference_mode()
def shared_test(plans):
    """Validate both OPA clusters and their difference on measured replication test images."""
    device = torch.device("cuda:0")
    backbone = make_backbone(device)
    stimuli = load_stimuli(laion_fmri.load_subject(SUBJECTS[0])._data_dir)
    with np.load(cache_path(SUBJECTS[0])) as arrays:
        names = arrays["test_image"]
    features = []
    for i in tqdm(range(0, len(names), 32), desc="shared replication test"):
        images = [clip_normalize(np.asarray(stimuli.images.get(str(key)))) for key in names[i:i + 32]]
        with torch.autocast("cuda"):
            features.append(embedding_of(backbone, torch.from_numpy(np.stack(images)).to(device)))
    features = torch.cat(features)
    rows = []
    for name in SUBJECTS:
        plan = plans[name]
        with np.load(cache_path(name)) as arrays:
            if not np.array_equal(names, arrays["test_image"]):
                raise ValueError(f"{name}: test image order differs")
            observed = arrays["test_beta"]
        readout = load_readout(checkpoint_file(name), plan["width"], device)
        predicted = readout.forward_higher(features, features, features, [READOUT_KEY]).cpu().numpy()
        pair = {k: np.stack([matrix[:, plan["columns"][k]].mean(axis=1)
                             for matrix in (predicted, observed)]) for k in TARGETS}
        pair["posterior_minus_anterior"] = pair[OPA[0]] - pair[OPA[1]]
        for target, (p, y) in pair.items():
            rows.append(dict(subject=name, target=target, images=len(y), r=np.corrcoef(p, y)[0, 1],
                             r2_oos=1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum()))
    save_scores(pd.DataFrame(rows), "shared_test.csv")


def generated_records(name, extension):
    records = []
    root, seeds, targets = (EXTENSION, EXTENSION_SEEDS, EXTENSION_TARGETS) if extension else (ROOT, SEEDS, TARGETS)
    for seed in seeds:
        if extension:
            digest = latent_sha256(initial_latents(seed, torch.float16, torch.device("cpu")))
        else:
            base = json.loads(_baseline_path(seed).read_text())
            digest = base["latent_sha256"]
            records.append(("baseline", seed, base["image"]))
        for target in targets:
            path = root / name / target / f"{seed:04d}"
            record = json.loads((path / "record.json").read_text())
            if (record["subject"], record["target"], record["seed"], record["latent_sha256"],
                record["passed"]) != (name, target, seed, digest, True):
                raise ValueError(f"invalid record {path}")
            records.append((target, seed, str(path / "image.png")))
    if not extension and name == "sub-01":
        records += [(r["guidance_roi"], r["seed"], r["image"]) for r in image_records()
                    if r["guidance_roi"] != "baseline"]
    return records


@torch.inference_mode()
def generated(plans, extension=False):
    device = torch.device("cuda:0")
    backbone = make_backbone(device)
    frames = []
    for name in SUBJECTS:
        plan = plans[name]
        if extension:
            cols = {key: plan["columns"][key] for key in EXTENSION_TARGETS}
        else:
            cols = dict(plan["columns"])
            ids = face_columns(laion_fmri.load_subject(name))
            cols.update(FFA=ids["FFA_z"], OFA=ids["OFA_z"])
        model = load_readout(checkpoint_file(name), plan["width"], device)
        records = generated_records(name, extension)
        for start in tqdm(range(0, len(records), 16), desc=f"{name} predicted ROI means"):
            batch = records[start:start + 16]
            images = [np.asarray(Image.open(p).convert("RGB"), dtype=np.float32) / 255 for _, _, p in batch]
            feat = embedding_of(backbone, _normalized_batch(images, device))
            pred = model.forward_higher(feat, feat, feat, [READOUT_KEY]).cpu().numpy()
            frame = pd.DataFrame(batch, columns=["target", "seed", "image"])
            for key, idx in cols.items():
                frame[key] = pred[:, idx].mean(axis=1)
            frames.append(frame.assign(subject=name))
    predicted = pd.concat(frames)
    labels = classify(sorted(predicted.image.unique()), lambda p: Image.open(p).convert("RGB"))
    scored = predicted.merge(labels, on="image", validate="many_to_one")
    save_scores(scored, (EXTENSION if extension else ROOT) / "generated.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    actions = {"natural": natural, "generated": generated, "shared_test": shared_test}
    parser.add_argument("source", choices=(*actions, "extension"))
    args = parser.parse_args()
    plans = json.loads((ROOT / "targets.json").read_text())
    if args.source == "extension":
        generated(plans, extension=True)
    else:
        actions[args.source](plans)
