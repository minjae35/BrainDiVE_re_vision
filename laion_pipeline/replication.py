"""Prepare subject-specific targets and generate the missing replication stimuli."""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import laion_fmri
import numpy as np
import torch
from scipy.special import logsumexp
from tqdm import tqdm

from laion_pipeline.ffa_union_guide import _baseline_path
from laion_pipeline.guidance import (
    attach_grad_probe, generate, load_original_pipeline_class, load_pipe, make_brain_tweak, save_image,
)
from laion_pipeline.guidance_seeds import initial_latents, latent_sha256
from laion_pipeline.masks import MASK_SOURCE, higher_visual_mask
from laion_pipeline.sub03_score import checkpoint_file, load_readout
from laion_pipeline.train import RUNS, make_backbone

ROOT = RUNS / "replication"
SUBJECTS = ("sub-01", "sub-03", "sub-05", "sub-06", "sub-07")
CATEGORIES = {"face": "face", "scene": "place", "body": "body", "text": "character"}
OPA = ("posterior", "anterior")
TARGETS = (*CATEGORIES, *OPA)
SEEDS = range(25)
EXTENSION = ROOT / "body_text_100"
EXTENSION_TARGETS = ("body", "text")
EXTENSION_SEEDS = range(25, 100)


def write_json(path, obj):
    with path.open("x") as out:
        json.dump(obj, out, allow_nan=False)


def opa_split(weights):
    norms = np.linalg.norm(weights, axis=1, keepdims=True)
    if len(weights) < 2 or not np.isfinite(norms).all() or (norms == 0).any():
        raise ValueError("invalid OPA weight vectors")
    x = weights / norms
    rng = np.random.default_rng(0)
    best = -np.inf
    for _ in range(32):
        centers = x[rng.choice(len(x), 2, replace=False)]
        for _ in range(200):
            logits = 64 * (x @ centers.T)
            resp = np.exp(logits - logsumexp(logits, axis=1, keepdims=True))
            new = resp.T @ x
            new /= np.linalg.norm(new, axis=1, keepdims=True)
            change = np.max(np.abs(new - centers))
            centers = new
            if change < 1e-7:
                break
        logits = 64 * (x @ centers.T)
        objective = logsumexp(logits, axis=1).sum()
        if objective > best:
            best = objective
            labels = logits.argmax(axis=1)
            cosine = centers[0] @ centers[1]
    if np.unique(labels).size != 2:
        raise ValueError("OPA mixture has an empty cluster")
    return labels, float(cosine)


def prepare():
    ROOT.mkdir(parents=True, exist_ok=True)
    plans = {}
    for name in tqdm(SUBJECTS, desc="freeze ROI columns"):
        sub = laion_fmri.load_subject(name)
        h = higher_visual_mask(sub)
        cols = {k: np.flatnonzero(sub.get_roi_mask(q, mask_source=MASK_SOURCE, z_threshold=2)[h])
                for k, q in {**CATEGORIES, "OPA": "OPA"}.items()}
        if any(len(v) == 0 for v in cols.values()):
            raise ValueError(f"{name} has an empty target")
        idx = cols.pop("OPA")
        ckpt = checkpoint_file(name)
        readout = load_readout(ckpt, int(h.sum()), torch.device("cpu"))
        labels, cosine = opa_split(readout.final_1_higher.weight.detach().double().numpy()[idx])
        xyz = sub.get_voxel_coordinates(mask=h, mask_source=MASK_SOURCE)[idx]
        order = sorted(range(2), key=lambda i: xyz[labels == i, 1].mean())
        coords = {}
        for target, i in zip(OPA, order):
            cols[target] = idx[labels == i]
            coords[target] = xyz[labels == i].tolist()
        plans[name] = dict(columns={k: v.tolist() for k, v in cols.items()}, opa_xyz=coords,
                           center_cosine=cosine, width=int(h.sum()),
                           checkpoint_sha256=hashlib.sha256(ckpt.read_bytes()).hexdigest())
    write_json(ROOT / "targets.json", plans)


def run(subjects, seeds, targets=TARGETS, output=ROOT, plan_path=ROOT / "targets.json"):
    plans = json.loads(plan_path.read_text())
    device = torch.device("cuda:0")
    pipe = load_pipe(load_original_pipeline_class(), device)
    backbone = make_backbone(device)
    log = {}
    attach_grad_probe(pipe, log)
    for name in subjects:
        plan = plans[name]
        ckpt = checkpoint_file(name)
        if hashlib.sha256(ckpt.read_bytes()).hexdigest() != plan["checkpoint_sha256"]:
            raise ValueError(f"{name} checkpoint changed")
        readout = load_readout(ckpt, plan["width"], device)
        for target in targets:
            folder = output / name / target
            folder.mkdir(parents=True, exist_ok=True)
            idx = torch.tensor(plan["columns"][target], device=device)
            pipe.brain_tweak = make_brain_tweak(backbone, readout, idx, log)
            for seed in tqdm(seeds, desc=f"{name} {target}"):
                path = folder / f"{seed:04d}"
                if path.is_dir():
                    if not (path / "image.png").is_file() or not (path / "record.json").is_file():
                        raise RuntimeError(f"incomplete {path}")
                    continue
                latents = initial_latents(seed, torch.float16, torch.device("cpu"))
                digest = latent_sha256(latents)
                baseline = None
                if seed in SEEDS:
                    control = json.loads(_baseline_path(seed).read_text())
                    if control["latent_sha256"] != digest or not control["passed"]:
                        raise ValueError("unmatched baseline")
                    baseline = control["image"]
                result = generate(pipe, log, 50, 100, seed, device, latents.to(device), f"{target} {seed}")
                if not result["passed"]:
                    raise RuntimeError(f"invalid gradients {name} {target} {seed}")
                with TemporaryDirectory(dir=folder) as tmp:
                    stage = Path(tmp) / "ready"
                    stage.mkdir()
                    save_image(result.pop("image"), stage / "image.png")
                    write_json(stage / "record.json", dict(subject=name, target=target,
                               latent_sha256=digest, baseline=baseline, **result))
                    stage.rename(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("prepare", "generate", "extend"))
    parser.add_argument("--seeds", nargs="+", type=int, choices=SEEDS)
    parser.add_argument("--target", choices=EXTENSION_TARGETS)
    parser.add_argument("--subjects", nargs="+", choices=SUBJECTS, default=SUBJECTS)
    args = parser.parse_args()
    if args.target and args.action != "extend":
        parser.error("--target applies only to extend")
    if args.action == "extend":
        if args.seeds:
            parser.error("extend uses seeds 25–99")
        run(args.subjects, EXTENSION_SEEDS, (args.target,) if args.target else EXTENSION_TARGETS, EXTENSION)
    elif args.action == "prepare":
        prepare()
    else:
        run(args.subjects, args.seeds or SEEDS)
