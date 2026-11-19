"""Preflight and two fixed workers for the prospective Table 1 generation pool."""

import argparse
import fcntl
import hashlib
import json
import os
import subprocess
import sys
import traceback
from importlib.metadata import version
from pathlib import Path
from tempfile import mkdtemp

import numpy as np
import torch
from huggingface_hub import constants
from PIL import Image
from tqdm import tqdm

from laion_pipeline.guidance import attach_grad_probe, generate, load_original_pipeline_class, load_pipe
from laion_pipeline.guidance import make_brain_tweak, save_image
from laion_pipeline.guidance_seeds import initial_latents, latent_sha256
from laion_pipeline.replication import CATEGORIES, EXTENSION, ROOT, SUBJECTS, write_json
from laion_pipeline.sub03_score import checkpoint_file, load_readout
from laion_pipeline.train import make_backbone

PROJECT = ROOT.parents[1]
AUDIT = PROJECT / "references/generation_audit"
OUT = ROOT.parent / "table1_20750"
PROTOCOL = "81613d2b02d1ccedd9c7683a471438d4f1e312ba"
NOISE = "a4c99afc5841a99b8e5615202f50c41d82fc8647b04a953655d2c033c82331bb"
ARCHIVE = "3380bb72110e2bd1523323e5822dc9cbf1ba5b750e155de8d47e8e7dfc52453c"


def grid(worker):
    for subject in SUBJECTS:
        for j, target in enumerate(CATEGORIES):
            if j % 2 == worker:
                if target in ("face", "scene"):
                    yield subject, target, 100, range(25, 100)
                yield subject, target, 130, range(1000)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def check_record(record, identity):
    fixed = dict(steps=50, cfg_scale=0, sag_scale=.75, prompt="", passed=True, **identity)
    if any(record.get(k) != v for k, v in fixed.items()):
        raise ValueError(f"record identity or settings mismatch: {identity}")
    trace = record["trace"]
    if [r["index"] for r in trace] != list(range(50)) or not all(
        r["delta_finite"] and r["delta_nonzero"] and
        np.isfinite([r["loss"], r["response"], r["delta_norm"]]).all() for r in trace
    ):
        raise ValueError(f"invalid step trace: {identity}")


def check_png(path):
    with Image.open(path) as im:
        if (im.format, im.mode, im.size) != ("PNG", "RGB", (512, 512)):
            raise ValueError(f"invalid PNG: {path}")
        im.load()


def preflight():
    if sys.prefix != "/venv/braindive" or not constants.HF_HUB_OFFLINE:
        raise RuntimeError("use the braindive interpreter with HF_HUB_OFFLINE=1")
    for line in (PROJECT / "references/readiness/requirements-analysis.txt").read_text().splitlines():
        if "==" in line:
            pkg, pinned = line.split("==")
            if version(pkg) != pinned:
                raise RuntimeError(f"{pkg} differs from {pinned}")
    if version("timm") != "1.0.31":
        raise RuntimeError("timm version changed")
    subprocess.run(["git", "diff", "--exit-code", PROTOCOL, "--", "references/generation_audit/protocol.md",
                    "references/generation_audit/frozen_inputs.sha256", "references/readiness/requirements-analysis.txt",
                    *[f"laion_pipeline/{p}.py" for p in ("dataset", "masks", "replication", "guidance",
                      "guidance_seeds", "train", "sub03_score", "replication_eval", "replication_report",
                      "ffa_union", "ffa_ofa_eval")]],
                   cwd=PROJECT, check=True)
    subprocess.run(["git", "diff", "--exit-code", "1a42c6e2e2b534b8a28ef2a968fd6ffe1ea4cd37", "--",
                    "brain_guide_pipeline.py", "encoder_model_vit.py"], cwd=PROJECT.parent / "BrainDiVE_original", check=True)
    hub = Path(constants.HF_HUB_CACHE)
    for manifest, directory in (("frozen_inputs.sha256", PROJECT), ("model_inputs.sha256", hub)):
        subprocess.run(["sha256sum", "--quiet", "--strict", "-c", AUDIT / manifest], cwd=directory, check=True)
    for line in (AUDIT / "model_inputs.sha256").read_text().splitlines():
        repo, _, revision, *_ = Path(line.split()[1]).parts
        if (hub / repo / "refs/main").read_text().strip() != revision:
            raise RuntimeError(f"{repo} cache revision changed")

    noise = [latent_sha256(initial_latents(i, torch.float16, "cpu")) for i in range(1000)]
    if hashlib.sha256(("\n".join(noise) + "\n").encode()).hexdigest() != NOISE:
        raise ValueError("latent sequence changed")
    plans = json.loads((ROOT / "targets.json").read_text())
    archive = hashlib.sha256()
    for name in SUBJECTS:
        if sha(checkpoint_file(name)) != plans[name]["checkpoint_sha256"]:
            raise ValueError(f"{name} readout differs from ROI manifest")
        for target in sorted(CATEGORIES):
            for seed in range(100 if target in ("body", "text") else 25):
                folder = (ROOT if seed < 25 else EXTENSION) / name / target / f"{seed:04d}"
                png, record = folder / "image.png", folder / "record.json"
                check_png(png)
                check_record(json.loads(record.read_text()), dict(subject=name, target=target, seed=seed,
                             clip_guidance_scale=100, latent_sha256=noise[seed]))
                for path in (png, record):
                    archive.update(path.relative_to(PROJECT).as_posix().encode() + b"\x00" + bytes.fromhex(sha(path)))
    if archive.hexdigest() != ARCHIVE:
        raise ValueError("archived PNG or record changed")
    return plans, noise


def run_candidate(folder, identity, sample, log):
    # One flocked writer owns this shard. Only a fully validated attempt gets a record.
    folder.mkdir(parents=True, exist_ok=True)
    completed = []
    for attempt in folder.glob("attempt-*"):
        started = attempt / "started.json"
        if started.exists():
            try:
                previous = json.loads(started.read_text())
            except json.JSONDecodeError:
                if set(attempt.iterdir()) == {started}:
                    continue
                raise
            if previous != identity:
                raise ValueError(f"attempt identity changed: {attempt}")
        record_path = attempt / "record.json"
        pending = attempt / "record.pending"
        if pending.exists() and not record_path.exists() and not (attempt / "failure.txt").exists():
            try:
                record = json.loads(pending.read_text())
            except json.JSONDecodeError:
                continue  # A terminated writer left a partial record.
            check_record(record, identity)
            if sha(attempt / "image.png") != record["png_sha256"]:
                raise ValueError(f"damaged staged image: {attempt}")
            check_png(attempt / "image.png")
            os.link(pending, record_path)
        if record_path.exists():
            completed.append(record_path)
    if completed:
        if len(completed) != 1:
            raise RuntimeError(f"duplicate completion: {folder}")
        record = json.loads(completed[0].read_text())
        check_record(record, identity)
        png = completed[0].with_name("image.png")
        if sha(png) != record["png_sha256"]:
            raise ValueError(f"damaged completed image: {png}")
        check_png(png)
        return
    attempt = Path(mkdtemp(dir=folder, prefix="attempt-"))
    write_json(attempt / "started.json", identity)
    try:
        result = sample()
        image = result.pop("image")
        if image.shape != (512, 512, 3) or not np.isfinite(image).all():
            np.save(attempt / "invalid-image.npy", image, allow_pickle=False)
            raise ValueError("invalid output pixels")
        png = attempt / "image.png"
        save_image(image, png)
        check_png(png)
        record = {**identity, **result, "png_sha256": sha(png)}
        check_record(record, identity)
        write_json(attempt / "record.pending", record)
        os.link(attempt / "record.pending", attempt / "record.json")
    except BaseException:
        (attempt / "failure.txt").write_text(traceback.format_exc() + "\n" + repr(log.get("steps", [])))
        raise


def worker_run(worker, plans, noise):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != str(worker) or torch.cuda.device_count() != 1:
        raise RuntimeError("bind the matching single CUDA device to each worker")
    device = torch.device("cuda:0")
    OUT.mkdir(exist_ok=True)
    with (OUT / f"worker-{worker}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        pipe = load_pipe(load_original_pipeline_class(), device)
        backbone = make_backbone(device)
        log = {}
        attach_grad_probe(pipe, log)
        source = sha(Path(__file__))
        current = None
        for subject, target, strength, seeds in grid(worker):
            plan = plans[subject]
            if current != subject:
                readout = load_readout(checkpoint_file(subject), plan["width"], device)
                current = subject
            idx = torch.tensor(plan["columns"][target], device=device)
            pipe.brain_tweak = make_brain_tweak(backbone, readout, idx, log)
            for seed in tqdm(seeds, desc=f"{subject} {target} γ={strength}"):
                latents = initial_latents(seed, torch.float16, "cpu")
                digest = latent_sha256(latents)
                if digest != noise[seed]:
                    raise ValueError(f"mismatched initial noise: {seed}")
                identity = dict(subject=subject, target=target, seed=seed, clip_guidance_scale=strength,
                                latent_sha256=digest, protocol_commit=PROTOCOL, worker_sha256=source,
                                checkpoint_sha256=plan["checkpoint_sha256"])
                folder = OUT / f"gamma{strength}" / subject / target / f"{seed:04d}"
                run_candidate(folder, identity, lambda: generate(pipe, log, 50, strength, seed, device,
                              latents.to(device), f"{target} {seed}"), log)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", type=int, choices=(0, 1), help="run this shard after author approval")
    args = parser.parse_args()
    plans, noise = preflight()
    print("Verified 1,250 archived PNG/record pairs and 1,000 initial latents.", flush=True)
    for worker in range(2):
        print(f"Worker {worker}: {sum(len(seeds) for *_, seeds in grid(worker)):,} new keys", flush=True)
    if args.worker is not None:
        worker_run(args.worker, plans, noise)
