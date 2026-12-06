"""Run the four remaining official split grids and summarize the fixed epoch."""

import argparse
import fcntl
import json
import math
import os
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

import laion_fmri
import numpy as np
import pandas as pd
from laion_fmri.splits import list_splits

from laion_pipeline.generalize import generalization_cache, generalization_dir
from laion_pipeline.masks import higher_visual_mask
from laion_pipeline.preprocess import MIN_TRAIN_TRIALS, official_image_sets
from laion_pipeline.train import RUNS

SUBJECTS = ("sub-01", "sub-03", "sub-05", "sub-06", "sub-07")
SPLITS = (*[f"random_{i}" for i in range(5)], *[f"cluster_k5_{i}" for i in range(5)], "tau", "ood")
METRICS = ("pearson_r2", "ols_r2")


def completed(job):
    name, split = job["subject"], job["split"]
    root = generalization_dir(name, split)
    data = json.loads((root / "metrics.json").read_text())
    config = data["config"]
    expected = dict(subject=name, pool=name, split=split, protocol="generalization", epochs=100,
                    n_train=job["n_train"], n_test=job["n_test"])
    if (any(config[k] != v for k, v in expected.items()) or data["used_to_select_checkpoint"] is not False
        or [r["epoch"] for r in data["history"]] != list(range(1, 101))):
        raise ValueError(f"invalid epoch-100 result: {root}")
    checkpoint = root / "real/00100.chkpt"
    if Path(data["checkpoint"]) != checkpoint or checkpoint.stat().st_size == 0:
        raise ValueError(f"invalid checkpoint: {root}")
    scores = [data["epoch100_pearson_r2"]["mean_r2"], data["epoch100_ols_r2"]["mean_ols_r2"]]
    for fn, value in zip(("voxel_r2.npy", "voxel_ols_r2.npy"), scores):
        voxels = np.load(root / "real" / fn)
        if voxels.shape != (config["n_voxels"],) or not math.isclose(
            voxels[np.isfinite(voxels)].mean(), value, abs_tol=1e-6
        ):
            raise ValueError(f"inconsistent {fn}: {root}")
    return dict(zip(METRICS, scores))


def prepare(directory):
    jobs, storage = [], 0
    for index, name in enumerate(SUBJECTS):
        sub = laion_fmri.load_subject(name)
        trials = sub.metadata
        shown = set(trials.image_name)
        width = int(higher_visual_mask(sub).sum())
        if set(list_splits(name)) != set(SPLITS):
            raise ValueError(f"{name}: unexpected official splits")
        folds = {}
        for split in SPLITS:
            train, test = official_image_sets(split, name)
            if not (train | test) <= shown or trials.image_name.isin(train).groupby(trials.session).sum().min() < MIN_TRAIN_TRIALS:
                raise ValueError(f"{name}/{split}: missing images or insufficient training trials")
            group = split.rsplit("_", 1)[0]
            if group in ("random", "cluster_k5"):
                folds.setdefault(group, []).append((train, test))
            job = dict(subject=name, split=split, gpu=(index - 1) % 2 if index else None,
                       n_train=len(train), n_test=len(test), overlap=len(train & test))
            root = generalization_dir(name, split)
            if root.exists() or index == 0:
                try:
                    completed(job)
                    job["initial"] = "complete"
                except (OSError, ValueError, KeyError) as exc:
                    if not index:
                        raise
                    job.update(initial="existing_incomplete", reason=str(exc))
            else:
                job["initial"] = "queued"
                storage += 21 * (width * 513 * 4 + 8192)
                if not generalization_cache(name, split).exists():
                    storage += (len(train) + len(test)) * (width * 4 + 512)
            jobs.append(job)
        for group, pairs in folds.items():
            pool = set.union(*(b for _, b in pairs))
            if sum(len(b) for _, b in pairs) != len(pool) or any(a | b != pool for a, b in pairs):
                raise ValueError(f"{name}/{group}: folds do not partition the same pool")
    free = shutil.disk_usage(RUNS).free
    if free < 1.2 * storage:
        raise OSError(f"insufficient disk space: {free} free, {storage} estimated bytes")
    directory.mkdir(parents=True, exist_ok=False)
    (directory / "plan.json").write_text(json.dumps(dict(jobs=jobs, estimated_bytes=storage, free_bytes=free), indent=2))
    print(f"{len(jobs)-12} jobs; estimate {storage/2**30:.1f} GiB; free {free/2**30:.1f} GiB")


def summarize(jobs, directory):
    rows, missing = [], []
    for job in jobs:
        name, split = job["subject"], job["split"]
        try:
            scores = completed(job)
            rows.append(dict(subject=name, split=split, family=split.rsplit("_", 1)[0],
                             n_train=job["n_train"], n_test=job["n_test"], **scores))
        except (OSError, ValueError, KeyError) as exc:
            missing.append(f"{name}/{split}: {exc}")
    with TemporaryDirectory(dir=directory) as tmp:
        out = Path(tmp) / "report"
        out.mkdir()
        table = pd.DataFrame(rows)
        table.to_csv(out / "folds.csv", index=False)
        summary = []
        for (name, group), frame in table.groupby(["subject", "family"]):
            if len(frame) == (5 if group in ("random", "cluster_k5") else 1):
                summary.append(dict(subject=name, family=group, n_folds=len(frame),
                                    **frame[list(METRICS)].mean().to_dict()))
        subjects = pd.DataFrame(summary)
        subjects.to_csv(out / "subjects.csv", index=False)
        lines = ["# Official generalization, epoch 100", "",
                 "Voxel means per split, equal fold means within subject, equal subject means across subjects.",
                 "Pearson r² squares the correlation; OLS R² uses 1 − SSE/SST without refitting predictions.", ""]
        if missing:
            lines += ["Incomplete splits", "", *missing]
        else:
            means = subjects.groupby("family")[list(METRICS)].mean()
            means.to_csv(out / "group.csv")
            for metric in METRICS:
                pivot = subjects.pivot(index="subject", columns="family", values=metric)
                pivot.loc["Mean"] = means[metric]
                lines += [f"## {metric}", "", "```", pivot.round(4).to_string(), "```", ""]
                for group in ("tau", "cluster_k5", "ood"):
                    delta = (pivot[group] - pivot.random).iloc[:-1]
                    lines.append(f"{group} minus random: mean {delta.mean():+.4f}, higher in {(delta > 0).sum()}/5.")
                lines.append("")
        (out / "summary.md").write_text("\n".join(lines) + "\n")
        out.rename(directory / "report")


def worker(directory, gpu):
    jobs = json.loads((directory / "plan.json").read_text())["jobs"]
    env = os.environ.copy()
    if "SLURM_JOB_ID" in env:
        if len(env.get("CUDA_VISIBLE_DEVICES", "").split(",")) != 1 or not env.get("CUDA_VISIBLE_DEVICES"):
            raise RuntimeError("Request exactly one Slurm GPU per worker")
    else:
        env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    with (directory / f"gpu{gpu}.jsonl").open("x", buffering=1) as journal:
        def record(job, status, **extra):
            print(json.dumps(dict(time=datetime.now(timezone.utc).isoformat(), subject=job["subject"],
                                  split=job["split"], status=status, **extra)), file=journal)
        for job in jobs:
            if job["gpu"] != gpu:
                continue
            name, split = job["subject"], job["split"]
            log = directory / f"{name}_{split}.log"
            try:
                if generalization_dir(name, split).exists():
                    completed(job)
                    record(job, "skipped_complete")
                    continue
                record(job, "running", log=log.name)
                cmd = [sys.executable, "-Bu", "-m", "laion_pipeline.generalize", "--subject", name, "--split", split]
                with subprocess.Popen(["tee", "-a", str(log)], stdin=subprocess.PIPE) as tee:
                    status = subprocess.run(cmd, env=env, stdout=tee.stdin, stderr=subprocess.STDOUT).returncode
                    tee.stdin.close()
                    if tee.wait():
                        raise OSError(f"could not write {log}")
                if status:
                    with log.open("rb") as f:
                        f.seek(max(0, log.stat().st_size - 4096))
                        tail = f.read().decode(errors="replace").splitlines()
                    raise RuntimeError(f"exit {status}: {tail[-1] if tail else 'empty log'}")
                completed(job)
                record(job, "complete")
            except (OSError, ValueError, KeyError, RuntimeError) as exc:
                record(job, "failed", reason=str(exc), log=log.name if log.exists() else None)
    with (directory / ".report.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        (directory / f"gpu{gpu}.done").touch(exist_ok=False)
        if (directory / f"gpu{1-gpu}.done").exists():
            summarize(jobs, directory)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("prepare", "worker"))
    parser.add_argument("directory", type=Path)
    parser.add_argument("--gpu", type=int, choices=(0, 1))
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args.directory)
    elif args.gpu is None:
        parser.error("worker requires --gpu")
    else:
        worker(args.directory, args.gpu)
