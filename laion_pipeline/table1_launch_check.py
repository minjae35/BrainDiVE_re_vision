"""Exercise each frozen worker's first planned key, then replay it in a fresh process."""

import argparse
import json
from unittest.mock import patch

from laion_pipeline import table1_generation as run

def first_job(worker):
    subject, target, strength, seeds = next(run.grid(worker))
    return subject, target, strength, seeds[:1]


def fingerprint(folder):
    paths = list(folder.glob("attempt-*"))
    if len(paths) != 1:
        raise RuntimeError(f"expected one first-job attempt in {folder}")
    return {p.relative_to(folder).as_posix(): (run.sha(p), p.stat().st_mtime_ns)
            for p in paths[0].iterdir() if p.is_file()}


def main(worker, replay):
    job = first_job(worker)
    subject, target, strength, seeds = job
    folder = run.OUT / f"gamma{strength}" / subject / target / f"{seeds[0]:04d}"
    plans, noise = run.preflight()
    before = fingerprint(folder) if replay else None
    with patch.object(run, "grid", return_value=[job]):
        if replay:
            with patch.object(run, "generate", side_effect=RuntimeError("unexpected resampling on resume")):
                run.worker_run(worker, plans, noise)
        else:
            run.worker_run(worker, plans, noise)
    after = fingerprint(folder)
    if replay and before != after:
        raise RuntimeError(f"resume modified {folder}")
    record, = folder.glob("attempt-*/record.json")
    r = json.loads(record.read_text())
    print(json.dumps(dict(worker=worker, replay=replay, subject=subject, target=target, seed=r["seed"],
                          latent=r["latent_sha256"], png=r["png_sha256"], record=run.sha(record),
                          elapsed_sec=r["elapsed_sec"], steps=len(r["trace"])), indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", type=int, choices=(0, 1), required=True)
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    main(args.worker, args.replay)
