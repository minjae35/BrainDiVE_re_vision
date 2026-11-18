"""Train the epoch-100 encoder on one official generalization split.

The architecture, loss, and optimizer match the replication run. Test
images are scored after each epoch and are not used to choose the
checkpoint or the session z-score.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
import torch
from laion_fmri.splits import list_splits
from torch.utils.data import DataLoader

from laion_pipeline.dataset import HigherVisualDataset, build_higher_readout
from laion_pipeline.metrics import summarize_r2, voxel_ols_r2
from laion_pipeline.preprocess import ReplicationArrays, build_generalization_arrays, official_image_sets
from laion_pipeline.train import (
    BATCH_SIZE,
    CACHE_DIR,
    DECAY_EPOCHS,
    RUNS,
    SEED,
    cache_path,
    evaluate,
    make_backbone,
    predict,
    set_seed,
    train_one,
)


def generalization_cache(subject_id: str, split_name: str) -> Path:
    return CACHE_DIR / f"{subject_id}_generalization_{split_name}.npz"


def generalization_dir(subject_id: str, split_name: str) -> Path:
    return RUNS / subject_id / "generalization" / split_name


def _load_or_build(subject_id: str, split_name: str) -> ReplicationArrays:
    path = generalization_cache(subject_id, split_name)
    if path.resolve() == cache_path(subject_id).resolve():
        raise RuntimeError("generalization cache points at the replication cache")
    if path.exists():
        arrays = ReplicationArrays.load(path)
        train, test = official_image_sets(split_name, subject_id)
        if set(arrays.train_image) != train or set(arrays.test_image) != test:
            raise RuntimeError(f"cached images do not match {split_name}")
    else:
        import laion_fmri

        arrays = build_generalization_arrays(laion_fmri.load_subject(subject_id), split_name)
        path.parent.mkdir(parents=True, exist_ok=True)
        arrays.save_new(path)
    if arrays.subject_id != subject_id:
        raise RuntimeError(f"cache subject {arrays.subject_id} != {subject_id}")
    if set(arrays.train_image) & set(arrays.test_image):
        raise RuntimeError("cached train and test images overlap")
    return arrays


def run(subject_id: str, split_name: str, epochs: int) -> dict:
    if split_name not in list_splits(subject_id):
        raise ValueError(f"unknown official split {split_name!r} for {subject_id}")
    if epochs != 100:
        raise ValueError("generalization uses the pre-specified epoch 100 checkpoint")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available in the braindive environment")
    device = torch.device("cuda:0")
    torch.backends.cudnn.benchmark = True
    run_root = generalization_dir(subject_id, split_name)
    run_root.mkdir(parents=True, exist_ok=False)
    run_dir = run_root / "real"
    run_dir.mkdir()
    logging.basicConfig(
        filename=run_root / "train.log",
        level=logging.INFO,
        format="%(asctime)s %(message)s",
        force=True,
    )
    log = logging.getLogger(f"generalize.{subject_id}.{split_name}")
    arrays = _load_or_build(subject_id, split_name)

    import laion_fmri
    from laion_fmri.stimuli import load_stimuli

    subject = laion_fmri.load_subject(subject_id)
    stimuli = load_stimuli(subject._data_dir)
    set_seed(SEED)
    train_data = HigherVisualDataset(arrays, "train", stimuli, augment=True)
    print("caching resized training and test images", file=sys.stderr, flush=True)
    train_data.preload()
    test_data = HigherVisualDataset(arrays, "test", stimuli, augment=False)
    test_data.preload()
    config = {
        "protocol": "generalization",
        "subject": subject_id,
        "split": split_name,
        "pool": subject_id,
        "seed": SEED,
        "epochs": epochs,
        "decay_epochs": DECAY_EPOCHS,
        "batch_size": BATCH_SIZE,
        "lr_init": 3e-4,
        "lr_decay": 0.5,
        "weight_decay_higher": 2e-2,
        "optimizer": "AdamW",
        "loss": "MSE",
        "backbone": "vit_base_patch16_clip_224.laion2b",
        "readout": "downproject_CLIP_split_linear.forward_higher",
        "n_train": int(len(train_data)),
        "n_test": int(len(test_data)),
        "n_voxels": int(arrays.n_higher_voxels),
        "zscore": "session mean and sd from training-split trials only",
        "checkpoint_rule": "Epoch 100 is pre-specified. Test scores do not select it.",
        "r2": "squared Pearson correlation across test images",
        "ols_r2": "coefficient of determination without refitting scale",
        "device": torch.cuda.get_device_name(device),
    }
    (run_root / "config.json").write_text(json.dumps(config, indent=2))
    print("loading OpenCLIP ViT-B/16", file=sys.stderr, flush=True)
    backbone = make_backbone(device)
    train_loader = DataLoader(train_data, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    test_loader = DataLoader(test_data, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    set_seed(SEED)
    readout = build_higher_readout(arrays.n_higher_voxels, trainable=True).to(device)
    history = train_one(
        readout, backbone, train_loader, test_loader, device, epochs, DECAY_EPOCHS, run_dir, log,
    )
    summary, scores = evaluate(readout, backbone, test_loader, device)
    if abs(summary["mean_r2"] - history[-1]["mean_r2"]) > 1e-6:
        raise RuntimeError("epoch-100 Pearson r² does not match the saved evaluation")
    predicted, observed = predict(readout, backbone, test_loader, device)
    ols = summarize_r2(voxel_ols_r2(predicted, observed))
    np.save(run_dir / "voxel_ols_r2.npy", voxel_ols_r2(predicted, observed))
    best = max(history, key=lambda row: row["mean_r2"])
    results = {
        "config": config,
        "checkpoint": str(run_dir / f"{epochs:05d}.chkpt"),
        "used_to_select_checkpoint": False,
        "epoch100_pearson_r2": summary,
        "epoch100_ols_r2": {
            "mean_ols_r2": ols["mean_r2"],
            "median_ols_r2": ols["median_r2"],
            "n_finite": ols["n_finite"],
            "n_voxels": ols["n_voxels"],
        },
        "monitored_max_pearson_r2": {
            "epoch": best["epoch"],
            "mean_r2": best["mean_r2"],
            "used_to_select_checkpoint": False,
        },
        "history": history,
    }
    kept = np.load(run_dir / "voxel_r2.npy")
    if not np.allclose(kept, scores, equal_nan=True, rtol=1e-5, atol=1e-5):
        raise RuntimeError("saved Pearson r² does not match the epoch-100 readout")
    (run_root / "metrics.json").write_text(json.dumps(results, indent=2))
    print(json.dumps({
        "split": split_name,
        "pearson": summary,
        "ols": results["epoch100_ols_r2"],
    }, indent=2))
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--subject", default="sub-01")
    parser.add_argument("--split", required=True)
    parser.add_argument("--epochs", type=int, default=100)
    args = parser.parse_args()
    run(args.subject, args.split, args.epochs)


if __name__ == "__main__":
    main()
