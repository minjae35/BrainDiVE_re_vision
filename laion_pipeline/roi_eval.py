"""Score the pre-specified epoch-100 readout on sub-01 ROIs.

The shared LAION 641 were scored after every training epoch. Those scores
describe the run. They are not used to pick a checkpoint. Epoch 100 is the
training length fixed before the run.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from laion_pipeline.axon_paths import PROJECT as AXON_PROJECT

import numpy as np
import torch
from torch.utils.data import DataLoader

from laion_pipeline.dataset import READOUT_KEY, HigherVisualDataset, build_higher_readout
from laion_pipeline.masks import MASK_SOURCE, higher_visual_mask
from laion_pipeline.metrics import voxel_correlation, voxel_ols_r2, voxel_r2
from laion_pipeline.preprocess import ReplicationArrays, training_validation_split
from laion_pipeline.rois import REPORT_ROIS, roi_placement
from laion_pipeline.train import embedding_of, make_backbone, predict

RUN = (AXON_PROJECT / "runs/sub-01/full100")
CACHE = (AXON_PROJECT / "cache/sub-01_replication_higher.npz")
CHECKPOINT = RUN / "real" / "00100.chkpt"


def _summary(values: np.ndarray) -> dict:
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        raise ValueError("score has no finite voxels")
    return {
        "n_voxels": int(values.size),
        "n_finite": int(finite.size),
        "mean": float(finite.mean()),
        "median": float(np.median(finite)),
    }


def load_epoch100(n_voxels: int, device: torch.device):
    readout = build_higher_readout(n_voxels, trainable=False).to(device)
    checkpoint = torch.load(CHECKPOINT, map_location=device, weights_only=False)
    if list(checkpoint) != ["network"]:
        raise RuntimeError(f"unexpected checkpoint keys {list(checkpoint)}")
    readout.load_state_dict(checkpoint["network"], strict=True)
    weight = readout.final_1_higher.weight
    if tuple(weight.shape) != (n_voxels, 512):
        raise RuntimeError(f"checkpoint width {tuple(weight.shape)} != {(n_voxels, 512)}")
    readout.eval()
    return readout


def input_grad_norm(readout, backbone, image: torch.Tensor) -> float:
    """Gradient of the mean prediction w.r.t. the CLIP-normalized image."""
    image = image.detach().requires_grad_(True)
    embedding = embedding_of(backbone, image)
    predicted = readout.forward_higher(embedding, embedding, embedding, [READOUT_KEY])
    grad, = torch.autograd.grad(predicted.mean(), image)
    return float(grad.detach().norm())


def score_roi(predicted: np.ndarray, observed: np.ndarray, indices: np.ndarray) -> dict:
    if indices.size == 0:
        return None
    pred = predicted[:, indices]
    obs = observed[:, indices]
    correlation = voxel_correlation(pred, obs)
    pearson = _summary(correlation)
    pearson["fraction_negative"] = float(np.mean(correlation[np.isfinite(correlation)] < 0))
    return {
        "pearson_r": pearson,
        "pearson_r2": _summary(voxel_r2(pred, obs)),
        "ols_r2": _summary(voxel_ols_r2(pred, obs)),
    }


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available")
    device = torch.device("cuda:0")
    arrays = ReplicationArrays.load(CACHE)
    recorded = json.loads((RUN / "metrics.json").read_text())
    history = recorded["models"]["real"]["history"]
    if history[-1]["epoch"] != 100:
        raise RuntimeError("metrics.json does not end at epoch 100")

    import laion_fmri
    from laion_fmri.stimuli import load_stimuli

    subject = laion_fmri.load_subject("sub-01")
    higher = higher_visual_mask(subject)
    general = subject.get_roi_mask("laiongeneral", mask_source=MASK_SOURCE)
    early = subject.get_roi_mask("EVC", mask_source=MASK_SOURCE)
    if int(higher.sum()) != arrays.train_beta.shape[1]:
        raise RuntimeError("higher-visual mask does not match the trained width")
    stimuli = load_stimuli(subject._data_dir)
    test_data = HigherVisualDataset(arrays, "test", stimuli, augment=False)
    print(f"resizing {len(test_data)} test images", file=sys.stderr, flush=True)
    test_data.preload()
    readout = load_epoch100(arrays.train_beta.shape[1], device)
    backbone = make_backbone(device)
    loader = DataLoader(test_data, batch_size=64, shuffle=False, num_workers=0)
    predicted, observed = predict(readout, backbone, loader, device)
    stored = np.load(RUN / "real" / "voxel_r2.npy")
    recomputed = voxel_r2(predicted, observed)
    if stored.shape != recomputed.shape:
        raise RuntimeError(f"stored R² shape {stored.shape} != recomputed {recomputed.shape}")
    max_abs = float(np.nanmax(np.abs(stored - recomputed)))

    sample = next(iter(loader))["image"][:1].to(device)
    grad_norm = input_grad_norm(readout, backbone, sample)

    fit_idx, val_idx = training_validation_split(arrays.train_image, fraction=0.1, seed=0)
    fit_names = set(arrays.train_image[fit_idx])
    val_names = set(arrays.train_image[val_idx])
    if fit_names & val_names or val_names & set(arrays.test_image):
        raise RuntimeError("validation split overlaps fit or test images")
    split_path = RUN / "validation_split.json"
    if not split_path.exists():
        split_path.write_text(json.dumps({
            "source": "sub-01 unique training images only",
            "fraction": 0.1,
            "seed": 0,
            "n_fit": int(len(fit_idx)),
            "n_validation": int(len(val_idx)),
            "fit_image": arrays.train_image[fit_idx].tolist(),
            "validation_image": arrays.train_image[val_idx].tolist(),
            "used_to_select_checkpoint": False,
        }, indent=2))

    rois = []
    for name in REPORT_ROIS:
        roi = subject.get_roi_mask(name, mask_source=MASK_SOURCE)
        mapped = roi_placement(higher, general, early, roi)
        scores = score_roi(predicted, observed, mapped["indices"])
        row = {
            "roi": name,
            "n_roi": mapped["n_roi"],
            "n_in_encoder": mapped["n_in_encoder"],
            "n_outside_encoder": mapped["n_outside_encoder"],
            "n_in_evc": mapped["n_in_evc"],
            "n_outside_laiongeneral": mapped["n_outside_laiongeneral"],
        }
        if scores is None:
            row["scores"] = None
        else:
            row.update(scores)
        rois.append(row)
        if scores is None:
            print(f"{name} has no voxels in the encoder", file=sys.stderr)
            continue
        print(
            f"{name:6} n {mapped['n_in_encoder']:4d}/{mapped['n_roi']:4d} "
            f"r {scores['pearson_r']['mean']:.3f} "
            f"r2 {scores['pearson_r2']['mean']:.3f} "
            f"ols {scores['ols_r2']['mean']:.3f}",
            file=sys.stderr,
            flush=True,
        )

    result = {
        "checkpoint": str(CHECKPOINT),
        "reported_epoch": 100,
        "selection": (
            "Epoch 100 is the pre-specified training length. "
            "The shared LAION 641 were scored every epoch, so they are not a validation set "
            "and were not used to choose this checkpoint."
        ),
        "recorded_epoch100": history[-1],
        "recomputed_pearson_r2_max_abs_diff": max_abs,
        "input_grad_norm": grad_norm,
        "monitored_curve": {
            "mean_pearson_r2_epoch_60": history[59]["mean_r2"],
            "mean_pearson_r2_epoch_100": history[99]["mean_r2"],
            "train_loss_epoch_60": history[59]["train_loss"],
            "train_loss_epoch_100": history[99]["train_loss"],
            "highest_monitored_mean_r2": max(row["mean_r2"] for row in history),
            "epoch_of_highest_monitored_mean_r2": max(history, key=lambda row: row["mean_r2"])["epoch"],
        },
        "validation_split": {
            "fraction": 0.1,
            "seed": 0,
            "n_fit": int(len(fit_idx)),
            "n_validation": int(len(val_idx)),
            "used_to_select_checkpoint": False,
        },
        "rois": rois,
    }
    out = RUN / "roi_epoch100.json"
    out.write_text(json.dumps(result, indent=2))
    print(f"wrote {out}", file=sys.stderr)
    print(f"checkpoint reload max |dr2| {max_abs:.3e} input grad {grad_norm:.3e}", file=sys.stderr)


if __name__ == "__main__":
    main()
