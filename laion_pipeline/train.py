"""Train the original higher-visual linear encoder on sub-01.

The frozen backbone is OpenCLIP ViT-B/16. The trained module is
``downproject_CLIP_split_linear.forward_higher``. Loss is MSE and the
optimizer is AdamW with the original learning rate, decay, and weight decay.
The 10-epoch run uses the first steps of the original 100-epoch decay.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import logging
import random
import sys
from pathlib import Path
from laion_pipeline.axon_paths import PROJECT as AXON_PROJECT

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from laion_pipeline.dataset import (
    ORIGINAL_CODE,
    READOUT_KEY,
    HigherVisualDataset,
    build_higher_readout,
    voxel_mse,
)
from laion_pipeline.metrics import summarize_r2, voxel_r2
from laion_pipeline.preprocess import ReplicationArrays

RUNS = (AXON_PROJECT / "runs")
CACHE_DIR = (AXON_PROJECT / "cache")

LR_INIT = 3e-4
LR_DECAY = 0.5
WEIGHT_DECAY = 2e-2
BATCH_SIZE = 64
DECAY_EPOCHS = 100
SEED = 0
SHUFFLE_SEED = 1


def shuffle_shift(image: torch.Tensor, extent: int = 4) -> torch.Tensor:
    """The shift used in ``BrainDiVE_original/encoder_trainer.py``."""
    offset_x = random.randint(-extent, extent)
    offset_y = random.randint(-extent, extent)
    height, width = image.shape[-2:]
    cropped = image[
        :,
        :,
        max(0, offset_x):min(height, height + offset_x),
        max(0, offset_y):min(width, width + offset_y),
    ]
    return torch.nn.functional.pad(
        cropped,
        (max(0, -offset_y), max(0, offset_y), max(0, -offset_x), max(0, offset_x)),
        mode="replicate",
    )


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def learning_rate(epoch: int, decay_epochs: int) -> float:
    return LR_INIT * (LR_DECAY ** (epoch / decay_epochs))


def make_backbone(device: torch.device):
    if str(ORIGINAL_CODE) not in sys.path:
        sys.path.append(str(ORIGINAL_CODE))
    import encoder_model_vit as model_vit

    backbone = model_vit.feature_extractor_vit([3, 5])
    backbone.to(device)
    backbone.eval()
    for parameter in backbone.parameters():
        parameter.requires_grad = False
    return backbone


def embedding_of(backbone, image: torch.Tensor) -> torch.Tensor:
    features = backbone(image)
    embedding = features[1].float()
    if embedding.shape[-1] != 512:
        raise RuntimeError(f"expected a 512-d CLIP embedding, got {tuple(embedding.shape)}")
    return embedding


@torch.no_grad()
def predict(readout, backbone, loader, device) -> tuple[np.ndarray, np.ndarray]:
    readout.eval()
    predicted = []
    observed = []
    for batch in loader:
        image = batch["image"].to(device, non_blocking=True)
        with torch.autocast("cuda"):
            embedding = embedding_of(backbone, image)
        predicted.append(readout.forward_higher(
            embedding, embedding, embedding, [READOUT_KEY],
        ).float().cpu())
        observed.append(batch["beta"])
    return torch.cat(predicted).numpy(), torch.cat(observed).numpy()


def evaluate(readout, backbone, loader, device) -> tuple[dict, np.ndarray]:
    predicted, observed = predict(readout, backbone, loader, device)
    scores = voxel_r2(predicted, observed)
    return summarize_r2(scores), scores


def train_one(readout, backbone, loader, test_loader, device, epochs, decay_epochs, run_dir, log):
    readout.train(True)
    decay = [parameter for name, parameter in readout.named_parameters() if "higher" in name]
    other = [parameter for name, parameter in readout.named_parameters() if "higher" not in name]
    groups = []
    if decay:
        groups.append({"params": decay, "lr": LR_INIT, "weight_decay": WEIGHT_DECAY})
    if other:
        groups.append({"params": other, "lr": LR_INIT, "weight_decay": 1.5e-2})
    optimizer = torch.optim.AdamW(groups, lr=LR_INIT, weight_decay=WEIGHT_DECAY)
    loss_fn = voxel_mse()
    history = []
    last_scores = None
    for epoch in range(1, epochs + 1):
        lr = learning_rate(epoch, decay_epochs)
        for group in optimizer.param_groups:
            group["lr"] = lr
        readout.train(True)
        total = 0.0
        seen = 0
        progress = tqdm(loader, desc=f"epoch {epoch}/{epochs}", dynamic_ncols=True, file=sys.stderr)
        for batch in progress:
            image = batch["image"].to(device, non_blocking=True)
            beta = batch["beta"].to(device, non_blocking=True)
            image = shuffle_shift(image) + torch.randn_like(image) * 0.05
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda"):
                with torch.no_grad():
                    embedding = embedding_of(backbone, image)
            predicted = readout.forward_higher(embedding, embedding, embedding, [READOUT_KEY])
            loss = loss_fn(predicted, beta)
            loss.backward()
            optimizer.step()
            total += float(loss.detach()) * image.shape[0]
            seen += image.shape[0]
            progress.set_postfix(loss=f"{total / seen:.4f}", lr=f"{lr:.3e}", epoch=epoch)
        summary, last_scores = evaluate(readout, backbone, test_loader, device)
        row = {"epoch": epoch, "train_loss": total / seen, "lr": lr, **summary}
        history.append(row)
        message = (
            f"epoch {epoch}/{epochs} loss {row['train_loss']:.4f} "
            f"mean R2 {summary['mean_r2']:.4f} median R2 {summary['median_r2']:.4f}"
        )
        log.info(message)
        print(message, file=sys.stderr, flush=True)
        if epoch == 1 or epoch == epochs or epoch % 5 == 0:
            torch.save({"network": readout.state_dict()}, run_dir / f"{epoch:05d}.chkpt")
    np.save(run_dir / "voxel_r2.npy", last_scores)
    return history


def cache_path(subject_id: str) -> Path:
    return CACHE_DIR / f"{subject_id}_replication_higher.npz"


def _write_metrics(run_root: Path, config: dict, name: str, history: list) -> dict:
    path = run_root / "metrics.json"
    with open(run_root / ".metrics.lock", "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        results = json.loads(path.read_text()) if path.exists() else {"config": config, "models": {}}
        results["config"] = config
        results["models"][name] = {"history": history, "test_r2": history[-1]}
        if "real" in results["models"] and "shuffle" in results["models"]:
            real = results["models"]["real"]["test_r2"]
            control = results["models"]["shuffle"]["test_r2"]
            results["real_beats_shuffle"] = (
                real["mean_r2"] > control["mean_r2"] and real["median_r2"] > control["median_r2"]
            )
            results["checkpoint"] = "Epoch 100 is pre-specified. Test R2 is not used to choose it."
        path.write_text(json.dumps(results, indent=2))
        fcntl.flock(lock, fcntl.LOCK_UN)
    return results


def run(tag: str, epochs: int, decay_epochs: int, models: tuple[str, ...], subject_id: str = "sub-01") -> dict:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available in the braindive environment")
    device = torch.device("cuda:0")
    torch.backends.cudnn.benchmark = True
    run_root = RUNS / subject_id / tag
    run_root.mkdir(parents=True, exist_ok=True)
    log_name = "train.log" if len(models) > 1 else f"train_{models[0]}.log"
    logging.basicConfig(
        filename=run_root / log_name,
        level=logging.INFO,
        format="%(asctime)s %(message)s",
        force=True,
    )
    log = logging.getLogger(f"train.{subject_id}.{'-'.join(models)}")
    cached = cache_path(subject_id)
    if not cached.exists():
        raise RuntimeError(f"missing {cached}; build the replication cache before training")
    arrays = ReplicationArrays.load(cached)
    if arrays.subject_id != subject_id:
        raise RuntimeError(f"cache subject {arrays.subject_id} != {subject_id}")
    if arrays.train_beta.shape[0] != 4712 or arrays.test_beta.shape[0] != 641:
        raise RuntimeError(f"unexpected image counts {arrays.train_beta.shape} {arrays.test_beta.shape}")
    if arrays.train_beta.shape[1] != arrays.n_higher_voxels or arrays.test_beta.shape[1] != arrays.n_higher_voxels:
        raise RuntimeError("beta width does not match this subject's higher-visual mask")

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
    permutation = np.random.RandomState(SHUFFLE_SEED).permutation(len(train_data))
    if np.array_equal(permutation, np.arange(len(train_data))):
        raise RuntimeError("shuffle permutation left the training pairs unchanged")
    shuffled = HigherVisualDataset(
        arrays, "train", augment=True, beta_order=permutation, resized=train_data.resized,
    )

    config = {
        "subject": subject_id,
        "checkpoint_rule": "Epoch 100 is pre-specified. The shared LAION test scores are not used to select it.",
        "tag": tag,
        "seed": SEED,
        "shuffle_seed": SHUFFLE_SEED,
        "epochs": epochs,
        "decay_epochs": decay_epochs,
        "batch_size": BATCH_SIZE,
        "lr_init": LR_INIT,
        "lr_decay": LR_DECAY,
        "weight_decay_higher": WEIGHT_DECAY,
        "optimizer": "AdamW",
        "loss": "MSE",
        "backbone": "vit_base_patch16_clip_224.laion2b",
        "readout": "downproject_CLIP_split_linear.forward_higher",
        "n_train": int(len(train_data)),
        "n_test": int(len(test_data)),
        "n_voxels": int(arrays.n_higher_voxels),
        "augmentation": "brightness 0.95-1.05, shift ±4, gaussian noise 0.05 on normalized pixels",
        "r2": "squared Pearson correlation across test images",
        "cudnn_benchmark": True,
        "device": torch.cuda.get_device_name(device),
        "note": (
            "Learning-rate decay uses the original 100-epoch horizon. "
            "A shorter run takes the early steps of that schedule. "
            "The shuffle control permutes training betas only and is scored on the true test pairs."
        ),
    }
    with open(run_root / ".metrics.lock", "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        (run_root / "config.json").write_text(json.dumps(config, indent=2))
        fcntl.flock(lock, fcntl.LOCK_UN)
    log.info("config %s", json.dumps(config))

    print("loading OpenCLIP ViT-B/16", file=sys.stderr, flush=True)
    backbone = make_backbone(device)
    test_loader = DataLoader(test_data, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    available = {"real": train_data, "shuffle": shuffled}
    unknown = set(models) - set(available)
    if unknown or not models:
        raise ValueError(f"models must be chosen from {sorted(available)}")
    results = {"config": config, "models": {}}
    for name in models:
        print(f"training {name}", file=sys.stderr, flush=True)
        set_seed(SEED)
        readout = build_higher_readout(arrays.n_higher_voxels, trainable=True).to(device)
        model_dir = run_root / name
        model_dir.mkdir(parents=True, exist_ok=True)
        loader = DataLoader(available[name], batch_size=BATCH_SIZE, shuffle=True, num_workers=0, drop_last=False)
        history = train_one(
            readout, backbone, loader, test_loader, device, epochs, decay_epochs, model_dir, log,
        )
        results = _write_metrics(run_root, config, name, history)
    log.info("finished %s", json.dumps({k: v.get("test_r2") for k, v in results["models"].items()}))
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--decay-epochs", type=int, default=DECAY_EPOCHS)
    parser.add_argument("--tag", default="smoke10")
    parser.add_argument("--models", default="real,shuffle")
    parser.add_argument("--subject", default="sub-01")
    args = parser.parse_args()
    models = tuple(part.strip() for part in args.models.split(",") if part.strip())
    run(args.tag, args.epochs, args.decay_epochs, models, args.subject)


if __name__ == "__main__":
    main()
