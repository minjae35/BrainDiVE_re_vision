"""Image-beta pairs for the original higher-visual linear encoder.

Images use the same OpenAI CLIP normalization as
``BrainDiVE_original/encoder_dataloader.py``. The readout is
``downproject_CLIP_split_linear.forward_higher`` and the loss is MSE.
Training lives in ``laion_pipeline.train``.
"""

from __future__ import annotations

import random
import sys
from pathlib import Path
from laion_pipeline.axon_paths import ORIGINAL as AXON_ORIGINAL

import numpy as np
import torch
from skimage.transform import resize
from tqdm import tqdm

from laion_pipeline.preprocess import ReplicationArrays, build_replication_arrays

ORIGINAL_CODE = AXON_ORIGINAL
CLIP_MEAN = np.array((0.48145466, 0.4578275, 0.40821073), dtype=np.float32)[:, None, None]
CLIP_STD = np.array((0.26862954, 0.26130258, 0.27577711), dtype=np.float32)[:, None, None]
READOUT_KEY = "1"


def _resized_chw(image_uint8: np.ndarray) -> np.ndarray:
    if image_uint8.ndim != 3 or image_uint8.shape[2] != 3:
        raise ValueError(f"expected HxWx3, got {image_uint8.shape}")
    resized = resize(image_uint8, (224, 224), preserve_range=True)
    return resized.astype(np.float32).transpose(2, 0, 1)


def clip_normalize(image_uint8: np.ndarray, augment: bool = False) -> np.ndarray:
    """Resize to 224 and apply the original encoder normalization.

    Training uses the original brightness scale of 0.95–1.05 before CLIP
    normalization. Shift and pixel noise stay in the training loop, where
    the original code applies them.
    """
    scale = random.uniform(0.95, 1.05) if augment else 1.0
    scaled = _resized_chw(image_uint8) * (scale / 255.0)
    return (scaled - CLIP_MEAN) / CLIP_STD


def voxel_mse() -> torch.nn.MSELoss:
    """The original encoder objective. Unchanged."""
    return torch.nn.MSELoss()


def build_higher_readout(n_higher_voxels: int, trainable: bool = False) -> torch.nn.Module:
    """Original linear higher-visual head, sized for this subject's mask.

    The released ``forward`` calls layers that ``__init__`` never creates.
    The paper path is ``forward_higher``: L2-normalize the CLIP embedding,
    then a linear map to higher-visual voxels.
    """
    if str(ORIGINAL_CODE) not in sys.path:
        sys.path.append(str(ORIGINAL_CODE))
    # The released module eagerly imports timm even for the parameter-only readout.
    # On CPU-only installs use its verbatim class, regression-tested against the pinned source.
    from importlib.util import find_spec
    if find_spec("timm") is None:
        from laion_pipeline.historical_readout import downproject_CLIP_split_linear
    else:
        from encoder_model_vit import downproject_CLIP_split_linear

    readout = downproject_CLIP_split_linear(
        num_early_output={READOUT_KEY: 1},
        num_higher_output={READOUT_KEY: int(n_higher_voxels)},
    )
    readout.train(trainable)
    for parameter in readout.parameters():
        parameter.requires_grad = trainable
    return readout


class HigherVisualDataset(torch.utils.data.Dataset):
    """One repeat-averaged image and its higher-visual beta vector."""

    def __init__(
        self,
        arrays: ReplicationArrays,
        split: str,
        stimuli=None,
        augment: bool = False,
        beta_order=None,
        resized=None,
    ):
        if split not in ("train", "test"):
            raise ValueError("split must be 'train' or 'test'")
        self.split = split
        self.stimuli = stimuli
        self.augment = augment
        self.resized = resized
        if split == "train":
            self.image_name = arrays.train_image
            self.beta = arrays.train_beta
        else:
            self.image_name = arrays.test_image
            self.beta = arrays.test_beta
        if beta_order is not None:
            order = np.asarray(beta_order)
            if (order.ndim != 1 or order.dtype.kind not in "iu"
                    or not np.array_equal(np.sort(order), np.arange(len(self.beta)))):
                raise ValueError("beta_order must be a permutation of the training rows")
            self.beta = self.beta[order]
        if len(self.image_name) != len(self.beta):
            raise RuntimeError("image and beta counts differ")

    def preload(self) -> None:
        self.resized = [
            self._resized_chw(i)
            for i in tqdm(range(len(self)), desc=f"resize {self.split}", dynamic_ncols=True, file=sys.stderr)
        ]
        self.stimuli = None

    def __len__(self) -> int:
        return len(self.image_name)

    def _resized_chw(self, index: int) -> np.ndarray:
        if self.resized is not None:
            return self.resized[index]
        name = str(self.image_name[index])
        image = np.asarray(self.stimuli.images.get(name, as_displayed=True))
        return _resized_chw(image)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor | str]:
        name = str(self.image_name[index])
        scale = random.uniform(0.95, 1.05) if self.augment else 1.0
        normalized = (self._resized_chw(index) * (scale / 255.0) - CLIP_MEAN) / CLIP_STD
        beta = self.beta[index]
        if not np.isfinite(beta).all():
            raise RuntimeError(f"non-finite beta for {name}")
        return {
            "image_name": name,
            "image": torch.from_numpy(np.ascontiguousarray(normalized)),
            "beta": torch.from_numpy(np.ascontiguousarray(beta)),
        }


def load_replication_arrays(subject, sessions: list[str] | None = None) -> ReplicationArrays:
    return build_replication_arrays(subject, sessions)
