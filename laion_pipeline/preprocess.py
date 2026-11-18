"""Session z-scoring and repeat averaging for one subject.

TYPED betas are ridge-shrunk. They are not treated as raw percent signal
change and they are not divided by 300. Each session is z-scored per voxel.
The mean and standard deviation come only from trials whose image is in the
training set. Repeats are averaged after that, per image.
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd

from laion_pipeline.masks import MASK_SOURCE, higher_visual_mask

STD_EPS = 1e-6
MIN_TRAIN_TRIALS = 2


@dataclass
class SessionArrays:
    session: str
    image_name: np.ndarray
    split: np.ndarray
    betas: np.ndarray
    n_train_trials: int


def official_image_sets(split_name: str, pool: str) -> tuple[set[str], set[str]]:
    """Train and test image ids from one bundled re:vision split."""
    from laion_fmri.splits import get_train_test_ids, load_split

    train, test = get_train_test_ids(split_name, pool)
    train_set, test_set = set(train), set(test)
    if len(train_set) != len(train) or len(test_set) != len(test):
        raise RuntimeError(f"{split_name} lists the same image twice")
    if train_set & test_set:
        raise RuntimeError(f"{split_name} puts the same image in train and test")
    loaded = load_split(split_name, pool)
    if len(train_set) != loaded.n_train or len(test_set) != loaded.n_test:
        raise RuntimeError(f"{split_name} counts do not match its id lists")
    return train_set, test_set


def replication_image_sets(metadata: pd.DataFrame, subject_id: str) -> tuple[set[str], set[str]]:
    """Unique images for this subject, and the shared LAION images."""
    participant = metadata["participant"].fillna("").astype(str)
    unique = set(
        metadata.loc[
            (metadata["unique_or_shared"] == "unique")
            & participant.str.split(";").apply(lambda parts: subject_id in parts),
            "image_name",
        ].astype(str)
    )
    test = set(
        metadata.loc[
            (metadata["unique_or_shared"] == "shared") & (metadata["dataset"] == "LAION"),
            "image_name",
        ].astype(str)
    )
    overlap = unique & test
    if overlap:
        raise RuntimeError(f"{len(overlap)} images are in both replication splits")
    return unique, test


def training_validation_split(train_image, fraction: float = 0.1, seed: int = 0):
    """Hold out training images for a later checkpoint choice.

    The shared LAION test images are not an input. Repeats are already
    averaged, so each name is one image. This split was not used to train
    or to choose the epoch-100 checkpoint.
    """
    names = np.asarray(train_image)
    if names.ndim != 1 or len(names) < 2:
        raise ValueError("train_image must be one row per training image")
    if len(np.unique(names)) != len(names):
        raise ValueError("training images must be unique")
    if not 0 < fraction < 1:
        raise ValueError("fraction must be between 0 and 1")
    n_val = int(round(len(names) * fraction))
    if n_val <= 0 or n_val >= len(names):
        raise ValueError("fraction leaves an empty fit or validation set")
    order = np.random.RandomState(seed).permutation(len(names))
    val_idx = np.sort(order[:n_val])
    fit_idx = np.sort(order[n_val:])
    return fit_idx, val_idx


def zscore_session(betas: np.ndarray, train_rows: np.ndarray) -> tuple[np.ndarray, int]:
    """Z-score every trial in the session with training-trial statistics.

    ``train_rows`` indexes the first axis. Trials outside that set do not
    enter the mean or the standard deviation. Returns the z-scored array and
    the number of training trials used.
    """
    if train_rows.size < MIN_TRAIN_TRIALS:
        raise ValueError(
            f"need at least {MIN_TRAIN_TRIALS} training trials to z-score, got {train_rows.size}"
        )
    train = betas[train_rows]
    mean = np.nanmean(train, axis=0)
    std = np.nanstd(train, axis=0)
    z = (betas - mean) / (std + STD_EPS)
    return z.astype(np.float32, copy=False), int(train_rows.size)


def load_session(
    subject,
    session: str,
    train_images: set[str],
    test_images: set[str],
    mask: np.ndarray,
) -> SessionArrays:
    """Stream one session and z-score it. Images outside this split are dropped."""
    table = subject.metadata
    table = table.loc[table["session"] == session].reset_index(drop=True)
    names = table["image_name"].astype(str).to_numpy()
    split = np.full(len(names), "unused", dtype=object)
    split[np.isin(names, list(train_images))] = "train"
    split[np.isin(names, list(test_images))] = "test"
    both = (np.isin(names, list(train_images))) & (np.isin(names, list(test_images)))
    if both.any():
        raise RuntimeError(f"{session}: {int(both.sum())} trials belong to train and test")

    train_rows = np.flatnonzero(split == "train")
    keep = split != "unused"
    betas = subject.get_betas(
        session,
        mask=mask,
        mask_source=MASK_SOURCE,
        streaming=True,
    )
    if betas.shape[0] != len(table):
        raise RuntimeError(
            f"{session}: get_betas returned {betas.shape[0]} trials, TSV has {len(table)}"
        )
    if betas.shape[1] != int(mask.sum()):
        raise RuntimeError(
            f"{session}: beta voxel axis {betas.shape[1]} != mask {int(mask.sum())}"
        )
    z, n_train = zscore_session(betas, train_rows)
    return SessionArrays(
        session=session,
        image_name=names[keep],
        split=split[keep],
        betas=z[keep],
        n_train_trials=n_train,
    )


def average_repetitions(parts: list[SessionArrays], split: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Average z-scored repeats of one split. Order is sorted image name."""
    names = []
    blocks = []
    for part in parts:
        take = part.split == split
        if not np.any(take):
            continue
        names.append(part.image_name[take])
        blocks.append(part.betas[take])
    if not blocks:
        raise RuntimeError(f"no trials in split {split}")
    image_name = np.concatenate(names)
    betas = np.concatenate(blocks, axis=0)
    order = np.argsort(image_name, kind="mergesort")
    image_name = image_name[order]
    betas = betas[order]
    unique, starts, counts = np.unique(image_name, return_index=True, return_counts=True)
    averaged = np.empty((len(unique), betas.shape[1]), dtype=np.float32)
    for i, (start, count) in enumerate(zip(starts, counts)):
        averaged[i] = np.nanmean(betas[start:start + count], axis=0)
    return unique.astype(str), averaged, counts.astype(np.int32)


@dataclass
class ReplicationArrays:
    subject_id: str
    sessions: tuple[str, ...]
    train_image: np.ndarray
    train_beta: np.ndarray
    train_reps: np.ndarray
    test_image: np.ndarray
    test_beta: np.ndarray
    test_reps: np.ndarray
    n_higher_voxels: int

    def save(self, path) -> None:
        np.savez_compressed(
            path,
            subject_id=np.array(self.subject_id),
            sessions=np.array(self.sessions),
            train_image=self.train_image,
            train_beta=self.train_beta,
            train_reps=self.train_reps,
            test_image=self.test_image,
            test_beta=self.test_beta,
            test_reps=self.test_reps,
            n_higher_voxels=np.array(self.n_higher_voxels),
        )

    def save_new(self, path: Path) -> None:
        """Publish a complete cache without replacing an existing file."""
        with NamedTemporaryFile(dir=path.parent) as tmp:
            self.save(tmp)
            tmp.flush()
            os.link(tmp.name, path)

    @classmethod
    def load(cls, path) -> "ReplicationArrays":
        with np.load(path, allow_pickle=False) as data:
            return cls(
                subject_id=str(data["subject_id"]),
                sessions=tuple(str(s) for s in data["sessions"]),
                train_image=data["train_image"],
                train_beta=data["train_beta"],
                train_reps=data["train_reps"],
                test_image=data["test_image"],
                test_beta=data["test_beta"],
                test_reps=data["test_reps"],
                n_higher_voxels=int(data["n_higher_voxels"]),
            )


def _repeat_averaged(subject, sessions, train_images: set[str], test_images: set[str]) -> ReplicationArrays:
    """Z-score each session from its training trials, then average repeats."""
    mask = higher_visual_mask(subject)
    parts = []
    for session in sessions:
        print(f"streaming {session}", file=sys.stderr, flush=True)
        part = load_session(subject, session, train_images, test_images, mask)
        train_names = set(part.image_name[part.split == "train"])
        test_names = set(part.image_name[part.split == "test"])
        if train_names & test_images or test_names & train_images or train_names & test_names:
            raise RuntimeError(f"{session}: an image repeat crosses the split")
        parts.append(part)
    train_name, train_beta, train_reps = average_repetitions(parts, "train")
    test_name, test_beta, test_reps = average_repetitions(parts, "test")
    if set(train_name) & set(test_name):
        raise RuntimeError("averaged train and test image names overlap")
    counted = subject.metadata.groupby("image_name").size()
    for names, reps in ((train_name, train_reps), (test_name, test_reps)):
        for name, rep in zip(names, reps):
            if int(rep) != int(counted.loc[name]):
                raise RuntimeError(f"{name} averaged {int(rep)} repeats, metadata has {int(counted.loc[name])}")
    return ReplicationArrays(
        subject_id=subject.subject_id,
        sessions=tuple(sessions),
        train_image=train_name,
        train_beta=train_beta,
        train_reps=train_reps,
        test_image=test_name,
        test_beta=test_beta,
        test_reps=test_reps,
        n_higher_voxels=int(mask.sum()),
    )


def build_replication_arrays(subject, sessions: list[str] | None = None) -> ReplicationArrays:
    """Stream the requested sessions and return repeat-averaged pairs.

    ``sessions=None`` uses every downloaded session, which for sub-01 is
    ses-01 through ses-30.
    """
    from laion_fmri.stimuli import load_stimuli

    sessions = list(subject.get_sessions() if sessions is None else sessions)
    train_images, test_images = replication_image_sets(
        load_stimuli(subject._data_dir).metadata, subject.subject_id,
    )
    return _repeat_averaged(subject, sessions, train_images, test_images)


def build_generalization_arrays(subject, split_name: str, sessions: list[str] | None = None) -> ReplicationArrays:
    """Repeat-averaged pairs for one official split.

    Z-score statistics use trials whose image is in that split's training
    ids. Test images do not enter the mean or the standard deviation.
    """
    sessions = list(subject.get_sessions() if sessions is None else sessions)
    train_images, test_images = official_image_sets(split_name, subject.subject_id)
    arrays = _repeat_averaged(subject, sessions, train_images, test_images)
    if set(arrays.train_image) != train_images or set(arrays.test_image) != test_images:
        raise RuntimeError(f"{split_name} images are missing from the averaged trials")
    return arrays
