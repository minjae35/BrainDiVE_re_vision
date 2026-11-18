"""Checks for the sub-01 loader. No encoder training and no diffusion."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import nibabel as nib
import numpy as np
import torch

PROJECT = Path("/workspace/BrainDiVE_re_vision")
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

import laion_fmri
from laion_fmri.stimuli import load_stimuli
from laion_pipeline.dataset import (
    HigherVisualDataset,
    build_higher_readout,
    clip_normalize,
    voxel_mse,
)
from laion_pipeline.indexing import assert_session_index
from laion_pipeline.masks import MASK_SOURCE, higher_visual_mask, rsquare_brain_mask
from laion_pipeline.preprocess import (
    build_replication_arrays,
    load_session,
    replication_image_sets,
)


class Sub01IndexAndMask(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.subject = laion_fmri.load_subject("sub-01")
        cls.stimuli = load_stimuli(cls.subject._data_dir)

    def test_beta_index_is_within_run_for_all_sessions(self):
        self.assertFalse(self.subject.has_anatomical())
        sessions = self.subject.get_sessions()
        self.assertEqual(len(sessions), 30)
        for session in sessions:
            summary = assert_session_index(self.subject, session)
            self.assertGreaterEqual(summary["n_runs"], 2)
            first = summary["boundaries"][0]
            second = summary["boundaries"][1]
            self.assertEqual(first["beta_index"], 0)
            self.assertEqual(first["volume_index"], 0)
            self.assertEqual(second["beta_index"], 0)
            self.assertEqual(second["tsv_row"], second["volume_index"])
            self.assertGreater(second["volume_index"], 0)
            self.assertNotEqual(first["image_name"], second["image_name"])

    def test_rsquare_mask_matches_roi_and_beta_grid(self):
        brain = rsquare_brain_mask(self.subject)
        higher = higher_visual_mask(self.subject)
        self.assertEqual(len(higher), int(brain.sum()))
        self.assertGreater(int(higher.sum()), 0)
        beta = nib.load(
            "/workspace/datasets/LAION-fMRI/derivatives/glmsingle-tedana/sub-01/"
            "ses-01/func/sub-01_ses-01_task-images_space-T1w_stat-effect_"
            "desc-SingletrialBetas_statmap.nii.gz"
        )
        r2_path = self.subject._brain_mask_path(MASK_SOURCE)
        r2 = nib.load(str(r2_path))
        self.assertEqual(beta.shape[:3], r2.shape)
        self.assertEqual(brain.size, int(np.prod(beta.shape[:3])))
        self.assertLess(float(np.max(np.abs(beta.affine - r2.affine))), 1e-5)
        with self.assertRaises(FileNotFoundError):
            self.subject.get_brain_mask("anatomical")

    def test_original_readout_and_mse_accept_the_mask_width(self):
        readout = build_higher_readout(8)
        predicted = readout.forward_higher(None, None, torch.zeros(2, 512), ["1"])
        loss = voxel_mse()(predicted, torch.zeros_like(predicted))
        self.assertEqual(tuple(predicted.shape), (2, 8))
        self.assertTrue(torch.isfinite(loss))


class Sub01OneSession(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.subject = laion_fmri.load_subject("sub-01")
        cls.stimuli = load_stimuli(cls.subject._data_dir)
        cls.mask = higher_visual_mask(cls.subject)
        train, test = replication_image_sets(cls.stimuli.metadata, "sub-01")
        cls.prepared = load_session(cls.subject, "ses-01", train, test, cls.mask)

    def test_run_boundary_beta_matches_nifti_volume(self):
        summary = assert_session_index(self.subject, "ses-01")
        boundary = summary["boundaries"][1]["volume_index"]
        betas = self.subject.get_betas(
            "ses-01",
            mask=self.mask,
            mask_source=MASK_SOURCE,
            streaming=True,
        )
        self.assertEqual(betas.shape[0], summary["n_volumes"])
        self.assertEqual(betas.shape[1], int(self.mask.sum()))

        brain = rsquare_brain_mask(self.subject)
        full = np.zeros(brain.shape, dtype=bool)
        full[brain] = self.mask
        coordinate = np.unravel_index(int(np.flatnonzero(full)[0]), (143, 143, 143))
        path = (
            "/workspace/datasets/LAION-fMRI/derivatives/glmsingle-tedana/sub-01/"
            "ses-01/func/sub-01_ses-01_task-images_space-T1w_stat-effect_"
            "desc-SingletrialBetas_statmap.nii.gz"
        )
        image = nib.load(path)
        for volume in (0, boundary):
            voxel = np.asarray(image.dataobj[..., volume], dtype=np.float32)[coordinate]
            self.assertTrue(np.isclose(voxel, betas[volume, 0], equal_nan=True))
        self.assertFalse(np.allclose(betas[0], betas[boundary], equal_nan=True))

        table = self.subject.metadata
        table = table.loc[table["session"] == "ses-01"].reset_index(drop=True)
        self.assertEqual(str(table.loc[boundary, "image_name"]), summary["boundaries"][1]["image_name"])
        self.assertEqual(int(table.loc[boundary, "beta_index"]), 0)
        self.assertNotEqual(str(table.loc[0, "image_name"]), str(table.loc[boundary, "image_name"]))

    def test_session_pairs_do_not_cross_the_split(self):
        train = set(self.prepared.image_name[self.prepared.split == "train"])
        test = set(self.prepared.image_name[self.prepared.split == "test"])
        self.assertTrue(train.isdisjoint(test))
        self.assertGreater(self.prepared.n_train_trials, 2)
        self.assertTrue(test)
        meta = self.stimuli.metadata.set_index("image_name")
        for name in list(test)[:20]:
            row = meta.loc[name]
            self.assertEqual(row["unique_or_shared"], "shared")
            self.assertEqual(row["dataset"], "LAION")
        for name in list(train)[:20]:
            self.assertEqual(meta.loc[name, "unique_or_shared"], "unique")
        image = np.asarray(self.stimuli.images.get(self.prepared.image_name[0], as_displayed=True))
        normalized = clip_normalize(image)
        self.assertEqual(normalized.shape, (3, 224, 224))
        self.assertTrue(np.isfinite(normalized).all())


class Sub01AllSessions(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.subject = laion_fmri.load_subject("sub-01")
        cls.stimuli = load_stimuli(cls.subject._data_dir)
        cls.arrays = build_replication_arrays(cls.subject)

    def test_full_split_counts_and_repeat_average(self):
        cache = PROJECT / "cache" / "sub-01_replication_higher.npz"
        if not cache.exists():
            cache.parent.mkdir(parents=True, exist_ok=True)
            self.arrays.save_new(cache)
        self.assertEqual(len(self.arrays.sessions), 30)
        self.assertEqual(len(self.arrays.train_image), 4712)
        self.assertEqual(len(self.arrays.test_image), 641)
        self.assertTrue(set(self.arrays.train_image).isdisjoint(set(self.arrays.test_image)))
        self.assertEqual(self.arrays.train_beta.shape[1], self.arrays.n_higher_voxels)
        self.assertEqual(self.arrays.test_beta.shape, (641, self.arrays.n_higher_voxels))
        self.assertTrue(np.isfinite(self.arrays.train_beta).all())
        self.assertTrue(np.isfinite(self.arrays.test_beta).all())

        trials = self.subject.metadata
        counted = trials.groupby("image_name").size()
        for name, reps in zip(self.arrays.train_image, self.arrays.train_reps):
            self.assertEqual(int(reps), int(counted.loc[name]))
        for name, reps in zip(self.arrays.test_image, self.arrays.test_reps):
            self.assertEqual(int(reps), int(counted.loc[name]))

        dataset = HigherVisualDataset(self.arrays, "test", self.stimuli)
        sample = dataset[0]
        self.assertEqual(sample["image"].shape, (3, 224, 224))
        self.assertEqual(sample["beta"].shape, (self.arrays.n_higher_voxels,))
        self.assertEqual(sample["image_name"], str(self.arrays.test_image[0]))

    def test_readout_matches_beta_width_and_loss_is_mse(self):
        readout = build_higher_readout(self.arrays.n_higher_voxels)
        self.assertEqual(readout.__class__.__name__, "downproject_CLIP_split_linear")
        features = torch.zeros(2, 512)
        predicted = readout.forward_higher(None, None, features, ["1"])
        self.assertEqual(tuple(predicted.shape), (2, self.arrays.n_higher_voxels))
        target = torch.zeros_like(predicted)
        loss = voxel_mse()(predicted, target)
        self.assertEqual(loss.ndim, 0)
        self.assertTrue(torch.isfinite(loss))


if __name__ == "__main__":
    unittest.main(verbosity=2)
