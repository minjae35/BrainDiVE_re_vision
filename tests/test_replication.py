import unittest

import numpy as np
import pandas as pd

from laion_pipeline.replication import EXTENSION_SEEDS, SEEDS, opa_split
from laion_pipeline.replication_eval import ATTRIBUTES, LABELS, classify_cosines
from laion_pipeline.replication_report import category_row, subject_effect, top


class OpaClusters(unittest.TestCase):
    def test_weight_directions_ignore_voxel_gain_and_label_order(self):
        x = np.array([[1., .05], [1., -.05], [.1, 1.], [-.1, 1.]])
        labels, cosine = opa_split(x * np.arange(1, 5)[:, None])
        self.assertEqual(labels[0], labels[1])
        self.assertEqual(labels[2], labels[3])
        self.assertNotEqual(labels[0], labels[2])
        self.assertLess(abs(cosine), 0.02)
        with self.assertRaises(ValueError):
            opa_split(np.zeros((4, 2)))


class ReplicationScores(unittest.TestCase):
    def test_one_winning_prompt_keeps_food_in_five_way_classification(self):
        scores = np.zeros((1, len(LABELS) + 2 * len(ATTRIBUTES)))
        scores[0, np.flatnonzero(LABELS == "scene")] = .8
        scores[0, np.flatnonzero(LABELS == "food")] = .81
        scores[0, len(LABELS):] = 1
        result = classify_cosines(scores, ["a"]).iloc[0]
        self.assertEqual(len(LABELS), 37)
        self.assertEqual(result.label, "food")
        self.assertEqual(result.indoor, 0)

    def test_top_fraction_keeps_ties_in_seed_order(self):
        frame = pd.DataFrame({"seed": range(24, -1, -1), "face": 0})
        self.assertEqual(top(frame, "face", .1).seed.tolist(), [0, 1, 2])

    def test_exact_test_uses_five_subjects(self):
        self.assertEqual(subject_effect([1, 2, 3, 4, 5])["p"], 2 / 32)
        self.assertEqual(subject_effect([0, 0, 0, 0, 0])["p"], 1)

    def test_extension_ranks_old_and_new_seeds_together(self):
        seeds = [*SEEDS, *EXTENSION_SEEDS]
        self.assertEqual(seeds, list(range(100)))
        guided = pd.DataFrame({"seed": seeds, "body": 0., "label": "text"})
        guided.loc[[0, 99], ["body", "label"]] = [1., "body"]
        natural = pd.DataFrame({"image": range(5353), "body": 0., "label": "text"})
        row = category_row("sub-01", "body", guided, natural)
        self.assertEqual((row["generated_10_n"], row["natural_1_n"]), (10, 54))
        self.assertEqual(row["primary"], .2)
