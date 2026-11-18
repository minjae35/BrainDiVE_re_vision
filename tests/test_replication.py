import unittest

import numpy as np

from laion_pipeline.replication import opa_split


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
