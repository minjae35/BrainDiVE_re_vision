import unittest

import numpy as np
import pandas as pd

from laion_pipeline.semantic_audit import SUBJECTS, caption_flags, summarize


class CaptionContrasts(unittest.TestCase):
    def test_distinct_human_mentions_and_word_boundaries(self):
        caps = pd.DataFrame(dict(image_name=["x"] * 6, source=["human"] * 5 + ["ai"],
                                 caption_idx=[1, 2, 3, 4, 5, 0],
                                 caption=["FACE, face", "surface", "bedroom", "bedrooms",
                                          "a line", "a portrait in a room"]))
        flags = caption_flags(caps, ["x"]).loc["x"]
        self.assertTrue(flags.P and flags.I)
        self.assertFalse(flags.F or flags.A)
        with self.assertRaises(ValueError):
            caption_flags(pd.concat([caps, caps.iloc[:1]]), ["x"])

    def test_holm_retains_unestimable_slots(self):
        rows = []
        for name in SUBJECTS:
            for h, n in (("H1", 1), ("H2", 4), ("H3", 5)):
                value = 0.25 if n >= 5 else np.nan
                rows.append(dict(subject=name, source="OOD", hypothesis=h, positive=n, negative=9,
                                 both=0, neither=371-n-9, interaction=value, left_effect=value, right_effect=0.))
        table = summarize(pd.DataFrame(rows)).set_index("hypothesis")
        self.assertAlmostEqual(table.loc["H3", "p_holm"], 3 * 2 / 32)
        self.assertTrue(np.isnan(table.loc["H1", "p_exact"]))
