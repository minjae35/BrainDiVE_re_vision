import sys
import unittest
from pathlib import Path

import laion_fmri

PROJECT = Path("/workspace/BrainDiVE_re_vision")
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from laion_pipeline.guidance import ffa1_output_indices, load_original_pipeline_class


class GuidanceImport(unittest.TestCase):
    def test_original_pipeline_class_loads_with_current_packages(self):
        pipeline = load_original_pipeline_class()
        self.assertEqual(pipeline.__name__, "mypipelineSAG")
        self.assertTrue(callable(pipeline.cond_fn))
        self.assertTrue(callable(pipeline.sag_masking))

    def test_ffa1_is_fully_inside_the_encoder(self):
        subject = laion_fmri.load_subject("sub-01")
        indices = ffa1_output_indices(subject)
        self.assertEqual(len(indices), 222)


if __name__ == "__main__":
    unittest.main(verbosity=2)
