import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from laion_pipeline.candidate_audit import REF, accuracy, run


class CandidateAudit(unittest.TestCase):
    def test_independent_rank_consensus_and_seed_coverage(self):
        folder = REF/"generation_audit/transfer"
        ranks = pd.read_csv(folder/"ranks.csv.gz")
        self.assertFalse(ranks.subject.eq(ranks.evaluator).any())
        self.assertFalse(ranks.duplicated(["subject","evaluator","target","seed"]).any())
        for _, g in ranks.groupby(["subject","evaluator","target"]):
            np.testing.assert_array_equal(np.sort(g["rank"]), np.arange(len(g)))
        gen = pd.read_csv(REF/"readiness/data/generated.csv.gz").set_index(["subject","target","seed"])
        by_seed = ranks.groupby(["subject","target","seed"])["rank"]
        self.assertTrue(by_seed.size().eq(4).all())
        labels = gen.join(by_seed.mean(),validate="one_to_one").reset_index()
        self.assertTrue(labels["rank"].notna().all())
        for row in pd.read_csv(folder/"rankings.csv").itertuples():
            g = labels[labels.subject.eq(row.subject) & labels.target.eq(row.target)]
            selected = g.sort_values(["rank","seed"]).head(row.n)
            self.assertAlmostEqual(selected.label.eq(row.target).mean(),row.other_acc)

    def test_rerank_and_round_up(self):
        rank = np.arange(25)[::-1]
        hits = np.arange(25) == 22
        self.assertAlmostEqual(accuracy(rank,hits,np.arange(25)[None,:])[0], 1/3)
        self.assertEqual(accuracy(rank,hits,np.arange(20)[None,:])[0], 0)

    def test_exact_deletions_and_paired_subsets_replay(self):
        with TemporaryDirectory() as tmp:
            output = Path(tmp)/"results"
            run(output)
            with self.assertRaises(FileExistsError):
                run(output)
            for path in output.iterdir():
                expected = REF/"generation_audit/results"/path.name
                pd.testing.assert_frame_equal(pd.read_csv(path), pd.read_csv(expected))
            table = pd.read_csv(output/"subsets.csv")
            full = table.query("subject=='mean' and method=='full'").set_index("target")
            for k,g in table.query("subject=='mean' and method=='delete_one'").groupby("target"):
                self.assertEqual(g.draws.item(),full.loc[k,"pool"])
                self.assertGreater(g["min"].item()*g["max"].item(),0)
