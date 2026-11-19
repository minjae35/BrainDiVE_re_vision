import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from laion_pipeline.table1_results import CATEGORIES, SUBJECTS, draws, rank_cell, report, sample_accuracy


class ProspectiveResults(unittest.TestCase):
    def test_reranks_duplicate_draws_and_breaks_ties_by_seed(self):
        subject = SUBJECTS[0]
        seed = np.arange(100)
        g = pd.DataFrame(dict(subject=subject, target="face", seed=seed, score=0.,
                              label=np.where(seed == 1, "face", "body")))
        for s in SUBJECTS:
            g[s] = seed
        cell = rank_cell(g.iloc[::-1], 100)
        self.assertEqual(cell["rank"].iloc[0], 1)
        self.assertEqual(cell.other_rank.iloc[-1], 1)
        ids = np.full((1, 100), 99)
        ids[0, :3] = [1, 1, 0]
        self.assertAlmostEqual(sample_accuracy(cell, ids)[0], .2)

    def test_complete_fixture_contrasts_and_resampling(self):
        frames, natural = [], []
        for subject in SUBJECTS:
            nat = pd.DataFrame(dict(subject=subject, image=np.arange(5353), label="food", winner_prompt=0,
                                    split=["test"]*641+["train"]*4712))
            for k in CATEGORIES:
                nat[k] = np.arange(5353)
                for gamma, n in [(100, 100), (130, 1000)]:
                    seed = np.arange(n)
                    g = pd.DataFrame(dict(subject=subject,target=k,gamma=gamma,seed=seed,
                                          score=seed, label=np.where((gamma==130)&(seed<100),k,"food")))
                    for s in SUBJECTS:
                        g[s] = seed
                    frames.append(g)
            natural.append(nat)
        ids = draws(32, 64)
        self.assertTrue(np.array_equal(ids[1], ids[2][:,:100]))
        self.assertTrue(all(len(np.unique(v)) == 100 for v in ids[3]))
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            report(pd.concat(frames),pd.concat(natural),p,ids)
            rows = pd.read_csv(p/"group.csv").set_index("family")
            for family, delta, prob in [("paper_scale",0,1),("guidance_at_100",100,.0625),("pool_at_130",-100,.0625)]:
                self.assertTrue(rows.loc[family].mean_pp.eq(delta).all())
                self.assertTrue(rows.loc[family].p_exact.eq(prob).all())
                self.assertTrue(rows.loc[family].p_holm.eq(min(1,4*prob)).all())
            self.assertEqual(len(pd.read_csv(p/"disjoint_blocks.csv")),200)
            self.assertEqual(len(pd.read_csv(p/"seed_uncertainty.csv")),96)
