"""Finite-pool sensitivity of the archived category specificity estimates."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parents[1]
REF = PROJECT / "references"
TARGETS = ("face", "scene", "body", "text")
SUBJECTS = ("sub-01", "sub-03", "sub-05", "sub-06", "sub-07")


def accuracy(rank, hit, subsets):
    k = (subsets.shape[1] + 9) // 10
    selected = np.argpartition(rank[subsets], k - 1, axis=1)[:, :k]
    return hit[np.take_along_axis(subsets, selected, axis=1)].mean(axis=1)


def describe(x):
    low, high = np.quantile(x, [.025, .975], method="inverted_cdf")
    return dict(low=low, high=high, min=x.min(), max=x.max(), mean=x.mean(),
                fraction_positive=(x > 1e-12).mean())


def run(out):
    if out.exists():
        raise FileExistsError(out)
    data = REF/"readiness/data"
    gen = pd.read_csv(data/"generated.csv.gz")
    natural = pd.read_csv(data/"natural.csv.gz")
    ids = pd.read_csv(data/"test_indices.csv.gz").query("shared and dataset == 'LAION'")
    shared = set(ids.stim_idx)
    assert len(shared) == 641
    reference = pd.read_csv(REF/"submission_audit/results/table1.csv").set_index(["subject", "target"])
    rng = np.random.default_rng(230603089)
    orders = {n: rng.random((20_000, n)).argsort(axis=1) for n in (25, 100)}
    rows, margins, blocks = [], [], []
    for target in TARGETS:
        n = 25 if target in ("face", "scene") else 100
        seeds = np.arange(n)
        subsets = {f"subset_{m}": orders[n][:,:m] for m in (10,20,25,50,75) if m < n}
        subsets["delete_one"] = np.stack([np.delete(seeds, i) for i in seeds])
        subsets["full"] = seeds[None, :]
        gains = {method: [] for method in subsets}
        for subject in SUBJECTS:
            g = gen[gen.subject.eq(subject) & gen.target.eq(target)].sort_values("seed")
            np.testing.assert_array_equal(g.seed, seeds)
            assert np.isfinite(g[target]).all()
            rank = np.argsort(np.argsort(-g[target].to_numpy(), kind="stable"))
            hit = g.label.eq(target).to_numpy()
            nat = natural[natural.subject.eq(subject)].sort_values([target, "tie"], ascending=[False, True])
            assert len(nat) == 5353 and nat.stim_idx.is_unique
            held = nat[nat.stim_idx.isin(shared)]
            assert len(held) == 641
            benchmark = nat.label.iloc[:54].eq(target).mean()
            alt_benchmark = held.label.iloc[:7].eq(target).mean()
            full = accuracy(rank, hit, seeds[None, :])[0]
            stored = reference.loc[(subject,target)]
            np.testing.assert_allclose([full, benchmark, full-benchmark],
                                       [stored.generated_10, stored.natural_1, stored.primary], atol=1e-12)
            for method, sample in subsets.items():
                delta = accuracy(rank, hit, sample) - benchmark
                gains[method].append(delta)
                rows.append(dict(target=target, subject=subject, method=method, pool=sample.shape[1],
                                 kept=(sample.shape[1]+9)//10, draws=len(sample), **describe(delta)))
            for block in seeds.reshape(-1,25):
                blocks.append(dict(subject=subject,target=target, first_seed=block[0],
                                   gain=accuracy(rank,hit,block[None,:])[0]-benchmark))
            loo = gains["delete_one"][-1]
            margins.append(dict(subject=subject,target=target, full=full, natural=benchmark, gain=full-benchmark,
                                natural_test=alt_benchmark, gain_test=full-alt_benchmark,
                                deletions_changing_gain=np.sum(~np.isclose(loo,full-benchmark)),
                                deletions_changing_sign=np.sum(np.sign(np.round(loo,12))!=np.sign(round(full-benchmark,12)))))
        for method, sample in subsets.items():
            rows.append(dict(target=target,subject="mean",method=method,pool=sample.shape[1],
                             kept=(sample.shape[1]+9)//10, draws=len(sample), **describe(np.mean(gains[method],axis=0))))
    with TemporaryDirectory(dir=out.parent) as temp:
        stage = Path(temp)/"results"
        stage.mkdir()
        for name, records in (("subsets",rows),("benchmarks",margins),("blocks",blocks)):
            pd.DataFrame(records).to_csv(stage/(name+".csv"), index=False)
        stage.rename(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output",type=Path)
    run(parser.parse_args().output)
