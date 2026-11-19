"""Check reported effects using the shareable numerical inputs, on CPU."""
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import sem, t

HERE = Path(__file__).resolve().parent
REF = HERE.parent
DATA = HERE / "data"


def signed_p(x):
    x = np.asarray(x)
    null = np.asarray(list(product((-1, 1), repeat=len(x)))) @ x
    return np.mean(np.abs(null) >= abs(sum(x)) - 1e-12)


def holm(p):
    p = np.asarray(p)
    order = np.argsort(p)
    return np.minimum(1, np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1)))[np.argsort(order)]


def check():
    natural = pd.read_csv(DATA / "natural.csv.gz")
    gen = pd.read_csv(DATA / "generated.csv.gz")
    saved = pd.read_csv(REF / "submission_audit/results/table1.csv")
    for row in saved.itertuples():
        pools = [(natural.query("subject == @row.subject"), "tie", "natural", (1, 2, 100)),
                 (gen.query("subject == @row.subject and target == @row.target"), "seed", "generated", (10, 20, 100))]
        for pool, tie, label, percents in pools:
            ranked = pool.sort_values([row.target, tie], ascending=[False, True])
            for percent in percents:
                k = (len(pool)*percent + 99)//100
                assert k == getattr(row, f"{label}_{percent}_n")
                np.testing.assert_allclose(ranked.label.iloc[:k].eq(row.target).mean(), getattr(row, f"{label}_{percent}"))
        np.testing.assert_allclose(row.generated_10-row.natural_1, row.primary)
    cat = saved.pivot(index="subject", columns="target", values="primary")[["face","scene","body","text"]]
    np.testing.assert_allclose(holm([signed_p(cat[k]) for k in cat]), [.375,.25,1,1])

    face = pd.read_csv(DATA / "encoder_pairs.csv")
    assert len(face) == 20 and not face.guide.eq(face.evaluator).any()
    np.testing.assert_array_equal((face.iloc[:,2:] > 0).sum(), [20,20,11,20])
    folds = pd.read_csv(REF / "opa_methods/results/folds.csv")
    idx = pd.read_csv(DATA / "test_indices.csv.gz")
    assert not idx.duplicated(["subject","split","stim_idx"]).any()
    for cell in folds.itertuples():
        rows = idx.query("subject == @cell.subject and split == @cell.split")
        if cell.scope == "shared":
            rows = rows[rows.shared]
        indoor, nature = rows.I.ge(2), rows.N.ge(2)
        np.testing.assert_array_equal([(indoor & ~nature).sum(), (nature & ~indoor).sum()], [cell.indoor,cell.nature])
        assert cell.eligible == (min(cell.indoor,cell.nature) >= 5) == np.isfinite(cell.h3)
        np.testing.assert_allclose(cell.posterior-cell.anterior,cell.h3)
    cluster = folds.query("family=='cluster_k5' and scope=='all'")
    np.testing.assert_array_equal(cluster.groupby("subject").eligible.sum(), [4]*5)
    assert (cluster.h3.gt(0).sum(), cluster.h3.lt(0).sum(), cluster.h3.isna().sum()) == (14,6,5)
    halves = pd.read_csv(REF / "final_report/results/cluster.csv").merge(cluster,on=["subject","split"],suffixes=("", "_source"))
    np.testing.assert_allclose(halves.h3,halves.h3_source)
    assert ((halves.h3_odd.lt(0) & halves.h3_even.lt(0)) & halves.h3.lt(0)).sum() == 6

    ood = pd.read_csv(DATA / "ood.csv.gz")
    inside, outdoor = ood.I.ge(2), ood.N.ge(2)
    assert len(ood) == 371 and ((inside & ~outdoor).sum(),(outdoor & ~inside).sum()) == (11,12)
    beta = ood.filter(regex=r"^sub-")
    fixed = beta[inside & ~outdoor].mean() - beta[outdoor & ~inside].mean()
    estimates = [fixed, folds.query("family=='tau' and scope=='all'").h3, folds.query("family=='ood'").h3]
    later = holm([signed_p(estimates[1]), 1, 1, 1, signed_p(estimates[2])])
    adjustments = (holm([1, 1, signed_p(fixed)])[2], later[0], later[4])
    for values, source, adjusted in zip(estimates, ["primary", "tau", "ood"], adjustments):
        if source == "primary":
            row = pd.read_csv(REF / "submission_audit/results/contrasts.csv").query("source=='OOD' and hypothesis=='H3'").iloc[0]
        else:
            row = pd.read_csv(REF / "opa_methods/results/group.csv").query("family==@source and complete_people==5").iloc[0]
        ci = t.interval(.95,4,loc=np.mean(values),scale=sem(values))
        np.testing.assert_allclose([np.mean(values),*ci,signed_p(values)], [row.delta,row.ci_low,row.ci_high,row.p_exact])
        np.testing.assert_allclose(adjusted,row.p_holm)
    print("Category gains (percentage points):", cat.mean().mul(100).round(1).to_dict())
    print("Cluster: 14 positive, 6 negative, 5 unavailable. Complete participants: 0/5.")
    print("Fixed OOD / expanded Tau / refit OOD H3:", [round(float(x.mean()),3) for x in estimates])


if __name__ == "__main__":
    check()
