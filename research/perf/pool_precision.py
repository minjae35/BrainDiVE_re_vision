"""Outcome-direction-blind finite-pool precision diagnostic using historical ranked candidates."""
import json
import numpy as np
import pandas as pd
from integrate import STUDY

path = STUDY/'runs/table1_20750/scored.csv.gz'
df = pd.read_csv(path)
df = df[df.gamma.eq(130)]
cells = []
for key, group in df.groupby(['subject','target'],sort=True):
    group = group.sort_values('seed')
    np.testing.assert_array_equal(group.seed, np.arange(1000))
    if not np.isfinite(group.score).all() or group.label.isna().any():
        raise ValueError(key)
    rank = group.score.rank(ascending=False,method='first').to_numpy()
    cells.append((key,rank,group.label.eq(key[1]).to_numpy()))
if len(cells)!=20:
    raise ValueError('Incomplete archived grid')
result = {}
rng=np.random.default_rng(20261205)
orders=np.stack([rng.permutation(1000) for _ in range(2000)])
for n in [100,250,500,750,1000]:
    ids=orders[:,:n]
    errors=[]
    grouped={}
    for (subject,target),rank,hits in cells:
        k=n//10
        subset_indices=np.argpartition(rank[ids],k-1,axis=1)[:,:k]
        acc=hits[np.take_along_axis(ids,subset_indices,axis=1)].mean(axis=1)
        error=(acc-hits[rank<=100].mean())*100
        grouped.setdefault(target,[]).append(error)
        errors.append(np.quantile(np.abs(error),.95))
    result[n]=dict(tail=k,worst_cell_q95_abs_pp=max(errors),
                   worst_category_mean_q95_abs_pp=max(np.quantile(np.abs(np.mean(err,axis=0)),.95)
                                                       for err in grouped.values()))
print(json.dumps(result,indent=2))
