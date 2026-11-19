"""Report the three frozen Table 1 contrasts after both generation shards complete."""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from scipy.stats import t

from laion_pipeline.candidate_audit import accuracy
from laion_pipeline.ffa_union import holm_adjust
from laion_pipeline.replication_report import subject_effect
from laion_pipeline.table1_evaluation import SCORES
from laion_pipeline.table1_generation import CATEGORIES, OUT, ROOT, SUBJECTS

FAMILIES = ("paper_scale", "guidance_at_100", "pool_at_130")


def draws(boot_n=10000, subset_n=20000):
    rng = np.random.default_rng(1301000)
    small = rng.integers(100, size=(boot_n, 100), dtype=np.int16)
    tail = rng.integers(100, 1000, size=(boot_n, 900), dtype=np.int16)
    nested = np.column_stack([small, tail])
    full = rng.integers(1000, size=(boot_n, 1000), dtype=np.int16)
    rng = np.random.default_rng(230603089)
    subsets = np.stack([rng.choice(1000, 100, replace=False) for _ in range(subset_n)]).astype(np.int16)
    return full, small, nested, subsets


def rank_cell(cell, n):
    cell = cell.sort_values("seed").reset_index(drop=True).copy()
    np.testing.assert_array_equal(cell.seed, np.arange(n))
    cell["rank"] = cell.score.rank(ascending=False, method="first").astype(int)
    independent = cell[[s for s in SUBJECTS if s != cell.subject.iloc[0]]]
    consensus = independent.rank(ascending=False, method="first").mean(axis=1)
    cell["other_rank"] = consensus.rank(method="first").astype(int)
    return cell


def sample_accuracy(cell, ids):
    bits = cell.label.eq(cell.target).to_numpy()
    return np.concatenate([accuracy(cell["rank"].to_numpy(), bits, ids[i:i+200]) for i in range(0,len(ids),200)])


def tail_hit_rate(cell):
    return cell.loc[cell["rank"] <= len(cell)//10, "label"].eq(cell.target.iloc[0]).mean()


def report(scores, natural, output, sample_ids):
    full, small, nested, subsets = sample_ids
    desc, contrasts, groups, seed_ranges, blocks, diagnostics, ranks, natural_ranks = [], [], [], [], [], [], [], []
    for target in CATEGORIES:
        buffers = []
        for subject in SUBJECTS:
            nat = natural[natural.subject.eq(subject)].sort_values([target,"image"], ascending=[False,True])
            if len(nat) != 5353 or nat.image.nunique() != 5353 or not np.isfinite(nat[target]).all():
                raise ValueError(f"invalid natural comparison: {subject} {target}")
            natural_ranks.append(nat[["subject","image",target,"label","winner_prompt"]].rename(columns={target:"score"})
                                 .assign(target=target, rank=np.arange(1,5354)))
            benchmark = nat.label.iloc[:54].eq(target).mean()
            held = nat[nat.split.eq("test")]
            if len(held) != 641:
                raise ValueError("invalid test-only comparison")
            data = scores[scores.subject.eq(subject) & scores.target.eq(target)]
            weak = rank_cell(data[data.gamma.eq(100)], 100)
            large = rank_cell(data[data.gamma.eq(130)], 1000)
            strong = rank_cell(large[large.seed < 100], 100)
            for cell in (weak, strong, large):
                n = len(cell)
                gamma = cell.gamma.iloc[0]
                ranks.append(cell[["subject","target","gamma","seed","rank","other_rank"]].assign(pool=n))
                hits = cell.label.eq(target)
                for k, nk in ((n,5353), (n//10,54), (n//5,108)):
                    desc.append(dict(subject=subject,target=target,gamma=gamma,pool=n,
                                     generated_hits=int(hits[cell["rank"]<=k].sum()),generated_n=k,
                                     natural_hits=int(nat.label.iloc[:nk].eq(target).sum()),natural_n=nk))
                diagnostics.append(dict(subject=subject,target=target,gamma=gamma,pool=n,
                                        other_encoder_gain_pp=100*(hits[cell.other_rank<=n//10].mean()-benchmark),
                                        heldout_natural_gain_pp=100*(tail_hit_rate(cell)-held.label.iloc[:7].eq(target).mean())))
            observed = np.array([tail_hit_rate(large)-benchmark, tail_hit_rate(strong)-tail_hit_rate(weak),
                                 tail_hit_rate(large)-tail_hit_rate(strong)])*100
            for family, delta in zip(FAMILIES, observed):
                contrasts.append(dict(subject=subject,target=target,family=family,delta_pp=delta))
            strong_draws = sample_accuracy(strong, small)
            conditional = [
                sample_accuracy(large, full)-benchmark,
                strong_draws-sample_accuracy(weak, small),
                sample_accuracy(large, nested)-strong_draws,
                tail_hit_rate(large)-sample_accuracy(large, subsets),
            ]
            buffers.append([100*x for x in conditional])
            for start in range(0,1000,100):
                block = large[(large.seed>=start) & (large.seed<start+100)].sort_values("rank").head(10)
                blocks.append(dict(subject=subject,target=target,first_seed=start,hits=int(block.label.eq(target).sum()),
                                   selected=10,gain_pp=100*(block.label.eq(target).mean()-benchmark)))
        for subject, samples in [*zip(SUBJECTS, buffers), ("mean", [np.mean(x,axis=0) for x in zip(*buffers)])]:
            for key, values in zip((*FAMILIES,"full_minus_uniform_subset"), samples):
                lo, hi = np.quantile(values, [.025,.975])
                seed_ranges.append(dict(subject=subject,target=target,contrast=key,draws=len(values),
                                        low_pp=lo,high_pp=hi))
    people = pd.DataFrame(contrasts)
    for family in FAMILIES:
        table = people[people.family.eq(family)]
        stats = []
        for target in CATEGORIES:
            x = table[table.target.eq(target)].delta_pp
            stat = subject_effect(x)
            half = t.ppf(.975,4)*stat["sd"]/np.sqrt(5)
            stats.append(dict(family=family,target=target,mean_pp=stat["mean"],low_pp=stat["mean"]-half,
                              high_pp=stat["mean"]+half,positive=stat["positive"],n=5,p_exact=stat["p"]))
        for row, p in zip(stats,holm_adjust([r["p_exact"] for r in stats])):
            groups.append(dict(**row,p_holm=p))
    for filename, frame in (("tail_counts",desc),("participants",contrasts),("group",groups),
                            ("seed_uncertainty",seed_ranges),("disjoint_blocks",blocks),("sensitivity",diagnostics)):
        pd.DataFrame(frame).to_csv(output/f"{filename}.csv",index=False)
    pd.concat(ranks).to_csv(output/"generated_ranks.csv.gz",index=False)
    pd.concat(natural_ranks).to_csv(output/"natural_ranks.csv.gz",index=False)
    with (output/"results.md").open("x") as f:
        f.write("# Prospective BrainDiVE Table 1 comparison\n\n")
        f.write("Differences are percentage points in CoCa five-way target classification accuracy. Positive values favor the first condition. The 5,353-image natural pool and guiding readouts were frozen before generation.\n\n")
        f.write("| Contrast | Target | Mean | 95% participant t interval | Positive / 5 | Exact p | Holm p |\n|---|---|---:|---:|---:|---:|---:|\n")
        for r in groups:
            f.write(f"| {r['family']} | {r['target']} | {r['mean_pp']:+.2f} | [{r['low_pp']:+.2f}, {r['high_pp']:+.2f}] | {r['positive']} | {r['p_exact']:.4f} | {r['p_holm']:.4f} |\n")
        f.write("\nPaper scale compares 100/1,000 generated at γ=130 with 54/5,353 natural images. Guidance compares γ=130 with γ=100 at N=100. Pool size compares N=1,000 with the nested first 100 seeds at γ=130. The latter two families are secondary.\n\n")
        f.write("All participant effects and denominators are in participants.csv and tail_counts.csv. Conditional seed intervals and finite-pool variation are in seed_uncertainty.csv and disjoint_blocks.csv. sensitivity.csv separately reports other-encoder reranking and held-out natural retrieval.\n\n")
        f.write("With five people the minimum two-sided exact sign-flip p is .0625. No four-category Holm family can meet .05. Pointwise t intervals use a different reference distribution. The group tests provide no within-person significance claim. Generated and retrieved images have different source and ranking mechanisms, precluding an unqualified label shuffle. CoCa outcomes do not measure human judgments or fMRI responses to generated stimuli. [Official statistics guide](https://www.re-vision-initiative.org/statistics)\n")


if __name__ == "__main__":
    out = OUT / "evaluation"
    if out.exists():
        raise FileExistsError(out)
    with TemporaryDirectory(dir=OUT) as tmp:
        stage = Path(tmp)/"evaluation"
        stage.mkdir()
        report(pd.read_csv(SCORES), pd.read_csv(ROOT/"natural.csv"), stage, draws())
        stage.rename(out)
