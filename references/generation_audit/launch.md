# Table 1 launch verification

On 19 November 2026, both RTX 4090 workers completed their first assigned seed in tmux in the braindive environment. The run used protocol `81613d2b02d1` and worker `1ff0f0106f86`. Both images count toward the 20,750 approved keys.

## First completed jobs

| Worker | Participant, target | γ, seed | Denoising time | PNG SHA-256 | Completion record SHA-256 |
|---|---|---|---:|---|---|
| 0 | Sub-01, face | 100, 25 | 10.007 s | `c0597d0e8b99cf8c97044d52203dc4fc95c67c3bce906245028187136d72e30f` | `d8c23befea960a4f5a3704543703bb55d031fdd110f618bcf5d54920824a693d` |
| 1 | Sub-01, place (scene) | 100, 25 | 10.047 s | `577ec1ba94f1e9581141e185cad322e3d92832f981efc2ef52f35d0362d951a8` | `b91d3d099490ed14deedf63e998d363601d873dc69da3cb7829f560c5b1803f1` |

Each record passed all 50 step checks. Both used latent SHA-256 `3a775780d45ef9dfe847b5d7d46030fb20782fbca3fc2fdabd141303ed76636b`. In a fresh process, we configured the sampler to raise if called and verified that resume reused each completion byte for byte, including its existing modification time. CoCa scoring was deferred until the full pool was ready. [First-job verification](../../laion_pipeline/table1_launch_check.py)

## Full run

Workers resumed at 11:37 UTC in `table1-full-0` and `table1-full-1`, skipping the first completed key on each shard and writing to `runs/table1_20750/`. At that point, 20,748 keys remained and disk had 611 GiB free. At $1.18131/hour, the 27.1–32.5 hour estimate implied $31.96–38.35 before transfers and waiting time.

The author waived intermediate backups and planned a local external-drive copy after completion. The backup implementation passed local fixture tests. [Backup code](../../laion_pipeline/table1_backup.py) · [Tests](../../tests/test_table1_launch.py)

## Checks before scoring

The completion job requires both workers to record exit status 0. It then validates every key, trace, PNG, latent, and checkpoint before scoring. The original analysis reuses historical labels and guide scores. Independent reranking and restricted natural retrieval are reported as separate analyses. [Completion job](finish_table1.sh) · [Final results and inference](paper_scale/results.md)

[Frozen analysis plan](protocol.md) · [Scoring](../../laion_pipeline/table1_evaluation.py) · [Analysis](../../laion_pipeline/table1_results.py)

[Official replication guide](https://www.re-vision-initiative.org/replication) · [Official permutation guide](https://www.re-vision-initiative.org/statistics)

[Full methods, checks, and historical details](https://github.com/minjae35/BrainDiVE_re_vision/blob/81d4a51b6ec98e2e2a0234899a68d4f212f77a44/references/generation_audit/launch.md)
