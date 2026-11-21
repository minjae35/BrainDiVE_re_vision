# Table 1 launch verification

On 19 November 2026, both RTX 4090 workers completed their first assigned seed in tmux using braindive (protocol `81613d2b02d1`, worker `1ff0f0106f86`). These images count toward the 20,750 approved keys.

| Worker | Participant, target | γ, seed | Denoising time | PNG SHA-256 | Completion record SHA-256 |
|---|---|---|---:|---|---|
| 0 | Sub-01, face | 100, 25 | 10.007 s | `c0597d0e8b99cf8c97044d52203dc4fc95c67c3bce906245028187136d72e30f` | `d8c23befea960a4f5a3704543703bb55d031fdd110f618bcf5d54920824a693d` |
| 1 | Sub-01, place (scene) | 100, 25 | 10.047 s | `577ec1ba94f1e9581141e185cad322e3d92832f981efc2ef52f35d0362d951a8` | `b91d3d099490ed14deedf63e998d363601d873dc69da3cb7829f560c5b1803f1` |

Both records passed 50 step checks and shared latent SHA-256 `3a775780d45ef9dfe847b5d7d46030fb20782fbca3fc2fdabd141303ed76636b`. A fresh process resumed each record with the sampler set to raise if called. Files and modification times were unchanged. No CoCa scores were computed. [First-job verification](../../laion_pipeline/table1_launch_check.py)

At the checkpoint, 20,748 keys remained, with 611 GiB free and a rate of $1.18131/hour. The 27.1–32.5 hour planning range implied $31.96–38.35 before transfers and waiting time. The author waived intermediate backup and planned a local external-drive copy after completion. Workers resumed at 11:37 UTC in `table1-full-0` and `table1-full-1`, skipped their first completed key, and wrote to `runs/table1_20750/`. The backup implementation was tested against local fixtures. [Backup code](../../laion_pipeline/table1_backup.py) · [Tests](../../tests/test_table1_launch.py)

The [completion job](finish_table1.sh) requires zero exits for both worker logs and validates every key, trace, PNG, latent, and checkpoint before scoring. Historical labels and guide scores are reused. Independent reranking and restricted natural retrieval are analyzed separately. [Final results and inference](paper_scale/results.md)

[Frozen analysis plan](protocol.md) · [Scoring](../../laion_pipeline/table1_evaluation.py) · [Analysis](../../laion_pipeline/table1_results.py)

[Official replication guide](https://www.re-vision-initiative.org/replication) · [Official permutation guide](https://www.re-vision-initiative.org/statistics)

[Full methods, checks, and historical details](https://github.com/minjae35/BrainDiVE_re_vision/blob/81d4a51b6ec98e2e2a0234899a68d4f212f77a44/references/generation_audit/launch.md)
