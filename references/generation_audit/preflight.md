# Table 1 generation preflight

On 19 November 2026 (UTC), CPU checks verified the planned pool and input identities. This preflight generated 0 images. The prospective protocol was frozen at `81613d2b02d1ccedd9c7683a471438d4f1e312ba`. [Protocol](protocol.md) · [First GPU jobs](launch.md)

| Per participant, within each broad target | Reuse at γ=100 | Add at γ=100 | Add at γ=130 |
|---|---:|---:|---:|
| Face, place (each) | seeds 0–24 | 25–99 | 0–999 |
| Body, word (each) | seeds 0–99 | 0 | 0–999 |
| Across the five participants | 1,250 | 750 | 20,000 |

## Input checks

The 1,250 archived RGB PNGs decoded at 512 × 512 with complete finite 50-step traces. All 12 frozen input hashes passed, including the five epoch-100 readouts. Reconstructed masks matched all 20 broad ROI columns in order. Each natural table contains 5,353 images, including 641 shared test images. The 1,000 distinct latents have shape (1,4,64,64), drawn on CPU in FP32 and cast to FP16. All historical records matched their regenerated seed digest. At γ=130 the first 100 seeds are a slice of the 1,000-candidate pool. Each new key samples once with the explicit latent and reset device generator. Cross-runtime pixel identity was not tested. [Historical hashes](frozen_inputs.sha256)

The audit checked SD snapshot `4e63672c`, timm ViT-B/16 `fbadfdd1`, CoCa ViT-L/14 `74207cb7`, 14 model/config/tokenizer files, and upstream sources at `1a42c6e2`. SD and the backbone loaded offline on CPU. The worker retains FP16 SD, batch one, DPM-Solver++ order 2 with midpoint, linspace, epsilon prediction and lower-order final, 50 steps, SAG .75, empty prompt, CFG 0, and timm 1.0.31. The gated original weights lack a byte-for-byte comparison. [Model hashes](model_inputs.sha256)

## Launch checks

Both RTX 4090 GPUs were available. Disk had 611 GiB free on container storage (`workspace_is_volume=false`). At the observed $1.1813116 per instance-hour, the balanced estimate was 54.11 GPU-hours, 27.06 elapsed hours, and $31.96. With 20% allowance, this was 32.47 hours and $38.35. Payload was estimated at 8.58 GB, or 10.29 GB with headroom, before transfers, retries, and ancillary storage.

Each shard enumerates 10,375 keys under `runs/table1_20750/` and takes an exclusive lock. It publishes completions atomically after image, identity, and trace checks, verifies old records before reuse, and preserves failed attempts. CPU fixtures exercised interruption, retry, corruption, and skip paths. An end-to-end GPU check followed separately. Use `--worker 0` and `--worker 1` in separate tmux panes with `CUDA_VISIBLE_DEVICES=0` and `1`, respectively, offline Hub access, and fresh logs. The frozen protocol specifies scoring, missing slots, and resampling.

```sh
HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES='' /venv/braindive/bin/python -B -m laion_pipeline.table1_generation
```

[Worker](../../laion_pipeline/table1_generation.py) · [Resume and coverage tests](../../tests/test_table1_generation.py)

[Vast pricing](https://docs.vast.ai/guides/instances/pricing)

[Full methods, checks, and historical details](https://github.com/minjae35/BrainDiVE_re_vision/blob/81d4a51b6ec98e2e2a0234899a68d4f212f77a44/references/generation_audit/preflight.md)
