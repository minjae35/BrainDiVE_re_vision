# Table 1 generation preflight

The CPU preflight on 19 November 2026 (UTC) verified the planned pool and input identities before generation began (0 images generated). The protocol was frozen at `81613d2b02d1ccedd9c7683a471438d4f1e312ba`. [Protocol](protocol.md) · [First GPU jobs](launch.md)

## Seed coverage

| Per participant, within each broad target | Reuse at γ=100 | Add at γ=100 | Add at γ=130 |
|---|---:|---:|---:|
| Face, place (each) | seeds 0–24 | 25–99 | 0–999 |
| Body, word (each) | seeds 0–99 | 0 | 0–999 |
| Across the five participants | 1,250 | 750 | 20,000 |

## Archived inputs

- All 1,250 archived RGB PNGs decoded at 512 × 512 and had complete, finite 50-step traces.
- All 12 frozen input hashes passed, including the five epoch-100 readouts. Reconstructed masks matched the saved column order for all 20 broad ROIs.
- Each natural table contained 5,353 images, including 641 shared test images.
- All historical records matched their regenerated seed digest. The 1,000 distinct latents have shape (1,4,64,64) and were drawn on CPU in FP32, then cast to FP16.

At γ = 130, the first 100 seeds form the nested subset of the 1,000-candidate pool. Each new key uses one draw with the explicit latent and reset device generator. The preflight checked latent identity. Cross-runtime pixel identity remains untested. [Historical hashes](frozen_inputs.sha256)

## Model and sampler

We checked SD snapshot `4e63672c`, timm ViT-B/16 `fbadfdd1`, CoCa ViT-L/14 `74207cb7`, 14 model/config/tokenizer files, and upstream sources at `1a42c6e2`. SD and the backbone loaded offline on CPU. The gated original weights remain outside the byte-level check. [Model hashes](model_inputs.sha256)

The worker uses FP16 SD with batch size one and timm 1.0.31. DPM-Solver++ uses order 2, midpoint, linspace, epsilon prediction, lower-order final, and 50 steps. SAG is .75 and text CFG is 0 with an empty prompt.

## Launch checks

Both RTX 4090 GPUs were available, and container storage had 611 GiB free (`workspace_is_volume=false`). At $1.1813116 per instance-hour, the balanced estimate was 54.11 GPU-hours, 27.06 elapsed hours, and $31.96. A 20% allowance raised elapsed time to 32.47 hours and cost to $38.35. The 8.58 GB payload estimate rose to 10.29 GB with headroom, before transfers, retries, and ancillary storage.

Each shard enumerates 10,375 keys under `runs/table1_20750/` and takes an exclusive lock. Completions are published atomically after the image, identity, and trace pass validation. The worker checks old records before reuse and preserves failed attempts. CPU fixtures covered interruption, retry, corruption, and skip paths. End-to-end GPU validation followed in the launch check linked above.

Use `--worker 0` and `--worker 1` in separate tmux panes, with `CUDA_VISIBLE_DEVICES=0` and `1`, respectively. Keep Hub access offline and use fresh logs. The frozen protocol specifies scoring, missing slots, and resampling.

Run the CPU preflight from the checkout root.

```sh
HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES='' /venv/braindive/bin/python -B -m laion_pipeline.table1_generation
```

[Worker](../../laion_pipeline/table1_generation.py) · [Resume and coverage tests](../../tests/test_table1_generation.py)

[Vast pricing](https://docs.vast.ai/guides/instances/pricing)

[Full methods, checks, and historical details](https://github.com/minjae35/BrainDiVE_re_vision/blob/81d4a51b6ec98e2e2a0234899a68d4f212f77a44/references/generation_audit/preflight.md)
