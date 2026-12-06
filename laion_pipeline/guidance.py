"""Brain-guided sampling with the original Stable Diffusion 2.1 pipeline.

The denoising loop, self-attention guidance, and brain objective are the
original ``mypipelineSAG`` implementation. Current package paths no longer
match that file's imports, so the file is loaded with those three names
aliased. The objective is unchanged: minimize the negative mean predicted
response of one ROI. FFA1 is indexed on the 9,248 higher-visual outputs.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from laion_pipeline.axon_paths import ORIGINAL as AXON_ORIGINAL, PROJECT as AXON_PROJECT

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from tqdm import tqdm

from laion_pipeline.dataset import CLIP_MEAN, CLIP_STD, READOUT_KEY
from laion_pipeline.masks import MASK_SOURCE, higher_visual_mask
from laion_pipeline.roi_eval import CHECKPOINT, load_epoch100
from laion_pipeline.rois import encoder_indices
from laion_pipeline.train import embedding_of, make_backbone

# The official stabilityai repo is gated and returns 401 without a license
# token. This community repo publishes the same SD 2.1-base checkpoint.
REPO = "sd2-community/stable-diffusion-2-1-base"
ORIGINAL = (AXON_ORIGINAL / "brain_guide_pipeline.py")
OUT = (AXON_PROJECT / "runs/sub-01/guidance_smoke")


def load_original_pipeline_class():
    """Load ``mypipelineSAG`` without editing ``BrainDiVE_original``."""
    os.environ.setdefault("MPLBACKEND", "Agg")
    source = ORIGINAL.read_text()
    source = source.replace(
        "from transformers import CLIPFeatureExtractor, CLIPTextModel, CLIPTokenizer",
        "from transformers import CLIPImageProcessor as CLIPFeatureExtractor, CLIPTextModel, CLIPTokenizer",
    )
    source = source.replace(
        """from diffusers.utils import (
    deprecate,
    is_accelerate_available,
    is_accelerate_version,
    logging,
    randn_tensor,
    replace_example_docstring,
)""",
        """from diffusers.utils import (
    deprecate,
    is_accelerate_available,
    is_accelerate_version,
    logging,
    replace_example_docstring,
)
from diffusers.utils.torch_utils import randn_tensor""",
    )
    source = source.replace(
        "from diffusers.pipeline_utils import DiffusionPipeline",
        "from diffusers.pipelines.pipeline_utils import DiffusionPipeline",
    )
    namespace = {"__name__": "brain_guide_pipeline", "__file__": str(ORIGINAL)}
    exec(compile(source, str(ORIGINAL), "exec"), namespace)
    return namespace["mypipelineSAG"]


def load_pipe(pipeline_cls, device: torch.device):
    from diffusers import DPMSolverMultistepScheduler

    pipe = pipeline_cls.from_pretrained(
        REPO,
        torch_dtype=torch.float16,
        safety_checker=None,
        feature_extractor=None,
    )
    pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)
    pipe = pipe.to(device)
    if not hasattr(pipe.unet, "attention_head_dim"):
        pipe.unet.attention_head_dim = pipe.unet.config.attention_head_dim
    original_set = pipe.scheduler.set_timesteps
    original_add_noise = pipe.scheduler.add_noise

    def set_timesteps(*args, **kwargs):
        # set_timesteps reads the training schedule with NumPy. Keep that copy
        # on CPU, then put the indexed schedule on the sampling device.
        pipe.scheduler.alphas_cumprod = pipe.scheduler.alphas_cumprod.detach().cpu()
        original_set(*args, **kwargs)
        pipe.scheduler.alphas_cumprod = pipe.scheduler.alphas_cumprod.to(device)

    def add_noise(original_samples, noise, timesteps):
        # The original call passes one timestep. Current DPM-Solver iterates it.
        if torch.is_tensor(timesteps) and timesteps.ndim == 0:
            timesteps = timesteps.reshape(1)
        return original_add_noise(original_samples, noise, timesteps)

    pipe.scheduler.set_timesteps = set_timesteps
    pipe.scheduler.add_noise = add_noise
    return pipe


def ffa1_output_indices(subject) -> np.ndarray:
    higher = higher_visual_mask(subject)
    roi = subject.get_roi_mask("FFA1", mask_source=MASK_SOURCE)
    mapped = encoder_indices(higher, roi)
    if mapped["n_in_encoder"] != mapped["n_roi"] or mapped["n_in_encoder"] == 0:
        raise RuntimeError(f"FFA1 is not fully inside the encoder: {mapped['n_in_encoder']}/{mapped['n_roi']}")
    return mapped["indices"]


def make_brain_tweak(backbone, readout, indices: torch.Tensor, log: dict):
    def brain_tweak(normalized_image: torch.Tensor) -> torch.Tensor:
        embedding = embedding_of(backbone, normalized_image)
        predicted = readout.forward_higher(embedding, embedding, embedding, [READOUT_KEY]).reshape(-1)
        response = predicted[indices].mean()
        log["response"] = float(response.detach())
        loss = -response
        log["loss"] = float(loss.detach())
        return loss

    return brain_tweak


def attach_grad_probe(pipe, log: dict) -> None:
    original = pipe.cond_fn.__func__

    def cond_fn(latents, timestep, index, text_embeddings, noise_pred_original, clip_guidance_scale):
        before = noise_pred_original.detach()
        noise_pred, latents_out = original(
            pipe, latents, timestep, index, text_embeddings, noise_pred_original, clip_guidance_scale,
        )
        delta = (noise_pred - before).float()
        log["steps"].append({
            "index": int(index),
            "loss": log.get("loss"),
            "response": log.get("response"),
            "delta_norm": float(delta.norm()),
            "delta_finite": bool(torch.isfinite(delta).all()),
            "delta_nonzero": bool(torch.count_nonzero(delta) > 0),
        })
        return noise_pred, latents_out

    pipe.cond_fn = cond_fn


def response_of_image(image_hwc, backbone, readout, indices, device) -> float:
    image = torch.from_numpy(np.ascontiguousarray(image_hwc)).permute(2, 0, 1)[None]
    image = image.to(device=device, dtype=torch.float32)
    resized = F.interpolate(image, size=224, mode="bilinear")
    mean = torch.as_tensor(CLIP_MEAN, device=device, dtype=torch.float32).view(1, 3, 1, 1)
    std = torch.as_tensor(CLIP_STD, device=device, dtype=torch.float32).view(1, 3, 1, 1)
    normalized = (resized - mean) / std
    with torch.no_grad():
        embedding = embedding_of(backbone, normalized)
        predicted = readout.forward_higher(embedding, embedding, embedding, [READOUT_KEY]).reshape(-1)
    return float(predicted[indices].mean())


def generate(pipe, log, steps: int, scale: float, seed: int, device, latents=None, desc: str | None = None) -> dict:
    log["steps"] = []
    log["loss"] = None
    log["response"] = None
    torch.cuda.reset_peak_memory_stats(device)
    generator = torch.Generator(device=device).manual_seed(seed)
    original_step = pipe.scheduler.step
    bar = tqdm(total=steps, desc=desc or f"steps {steps} scale {scale:g}", dynamic_ncols=True, file=sys.stderr)

    def ticking(*args, **kwargs):
        result = original_step(*args, **kwargs)
        last = log["steps"][-1] if log["steps"] else {}
        bar.set_postfix(
            loss=None if last.get("loss") is None else f"{last['loss']:.4f}",
            grad=None if last.get("delta_norm") is None else f"{last['delta_norm']:.3e}",
            scale=f"{scale:g}",
        )
        bar.update(1)
        return result

    pipe.scheduler.step = ticking
    started = time.perf_counter()
    try:
        output = pipe(
            "",
            sag_scale=0.75,
            guidance_scale=0.0,
            num_inference_steps=steps,
            generator=generator,
            latents=None if latents is None else latents.clone(),
            clip_guidance_scale=scale,
            output_type="np",
        )
    finally:
        pipe.scheduler.step = original_step
        bar.close()
    elapsed = time.perf_counter() - started
    image = np.asarray(output.images)
    if isinstance(output.images, (list, tuple)):
        image = np.asarray(output.images[0])
    if image.ndim == 4:
        image = image[0]
    finite_steps = [row for row in log["steps"] if row["delta_finite"] and row["delta_nonzero"]]
    guided = scale > 0
    passed = (not guided) or (len(finite_steps) == steps and all(np.isfinite(row["loss"]) for row in log["steps"]))
    return {
        "steps": steps,
        "clip_guidance_scale": scale,
        "seed": seed,
        "sag_scale": 0.75,
        "cfg_scale": 0.0,
        "prompt": "",
        "elapsed_sec": elapsed,
        "peak_vram_mib": torch.cuda.max_memory_allocated(device) / (1024 ** 2),
        "passed": passed,
        "trace": log["steps"],
        "image": image,
    }


def save_image(image_hwc: np.ndarray, path: Path) -> None:
    array = np.clip(np.round(image_hwc * 255), 0, 255).astype(np.uint8)
    Image.fromarray(array).save(path)


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available")
    device = torch.device("cuda:0")
    OUT.mkdir(parents=True, exist_ok=True)
    import diffusers
    import transformers
    import laion_fmri

    subject = laion_fmri.load_subject("sub-01")
    indices_np = ffa1_output_indices(subject)
    print(f"loading {REPO}", file=sys.stderr, flush=True)
    pipe = load_pipe(load_original_pipeline_class(), device)
    print("loading encoder", file=sys.stderr, flush=True)
    readout = load_epoch100(9248, device)
    backbone = make_backbone(device)
    indices = torch.as_tensor(indices_np, device=device, dtype=torch.long)
    log = {"steps": []}
    pipe.brain_tweak = make_brain_tweak(backbone, readout, indices, log)
    attach_grad_probe(pipe, log)

    config = {
        "repo": REPO,
        "official_repo": "stabilityai/stable-diffusion-2-1-base",
        "checkpoint": str(CHECKPOINT),
        "roi": "FFA1",
        "n_ffa1": int(indices_np.size),
        "seed": 0,
        "cfg_scale": 0.0,
        "sag_scale": 0.75,
        "prompt": "",
        "scheduler": "DPMSolverMultistepScheduler",
        "objective": "negative mean predicted FFA1 response",
        "diffusers": diffusers.__version__,
        "transformers": transformers.__version__,
        "safety_checker": None,
        "device": torch.cuda.get_device_name(device),
    }
    (OUT / "config.json").write_text(json.dumps(config, indent=2))

    reports = []
    for steps, scale, name in ((2, 100.0, "grad100"), (2, 130.0, "grad130")):
        print(f"running {name}", file=sys.stderr, flush=True)
        result = generate(pipe, log, steps, scale, seed=0, device=device)
        result.pop("image")
        reports.append({"name": name, **result})
        print(
            f"{name} passed {result['passed']} peak {result['peak_vram_mib']:.0f} MiB "
            f"time {result['elapsed_sec']:.1f}s",
            file=sys.stderr,
            flush=True,
        )
        if not result["passed"]:
            (OUT / "metrics.json").write_text(json.dumps({"config": config, "runs": reports}, indent=2))
            raise RuntimeError(f"{name} did not pass the gradient check")

    for scale, name in ((0.0, "baseline50"), (100.0, "ffa1_scale100"), (130.0, "ffa1_scale130")):
        print(f"running {name}", file=sys.stderr, flush=True)
        result = generate(pipe, log, 50, scale, seed=0, device=device)
        image = result.pop("image")
        save_image(image, OUT / f"{name}.png")
        result["ffa1_response"] = response_of_image(image, backbone, readout, indices, device)
        reports.append({"name": name, **result})
        (OUT / "metrics.json").write_text(json.dumps({"config": config, "runs": reports}, indent=2))
        print(
            f"{name} response {result['ffa1_response']:.4f} peak {result['peak_vram_mib']:.0f} MiB "
            f"time {result['elapsed_sec']:.1f}s",
            file=sys.stderr,
            flush=True,
        )
        if scale > 0 and not result["passed"]:
            (OUT / "metrics.json").write_text(json.dumps({"config": config, "runs": reports}, indent=2))
            raise RuntimeError(f"{name} guidance was not finite")

    (OUT / "metrics.json").write_text(json.dumps({"config": config, "runs": reports}, indent=2))
    print(f"wrote {OUT}", file=sys.stderr)


if __name__ == "__main__":
    main()
