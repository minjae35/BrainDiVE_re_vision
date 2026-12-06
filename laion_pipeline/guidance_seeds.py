"""Five-seed FFA1 comparison of baseline, scale 100, and scale 130.

Images from one seed share the initial noise. A separate OpenAI CLIP
ViT-B/32 scores whether the picture looks like a face. That score is not
an fMRI measurement and does not validate the encoder.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from laion_pipeline.axon_paths import PROJECT as AXON_PROJECT

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

from laion_pipeline.guidance import (
    REPO,
    ffa1_output_indices,
    generate,
    load_original_pipeline_class,
    load_pipe,
    make_brain_tweak,
    attach_grad_probe,
    response_of_image,
    save_image,
)
from laion_pipeline.roi_eval import CHECKPOINT, load_epoch100
from laion_pipeline.train import make_backbone

OUT = (AXON_PROJECT / "runs/sub-01/ffa1_scale_seeds")
CONDITIONS = (("baseline", 0.0), ("scale100", 100.0), ("scale130", 130.0))
FACE_PROMPTS = ("a photo of a human face", "a close-up portrait of a person's face")
OTHER_PROMPTS = ("a photo of an animal", "a photo of a landscape", "a photo of an object")
CLIP_ID = "openai/clip-vit-base-patch32"


def initial_latents(seed: int, dtype, device) -> torch.Tensor:
    generator = torch.Generator(device="cpu").manual_seed(seed)
    latents = torch.randn(1, 4, 64, 64, generator=generator, dtype=torch.float32)
    return latents.to(device=device, dtype=dtype)


def latent_sha256(latents: torch.Tensor) -> str:
    raw = latents.detach().float().cpu().numpy().tobytes()
    return hashlib.sha256(raw).hexdigest()


def condition_stats(values: list[float]) -> dict:
    array = np.asarray(values, dtype=np.float64)
    if array.size < 2:
        raise ValueError("need at least two values")
    return {
        "n": int(array.size),
        "mean": float(array.mean()),
        "std": float(array.std(ddof=1)),
    }


def model_revision() -> dict:
    from huggingface_hub import hf_hub_download, model_info

    info = model_info(REPO)
    unet = json.loads(Path(hf_hub_download(REPO, "unet/config.json")).read_text())
    scheduler = json.loads(Path(hf_hub_download(REPO, "scheduler/scheduler_config.json")).read_text())
    text = json.loads(Path(hf_hub_download(REPO, "text_encoder/config.json")).read_text())
    return {
        "repo": REPO,
        "revision": info.sha,
        "official_repo": "stabilityai/stable-diffusion-2-1-base",
        "official_repo_access": "401 without a license token; weights were not byte-compared",
        "model_card": "Stable Diffusion v2-1-base, 512-base-ema fine-tuned for 220k steps, OpenCLIP-ViT/H text encoder",
        "unet_sample_size": unet.get("sample_size"),
        "cross_attention_dim": unet.get("cross_attention_dim"),
        "attention_head_dim": unet.get("attention_head_dim"),
        "prediction_type": scheduler.get("prediction_type"),
        "text_hidden_size": text.get("hidden_size"),
        "compatibility": (
            "sample_size 64 is the 512 px SD 2.1-base, not the 768 px model. "
            "prediction_type epsilon matches that base checkpoint; the 768 model uses v-prediction. "
            "cross_attention_dim 1024 and text hidden size 1024 match its OpenCLIP-ViT/H text encoder. "
            "attention_head_dim ends in 20, which is the head count the original SAG code uses."
        ),
    }


def load_face_clip(device):
    from transformers import CLIPModel, CLIPProcessor

    model = CLIPModel.from_pretrained(CLIP_ID).to(device)
    model.eval()
    processor = CLIPProcessor.from_pretrained(CLIP_ID)
    return model, processor


def clip_face_probability(model, processor, image_hwc, device) -> float:
    """Zero-shot face probability from OpenAI CLIP ViT-B/32.

    This model is not the OpenCLIP ViT-B/16 backbone used by the encoder.
    The probability does not measure a brain response.
    """
    image = Image.fromarray(np.clip(np.round(image_hwc * 255), 0, 255).astype(np.uint8))
    prompts = list(FACE_PROMPTS) + list(OTHER_PROMPTS)
    batch = processor(text=prompts, images=image, return_tensors="pt", padding=True)
    batch = {key: value.to(device) for key, value in batch.items()}
    with torch.no_grad():
        logits = model(**batch).logits_per_image[0].float()
    probability = torch.softmax(logits, dim=0)
    return float(probability[: len(FACE_PROMPTS)].sum())


def run_seeds(seeds: list[int], out_dir: Path) -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available")
    device = torch.device("cuda:0")
    out_dir.mkdir(parents=True, exist_ok=True)
    revision_path = out_dir / "model_revision.json"
    try:
        fd = os.open(revision_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
    except FileExistsError:
        pass
    else:
        with os.fdopen(fd, "w") as handle:
            json.dump(model_revision(), handle, indent=2)

    import laion_fmri

    subject = laion_fmri.load_subject("sub-01")
    indices_np = ffa1_output_indices(subject)
    pipe = load_pipe(load_original_pipeline_class(), device)
    readout = load_epoch100(9248, device)
    backbone = make_backbone(device)
    indices = torch.as_tensor(indices_np, device=device, dtype=torch.long)
    log = {"steps": []}
    pipe.brain_tweak = make_brain_tweak(backbone, readout, indices, log)
    attach_grad_probe(pipe, log)
    clip_model, clip_processor = load_face_clip(device)

    for seed in tqdm(seeds, desc="seeds", dynamic_ncols=True, file=sys.stderr):
        latents = initial_latents(seed, pipe.unet.dtype, device)
        digest = latent_sha256(latents)
        rows = []
        for name, scale in CONDITIONS:
            result = generate(
                pipe, log, 50, scale, seed, device,
                latents=latents, desc=f"seed {seed} {name}",
            )
            image = result.pop("image")
            path = out_dir / f"seed{seed}_{name}.png"
            save_image(image, path)
            result.pop("trace", None)
            result["ffa1_response"] = response_of_image(image, backbone, readout, indices, device)
            result["clip_face_probability"] = clip_face_probability(clip_model, clip_processor, image, device)
            result["latent_sha256"] = digest
            result["image"] = path.name
            rows.append(result)
            print(
                f"seed {seed} {name} ffa1 {result['ffa1_response']:.4f} "
                f"clip {result['clip_face_probability']:.3f} "
                f"{result['elapsed_sec']:.1f}s {result['peak_vram_mib']:.0f} MiB",
                file=sys.stderr, flush=True,
            )
        if len({row["latent_sha256"] for row in rows}) != 1:
            raise RuntimeError(f"seed {seed} did not share one initial noise")
        (out_dir / f"seed{seed}.json").write_text(json.dumps({"seed": seed, "runs": rows}, indent=2))


def collect(out_dir: Path) -> dict:
    records = []
    for seed in range(5):
        path = out_dir / f"seed{seed}.json"
        if not path.exists():
            raise FileNotFoundError(path)
        records.append(json.loads(path.read_text()))
    by_condition = {}
    for name, scale in CONDITIONS:
        rows = [row for record in records for row in record["runs"] if row["clip_guidance_scale"] == scale]
        if len(rows) != 5:
            raise RuntimeError(f"{name} has {len(rows)} images")
        by_condition[name] = {
            "clip_guidance_scale": scale,
            "ffa1_response": condition_stats([row["ffa1_response"] for row in rows]),
            "elapsed_sec": condition_stats([row["elapsed_sec"] for row in rows]),
            "peak_vram_mib": condition_stats([row["peak_vram_mib"] for row in rows]),
            "clip_face_probability": condition_stats([row["clip_face_probability"] for row in rows]),
            "per_seed": [
                {
                    "seed": row["seed"],
                    "ffa1_response": row["ffa1_response"],
                    "clip_face_probability": row["clip_face_probability"],
                    "elapsed_sec": row["elapsed_sec"],
                    "peak_vram_mib": row["peak_vram_mib"],
                    "passed": row["passed"],
                }
                for row in rows
            ],
        }
    paired = []
    for record in records:
        by_scale = {row["clip_guidance_scale"]: row for row in record["runs"]}
        paired.append({
            "seed": record["seed"],
            "scale100_minus_baseline": by_scale[100.0]["ffa1_response"] - by_scale[0.0]["ffa1_response"],
            "scale130_minus_baseline": by_scale[130.0]["ffa1_response"] - by_scale[0.0]["ffa1_response"],
            "scale100_minus_scale130": by_scale[100.0]["ffa1_response"] - by_scale[130.0]["ffa1_response"],
            "shared_latent": len({row["latent_sha256"] for row in record["runs"]}) == 1,
        })
    above = {
        "scale100": int(sum(item["scale100_minus_baseline"] > 0 for item in paired)),
        "scale130": int(sum(item["scale130_minus_baseline"] > 0 for item in paired)),
        "scale100_above_scale130": int(sum(item["scale100_minus_scale130"] > 0 for item in paired)),
    }
    return {
        "checkpoint": str(CHECKPOINT),
        "roi": "FFA1",
        "seeds": list(range(5)),
        "clip_model": CLIP_ID,
        "clip_note": (
            "OpenAI CLIP ViT-B/32 zero-shot face probability. "
            "It is not the encoder backbone and it does not measure an fMRI response."
        ),
        "conditions": by_condition,
        "paired": paired,
        "seeds_higher": above,
        "selection": "No scale is chosen from seed 0 alone.",
        "model_revision": json.loads((out_dir / "model_revision.json").read_text()),
    }


def write_gallery(out_dir: Path, summary: dict) -> None:
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(5, 3, figsize=(9, 14))
    for row, seed in enumerate(range(5)):
        for column, (name, _) in enumerate(CONDITIONS):
            image = np.asarray(Image.open(out_dir / f"seed{seed}_{name}.png"))
            axes[row, column].imshow(image)
            axes[row, column].set_xticks([])
            axes[row, column].set_yticks([])
            stats = summary["conditions"][name]["per_seed"][row]
            axes[row, column].set_title(
                f"seed {seed} {name}\nFFA1 {stats['ffa1_response']:.3f}  CLIP {stats['clip_face_probability']:.2f}",
                fontsize=8,
            )
    figure.tight_layout()
    figure.savefig(out_dir / "gallery.png", dpi=120)
    plt.close(figure)
    html = ["<html><body><table>"]
    html.append("<tr><th>seed</th><th>baseline</th><th>scale 100</th><th>scale 130</th></tr>")
    for seed in range(5):
        cells = []
        for name, _ in CONDITIONS:
            cells.append(f"<td><img src='seed{seed}_{name}.png' width='256'></td>")
        html.append(f"<tr><td>{seed}</td>{''.join(cells)}</tr>")
    html.append("</table><p>CLIP face scores are not fMRI measurements.</p></body></html>")
    (out_dir / "gallery.html").write_text("\n".join(html))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", default="")
    parser.add_argument("--merge", action="store_true")
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    if args.merge:
        summary = collect(args.out)
        args.out.joinpath("summary.json").write_text(json.dumps(summary, indent=2))
        write_gallery(args.out, summary)
        print(f"wrote {args.out / 'gallery.png'}", file=sys.stderr)
        return
    seeds = [int(part) for part in args.seeds.split(",") if part]
    if not seeds:
        raise SystemExit("pass --seeds or --merge")
    run_seeds(seeds, args.out)


if __name__ == "__main__":
    main()
