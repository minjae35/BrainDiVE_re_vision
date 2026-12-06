"""OFA, PPA, and EBA guidance at scale 100, seeds 0-4.

Baseline and FFA1 scale-100 images from the earlier shared-noise run are
reused when their settings match. Each image is scored on every encoder
ROI. OpenAI CLIP ViT-B/32 supplies face, place, body, and text probabilities.
Those probabilities are not fMRI measurements.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from laion_pipeline.axon_paths import PROJECT as AXON_PROJECT

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from tqdm import tqdm

from laion_pipeline.dataset import CLIP_MEAN, CLIP_STD, READOUT_KEY
from laion_pipeline.guidance import (
    attach_grad_probe,
    generate,
    load_original_pipeline_class,
    load_pipe,
    make_brain_tweak,
    save_image,
)
from laion_pipeline.guidance_seeds import initial_latents, latent_sha256
from laion_pipeline.masks import MASK_SOURCE, higher_visual_mask
from laion_pipeline.roi_eval import CHECKPOINT, load_epoch100
from laion_pipeline.rois import encoder_indices
from laion_pipeline.train import embedding_of, make_backbone

OUT = (AXON_PROJECT / "runs/sub-01/roi_selectivity")
PREVIOUS = (AXON_PROJECT / "runs/sub-01/ffa1_scale_seeds")
GENERATE = ("OFA", "PPA", "EBA")
COMPARE = ("baseline", "FFA1", "OFA", "PPA", "EBA")
SCORE_ROIS = ("FFA1", "FFA2", "OFA", "PPA", "OPA", "EBA", "FBA", "VWFA1", "VWFA2")
SCALE = 100.0
CLIP_ID = "openai/clip-vit-base-patch32"
CLIP_GROUPS = (
    ("face", ("a photo of a human face", "a close-up portrait of a person's face")),
    ("place", ("a photo of a place", "a photo of a landscape or a room")),
    ("body", ("a photo of a human body", "a photo of a person's body")),
    ("text", ("a photo of written text", "a photo of letters or words")),
)


def grouped_softmax(logits: torch.Tensor, groups: tuple[tuple[str, tuple[str, ...]], ...]) -> dict[str, float]:
    probability = torch.softmax(logits.float(), dim=0)
    scores = {}
    start = 0
    for name, prompts in groups:
        stop = start + len(prompts)
        scores[name] = float(probability[start:stop].sum())
        start = stop
    if start != int(logits.shape[0]):
        raise ValueError("group sizes do not match the logits")
    return scores


def baseline_is_reusable(record: dict, expected_sha: str) -> bool:
    rows = [row for row in record["runs"] if row["clip_guidance_scale"] == 0.0]
    if len(rows) != 1:
        return False
    row = rows[0]
    return (
        row["steps"] == 50
        and row["sag_scale"] == 0.75
        and row["cfg_scale"] == 0.0
        and row["prompt"] == ""
        and row["passed"] is True
        and row["latent_sha256"] == expected_sha
    )


def roi_index_map(subject) -> dict[str, np.ndarray]:
    higher = higher_visual_mask(subject)
    mapping = {}
    for name in SCORE_ROIS:
        mapped = encoder_indices(higher, subject.get_roi_mask(name, mask_source=MASK_SOURCE))
        if mapped["n_in_encoder"] == 0:
            raise RuntimeError(f"{name} has no encoder voxels")
        mapping[name] = mapped["indices"]
    return mapping


def load_png(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0


def roi_responses(image_hwc, backbone, readout, indices: dict[str, torch.Tensor], device) -> dict[str, float]:
    image = torch.from_numpy(np.ascontiguousarray(image_hwc)).permute(2, 0, 1)[None]
    image = image.to(device=device, dtype=torch.float32)
    resized = F.interpolate(image, size=224, mode="bilinear")
    mean = torch.as_tensor(CLIP_MEAN, device=device, dtype=torch.float32).view(1, 3, 1, 1)
    std = torch.as_tensor(CLIP_STD, device=device, dtype=torch.float32).view(1, 3, 1, 1)
    normalized = (resized - mean) / std
    with torch.no_grad():
        embedding = embedding_of(backbone, normalized)
        predicted = readout.forward_higher(embedding, embedding, embedding, [READOUT_KEY]).reshape(-1)
    return {name: float(predicted[index].mean()) for name, index in indices.items()}


def load_clip(device):
    from transformers import CLIPModel, CLIPProcessor

    model = CLIPModel.from_pretrained(CLIP_ID).to(device)
    model.eval()
    processor = CLIPProcessor.from_pretrained(CLIP_ID)
    return model, processor


def clip_categories(model, processor, image_hwc, device) -> dict[str, float]:
    image = Image.fromarray(np.clip(np.round(image_hwc * 255), 0, 255).astype(np.uint8))
    prompts = [prompt for _, group in CLIP_GROUPS for prompt in group]
    batch = processor(text=prompts, images=image, return_tensors="pt", padding=True)
    batch = {key: value.to(device) for key, value in batch.items()}
    with torch.no_grad():
        logits = model(**batch).logits_per_image[0]
    return grouped_softmax(logits, CLIP_GROUPS)


def _mean_std(values: list[float]) -> dict:
    array = np.asarray(values, dtype=np.float64)
    return {"n": int(array.size), "mean": float(array.mean()), "std": float(array.std(ddof=1))}


def selectivity_table(rows: list[dict]) -> dict:
    by_key = {(row["seed"], row["guidance_roi"]): row for row in rows}
    table = {}
    for target in ("FFA1", "OFA", "PPA", "EBA"):
        deltas = {roi: [] for roi in SCORE_ROIS}
        responses = {roi: [] for roi in SCORE_ROIS}
        largest = 0
        for seed in range(5):
            base = by_key[(seed, "baseline")]["roi_response"]
            guided = by_key[(seed, target)]["roi_response"]
            delta = {roi: guided[roi] - base[roi] for roi in SCORE_ROIS}
            for roi in SCORE_ROIS:
                deltas[roi].append(delta[roi])
                responses[roi].append(guided[roi])
            if max(delta, key=delta.get) == target:
                largest += 1
        off_target = [value for roi, values in deltas.items() if roi != target for value in values]
        table[target] = {
            "mean_response": {roi: _mean_std(responses[roi]) for roi in SCORE_ROIS},
            "mean_delta_from_baseline": {roi: _mean_std(deltas[roi]) for roi in SCORE_ROIS},
            "seeds_target_increased": int(sum(value > 0 for value in deltas[target])),
            "seeds_target_largest_increase": largest,
            "off_target_delta": _mean_std(off_target),
        }
    return table


def _record_reused(seed: int, guidance_roi: str, image_path: Path, previous: dict, responses: dict, categories: dict) -> dict:
    return {
        "seed": seed,
        "guidance_roi": guidance_roi,
        "clip_guidance_scale": previous["clip_guidance_scale"],
        "steps": previous["steps"],
        "sag_scale": previous["sag_scale"],
        "cfg_scale": previous["cfg_scale"],
        "prompt": previous["prompt"],
        "elapsed_sec": previous["elapsed_sec"],
        "peak_vram_mib": previous["peak_vram_mib"],
        "passed": previous["passed"],
        "latent_sha256": previous["latent_sha256"],
        "image": str(image_path),
        "reused": True,
        "roi_response": responses,
        "clip_category": categories,
    }


def run_seeds(seeds: list[int], out_dir: Path) -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available")
    device = torch.device("cuda:0")
    out_dir.mkdir(parents=True, exist_ok=True)
    import laion_fmri

    subject = laion_fmri.load_subject("sub-01")
    numpy_indices = roi_index_map(subject)
    counts = {name: int(index.size) for name, index in numpy_indices.items()}
    counts_path = out_dir / "roi_counts.json"
    if not counts_path.exists():
        counts_path.write_text(json.dumps(counts, indent=2))
    pipe = load_pipe(load_original_pipeline_class(), device)
    readout = load_epoch100(9248, device)
    backbone = make_backbone(device)
    indices = {
        name: torch.as_tensor(index, device=device, dtype=torch.long)
        for name, index in numpy_indices.items()
    }
    log = {"steps": []}
    attach_grad_probe(pipe, log)
    clip_model, clip_processor = load_clip(device)
    gpu_name = torch.cuda.get_device_name(device)

    for seed in tqdm(seeds, desc="seeds", dynamic_ncols=True, file=sys.stderr):
        latents = initial_latents(seed, torch.float16, torch.device("cpu"))
        digest = latent_sha256(latents)
        previous = json.loads((PREVIOUS / f"seed{seed}.json").read_text())
        if not baseline_is_reusable(previous, digest):
            raise RuntimeError(f"seed {seed} baseline does not match this noise and cannot be reused")
        by_scale = {row["clip_guidance_scale"]: row for row in previous["runs"]}
        if by_scale[SCALE]["latent_sha256"] != digest:
            raise RuntimeError(f"seed {seed} FFA1 image used different noise")
        reused_images = {
            "baseline": (PREVIOUS / f"seed{seed}_baseline.png", by_scale[0.0]),
            "FFA1": (PREVIOUS / f"seed{seed}_scale100.png", by_scale[SCALE]),
        }
        for name, (path, meta) in reused_images.items():
            image = load_png(path)
            record = _record_reused(
                seed, name, path, meta,
                roi_responses(image, backbone, readout, indices, device),
                clip_categories(clip_model, clip_processor, image, device),
            )
            record["gpu"] = gpu_name
            (out_dir / f"seed{seed}_{name}.json").write_text(json.dumps(record, indent=2))

        latents = latents.to(device=device, dtype=pipe.unet.dtype)
        for roi in GENERATE:
            pipe.brain_tweak = make_brain_tweak(backbone, readout, indices[roi], log)
            result = generate(
                pipe, log, 50, SCALE, seed, device,
                latents=latents, desc=f"seed {seed} {roi}",
            )
            image = result.pop("image")
            path = out_dir / f"seed{seed}_{roi}.png"
            save_image(image, path)
            result.pop("trace", None)
            result.update({
                "guidance_roi": roi,
                "latent_sha256": digest,
                "image": str(path),
                "reused": False,
                "gpu": gpu_name,
                "roi_response": roi_responses(image, backbone, readout, indices, device),
                "clip_category": clip_categories(clip_model, clip_processor, image, device),
            })
            if latent_sha256(latents) != digest:
                raise RuntimeError(f"seed {seed} {roi} changed the initial noise")
            (out_dir / f"seed{seed}_{roi}.json").write_text(json.dumps(result, indent=2))
            target = result["roi_response"][roi]
            print(
                f"seed {seed} {roi} target {target:.4f} "
                f"{result['elapsed_sec']:.1f}s {result['peak_vram_mib']:.0f} MiB",
                file=sys.stderr, flush=True,
            )


def collect(out_dir: Path) -> dict:
    rows = []
    for seed in range(5):
        for name in COMPARE:
            path = out_dir / f"seed{seed}_{name}.json"
            if not path.exists():
                raise FileNotFoundError(path)
            rows.append(json.loads(path.read_text()))
    baseline = [row for row in rows if row["guidance_roi"] == "baseline"]
    generated = [row for row in rows if row["guidance_roi"] in GENERATE]
    timing = {
        roi: _mean_std([row["elapsed_sec"] for row in generated if row["guidance_roi"] == roi])
        for roi in GENERATE
    }
    vram = {
        roi: _mean_std([row["peak_vram_mib"] for row in generated if row["guidance_roi"] == roi])
        for roi in GENERATE
    }
    clip = {}
    responses = {}
    for name in COMPARE:
        chosen = [row for row in rows if row["guidance_roi"] == name]
        clip[name] = {
            category: _mean_std([row["clip_category"][category] for row in chosen])
            for category, _ in CLIP_GROUPS
        }
        responses[name] = {
            roi: _mean_std([row["roi_response"][roi] for row in chosen])
            for roi in SCORE_ROIS
        }
    return {
        "checkpoint": str(CHECKPOINT),
        "scale": SCALE,
        "seeds": list(range(5)),
        "generated": list(GENERATE),
        "reused": "baseline and FFA1 scale 100 from runs/sub-01/ffa1_scale_seeds",
        "score_rois": list(SCORE_ROIS),
        "roi_counts": json.loads((out_dir / "roi_counts.json").read_text()),
        "clip_model": CLIP_ID,
        "clip_note": (
            "OpenAI CLIP ViT-B/32 zero-shot probabilities over face, place, body, and text. "
            "This is not the encoder backbone and it does not measure an fMRI response."
        ),
        "baseline_response": responses["baseline"],
        "guided_response": {name: responses[name] for name in ("FFA1", "OFA", "PPA", "EBA")},
        "clip_category": clip,
        "selectivity": selectivity_table(rows),
        "elapsed_sec": timing,
        "peak_vram_mib": vram,
        "baseline_elapsed_sec": _mean_std([row["elapsed_sec"] for row in baseline]),
        "baseline_peak_vram_mib": _mean_std([row["peak_vram_mib"] for row in baseline]),
        "all_passed": all(row["passed"] for row in rows),
        "shared_noise": {
            str(seed): len({row["latent_sha256"] for row in rows if row["seed"] == seed}) == 1
            for seed in range(5)
        },
    }


def write_gallery(out_dir: Path, summary: dict) -> None:
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(5, 5, figsize=(16, 16))
    for row, seed in enumerate(range(5)):
        for column, name in enumerate(COMPARE):
            record = json.loads((out_dir / f"seed{seed}_{name}.json").read_text())
            image = load_png(Path(record["image"]))
            axes[row, column].imshow(image)
            axes[row, column].set_xticks([])
            axes[row, column].set_yticks([])
            top = max(record["clip_category"], key=record["clip_category"].get)
            if name == "baseline":
                title = f"seed {seed} baseline\nCLIP {top}"
            else:
                response = record["roi_response"][name]
                title = f"seed {seed} {name}\n{name} {response:.2f}  CLIP {top}"
            axes[row, column].set_title(title, fontsize=8)
    figure.tight_layout()
    figure.savefig(out_dir / "gallery.png", dpi=110)
    plt.close(figure)

    labels = list(SCORE_ROIS)
    matrix = np.array([
        [summary["selectivity"][target]["mean_delta_from_baseline"][roi]["mean"] for roi in labels]
        for target in ("FFA1", "OFA", "PPA", "EBA")
    ])
    heat, axis = plt.subplots(figsize=(10, 3.4))
    image = axis.imshow(matrix, cmap="coolwarm", vmin=-0.2, vmax=1.2)
    axis.set_xticks(range(len(labels)), labels, rotation=45, ha="right")
    axis.set_yticks(range(4), ("FFA1", "OFA", "PPA", "EBA"))
    axis.set_xlabel("scored ROI")
    axis.set_ylabel("guided ROI")
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            axis.text(j, i, f"{matrix[i, j]:.2f}", ha="center", va="center", fontsize=7)
    heat.colorbar(image, ax=axis, label="mean response minus baseline")
    heat.tight_layout()
    heat.savefig(out_dir / "selectivity.png", dpi=120)
    plt.close(heat)

    html = ["<html><body><table>"]
    html.append("<tr><th>seed</th>" + "".join(f"<th>{name}</th>" for name in COMPARE) + "</tr>")
    for seed in range(5):
        cells = []
        for name in COMPARE:
            record = json.loads((out_dir / f"seed{seed}_{name}.json").read_text())
            source = Path(record["image"])
            relative = Path(os_rel(source, out_dir))
            cells.append(f"<td><img src='{relative}' width='220'></td>")
        html.append(f"<tr><td>{seed}</td>{''.join(cells)}</tr>")
    html.append("</table><p>CLIP categories are not fMRI measurements.</p></body></html>")
    (out_dir / "gallery.html").write_text("\n".join(html))


def os_rel(path: Path, start: Path) -> str:
    return Path(os_path_rel(path, start)).as_posix()


def os_path_rel(path: Path, start: Path) -> str:
    import os
    return os.path.relpath(path, start)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", default="")
    parser.add_argument("--merge", action="store_true")
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    if args.merge:
        summary = collect(args.out)
        if not all(summary["shared_noise"].values()):
            raise RuntimeError("a seed does not share one initial noise")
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
