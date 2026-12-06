"""Extend FFA1, OFA, PPA, and EBA guidance from five seeds to twenty-five.

Seeds 0-4 keep the images and scores already written. Seeds 5-24 use the
same scale, pipeline, and initial-noise function. ROI scores are this
encoder's predictions. They are not measured fMRI responses, because the
encoder that guides sampling is also the encoder that scores the images.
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
from scipy import stats
from tqdm import tqdm

from laion_pipeline.dataset import CLIP_MEAN, CLIP_STD
from laion_pipeline.guidance import (
    attach_grad_probe,
    generate,
    load_original_pipeline_class,
    load_pipe,
    make_brain_tweak,
    save_image,
)
from laion_pipeline.guidance_rois import (
    CLIP_GROUPS,
    CLIP_ID,
    COMPARE,
    OUT as PREVIOUS_OUT,
    SCORE_ROIS,
    SCALE,
    clip_categories,
    load_clip,
    load_png,
    roi_index_map,
    roi_responses,
)
from laion_pipeline.guidance_seeds import initial_latents, latent_sha256
from laion_pipeline.roi_eval import CHECKPOINT, load_epoch100
from laion_pipeline.train import embedding_of, make_backbone

OUT = (AXON_PROJECT / "runs/sub-01/roi_selectivity25")
CACHE = (AXON_PROJECT / "cache/sub-01_replication_higher.npz")
GUIDE = ("FFA1", "OFA", "PPA", "EBA")
OLD_SEEDS = range(5)
NEW_SEEDS = range(5, 25)
LIMITATION = (
    "The same epoch-100 encoder provides the guidance target and the ROI scores. "
    "A higher score means a higher predicted response from this encoder. "
    "It does not show that the measured fMRI response increased."
)


def summarize_values(values: list[float]) -> dict:
    array = np.asarray(values, dtype=np.float64)
    if array.size < 2:
        raise ValueError("need at least two values")
    mean = float(array.mean())
    std = float(array.std(ddof=1))
    half = float(stats.t.ppf(0.975, array.size - 1) * std / np.sqrt(array.size))
    return {
        "n": int(array.size),
        "mean": mean,
        "std": std,
        "ci95": [mean - half, mean + half],
    }


def paired_deltas(rows: list[dict]) -> dict[str, dict[str, list[float]]]:
    by_key = {(row["seed"], row["guidance_roi"]): row for row in rows}
    seeds = sorted({row["seed"] for row in rows})
    deltas = {target: {roi: [] for roi in SCORE_ROIS} for target in GUIDE}
    for target in GUIDE:
        for seed in seeds:
            base = by_key[(seed, "baseline")]["roi_response"]
            guided = by_key[(seed, target)]["roi_response"]
            for roi in SCORE_ROIS:
                deltas[target][roi].append(guided[roi] - base[roi])
    return deltas


def standardized_selectivity(deltas: dict, reference_std: dict[str, float]) -> dict:
    """Scale each ROI's paired increase by that ROI's reference standard deviation."""
    for roi, scale in reference_std.items():
        if scale <= 0:
            raise ValueError(f"{roi} reference scale is not positive")
    result = {}
    for target, per_roi in deltas.items():
        z_values = {
            roi: [value / reference_std[roi] for value in values]
            for roi, values in per_roi.items()
        }
        index = []
        n = len(z_values[target])
        for item in range(n):
            others = [z_values[roi][item] for roi in SCORE_ROIS if roi != target]
            index.append(z_values[target][item] - float(np.mean(others)))
        result[target] = {
            "z_delta": {roi: summarize_values(z_values[roi]) for roi in SCORE_ROIS},
            "selectivity_index": summarize_values(index),
        }
    return result


def condition_contrast(rows: list[dict], left: str, right: str) -> dict:
    by_key = {(row["seed"], row["guidance_roi"]): row for row in rows}
    seeds = sorted({row["seed"] for row in rows})
    roi_gap = {roi: [] for roi in SCORE_ROIS}
    clip_gap = {name: [] for name, _ in CLIP_GROUPS}
    for seed in seeds:
        a = by_key[(seed, left)]
        b = by_key[(seed, right)]
        for roi in SCORE_ROIS:
            roi_gap[roi].append(a["roi_response"][roi] - b["roi_response"][roi])
        for name, _ in CLIP_GROUPS:
            clip_gap[name].append(a["clip_category"][name] - b["clip_category"][name])
    return {
        "encoder_prediction": {roi: summarize_values(roi_gap[roi]) for roi in SCORE_ROIS},
        "clip_category": {name: summarize_values(clip_gap[name]) for name, _ in CLIP_GROUPS},
        "note": "CLIP gaps describe the picture category. Encoder gaps are predicted responses from the guiding encoder.",
    }


def _normalized_batch(images, device) -> torch.Tensor:
    frames = []
    mean = torch.as_tensor(CLIP_MEAN, device=device, dtype=torch.float32).view(1, 3, 1, 1)
    std = torch.as_tensor(CLIP_STD, device=device, dtype=torch.float32).view(1, 3, 1, 1)
    for image in images:
        frame = torch.from_numpy(np.ascontiguousarray(image)).permute(2, 0, 1)[None]
        frame = frame.to(device=device, dtype=torch.float32)
        if float(frame.max()) > 1.5:
            frame = frame / 255.0
        frame = F.interpolate(frame, size=224, mode="bilinear")
        frames.append((frame - mean) / std)
    return torch.cat(frames, dim=0)


def natural_reference(device, indices: dict[str, torch.Tensor], backbone, readout, batch_size: int = 32) -> dict:
    """Mean and SD of encoder ROI predictions on the 641 shared LAION test images.

    Images use the same bilinear 224 path as the guidance scores. The values
    are predicted responses, not the recorded betas.
    """
    import laion_fmri

    from laion_fmri.stimuli import load_stimuli

    names = np.load(CACHE)["test_image"]
    subject = laion_fmri.load_subject("sub-01")
    stimuli = load_stimuli(subject._data_dir)
    collected = {roi: [] for roi in SCORE_ROIS}
    for start in tqdm(range(0, len(names), batch_size), desc="reference images", file=sys.stderr):
        batch_names = names[start:start + batch_size]
        images = [np.asarray(stimuli.images.get(str(name), as_displayed=True)) for name in batch_names]
        normalized = _normalized_batch(images, device)
        with torch.no_grad():
            embedding = embedding_of(backbone, normalized)
            predicted = readout.forward_higher(embedding, embedding, embedding, ["1"])
        for roi, index in indices.items():
            collected[roi].extend(predicted[:, index].mean(dim=1).detach().cpu().tolist())
    reference = {}
    for roi, values in collected.items():
        array = np.asarray(values, dtype=np.float64)
        reference[roi] = {
            "n": int(array.size),
            "mean": float(array.mean()),
            "std": float(array.std(ddof=1)),
        }
    return {
        "source": "sub-01 shared LAION test images",
        "n_images": int(len(names)),
        "preprocessing": "bilinear resize to 224 and OpenAI CLIP normalization",
        "quantity": "encoder predicted ROI mean, not measured fMRI",
        "rois": reference,
    }


def _write_record(path: Path, result: dict, image, guidance_roi: str, digest: str, responses: dict, categories: dict, gpu_name: str) -> None:
    result.pop("trace", None)
    result.pop("image", None)
    result.update({
        "guidance_roi": guidance_roi,
        "latent_sha256": digest,
        "image": str(path),
        "reused": False,
        "gpu": gpu_name,
        "roi_response": responses,
        "clip_category": categories,
    })
    path.with_suffix(".json").write_text(json.dumps(result, indent=2))


def run_seeds(seeds: list[int], out_dir: Path) -> None:
    if any(seed < 5 or seed > 24 for seed in seeds):
        raise ValueError("this run adds seeds 5-24 and does not rewrite seeds 0-4")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available")
    device = torch.device("cuda:0")
    out_dir.mkdir(parents=True, exist_ok=True)
    import laion_fmri

    subject = laion_fmri.load_subject("sub-01")
    numpy_indices = roi_index_map(subject)
    counts_path = out_dir / "roi_counts.json"
    if not counts_path.exists():
        counts_path.write_text(json.dumps({name: int(index.size) for name, index in numpy_indices.items()}, indent=2))
    pipe = load_pipe(load_original_pipeline_class(), device)
    readout = load_epoch100(9248, device)
    backbone = make_backbone(device)
    indices = {
        name: torch.as_tensor(index, device=device, dtype=torch.long)
        for name, index in numpy_indices.items()
    }
    log = {"steps": []}
    attach_grad_probe(pipe, log)
    pipe.brain_tweak = make_brain_tweak(backbone, readout, indices["FFA1"], log)
    clip_model, clip_processor = load_clip(device)
    gpu_name = torch.cuda.get_device_name(device)

    for seed in tqdm(seeds, desc="seeds", dynamic_ncols=True, file=sys.stderr):
        needed = ["baseline", *GUIDE]
        if all((out_dir / f"seed{seed}_{name}.json").exists() for name in needed):
            continue
        latents = initial_latents(seed, torch.float16, torch.device("cpu"))
        digest = latent_sha256(latents)
        latents = latents.to(device=device, dtype=pipe.unet.dtype)
        jobs = (("baseline", 0.0, "FFA1"),) + tuple((roi, SCALE, roi) for roi in GUIDE)
        for name, scale, tweak_roi in jobs:
            pipe.brain_tweak = make_brain_tweak(backbone, readout, indices[tweak_roi], log)
            result = generate(
                pipe, log, 50, scale, seed, device,
                latents=latents, desc=f"seed {seed} {name}",
            )
            image = result.pop("image")
            path = out_dir / f"seed{seed}_{name}.png"
            save_image(image, path)
            _write_record(
                path, result, image, name, digest,
                roi_responses(image, backbone, readout, indices, device),
                clip_categories(clip_model, clip_processor, image, device),
                gpu_name,
            )
            if latent_sha256(latents) != digest:
                raise RuntimeError(f"seed {seed} {name} changed the initial noise")
            print(
                f"seed {seed} {name} {result['elapsed_sec']:.1f}s {result['peak_vram_mib']:.0f} MiB",
                file=sys.stderr, flush=True,
            )


def load_rows() -> list[dict]:
    rows = []
    for seed in OLD_SEEDS:
        for name in COMPARE:
            path = PREVIOUS_OUT / f"seed{seed}_{name}.json"
            if not path.exists():
                raise FileNotFoundError(path)
            rows.append(json.loads(path.read_text()))
    for seed in NEW_SEEDS:
        for name in COMPARE:
            path = OUT / f"seed{seed}_{name}.json"
            if not path.exists():
                raise FileNotFoundError(path)
            rows.append(json.loads(path.read_text()))
    return rows


def collect(rows: list[dict], reference: dict) -> dict:
    deltas = paired_deltas(rows)
    reference_std = {roi: reference["rois"][roi]["std"] for roi in SCORE_ROIS}
    raw = {
        target: {roi: summarize_values(values) for roi, values in per_roi.items()}
        for target, per_roi in deltas.items()
    }
    by_name = {}
    for name in COMPARE:
        chosen = [row for row in rows if row["guidance_roi"] == name]
        by_name[name] = {
            "encoder_prediction": {
                roi: summarize_values([row["roi_response"][roi] for row in chosen])
                for roi in SCORE_ROIS
            },
            "clip_category": {
                category: summarize_values([row["clip_category"][category] for row in chosen])
                for category, _ in CLIP_GROUPS
            },
        }
    generated = [row for row in rows if row["seed"] >= 5 and not row["reused"]]
    return {
        "checkpoint": str(CHECKPOINT),
        "scale": SCALE,
        "seeds": list(range(25)),
        "reused_seeds": list(OLD_SEEDS),
        "new_seeds": list(NEW_SEEDS),
        "limitation": LIMITATION,
        "clip_model": CLIP_ID,
        "clip_note": (
            "OpenAI CLIP ViT-B/32 probabilities for face, place, body, and text. "
            "These describe the generated picture. They are separate from the encoder predictions "
            "and they are not fMRI measurements."
        ),
        "reference": reference,
        "raw_paired_delta": raw,
        "standardized_selectivity": standardized_selectivity(deltas, reference_std),
        "ffa1_minus_ofa": condition_contrast(rows, "FFA1", "OFA"),
        "condition_summary": by_name,
        "elapsed_sec_new_seeds": {
            name: summarize_values([
                row["elapsed_sec"] for row in generated if row["guidance_roi"] == name
            ])
            for name in COMPARE
        },
        "peak_vram_mib_new_seeds": {
            name: summarize_values([
                row["peak_vram_mib"] for row in generated if row["guidance_roi"] == name
            ])
            for name in COMPARE
        },
        "all_passed": all(row["passed"] for row in rows),
        "shared_noise": {
            str(seed): len({row["latent_sha256"] for row in rows if row["seed"] == seed}) == 1
            for seed in range(25)
        },
    }


def _record(seed: int, name: str) -> dict:
    folder = PREVIOUS_OUT if seed < 5 else OUT
    return json.loads((folder / f"seed{seed}_{name}.json").read_text())


def write_ffa_gallery(summary: dict) -> None:
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(25, 3, figsize=(8, 42))
    for row, seed in enumerate(range(25)):
        for column, name in enumerate(("baseline", "FFA1", "OFA")):
            record = _record(seed, name)
            axes[row, column].imshow(load_png(Path(record["image"])))
            axes[row, column].set_xticks([])
            axes[row, column].set_yticks([])
            ffa1 = record["roi_response"]["FFA1"]
            ofa = record["roi_response"]["OFA"]
            top = max(record["clip_category"], key=record["clip_category"].get)
            axes[row, column].set_title(
                f"seed {seed} {name}\nFFA1 {ffa1:.2f}  OFA {ofa:.2f}  CLIP {top}",
                fontsize=7,
            )
    figure.suptitle("Same seed, shared noise. Encoder scores are predictions, not measured fMRI.", fontsize=11)
    figure.tight_layout()
    figure.savefig(OUT / "gallery_ffa1_ofa.png", dpi=80)
    plt.close(figure)

    labels = list(SCORE_ROIS)
    matrix = np.array([
        [summary["standardized_selectivity"][target]["z_delta"][roi]["mean"] for roi in labels]
        for target in GUIDE
    ])
    heat, axis = plt.subplots(figsize=(10, 3.4))
    image = axis.imshow(matrix, cmap="coolwarm", vmin=-1.5, vmax=1.5)
    axis.set_xticks(range(len(labels)), labels, rotation=45, ha="right")
    axis.set_yticks(range(len(GUIDE)), GUIDE)
    axis.set_xlabel("scored ROI")
    axis.set_ylabel("guided ROI")
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            axis.text(j, i, f"{matrix[i, j]:.2f}", ha="center", va="center", fontsize=7)
    heat.colorbar(image, ax=axis, label="paired increase / natural-image SD")
    heat.tight_layout()
    heat.savefig(OUT / "selectivity_z.png", dpi=120)
    plt.close(heat)

    html = [
        "<html><body>",
        "<p>Columns are the same seed. FFA1 and OFA can be compared for a whole face, a face part, or a non-human face.</p>",
        "<p>Numbers elsewhere are encoder predictions or CLIP categories, not measured fMRI.</p>",
        "<table><tr><th>seed</th><th>baseline</th><th>FFA1</th><th>OFA</th></tr>",
    ]
    for seed in range(25):
        cells = []
        for name in ("baseline", "FFA1", "OFA"):
            source = Path(_record(seed, name)["image"])
            relative = Path(__import__("os").path.relpath(source, OUT)).as_posix()
            cells.append(f"<td><img src='{relative}' width='240'></td>")
        html.append(f"<tr><td>{seed}</td>{''.join(cells)}</tr>")
    html.append("</table></body></html>")
    (OUT / "gallery_ffa1_ofa.html").write_text("\n".join(html))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", default="")
    parser.add_argument("--merge", action="store_true")
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    if args.merge:
        device = torch.device("cuda:0")
        import laion_fmri

        subject = laion_fmri.load_subject("sub-01")
        numpy_indices = roi_index_map(subject)
        readout = load_epoch100(9248, device)
        backbone = make_backbone(device)
        indices = {
            name: torch.as_tensor(index, device=device, dtype=torch.long)
            for name, index in numpy_indices.items()
        }
        reference_path = args.out / "natural_reference.json"
        if reference_path.exists():
            reference = json.loads(reference_path.read_text())
        else:
            reference = natural_reference(device, indices, backbone, readout)
            reference_path.write_text(json.dumps(reference, indent=2))
        summary = collect(load_rows(), reference)
        if not all(summary["shared_noise"].values()):
            raise RuntimeError("a seed does not share one initial noise")
        args.out.joinpath("summary.json").write_text(json.dumps(summary, indent=2))
        write_ffa_gallery(summary)
        print(f"wrote {args.out / 'gallery_ffa1_ofa.png'}", file=sys.stderr)
        return
    seeds = [int(part) for part in args.seeds.split(",") if part]
    if not seeds:
        raise SystemExit("pass --seeds or --merge")
    run_seeds(seeds, args.out)


if __name__ == "__main__":
    main()
