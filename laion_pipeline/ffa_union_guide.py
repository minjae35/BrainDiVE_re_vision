"""Combined FFA versus thresholded OFA at scale 100.

FFA is the encoder columns in (FFA1 or FFA2) and faceVsOthers z>2: 293
voxels. OFA is the encoder columns in OFA and the same z>2 cut: 129
voxels. NSD t>2 and this LAION z>2 are not the same threshold. Existing
FFA1 images, baselines, and checkpoints are only read.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from laion_pipeline.axon_paths import PROJECT as AXON_PROJECT

import numpy as np
import torch
from tqdm import tqdm

from laion_pipeline.ffa_ofa_eval import DETAIL_GROUPS, HUMAN_PROTOCOL, score_image
from laion_pipeline.ffa_union import holm_adjust, two_sided_p
from laion_pipeline.guidance import (
    attach_grad_probe,
    generate,
    load_original_pipeline_class,
    load_pipe,
    make_brain_tweak,
    save_image,
)
from laion_pipeline.guidance_n25 import OUT as SEEDS_5_24, summarize_values
from laion_pipeline.guidance_rois import (
    OUT as SEEDS_0_4,
    SCORE_ROIS,
    load_png,
    roi_index_map,
    roi_responses,
)
from laion_pipeline.guidance_seeds import initial_latents, latent_sha256
from laion_pipeline.masks import MASK_SOURCE, higher_visual_mask
from laion_pipeline.roi_eval import CHECKPOINT, load_epoch100
from laion_pipeline.train import make_backbone

OUT = (AXON_PROJECT / "runs/sub-01/ffa_union_guidance")
OLD_EVAL = (AXON_PROJECT / "runs/sub-01/ffa_ofa_eval/image_scores.json")
PROTECTED = (SEEDS_0_4, SEEDS_5_24, (AXON_PROJECT / "runs/sub-01/full100"))
SCALE = 100.0
TARGETS = ("FFA", "OFA")
THRESHOLD_NOTE = (
    "NSD t>2 is a t statistic from the NSD faces localizer. "
    "LAION z>2 is a z statistic from faceVsOthers. "
    "The two cuts are not the same statistical criterion."
)


def encoder_columns(higher, roi) -> np.ndarray:
    """Column ids in the higher-visual readout for voxels in ``roi``."""
    higher = np.asarray(higher, dtype=bool)
    roi = np.asarray(roi, dtype=bool)
    if higher.shape != roi.shape:
        raise ValueError("encoder mask and ROI mask are not on the same axis")
    columns = np.flatnonzero(roi[higher])
    higher_ids = np.flatnonzero(higher)
    voxels = higher_ids[columns]
    if not (roi[voxels].all() and higher[voxels].all()):
        raise RuntimeError("encoder columns do not point back at the ROI")
    return columns


def thresholded_targets(subject) -> dict:
    """Build the 293 and 129 column sets and check the localizer axis."""
    from laion_fmri._paths import ROI_CONTRASTS

    higher = higher_visual_mask(subject)
    z = subject.get_localizer(*ROI_CONTRASTS["face"], mask_source=MASK_SOURCE)
    if z.shape != higher.shape:
        raise RuntimeError(f"localizer axis {z.shape} != encoder axis {higher.shape}")
    above = z > 2
    targets = {}
    expected = {"FFA": 293, "OFA": 129}
    for name, query in (("FFA", ["FFA1", "FFA2"]), ("OFA", "OFA")):
        parcel = subject.get_roi_mask(query, mask_source=MASK_SOURCE)
        api = subject.get_roi_mask(query, mask_source=MASK_SOURCE, z_threshold=2)
        manual = parcel & above
        if parcel.shape != higher.shape or not np.array_equal(api, manual):
            raise RuntimeError(f"{name} localizer mask does not match z>2 on the parcel")
        columns = encoder_columns(higher, manual)
        if int(columns.size) != expected[name]:
            raise RuntimeError(f"{name} has {columns.size} encoder voxels, expected {expected[name]}")
        targets[name] = {
            "columns": columns,
            "n": int(columns.size),
            "query": query if isinstance(query, str) else list(query),
        }
    targets["threshold_note"] = THRESHOLD_NOTE
    targets["axis"] = (
        "ROI parcels and faceVsOthers z share the rsquare brain-mask axis, "
        "which is the encoder voxel order. The volumetric z-map is a separate "
        "GLM from the surface map the parcels were drawn on, resampled onto that grid."
    )
    return targets


def bootstrap_mean_ci(values: list[float], n_boot: int = 10000, seed: int = 0) -> dict:
    array = np.asarray(values, dtype=np.float64)
    if array.size < 2:
        raise ValueError("need at least two values")
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, array.size, size=(n_boot, array.size))
    means = array[draws].mean(axis=1)
    low, high = np.quantile(means, [0.025, 0.975])
    return {
        "n": int(array.size),
        "mean": float(array.mean()),
        "std": float(array.std(ddof=1)),
        "bootstrap_ci95": [float(low), float(high)],
        "n_boot": n_boot,
        "seed": seed,
    }


def _baseline_path(seed: int) -> Path:
    folder = SEEDS_0_4 if seed < 5 else SEEDS_5_24
    return folder / f"seed{seed}_baseline.json"


def _refuse_protected(out_dir: Path) -> None:
    resolved = out_dir.resolve()
    for protected in PROTECTED:
        if resolved == protected.resolve():
            raise RuntimeError(f"refusing to write over {protected}")


def run_seeds(seeds: list[int], out_dir: Path) -> None:
    _refuse_protected(out_dir)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available")
    device = torch.device("cuda:0")
    out_dir.mkdir(parents=True, exist_ok=True)
    import laion_fmri

    subject = laion_fmri.load_subject("sub-01")
    targets = thresholded_targets(subject)
    target_path = out_dir / "targets.json"
    if not target_path.exists():
        payload = json.dumps({
            "FFA": targets["FFA"]["n"],
            "OFA": targets["OFA"]["n"],
            "threshold_note": targets["threshold_note"],
            "axis": targets["axis"],
            "checkpoint": str(CHECKPOINT),
        }, indent=2)
        target_path.write_text(payload)
    numpy_indices = roi_index_map(subject)
    numpy_indices["FFA_z"] = targets["FFA"]["columns"]
    numpy_indices["OFA_z"] = targets["OFA"]["columns"]
    pipe = load_pipe(load_original_pipeline_class(), device)
    readout = load_epoch100(9248, device)
    backbone = make_backbone(device)
    indices = {
        name: torch.as_tensor(index, device=device, dtype=torch.long)
        for name, index in numpy_indices.items()
    }
    log = {"steps": []}
    attach_grad_probe(pipe, log)
    gpu_name = torch.cuda.get_device_name(device)

    for seed in tqdm(seeds, desc="seeds", dynamic_ncols=True, file=sys.stderr):
        if all((out_dir / f"seed{seed}_{name}.json").exists() for name in ("baseline", *TARGETS)):
            continue
        latents = initial_latents(seed, torch.float16, torch.device("cpu"))
        digest = latent_sha256(latents)
        previous = json.loads(_baseline_path(seed).read_text())
        if previous["latent_sha256"] != digest or previous["guidance_roi"] != "baseline":
            raise RuntimeError(f"seed {seed} baseline noise does not match")
        image = load_png(Path(previous["image"]))
        (out_dir / f"seed{seed}_baseline.json").write_text(json.dumps({
            "seed": seed,
            "guidance_roi": "baseline",
            "reused": True,
            "image": previous["image"],
            "latent_sha256": digest,
            "elapsed_sec": previous["elapsed_sec"],
            "peak_vram_mib": previous["peak_vram_mib"],
            "passed": previous["passed"],
            "roi_response": roi_responses(image, backbone, readout, indices, device),
        }, indent=2))
        latents = latents.to(device=device, dtype=pipe.unet.dtype)
        for name, key in (("FFA", "FFA_z"), ("OFA", "OFA_z")):
            pipe.brain_tweak = make_brain_tweak(backbone, readout, indices[key], log)
            result = generate(
                pipe, log, 50, SCALE, seed, device,
                latents=latents, desc=f"seed {seed} {name}",
            )
            image = result.pop("image")
            path = out_dir / f"seed{seed}_{name}.png"
            save_image(image, path)
            result.pop("trace", None)
            result.update({
                "guidance_roi": name,
                "target_voxels": int(indices[key].numel()),
                "latent_sha256": digest,
                "image": str(path),
                "reused": False,
                "gpu": gpu_name,
                "roi_response": roi_responses(image, backbone, readout, indices, device),
            })
            if latent_sha256(latents) != digest:
                raise RuntimeError(f"seed {seed} {name} changed the initial noise")
            (out_dir / f"seed{seed}_{name}.json").write_text(json.dumps(result, indent=2))
            print(
                f"seed {seed} {name} target {result['roi_response'][key]:.4f} "
                f"{result['elapsed_sec']:.1f}s",
                file=sys.stderr, flush=True,
            )


def _rows(out_dir: Path) -> list[dict]:
    rows = []
    for seed in range(25):
        for name in ("baseline", *TARGETS):
            path = out_dir / f"seed{seed}_{name}.json"
            if not path.exists():
                raise FileNotFoundError(path)
            rows.append(json.loads(path.read_text()))
    return rows


def paired_target_deltas(rows: list[dict]) -> dict:
    by_key = {(row["seed"], row["guidance_roi"]): row for row in rows}
    keys = ("FFA_z", "OFA_z", *SCORE_ROIS)
    deltas = {target: {key: [] for key in keys} for target in TARGETS}
    for target in TARGETS:
        for seed in range(25):
            base = by_key[(seed, "baseline")]["roi_response"]
            guided = by_key[(seed, target)]["roi_response"]
            for key in keys:
                deltas[target][key].append(guided[key] - base[key])
    return deltas


def _family_correction(gaps: dict[str, list[float]]) -> dict:
    names = list(gaps)
    raw = [two_sided_p(gaps[name]) for name in names]
    holm = holm_adjust(raw)
    return {
        name: {
            **bootstrap_mean_ci(gaps[name], seed=1000 + i),
            "p_raw": raw[i],
            "p_holm": holm[i],
            "holm_rejects_0.05": holm[i] < 0.05,
        }
        for i, name in enumerate(names)
    }


def analyze(out_dir: Path, scored: list[dict]) -> dict:
    rows = _rows(out_dir)
    deltas = paired_target_deltas(rows)
    target_summary = {
        target: {
            key: {**summarize_values(values), **bootstrap_mean_ci(values, seed=20)}
            for key, values in per_key.items()
            if key in ("FFA_z", "OFA_z", "FFA1", "FFA2", "OFA")
        }
        for target, per_key in deltas.items()
    }
    within = {}
    for target, other, key, other_key in (
        ("FFA", "OFA_z", "FFA_z", "OFA_z"),
        ("OFA", "FFA_z", "OFA_z", "FFA_z"),
    ):
        gap = [a - b for a, b in zip(deltas[target][key], deltas[target][other_key])]
        within[target] = bootstrap_mean_ci(gap, seed=11 if target == "FFA" else 12)
        within[target]["compared_with"] = other
    by_key = {(row["seed"], row["guidance_roi"]): row for row in scored}
    detail_names = [name for name, _ in DETAIL_GROUPS]
    gaps = {
        name: [
            by_key[(seed, "FFA")]["face_detail"][name] - by_key[(seed, "OFA")]["face_detail"][name]
            for seed in range(25)
        ]
        for name in detail_names
    }
    old = json.loads(OLD_EVAL.read_text()) if OLD_EVAL.exists() else []
    old_by = {(row["seed"], row["guidance_roi"]): row for row in old}
    old_gaps = {
        name: [
            old_by[(seed, "FFA1")]["face_detail"][name] - old_by[(seed, "OFA")]["face_detail"][name]
            for seed in range(25)
        ]
        for name in detail_names
    } if old else {}
    shared = {
        str(seed): len({row["latent_sha256"] for row in rows if row["seed"] == seed}) == 1
        for seed in range(25)
    }
    if not all(shared.values()):
        raise RuntimeError("a seed does not share one initial noise")
    return {
        "checkpoint": str(CHECKPOINT),
        "targets": json.loads((out_dir / "targets.json").read_text()),
        "limitation": (
            "The epoch-100 sub-01 encoder both guides and scores these images. "
            "The increases are predicted responses, not measured fMRI."
        ),
        "threshold_note": THRESHOLD_NOTE,
        "human_protocol": HUMAN_PROTOCOL,
        "paired_delta": target_summary,
        "within_face_ffa_minus_ofa": within,
        "clip_ffa_minus_ofa": _family_correction(gaps),
        "previous_ffa1_ofa_clip": _family_correction(old_gaps) if old_gaps else None,
        "elapsed_sec": {
            name: summarize_values([
                row["elapsed_sec"] for row in rows if row["guidance_roi"] == name and not row["reused"]
            ])
            for name in TARGETS
        },
        "all_passed": all(row["passed"] for row in rows),
        "shared_noise": shared,
    }


def score_images(out_dir: Path, device) -> list[dict]:
    from laion_pipeline.ffa_ofa_eval import load_probe

    model, processor = load_probe(device)
    scored = []
    rows = [row for row in _rows(out_dir) if row["guidance_roi"] in ("baseline", *TARGETS)]
    for row in tqdm(rows, desc="clip probe", file=sys.stderr):
        record = score_image(model, processor, load_png(Path(row["image"])), device)
        record["seed"] = row["seed"]
        record["guidance_roi"] = row["guidance_roi"]
        scored.append(record)
    return scored


def write_gallery(out_dir: Path) -> None:
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(25, 3, figsize=(8, 42))
    for row, seed in enumerate(range(25)):
        for column, name in enumerate(("baseline", "FFA", "OFA")):
            record = json.loads((out_dir / f"seed{seed}_{name}.json").read_text())
            axes[row, column].imshow(load_png(Path(record["image"])))
            axes[row, column].set_xticks([])
            axes[row, column].set_yticks([])
            ffa = record["roi_response"]["FFA_z"]
            ofa = record["roi_response"]["OFA_z"]
            axes[row, column].set_title(
                f"seed {seed} {name}\nFFA {ffa:.2f}  OFA {ofa:.2f}",
                fontsize=7,
            )
    figure.suptitle("Combined FFA (293) and z>2 OFA (129). Scores are encoder predictions.", fontsize=11)
    figure.tight_layout()
    figure.savefig(out_dir / "gallery.png", dpi=80)
    plt.close(figure)
    html = ["<html><body><table>", "<tr><th>seed</th><th>baseline</th><th>FFA</th><th>OFA</th></tr>"]
    for seed in range(25):
        cells = []
        for name in ("baseline", "FFA", "OFA"):
            source = Path(json.loads((out_dir / f"seed{seed}_{name}.json").read_text())["image"])
            relative = Path(__import__("os").path.relpath(source, out_dir)).as_posix()
            cells.append(f"<td><img src='{relative}' width='240'></td>")
        html.append(f"<tr><td>{seed}</td>{''.join(cells)}</tr>")
    html.append("</table></body></html>")
    (out_dir / "gallery.html").write_text("\n".join(html))


def sub03_alignment() -> dict:
    """Check how a future sub-03 encoder would read these images. Do not train."""
    import laion_fmri

    subject = laion_fmri.load_subject("sub-03")
    higher = higher_visual_mask(subject)
    report = {"subject": "sub-03", "training": "not_started", "n_higher": int(higher.sum())}
    for name, query in (("FFA1", "FFA1"), ("FFA2", "FFA2"), ("OFA", "OFA")):
        parcel = subject.get_roi_mask(query, mask_source=MASK_SOURCE)
        z = subject.get_roi_mask(query, mask_source=MASK_SOURCE, z_threshold=2)
        if parcel.shape != higher.shape:
            raise RuntimeError("sub-03 ROI axis does not match its encoder mask")
        report[name] = {
            "n_parcel": int(parcel.sum()),
            "n_z2_in_encoder": int((z & higher).sum()),
        }
    union = subject.get_roi_mask(["FFA1", "FFA2"], mask_source=MASK_SOURCE, z_threshold=2)
    report["FFA_union_z_in_encoder"] = int((union & higher).sum())
    report["alignment"] = (
        "sub-03 columns are that subject's own higher-visual order. "
        "They do not line up with sub-01 column 0..9247. "
        "Score a sub-01 image by running it through a sub-03 encoder and reading sub-03 ROI columns. "
        "Do not copy sub-01 voxel indices."
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", default="")
    parser.add_argument("--merge", action="store_true")
    parser.add_argument("--sub03-prep", action="store_true")
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    if args.sub03_prep:
        _refuse_protected(args.out)
        args.out.mkdir(parents=True, exist_ok=True)
        report = sub03_alignment()
        (args.out / "sub03_prep.json").write_text(json.dumps(report, indent=2))
        print(json.dumps(report, indent=2))
        return
    if args.merge:
        device = torch.device("cuda:0")
        scored = score_images(args.out, device)
        (args.out / "image_scores.json").write_text(json.dumps(scored, indent=2))
        summary = analyze(args.out, scored)
        (args.out / "summary.json").write_text(json.dumps(summary, indent=2))
        write_gallery(args.out)
        print(f"wrote {args.out / 'gallery.png'}", file=sys.stderr)
        return
    seeds = [int(part) for part in args.seeds.split(",") if part]
    if not seeds:
        raise SystemExit("pass --seeds, --merge, or --sub03-prep")
    run_seeds(seeds, args.out)


if __name__ == "__main__":
    main()
