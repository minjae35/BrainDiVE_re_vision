"""Score existing sub-01 images with one subject's epoch-100 encoder.

The images stay where the sub-01 union run wrote them. This module does
not generate images, does not train, and does not use those images to
choose a checkpoint. FFA and OFA columns come from the scoring subject.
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

from laion_pipeline.dataset import READOUT_KEY, build_higher_readout
from laion_pipeline.ffa_union import holm_adjust, two_sided_p
from laion_pipeline.ffa_union_guide import bootstrap_mean_ci, encoder_columns
from laion_pipeline.guidance_n25 import _normalized_batch, summarize_values
from laion_pipeline.guidance_rois import load_png, roi_responses
from laion_pipeline.masks import MASK_SOURCE, higher_visual_mask
from laion_pipeline.train import cache_path, embedding_of, make_backbone

RUNS = (AXON_PROJECT / "runs")
IMAGES = RUNS / "sub-01" / "ffa_union_guidance"
SUB01_SUMMARY = IMAGES / "summary.json"
KINDS = ("baseline", "FFA", "OFA")
ROIS = ("FFA1", "FFA2", "OFA", "FFA_z", "OFA_z")


def score_dir(subject_id: str) -> Path:
    return RUNS / subject_id / "independent_score"


def checkpoint_file(subject_id: str) -> Path:
    return RUNS / subject_id / "full100" / "real" / "00100.chkpt"


def face_columns(subject) -> dict[str, np.ndarray]:
    """This subject's columns. Nothing here is copied from another subject."""
    from laion_fmri._paths import ROI_CONTRASTS

    higher = higher_visual_mask(subject)
    z = subject.get_localizer(*ROI_CONTRASTS["face"], mask_source=MASK_SOURCE)
    if z.shape != higher.shape:
        raise RuntimeError(f"localizer axis {z.shape} != encoder axis {higher.shape}")
    above = np.asarray(z > 2)
    columns = {}
    for name in ("FFA1", "FFA2", "OFA"):
        parcel = np.asarray(subject.get_roi_mask(name, mask_source=MASK_SOURCE), dtype=bool)
        if parcel.shape != higher.shape:
            raise RuntimeError(f"{name} is not on the encoder axis")
        columns[name] = encoder_columns(higher, parcel)
    ffa = np.asarray(
        subject.get_roi_mask(["FFA1", "FFA2"], mask_source=MASK_SOURCE, z_threshold=2),
        dtype=bool,
    )
    ofa = np.asarray(
        subject.get_roi_mask("OFA", mask_source=MASK_SOURCE, z_threshold=2),
        dtype=bool,
    )
    parcel_ffa = np.asarray(subject.get_roi_mask(["FFA1", "FFA2"], mask_source=MASK_SOURCE), dtype=bool)
    parcel_ofa = np.asarray(subject.get_roi_mask("OFA", mask_source=MASK_SOURCE), dtype=bool)
    if not np.array_equal(ffa, parcel_ffa & above):
        raise RuntimeError("FFA z>2 mask is not the parcel intersected with faceVsOthers")
    if not np.array_equal(ofa, parcel_ofa & above):
        raise RuntimeError("OFA z>2 mask is not the parcel intersected with faceVsOthers")
    if np.any(ffa & ofa):
        raise RuntimeError("thresholded FFA and OFA overlap")
    columns["FFA_z"] = encoder_columns(higher, ffa)
    columns["OFA_z"] = encoder_columns(higher, ofa)
    if columns["FFA_z"].size == 0 or columns["OFA_z"].size == 0:
        raise RuntimeError("a thresholded face ROI has no encoder voxels")
    return columns


def load_readout(path: Path, n_voxels: int, device: torch.device):
    readout = build_higher_readout(n_voxels, trainable=False).to(device)
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    if list(checkpoint) != ["network"]:
        raise RuntimeError(f"unexpected checkpoint keys {list(checkpoint)}")
    readout.load_state_dict(checkpoint["network"], strict=True)
    if tuple(readout.final_1_higher.weight.shape) != (n_voxels, 512):
        raise RuntimeError("checkpoint width does not match this subject")
    readout.eval()
    return readout


def image_records() -> list[dict]:
    rows = []
    for seed in range(25):
        for kind in KINDS:
            path = IMAGES / f"seed{seed}_{kind}.json"
            row = json.loads(path.read_text())
            if row["seed"] != seed or row["guidance_roi"] != kind:
                raise RuntimeError(f"{path.name} does not match its seed or condition")
            if not Path(row["image"]).is_file():
                raise RuntimeError(f"missing image {row['image']}")
            rows.append(row)
    return rows


def score_rows(rows, backbone, readout, indices, device) -> list[dict]:
    scored = []
    for row in tqdm(rows, desc="score images", file=sys.stderr):
        responses = roi_responses(load_png(row["image"]), backbone, readout, indices, device)
        scored.append({
            "seed": int(row["seed"]),
            "guidance_roi": row["guidance_roi"],
            "image": row["image"],
            "roi_response": responses,
        })
    return scored


def paired_increases(scored: list[dict]) -> dict[str, dict[str, list[float]]]:
    by_key = {(row["seed"], row["guidance_roi"]): row for row in scored}
    seeds = sorted({row["seed"] for row in scored})
    if len(by_key) != len(seeds) * 3:
        raise RuntimeError("each seed needs a baseline, an FFA image, and an OFA image")
    increases = {kind: {roi: [] for roi in ROIS} for kind in ("FFA", "OFA")}
    for kind in ("FFA", "OFA"):
        for seed in seeds:
            base = by_key[(seed, "baseline")]["roi_response"]
            guided = by_key[(seed, kind)]["roi_response"]
            for roi in ROIS:
                increases[kind][roi].append(guided[roi] - base[roi])
    return increases


def within_face(increases: dict[str, dict[str, list[float]]]) -> dict[str, list[float]]:
    """FFA arm is FFA_z minus OFA_z. OFA arm is OFA_z minus FFA_z."""
    ffa = np.asarray(increases["FFA"]["FFA_z"]) - np.asarray(increases["FFA"]["OFA_z"])
    ofa = np.asarray(increases["OFA"]["OFA_z"]) - np.asarray(increases["OFA"]["FFA_z"])
    return {"FFA": ffa.tolist(), "OFA": ofa.tolist()}


def standardize(increases: dict, reference_std: dict[str, float]) -> dict:
    scaled = {}
    for kind, rois in increases.items():
        scaled[kind] = {
            roi: [value / reference_std[roi] for value in values]
            for roi, values in rois.items()
        }
    return scaled


def _pack(values: list[float], seed: int) -> dict:
    summary = summarize_values(values)
    summary["p"] = two_sided_p(values)
    summary.update({k: v for k, v in bootstrap_mean_ci(values, seed=seed).items() if k == "bootstrap_ci95"})
    return summary


def confirm_tests(raw: dict, standardized_increases: dict) -> dict:
    """Four pre-specified contrasts. Holm is applied inside this family."""
    within_raw = within_face(raw)
    within_z = within_face(standardized_increases)
    specs = [
        ("FFA guidance raises FFA_z", raw["FFA"]["FFA_z"]),
        ("OFA guidance raises OFA_z", raw["OFA"]["OFA_z"]),
        ("FFA guidance, standardized FFA_z minus OFA_z", within_z["FFA"]),
        ("OFA guidance, standardized OFA_z minus FFA_z", within_z["OFA"]),
    ]
    adjusted = holm_adjust([two_sided_p(values) for _, values in specs])
    tests = {}
    for (name, values), p_holm in zip(specs, adjusted):
        packed = _pack(values, seed=len(tests) + 3)
        packed["p_holm"] = p_holm
        tests[name] = packed
    return {
        "family": [name for name, _ in specs],
        "tests": tests,
        "raw_within_face": {name: _pack(values, seed=11 + i) for i, (name, values) in enumerate(within_raw.items())},
    }


def direction_vs_sub01(sub03: dict, sub01: dict) -> dict:
    """Same sign as the sub-01 paired means. A zero mean is not agreement."""
    pairs = {
        "FFA guidance raises FFA_z": (
            sub03["paired_delta"]["FFA"]["FFA_z"]["mean"],
            sub01["paired_delta"]["FFA"]["FFA_z"]["mean"],
        ),
        "OFA guidance raises OFA_z": (
            sub03["paired_delta"]["OFA"]["OFA_z"]["mean"],
            sub01["paired_delta"]["OFA"]["OFA_z"]["mean"],
        ),
        "FFA guidance prefers FFA_z": (
            sub03["raw_within_face"]["FFA"]["mean"],
            sub01["within_face_ffa_minus_ofa"]["FFA"]["mean"],
        ),
        "OFA guidance prefers OFA_z": (
            sub03["raw_within_face"]["OFA"]["mean"],
            sub01["within_face_ffa_minus_ofa"]["OFA"]["mean"],
        ),
    }
    compared = {}
    for name, (left, right) in pairs.items():
        compared[name] = {
            "sub03_mean": left,
            "sub01_mean": right,
            "same_direction": bool(left * right > 0),
        }
    return compared


def natural_reference(names, stimuli, backbone, readout, indices, device, batch_size: int = 32) -> dict:
    collected = {roi: [] for roi in indices}
    for start in tqdm(range(0, len(names), batch_size), desc="natural images", file=sys.stderr):
        batch_names = names[start:start + batch_size]
        images = [np.asarray(stimuli.images.get(str(name), as_displayed=True)) for name in batch_names]
        normalized = _normalized_batch(images, device)
        with torch.no_grad():
            embedding = embedding_of(backbone, normalized)
            predicted = readout.forward_higher(embedding, embedding, embedding, [READOUT_KEY])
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
        if reference[roi]["std"] <= 0:
            raise RuntimeError(f"{roi} natural-image SD is not positive")
    return reference


def main(subject_id: str = "sub-03") -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available")
    checkpoint = checkpoint_file(subject_id)
    out = score_dir(subject_id)
    if (out / "summary.json").exists():
        raise RuntimeError(f"refusing to overwrite {out / 'summary.json'}")
    if not checkpoint.is_file():
        raise RuntimeError(f"missing {checkpoint}")
    device = torch.device("cuda:0")
    out.mkdir(parents=True, exist_ok=True)
    import laion_fmri
    from laion_fmri.stimuli import load_stimuli

    subject = laion_fmri.load_subject(subject_id)
    numpy_indices = face_columns(subject)
    counts = {name: int(index.size) for name, index in numpy_indices.items()}
    arrays_path = cache_path(subject_id)
    names = np.load(arrays_path)["test_image"]
    if len(names) != 641:
        raise RuntimeError(f"expected 641 reference images, found {len(names)}")
    n_voxels = int(np.load(arrays_path)["n_higher_voxels"])
    readout = load_readout(checkpoint, n_voxels, device)
    backbone = make_backbone(device)
    indices = {
        name: torch.as_tensor(index, device=device, dtype=torch.long)
        for name, index in numpy_indices.items()
    }
    reference = natural_reference(
        names, load_stimuli(subject._data_dir), backbone, readout, indices, device,
    )
    scored = score_rows(image_records(), backbone, readout, indices, device)
    if sorted({row["seed"] for row in scored}) != list(range(25)):
        raise RuntimeError("scoring did not cover seeds 0-24")
    increases = paired_increases(scored)
    scaled = standardize(increases, {roi: reference[roi]["std"] for roi in ROIS})
    packed = {
        kind: {roi: _pack(values, seed=20) for roi, values in rois.items()}
        for kind, rois in increases.items()
    }
    packed_z = {
        kind: {roi: _pack(values, seed=21) for roi, values in rois.items()}
        for kind, rois in scaled.items()
    }
    tests = confirm_tests(increases, scaled)
    sub01 = json.loads(SUB01_SUMMARY.read_text())
    comparison = direction_vs_sub01(
        {"paired_delta": packed, "raw_within_face": tests["raw_within_face"]},
        sub01,
    )
    summary = {
        "subject": subject_id,
        "checkpoint": str(checkpoint),
        "images": str(IMAGES),
        "n_images": len(scored),
        "new_images_generated": False,
        "encoder_trained_on_these_images": False,
        "checkpoint_selected_from_these_images": False,
        "threshold_note": (
            "NSD t>2 and LAION faceVsOthers z>2 are not the same criterion. "
            f"FFA_z and OFA_z use {subject_id}'s own z>2 masks."
        ),
        "quantity": f"{subject_id} encoder prediction, not measured fMRI",
        "n_voxels": counts,
        "natural_reference": reference,
        "paired_delta": packed,
        "standardized_delta": packed_z,
        "tests": tests,
        "direction_vs_sub01": comparison,
    }
    (out / "image_scores.json").write_text(json.dumps(scored, indent=2))
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({"subject": subject_id, "n_voxels": counts, "direction_vs_sub01": comparison}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--subject", default="sub-03")
    main(parser.parse_args().subject)
