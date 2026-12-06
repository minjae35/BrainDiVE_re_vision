"""Subject-level comparison of the five encoders.

Each subject contributes one mean, taken over the same 25 seeds. Those
seeds are repeated images, not additional participants.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from laion_pipeline.axon_paths import PROJECT as AXON_PROJECT

import numpy as np
import torch

from laion_pipeline.guidance_n25 import summarize_values
from laion_pipeline.sub03_score import (
    IMAGES,
    KINDS,
    ROIS,
    checkpoint_file,
    confirm_tests,
    face_columns,
    load_readout,
    natural_reference,
    paired_increases,
    standardize,
)
from laion_pipeline.train import cache_path, make_backbone

RUNS = (AXON_PROJECT / "runs")
OUT = RUNS / "cross_subject"
SUBJECTS = ("sub-01", "sub-03", "sub-05", "sub-06", "sub-07")
HELD_OUT = ("sub-03", "sub-05", "sub-06", "sub-07")
EFFECTS = (
    "ffa_increase",
    "ofa_increase",
    "ffa_selectivity_z",
    "ofa_selectivity_z",
)


def _effect(summary: dict) -> dict:
    tests = summary["tests"]["tests"]
    raw = summary["tests"]["raw_within_face"]
    return {
        "ffa_increase": tests["FFA guidance raises FFA_z"],
        "ofa_increase": tests["OFA guidance raises OFA_z"],
        "ffa_selectivity_z": tests["FFA guidance, standardized FFA_z minus OFA_z"],
        "ofa_selectivity_z": tests["OFA guidance, standardized OFA_z minus FFA_z"],
        "ffa_selectivity_raw": raw["FFA"],
        "ofa_selectivity_raw": raw["OFA"],
        "natural_std": {
            roi: summary["natural_reference"][roi]["std"] for roi in ("FFA_z", "OFA_z")
        },
        "n_voxels": summary["n_voxels"],
    }


def across_subjects(records: list[dict], key: str) -> dict:
    """Summarize one effect across subjects. Seeds are not additional subjects."""
    if len(records) < 2:
        raise ValueError("need at least two subjects")
    means = [float(record[key]["mean"]) for record in records]
    summary = summarize_values(means)
    summary["subjects"] = [record["subject"] for record in records]
    summary["subject_means"] = means
    summary["n_positive"] = int(sum(value > 0 for value in means))
    summary["n_seed_ci_above_0"] = int(sum(record[key]["ci95"][0] > 0 for record in records))
    summary["n_seed_ci_below_0"] = int(sum(record[key]["ci95"][1] < 0 for record in records))
    summary["unit"] = "one mean per subject; each mean averages the same 25 seeds"
    return summary


def encoder_performance(subject_id: str) -> dict:
    metrics = json.loads((RUNS / subject_id / "full100" / "metrics.json").read_text())
    real = metrics["models"]["real"]["test_r2"]
    row = {
        "n_voxels": int(real["n_voxels"]),
        "real_loss": float(real["train_loss"]),
        "real_mean_r2": float(real["mean_r2"]),
        "real_median_r2": float(real["median_r2"]),
        "shuffle_mean_r2": None,
        "shuffle_median_r2": None,
        "real_beats_shuffle": None,
        "checkpoint": str(checkpoint_file(subject_id)),
    }
    if "shuffle" not in metrics["models"]:
        row["shuffle_note"] = "No 100-epoch shuffle checkpoint was saved for this subject."
        return row
    control = metrics["models"]["shuffle"]["test_r2"]
    row["shuffle_mean_r2"] = float(control["mean_r2"])
    row["shuffle_median_r2"] = float(control["median_r2"])
    row["real_beats_shuffle"] = bool(metrics["real_beats_shuffle"])
    return row


def _sub01_rows() -> list[dict]:
    rows = []
    for seed in range(25):
        for kind in KINDS:
            path = IMAGES / f"seed{seed}_{kind}.json"
            row = json.loads(path.read_text())
            kept = {roi: row["roi_response"][roi] for roi in ROIS}
            rows.append({"seed": int(row["seed"]), "guidance_roi": row["guidance_roi"], "roi_response": kept})
    return rows


def sub01_effect(natural: dict) -> dict:
    """Rebuild sub-01 effects from the saved image scores. The encoder is not rerun."""
    saved = json.loads((IMAGES / "summary.json").read_text())
    increases = paired_increases(_sub01_rows())
    scaled = standardize(increases, {roi: natural[roi]["std"] for roi in ROIS})
    tests = confirm_tests(increases, scaled)
    effect = _effect({
        "tests": tests,
        "natural_reference": natural,
        "n_voxels": _sub01_counts(),
    })
    published = saved["paired_delta"]["FFA"]["FFA_z"]["mean"]
    if abs(effect["ffa_increase"]["mean"] - published) > 1e-8:
        raise RuntimeError("rebuilt sub-01 FFA increase does not match the saved summary")
    published_ofa = saved["paired_delta"]["OFA"]["OFA_z"]["mean"]
    if abs(effect["ofa_increase"]["mean"] - published_ofa) > 1e-8:
        raise RuntimeError("rebuilt sub-01 OFA increase does not match the saved summary")
    effect["role"] = "guiding encoder"
    return effect


def _sub01_counts() -> dict:
    targets = json.loads((IMAGES / "targets.json").read_text())
    return {"FFA_z": int(targets["FFA"]), "OFA_z": int(targets["OFA"])}


def write_sub01_natural(device: torch.device) -> dict:
    path = OUT / "sub-01_natural.json"
    if path.exists():
        return json.loads(path.read_text())
    import laion_fmri
    from laion_fmri.stimuli import load_stimuli

    OUT.mkdir(parents=True, exist_ok=True)
    subject = laion_fmri.load_subject("sub-01")
    columns = face_columns(subject)
    names = np.load(cache_path("sub-01"))["test_image"]
    n_voxels = int(np.load(cache_path("sub-01"))["n_higher_voxels"])
    readout = load_readout(checkpoint_file("sub-01"), n_voxels, device)
    backbone = make_backbone(device)
    indices = {
        name: torch.as_tensor(index, device=device, dtype=torch.long)
        for name, index in columns.items()
    }
    reference = natural_reference(
        names, load_stimuli(subject._data_dir), backbone, readout, indices, device,
    )
    path.write_text(json.dumps(reference, indent=2))
    return reference


def assemble(natural: dict) -> dict:
    records = []
    sub01 = sub01_effect(natural)
    sub01["subject"] = "sub-01"
    sub01["encoder"] = encoder_performance("sub-01")
    records.append(sub01)
    for subject_id in HELD_OUT:
        summary = json.loads((RUNS / subject_id / "independent_score" / "summary.json").read_text())
        if summary["subject"] != subject_id:
            raise RuntimeError(f"{subject_id} summary belongs to {summary['subject']}")
        effect = _effect(summary)
        effect["subject"] = subject_id
        effect["role"] = "held-out encoder"
        effect["encoder"] = encoder_performance(subject_id)
        records.append(effect)
    report = {
        "subjects": [record["subject"] for record in records],
        "unit": "subject. Seed-level intervals describe images within one subject.",
        "records": records,
        "all_five": {key: across_subjects(records, key) for key in EFFECTS},
        "held_out_four": {key: across_subjects(records[1:], key) for key in EFFECTS},
        "guiding_encoder": "sub-01 scored the images it guided. The other four did not.",
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps(report, indent=2))
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--natural-only", action="store_true")
    args = parser.parse_args()
    if not torch.cuda.is_available() and not (OUT / "sub-01_natural.json").exists():
        raise RuntimeError("CUDA is required to score sub-01 natural images")
    device = torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")
    natural = write_sub01_natural(device)
    if args.natural_only:
        print(json.dumps({roi: natural[roi]["std"] for roi in ("FFA_z", "OFA_z")}))
        return
    report = assemble(natural)
    brief = {
        subject: {
            "real_mean_r2": row["encoder"]["real_mean_r2"],
            "ffa_increase": row["ffa_increase"]["mean"],
            "ofa_increase": row["ofa_increase"]["mean"],
            "ffa_selectivity_z": row["ffa_selectivity_z"]["mean"],
            "ofa_selectivity_z": row["ofa_selectivity_z"]["mean"],
        }
        for subject, row in ((record["subject"], record) for record in report["records"])
    }
    print(json.dumps(brief, indent=2))


if __name__ == "__main__":
    main()
