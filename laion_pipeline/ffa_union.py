"""How a combined FFA target would be built from the current sub-01 encoder.

The original guidance script unions floc-faces labels 2 and 3, then
intersects that union with a t>2 faces mask. LAION-fMRI names those
parcels FFA1 and FFA2. This module records the voxel counts and the
experiment that would use the union. It does not generate images or
train an encoder.
"""

from __future__ import annotations

import json
from pathlib import Path
from laion_pipeline.axon_paths import PROJECT as AXON_PROJECT

import numpy as np
from scipy import stats

PLAN_OUT = (AXON_PROJECT / "runs/sub-01/ffa_union_plan")
PROBE_SCORES = (AXON_PROJECT / "runs/sub-01/ffa_ofa_eval/image_scores.json")

PAPER_FFA_RULE = (
    "run_brain_guidance_category.py sets FFA to floc-faces labels 2 and 3, "
    "FFA-1 and FFA-2, and intersects them with the t>2 faces mask. "
    "OFA is floc-faces label 1, intersected with the same kind of mask."
)


def holm_adjust(p_values: list[float]) -> list[float]:
    """Monotone Holm adjusted p-values, in the input order."""
    p = np.asarray(p_values, dtype=np.float64)
    if np.any((p < 0) | (p > 1) | ~np.isfinite(p)):
        raise ValueError("p-values must be finite and between 0 and 1")
    order = np.argsort(p)
    adjusted = np.empty(p.size, dtype=np.float64)
    running = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, float(p[idx]) * (p.size - rank))
        running = max(running, val)
        adjusted[idx] = running
    return adjusted.tolist()


def bonferroni_adjust(p_values: list[float]) -> list[float]:
    m = len(p_values)
    return [min(1.0, float(p) * m) for p in p_values]


def two_sided_p(values: list[float]) -> float:
    array = np.asarray(values, dtype=np.float64)
    if array.size < 2:
        raise ValueError("need at least two paired differences")
    return float(stats.ttest_1samp(array, 0.0).pvalue)


def correct_families(families: dict[str, dict[str, list[float]]]) -> dict:
    """Holm within each attribute family, plus one Holm across all of them."""
    corrected = {}
    flat_names = []
    flat_p = []
    for family, attributes in families.items():
        names = list(attributes)
        raw = [two_sided_p(attributes[name]) for name in names]
        holm = holm_adjust(raw)
        bonferroni = bonferroni_adjust(raw)
        corrected[family] = {
            name: {
                "p_raw": raw[i],
                "p_holm": holm[i],
                "p_bonferroni": bonferroni[i],
                "holm_rejects_0.05": holm[i] < 0.05,
            }
            for i, name in enumerate(names)
        }
        flat_names.extend(f"{family}.{name}" for name in names)
        flat_p.extend(raw)
    all_holm = holm_adjust(flat_p)
    corrected["all_attributes_together"] = {
        name: {"p_raw": flat_p[i], "p_holm": all_holm[i], "holm_rejects_0.05": all_holm[i] < 0.05}
        for i, name in enumerate(flat_names)
    }
    return corrected


def placement_counts(higher, general, early, roi) -> dict:
    higher = np.asarray(higher, dtype=bool)
    general = np.asarray(general, dtype=bool)
    early = np.asarray(early, dtype=bool)
    roi = np.asarray(roi, dtype=bool)
    return {
        "n_roi": int(roi.sum()),
        "n_in_encoder": int((roi & higher).sum()),
        "n_in_evc": int((roi & early).sum()),
        "n_outside_laiongeneral": int((roi & ~general).sum()),
    }


def ffa_union_account(ffa1, ffa2, ofa, higher, general, early, ffa1_z=None, ffa2_z=None, ofa_z=None) -> dict:
    """Count the label union and, when supplied, the z>2 intersection."""
    ffa1 = np.asarray(ffa1, dtype=bool)
    ffa2 = np.asarray(ffa2, dtype=bool)
    ofa = np.asarray(ofa, dtype=bool)
    union = ffa1 | ffa2
    account = {
        "paper_rule": PAPER_FFA_RULE,
        "overlap_ffa1_ffa2": int((ffa1 & ffa2).sum()),
        "overlap_union_ofa": int((union & ofa).sum()),
        "FFA1": placement_counts(higher, general, early, ffa1),
        "FFA2": placement_counts(higher, general, early, ffa2),
        "FFA_union": placement_counts(higher, general, early, union),
        "OFA": placement_counts(higher, general, early, ofa),
    }
    if ffa1_z is not None:
        union_z = np.asarray(ffa1_z, dtype=bool) | np.asarray(ffa2_z, dtype=bool)
        account["z_threshold"] = {
            "contrast": "floc faceVsOthers z>2, applied inside each named parcel",
            "difference_from_paper": (
                "The paper threshold is an NSD t>2 faces mask. "
                "This is the LAION localizer z on faceVsOthers. "
                "The parcels and the subjects are not the NSD atlas."
            ),
            "FFA1": placement_counts(higher, general, early, ffa1_z),
            "FFA2": placement_counts(higher, general, early, ffa2_z),
            "FFA_union": placement_counts(higher, general, early, union_z),
            "OFA": placement_counts(higher, general, early, ofa_z),
        }
    account["remaining_difference"] = (
        "A combined target on this encoder can include only the union voxels inside "
        "laiongeneral and outside EVC. FFA2 voxels outside laiongeneral have no readout "
        "column. Putting them in the objective would require a new encoder. "
        "The paper's FFA also mixes FFA-1 and FFA-2 and then applies t>2, but on NSD subjects."
    )
    return account


def experiment_plan(account: dict) -> dict:
    z_union = account["z_threshold"]["FFA_union"]["n_in_encoder"]
    z_ofa = account["z_threshold"]["OFA"]["n_in_encoder"]
    return {
        "status": "designed_not_started",
        "preserves": [
            "runs/sub-01/ffa1_scale_seeds",
            "runs/sub-01/roi_selectivity",
            "runs/sub-01/roi_selectivity25",
            "runs/sub-01/ffa_ofa_eval",
        ],
        "training": "Not required for the voxels already in the epoch-100 readout.",
        "training_if_outside_voxels_are_required": (
            "The FFA2 voxels outside laiongeneral are not encoder outputs. "
            "Including them means training a new readout on a wider mask. That training is not part of this design."
        ),
        "objective": "negative mean of the epoch-100 predictions on the combined-FFA encoder indices",
        "proposed_target_voxels": {
            "combined_FFA": "encoder voxels in (FFA1 or FFA2) and faceVsOthers z>2",
            "n_combined_FFA": z_union,
            "matched_OFA": "encoder voxels in OFA and faceVsOthers z>2",
            "n_OFA": z_ofa,
            "why_rethreshold_OFA": (
                "The saved OFA images were guided by all 254 OFA encoder voxels. "
                "Comparing them with a z>2 FFA union would mix the ROI change with the threshold change."
            ),
        },
        "generation": {
            "status": "not_started",
            "reuse": "seeds 0-24 initial noise and baseline images",
            "new_images": "25 combined-FFA images and 25 z>2 OFA images",
            "settings": "scale 100, 50 steps, empty prompt, CFG 0, SAG 0.75, same pipeline",
        },
        "independent_encoder": {
            "status": "not_started",
            "subjects_on_disk": ["sub-03", "sub-05", "sub-06", "sub-07"],
            "first_subject": "sub-03",
            "why_not_sub_02": "sub-02 is not in this download. sub-03 is the next subject with betas and ROIs.",
            "training": (
                "Same architecture, loss, and 100-epoch protocol on sub-03 alone. "
                "Do not choose its checkpoint from sub-01 images."
            ),
            "use": (
                "Score the frozen sub-01 images with the sub-03 encoder. "
                "Do not use it to guide those images."
            ),
            "still_unresolved": (
                "A second encoder still predicts a response. "
                "It does not measure either subject's fMRI while they view the generated images."
            ),
        },
    }


def load_subject_account():
    import laion_fmri

    from laion_pipeline.masks import MASK_SOURCE, higher_visual_mask

    subject = laion_fmri.load_subject("sub-01")
    higher = higher_visual_mask(subject)
    general = subject.get_roi_mask("laiongeneral", mask_source=MASK_SOURCE)
    early = subject.get_roi_mask("EVC", mask_source=MASK_SOURCE)

    def mask(name, z=None):
        return subject.get_roi_mask(name, mask_source=MASK_SOURCE, z_threshold=z)

    return ffa_union_account(
        mask("FFA1"), mask("FFA2"), mask("OFA"), higher, general, early,
        mask("FFA1", 2), mask("FFA2", 2), mask("OFA", 2),
    )


def probe_families(scored: list[dict]) -> dict[str, dict[str, list[float]]]:
    by_key = {(row["seed"], row["guidance_roi"]): row for row in scored}
    seeds = sorted({row["seed"] for row in scored if row["guidance_roi"] == "FFA1"})
    families = {}
    for probe in ("face_detail", "paper_category"):
        names = list(by_key[(seeds[0], "FFA1")][probe])
        families[probe] = {
            name: [
                by_key[(seed, "FFA1")][probe][name] - by_key[(seed, "OFA")][probe][name]
                for seed in seeds
            ]
            for name in names
        }
    return families


def main() -> None:
    account = load_subject_account()
    plan = experiment_plan(account)
    scored = json.loads(PROBE_SCORES.read_text())
    correction = correct_families(probe_families(scored))
    PLAN_OUT.mkdir(parents=True, exist_ok=True)
    (PLAN_OUT / "definition.json").write_text(json.dumps({"account": account, "plan": plan}, indent=2))
    (PLAN_OUT / "multiple_comparison.json").write_text(json.dumps(correction, indent=2))
    print(f"wrote {PLAN_OUT / 'definition.json'}")


if __name__ == "__main__":
    main()
