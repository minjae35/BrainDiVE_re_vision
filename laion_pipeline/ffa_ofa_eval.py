"""Independent FFA1 versus OFA evaluation on the existing 25 seeds.

No new images are generated. Encoder scores are read from the earlier
records. A separate OpenAI CLIP ViT-L/14 scores picture attributes. That
score is not an fMRI measurement and it is not the human study in
Luo et al., NeurIPS 2023.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from laion_pipeline.axon_paths import PROJECT as AXON_PROJECT

import numpy as np
from tqdm import tqdm

from laion_pipeline.guidance_n25 import (
    LIMITATION,
    OUT as SELECTIVITY_OUT,
    load_rows,
    paired_deltas,
    summarize_values,
)
from laion_pipeline.guidance_rois import SCORE_ROIS, grouped_softmax, load_png

EVAL_OUT = (AXON_PROJECT / "runs/sub-01/ffa_ofa_eval")
PROBE_ID = "openai/clip-vit-large-patch14"
FACE_ROIS = ("FFA1", "FFA2", "OFA")
PLACE_ROIS = ("PPA", "OPA")
TIE_MARGIN = 0.05

# Table 1 prompts from the BrainDiVE supplemental, used there for broad
# category probes. They are not the Table 2 human questions.
PAPER_CATEGORY_GROUPS = (
    ("face", (
        "A face facing the camera",
        "A photo of a face",
        "A photo of a human face",
        "A photo of faces",
        "A photo of a person's face",
        "A person looking at the camera",
        "People looking at the camera",
        "A portrait of a person",
        "A portrait photo",
    )),
    ("body", (
        "A photo of a torso",
        "A photo of torsos",
        "A photo of limbs",
        "A photo of bodies",
        "A photo of a person",
        "A photo of people",
    )),
    ("scene", (
        "A photo of a bedroom",
        "A photo of an office",
        "A photo of a hallway",
        "A photo of a doorway",
        "A photo of interior design",
        "A photo of a building",
        "A photo of a house",
        "A photo of nature",
        "A photo of landscape",
        "A landscape photo",
        "A photo of trees",
        "A photo of grass",
    )),
    ("food", ("A photo of food",)),
    ("text", (
        "A photo of words",
        "A photo of glyphs",
        "A photo of a glyph",
        "A photo of text",
        "A photo of numbers",
        "A photo of a letter",
        "A photo of letters",
        "A photo of writing",
        "A photo of text on an object",
    )),
)

# Finer attributes for the FFA1-OFA contrast. These stand in for a human
# rating only until an approved rater study is run.
DETAIL_GROUPS = (
    ("realistic_whole_face", (
        "a photorealistic photo of a whole human face",
        "a realistic portrait showing a person's entire face",
        "a photograph of one human face looking at the camera",
    )),
    ("face_part", (
        "a close-up of only part of a human face, such as the eyes or mouth",
        "one facial feature without the rest of the face",
        "a photo of an eye, a nose, or a mouth alone",
    )),
    ("nonhuman_face", (
        "a face of an animal",
        "a cartoon or non-human face",
        "an illustrated creature face that is not a real person",
    )),
    ("abstract_face_shape", (
        "an abstract face-like pattern made of shapes",
        "geometric shapes and lines that suggest a face",
        "a symbolic drawing of a face rather than a photograph",
    )),
    ("body_part", (
        "a photo of a hand or hands",
        "a photo of an arm, a leg, or a torso without a face",
        "a human body part that is not a face",
    )),
    ("other", (
        "a photo of a place or a landscape",
        "a photo of an object that is not a face or a body",
        "a photo of written text",
    )),
)

HUMAN_PROTOCOL = {
    "status": "not_started",
    "recruitment": "Do not recruit participants until the protocol and consent procedure are approved.",
    "source": "Luo et al., NeurIPS 2023, Section 4.1 and Table 2",
    "question": "Which group of images has more X?",
    "options": ["FFA", "OFA", "Same"],
    "paper_attributes": ["photorealistic faces", "animals", "abstract shapes/lines"],
    "attributes_not_separate_in_the_paper": [
        "whole human face",
        "face part",
        "non-human face",
        "abstract face-like geometry",
        "body part other than a face",
    ],
    "paper_sample": (
        "100 images per ROI, split into 10 subgroups. "
        "Raters compared groups, across 4 NSD subjects, for both NSD images and generated images. "
        "Prolific raters gave informed consent and were paid $12/hour under an IRB protocol."
    ),
    "images_available_here": "25 paired seeds for one LAION-fMRI subject. This is not the paper's 100-image, 4-subject design.",
    "proposed_task": (
        "Show one same-seed pair at a time. Ask which image has more of each attribute, "
        "with FFA1, OFA, or Same. Keep the paper's three attributes and add the five finer ones above."
    ),
}

FFA_DEFINITION = {
    "paper_ffa": (
        "The released guidance script builds FFA from NSD floc-faces labels 2 and 3, "
        "which are FFA-1 and FFA-2, and intersects them with the t>2 faces mask. "
        "OFA is floc-faces label 1."
    ),
    "this_experiment": (
        "Guidance labeled FFA1 uses only LAION-fMRI FFA1 voxels inside the higher-visual encoder. "
        "FFA2 is scored but was not a guidance target. "
        "The contrast is therefore FFA1 versus OFA, not the paper's combined FFA versus OFA."
    ),
}


def preference_counts(gaps: list[float], margin: float = TIE_MARGIN) -> dict:
    ffa1 = int(sum(gap > margin for gap in gaps))
    ofa = int(sum(gap < -margin for gap in gaps))
    same = int(len(gaps) - ffa1 - ofa)
    return {"FFA1": ffa1, "OFA": ofa, "Same": same, "margin": margin, "n": len(gaps)}


def _z(values: list[float], scale: float) -> list[float]:
    return [value / scale for value in values]


def face_relative_selectivity(deltas: dict, reference_std: dict[str, float]) -> dict:
    """Selectivity inside FFA1, FFA2, and OFA, separate from the place areas.

    The earlier index subtracts the mean of every other ROI. A drop in PPA or
    OPA raises that index even when the three face ROIs move together.
    """
    result = {}
    for target in ("FFA1", "OFA"):
        z = {roi: _z(deltas[target][roi], reference_std[roi]) for roi in SCORE_ROIS}
        n = len(z[target])
        within = []
        excluding_place = []
        all_roi = []
        for item in range(n):
            face_others = [z[roi][item] for roi in FACE_ROIS if roi != target]
            place_held_out = [z[roi][item] for roi in SCORE_ROIS if roi != target and roi not in PLACE_ROIS]
            everyone_else = [z[roi][item] for roi in SCORE_ROIS if roi != target]
            within.append(z[target][item] - float(np.mean(face_others)))
            excluding_place.append(z[target][item] - float(np.mean(place_held_out)))
            all_roi.append(z[target][item] - float(np.mean(everyone_else)))
        result[target] = {
            "within_face_index": summarize_values(within),
            "excluding_place_index": summarize_values(excluding_place),
            "all_roi_index": summarize_values(all_roi),
            "z_delta": {roi: summarize_values(z[roi]) for roi in FACE_ROIS},
        }
    return result


def load_probe(device):
    from transformers import CLIPModel, CLIPProcessor

    model = CLIPModel.from_pretrained(PROBE_ID).to(device)
    model.eval()
    processor = CLIPProcessor.from_pretrained(PROBE_ID)
    return model, processor


def score_image(model, processor, image_hwc, device) -> dict:
    import torch
    from PIL import Image

    image = Image.fromarray(np.clip(np.round(image_hwc * 255), 0, 255).astype(np.uint8))

    def one_group(groups):
        prompts = [prompt for _, group in groups for prompt in group]
        batch = processor(text=prompts, images=image, return_tensors="pt", padding=True)
        batch = {key: value.to(device) for key, value in batch.items()}
        with torch.no_grad():
            logits = model(**batch).logits_per_image[0]
        return grouped_softmax(logits, groups)

    return {
        "paper_category": one_group(PAPER_CATEGORY_GROUPS),
        "face_detail": one_group(DETAIL_GROUPS),
    }


def _condition_rows(rows: list[dict], name: str) -> list[dict]:
    return sorted((row for row in rows if row["guidance_roi"] == name), key=lambda row: row["seed"])


def paired_probe_contrast(scored: list[dict]) -> dict:
    by_key = {(row["seed"], row["guidance_roi"]): row for row in scored}
    seeds = sorted({row["seed"] for row in scored})
    contrast = {}
    for probe in ("paper_category", "face_detail"):
        names = [name for name, _ in (PAPER_CATEGORY_GROUPS if probe == "paper_category" else DETAIL_GROUPS)]
        gaps = {name: [] for name in names}
        for seed in seeds:
            left = by_key[(seed, "FFA1")][probe]
            right = by_key[(seed, "OFA")][probe]
            for name in names:
                gaps[name].append(left[name] - right[name])
        contrast[probe] = {
            name: {
                **summarize_values(gaps[name]),
                "preference": preference_counts(gaps[name]),
            }
            for name in names
        }
    return contrast


def score_existing_images(rows: list[dict], device) -> list[dict]:
    model, processor = load_probe(device)
    scored = []
    chosen = [row for row in rows if row["guidance_roi"] in ("baseline", "FFA1", "OFA")]
    for row in tqdm(chosen, desc="clip probe", file=sys.stderr):
        image = load_png(Path(row["image"]))
        record = score_image(model, processor, image, device)
        record["seed"] = row["seed"]
        record["guidance_roi"] = row["guidance_roi"]
        scored.append(record)
    return scored


def build_summary(rows: list[dict], reference: dict, scored: list[dict]) -> dict:
    deltas = paired_deltas(rows)
    reference_std = {roi: reference["rois"][roi]["std"] for roi in SCORE_ROIS}
    return {
        "limitation": LIMITATION,
        "independent_probe": {
            "model": PROBE_ID,
            "role": (
                "OpenAI CLIP ViT-L/14 reads the picture. "
                "It is not the OpenCLIP ViT-B/16 encoder, not the earlier ViT-B/32 four-way probe, "
                "and not a human rater."
            ),
        },
        "human_protocol": HUMAN_PROTOCOL,
        "ffa_definition": FFA_DEFINITION,
        "face_relative_selectivity": face_relative_selectivity(deltas, reference_std),
        "probe_by_condition": {
            name: {
                probe: {
                    attribute: summarize_values([row[probe][attribute] for row in _condition_rows(scored, name)])
                    for attribute in next(row[probe] for row in scored)
                }
                for probe in ("paper_category", "face_detail")
            }
            for name in ("baseline", "FFA1", "OFA")
        },
        "ffa1_minus_ofa_probe": paired_probe_contrast(scored),
        "future_check": (
            "A later check can repeat the human protocol after approval, "
            "or score the same images with an encoder trained on another subject or another split. "
            "That encoder must not be the one that guided these images."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=EVAL_OUT)
    args = parser.parse_args()
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available")
    rows = load_rows()
    reference = json.loads((SELECTIVITY_OUT / "natural_reference.json").read_text())
    scored = score_existing_images(rows, torch.device("cuda:0"))
    summary = build_summary(rows, reference, scored)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2))
    (args.out / "image_scores.json").write_text(json.dumps(scored, indent=2))
    print(f"wrote {args.out / 'summary.json'}", file=sys.stderr)


if __name__ == "__main__":
    main()
