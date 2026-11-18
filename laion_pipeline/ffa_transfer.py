"""Generate matched FFA/OFA stimuli and evaluate off-diagonal encoder pairs."""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import laion_fmri
import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageDraw
from laion_fmri.stimuli import load_stimuli
from tqdm import tqdm

from laion_pipeline.ffa_ofa_eval import DETAIL_GROUPS
from laion_pipeline.ffa_union import holm_adjust
from laion_pipeline.guidance_rois import grouped_softmax
from laion_pipeline.ffa_union_guide import TARGETS, _baseline_path
from laion_pipeline.replication import ROOT, SEEDS, SUBJECTS, run, write_json
from laion_pipeline.replication_eval import coca_cosines
from laion_pipeline.replication_report import family, panel
from laion_pipeline.sub03_score import checkpoint_file, face_columns, image_records, load_readout, score_rows
from laion_pipeline.subject_compare import EFFECTS
from laion_pipeline.train import RUNS, make_backbone

OUT = ROOT / "ffa_ofa_transfer"
PLAN = OUT / "targets.json"


def prepare():
    original = json.loads((ROOT / "targets.json").read_text())
    plans = {}
    for name in tqdm(SUBJECTS, desc="face localizers"):
        ckpt = checkpoint_file(name)
        digest = hashlib.sha256(ckpt.read_bytes()).hexdigest()
        if digest != original[name]["checkpoint_sha256"]:
            raise ValueError(f"{name} checkpoint changed")
        ids = face_columns(laion_fmri.load_subject(name))
        plans[name] = dict(columns={k: ids[k + "_z"].tolist() for k in TARGETS},
                           width=original[name]["width"], checkpoint_sha256=digest)
    for row in image_records():
        base = json.loads(_baseline_path(row["seed"]).read_text())
        if not row["passed"] or row["latent_sha256"] != base["latent_sha256"]:
            raise ValueError("Sub-01 noise mismatch")
        if row["guidance_roi"] == "baseline" and row["image"] != base["image"]:
            raise ValueError("Sub-01 baseline mismatch")
    OUT.mkdir(parents=True, exist_ok=True)
    write_json(PLAN, plans)


def stimuli():
    records = {name: [] for name in SUBJECTS}
    pilot = image_records()
    controls = {r["seed"]: r for r in pilot if r["guidance_roi"] == "baseline"}
    records["sub-01"] = [r for r in pilot if r["guidance_roi"] in TARGETS]
    for name in SUBJECTS[1:]:
        for seed in SEEDS:
            for target in TARGETS:
                folder = OUT / name / target / f"{seed:04d}"
                row = json.loads((folder / "record.json").read_text())
                base = controls[seed]
                if (row["subject"], row["target"], row["seed"], row["latent_sha256"], row["baseline"],
                    row["steps"], row["clip_guidance_scale"], row["passed"]) != (
                    name, target, seed, base["latent_sha256"], base["image"], 50, 100, True
                ):
                    raise ValueError(f"unexpected generation record in {folder}")
                records[name].append(dict(seed=seed, guidance_roi=target, image=str(folder / "image.png")))
    return records, controls


def score(records, controls, plans):
    device = torch.device("cuda:0")
    backbone = make_backbone(device)
    rows, ranking = [], []
    for evaluator in SUBJECTS:
        old = image_records() if evaluator == "sub-01" else json.loads(
            (RUNS / evaluator / "independent_score/image_scores.json").read_text())
        baselines = {r["seed"]: r for r in old if r["guidance_roi"] == "baseline"}
        if set(baselines) != set(SEEDS) or any(baselines[s]["image"] != controls[s]["image"] for s in SEEDS):
            raise ValueError(f"{evaluator}: invalid baseline scores")
        plan = plans[evaluator]
        ckpt = checkpoint_file(evaluator)
        if hashlib.sha256(ckpt.read_bytes()).hexdigest() != plan["checkpoint_sha256"]:
            raise ValueError(f"{evaluator}: checkpoint changed")
        readout = load_readout(ckpt, plan["width"], device)
        indices = {k + "_z": torch.tensor(v, device=device) for k, v in plan["columns"].items()}
        for guide in SUBJECTS:
            if guide == "sub-01":
                if guide == evaluator:
                    # The replication CSV scores the saved PNGs, including Sub-01.
                    pilot = pd.read_csv(ROOT / "generated.csv")
                    subset = pilot[(pilot.subject == guide) & pilot.target.isin(TARGETS)]
                    ranking.extend(subset[["seed", "image", "target", *TARGETS]].assign(guide=guide).to_dict("records"))
                    continue
                scores = [r for r in old if r["guidance_roi"] in TARGETS]
            else:
                scores = score_rows(records[guide], backbone, readout, indices, device)
            for r in scores:
                base = baselines[r["seed"]]["roi_response"]
                values = {k: r["roi_response"][k + "_z"] for k in TARGETS}
                item = dict(guide=guide, seed=r["seed"], target=r["guidance_roi"], image=r["image"], **values)
                if guide == evaluator:
                    ranking.append(item)
                else:
                    rows.append(dict(**item, evaluator=evaluator, **{k + "_base": base[k + "_z"] for k in TARGETS}))
    return pd.DataFrame(rows), pd.DataFrame(ranking)


def detail_scores(records):
    rows = [dict(guide=name, seed=r["seed"], target=r["guidance_roi"], image=r["image"])
            for name, images in records.items() for r in images]
    frame = pd.DataFrame(rows)
    prompts = [p for _, group in DETAIL_GROUPS for p in group]
    cosine, scale = coca_cosines(frame.image.tolist(), lambda p: Image.open(p).convert("RGB"), prompts)
    scores = [grouped_softmax(logits, DETAIL_GROUPS) for logits in torch.from_numpy(cosine) * scale]
    return frame.join(pd.DataFrame(scores))


def seed_contrasts(scores, reference_sd):
    if (scores.guide == scores.evaluator).any():
        raise ValueError("self-evaluation in transfer scores")
    ids = ["guide", "evaluator", "seed"]
    f, o = [scores[scores.target == k].set_index(ids).sort_index() for k in TARGETS]
    expected = pd.MultiIndex.from_tuples([(g, e, s) for g in SUBJECTS for e in SUBJECTS
                                          if g != e for s in SEEDS], names=ids)
    if (not f.index.equals(expected) or not f.index.equals(o.index)
        or not f[["FFA_base", "OFA_base"]].equals(o[["FFA_base", "OFA_base"]])):
        raise ValueError("incomplete matched ROI scores")
    contrasts = pd.DataFrame(index=f.index)
    for target, other, frame in (("FFA", "OFA", f), ("OFA", "FFA", o)):
        delta = frame[target] - frame[target + "_base"]
        rival = frame[other] - frame[other + "_base"]
        who = frame.index.get_level_values("evaluator")
        contrasts[target.lower() + "_increase"] = delta
        contrasts[target.lower() + "_selectivity_z"] = (
            delta / who.map(reference_sd[target]) - rival / who.map(reference_sd[other]))
    return contrasts.reset_index()


def seed_tests(frame):
    # Exact sign flips, paired by seed across all guides and evaluators.
    results = {}
    for col in frame:
        values = frame[col].to_numpy()
        if len(values) != len(SEEDS) or not np.isfinite(values).all():
            raise ValueError("expected 25 complete seed means")
        sides = []
        for part in np.array_split(values, 2):
            sums = np.array([0.])
            for x in part:
                sums = np.r_[sums - x, sums + x]
            sides.append(np.sort(sums))
        left, right = sides
        threshold = abs(values.sum()) - 1e-12
        hits = np.searchsorted(right, -threshold - left, side="right").sum()
        hits += (len(right) - np.searchsorted(right, threshold - left, side="left")).sum()
        results[col] = dict(mean=float(values.mean()), p=min(1., float(hits / (len(left) * len(right)))))
    for entry, adjusted in zip(results.values(), holm_adjust([e["p"] for e in results.values()])):
        entry["p_holm"] = adjusted
    return results


def report(scores, ranking, detail, out):
    saved = json.loads((RUNS / "cross_subject/summary.json").read_text())["records"]
    sd = {k: {r["subject"]: r["natural_std"][k + "_z"] for r in saved} for k in TARGETS}
    effects = seed_contrasts(scores, sd)
    pairs = effects.groupby(["guide", "evaluator"])[list(EFFECTS)].mean()
    for row in saved[1:]:
        pilot = pairs.loc["sub-01", row["subject"]]
        if not np.allclose(pilot, [row[e]["mean"] for e in EFFECTS], atol=1e-7, rtol=0):
            raise ValueError("Sub-01 results differ from saved independent evaluation")
    labels = [k for k, _ in DETAIL_GROUPS]
    a, b = [detail[detail.target == k].set_index(["guide", "seed"])[labels] for k in TARGETS]
    gap = a - b
    for name, table in (("encoder_images", scores), ("coca_images", detail), ("encoder_seed_effects", effects)):
        table.to_csv(out / f"{name}.csv", index=False)
    pairs.to_csv(out / "encoder_pairs.csv")
    pairs.groupby(level="guide").mean().to_csv(out / "encoder_by_guide.csv")
    gap.groupby(level="guide").mean().to_csv(out / "coca_by_guide.csv")
    natural = pd.read_csv(ROOT / "natural.csv")
    images = load_stimuli(laion_fmri.load_subject(SUBJECTS[0])._data_dir)
    ranked = ranking.merge(detail, on=["guide", "target", "seed", "image"], validate="one_to_one")
    ranked["target_response"] = np.where(ranked.target == "FFA", ranked.FFA, ranked.OFA)
    best = ranked.sort_values(["target_response", "seed"], ascending=[False, True]).groupby(["guide", "target"]).head(5)
    best.to_csv(out / "top5_generated.csv", index=False)
    for guide in SUBJECTS:
        panel(out / f"{guide}_FFA_OFA.jpg", TARGETS, natural[natural.subject == guide],
              ranked[ranked.guide == guide], images, 5)
    omitted = {name: effects[(effects.guide != name) & (effects.evaluator != name)][list(EFFECTS)].mean()
               for name in SUBJECTS}
    pd.DataFrame(omitted).T.to_csv(out / "leave_one_person_out.csv", index_label="omitted")
    write_json(out / "statistics.json", {
        "encoder_fixed_models_by_seed": seed_tests(effects.groupby("seed")[list(EFFECTS)].mean()),
        "coca_by_seed": seed_tests(gap.groupby(level="seed").mean()),
        "coca_by_guide": family(gap.groupby(level="guide").mean(), labels),
    })
    tile = 104
    sheet = Image.new("RGB", (110 + 5 * tile, 24 + 10 * tile), "white")
    draw = ImageDraw.Draw(sheet)
    for seed in range(5):
        draw.text((116 + seed * tile, 5), f"seed {seed}", fill="black")
    for i, ((guide, target), group) in enumerate(detail.groupby(["guide", "target"], sort=True)):
        y = 24 + i * tile
        draw.text((5, y + tile // 2), f"{guide} {target}", fill="black")
        for r in group[group.seed < 5].itertuples():
            with Image.open(r.image) as im:
                sheet.paste(im.resize((tile, tile), Image.Resampling.LANCZOS), (110 + r.seed * tile, y))
    sheet.save(out / "same_seeds.jpg", quality=90)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("prepare", "generate", "evaluate"))
    parser.add_argument("--subjects", nargs="+", choices=SUBJECTS[1:], default=SUBJECTS[1:])
    args = parser.parse_args()
    if args.action == "prepare":
        prepare()
    elif args.action == "generate":
        run(args.subjects, SEEDS, TARGETS, OUT, PLAN)
    else:
        records, controls = stimuli()
        if (OUT / "report").exists():
            raise FileExistsError(OUT / "report")
        with TemporaryDirectory(dir=OUT) as tmp:
            out = Path(tmp) / "report"
            out.mkdir()
            scores, ranking = score(records, controls, json.loads(PLAN.read_text()))
            report(scores, ranking, detail_scores(records), out)
            out.rename(OUT / "report")
