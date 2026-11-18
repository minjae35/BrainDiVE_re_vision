"""Summarize the five participants and render the ranked stimulus panels."""

import argparse
import json
import math
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

import laion_fmri
import numpy as np
import pandas as pd
from laion_fmri.stimuli import load_stimuli
from PIL import Image, ImageDraw, ImageOps
from scipy.stats import rankdata
from tqdm import tqdm

from laion_pipeline.ffa_union import holm_adjust
from laion_pipeline.masks import MASK_SOURCE, higher_visual_mask
from laion_pipeline.replication import (
    CATEGORIES, EXTENSION, EXTENSION_SEEDS, EXTENSION_TARGETS, OPA, ROOT, SEEDS, SUBJECTS, TARGETS, write_json,
)
from laion_pipeline.replication_eval import ATTRIBUTES
from laion_pipeline.train import RUNS


def top(frame, target, fraction):
    size = math.ceil(len(frame) * fraction)
    tie = "seed" if "seed" in frame else "image"
    return frame.sort_values([target, tie], ascending=[False, True]).head(size)


def subject_effect(values):
    x = np.asarray(values, dtype=float)
    if len(x) < 2 or not np.isfinite(x).all():
        raise ValueError("missing subject effect")
    signs = np.array(list(product((-1, 1), repeat=len(x))))
    null = np.abs((signs * x).mean(axis=1))
    return dict(n=len(x), mean=x.mean(), sd=x.std(ddof=1), positive=int((x > 0).sum()),
                p=float(np.mean(null >= abs(x.mean()) - 1e-12)))


def family(table, columns):
    rows = [subject_effect(table[col]) for col in columns]
    for result, adjusted in zip(rows, holm_adjust([r["p"] for r in rows])):
        result["p_holm"] = adjusted
    return dict(zip(columns, rows))


def accuracy(frame, target):
    return (frame.label == target).mean()


def category_row(name, target, guided, n):
    row = dict(subject=name, target=target)
    for prefix, table, fractions in (
        ("generated", guided, (1, .1, .2)), ("natural", n, (1, .01, .02))
    ):
        for frac in fractions:
            subset = top(table, target, frac)
            key = f"{prefix}_{round(100 * frac)}"
            row[key] = accuracy(subset, target)
            row[key + "_n"] = len(subset)
    row["primary"] = row["generated_10"] - row["natural_1"]
    row["secondary"] = row["generated_20"] - row["natural_2"]
    return row


def extended_categories():
    pilot = pd.read_csv(ROOT / "generated.csv")
    new = pd.read_csv(EXTENSION / "generated.csv")
    natural = pd.read_csv(ROOT / "natural.csv")
    previous = pd.read_csv(ROOT / "report/category.csv")
    categories = []
    for name in SUBJECTS:
        n = natural[natural.subject == name]
        if len(n) != 5353 or n.image.duplicated().any():
            raise ValueError(f"{name}: incomplete measured pool")
        for target in EXTENSION_TARGETS:
            old = pilot[(pilot.subject == name) & (pilot.target == target)]
            extra = new[(new.subject == name) & (new.target == target)]
            if sorted(old.seed) != list(SEEDS) or sorted(extra.seed) != list(EXTENSION_SEEDS):
                raise ValueError(f"{name}: incomplete {target} seeds")
            categories.append(category_row(name, target, pd.concat([old, extra]), n))
    expanded = pd.DataFrame(categories)
    kept = previous[~previous.target.isin(EXTENSION_TARGETS)]
    combined = pd.concat([kept, expanded])
    contrasts = {effect: family(combined.pivot(index="subject", columns="target", values=effect), CATEGORIES)
                 for effect in ("primary", "secondary")}
    with TemporaryDirectory(dir=EXTENSION) as tmp:
        out = Path(tmp) / "report"
        out.mkdir()
        expanded.to_csv(out / "category.csv", index=False)
        write_json(out / "subject_statistics.json", contrasts)
        out.rename(EXTENSION / "report")


def results(natural, generated, plans, out):
    categories, attributes, anatomy, response_matrix = [], [], [], []
    for name in SUBJECTS:
        n = natural[natural.subject == name]
        g = generated[generated.subject == name]
        if len(n) != 5353 or n.image.duplicated().any():
            raise ValueError(f"{name}: incomplete measured pool")
        base = g[g.target == "baseline"].set_index("seed").sort_index()
        if list(base.index) != list(SEEDS):
            raise ValueError(f"{name}: incomplete baseline")
        for target in TARGETS:
            guided = g[g.target == target].sort_values("seed")
            if list(guided.seed) != list(SEEDS):
                raise ValueError(f"{name}: incomplete {target}")
            diff = guided.set_index("seed")[list(TARGETS)] - base[list(TARGETS)]
            response_matrix.append(dict(subject=name, target=target, **diff.mean().to_dict()))
            if target in CATEGORIES:
                row = dict(subject=name, target=target, baseline=accuracy(base, target))
                row.update(category_row(name, target, guided, n))
                row["vs_baseline"] = row["generated_100"] - row["baseline"]
                categories.append(row)
        for source, a, b in (
            ("generated", g[g.target == OPA[0]], g[g.target == OPA[1]]),
            ("natural_top1", top(n, OPA[0], .01), top(n, OPA[1], .01)),
        ):
            gap = a[list(ATTRIBUTES)].mean() - b[list(ATTRIBUTES)].mean()
            attributes.append(dict(subject=name, source=source, **gap.to_dict()))
        post, ant = [np.asarray(plans[name]["opa_xyz"][key]) for key in OPA]
        gap = ant.mean(axis=0) - post.mean(axis=0)
        ranks = rankdata(np.r_[post[:, 1], ant[:, 1]])
        u = ranks[len(post):].sum() - len(ant) * (len(ant) + 1) / 2
        anatomy.append(dict(subject=name, posterior=len(post), anterior=len(ant),
                            center_cosine=plans[name]["center_cosine"],
                            dx=gap[0], dy=gap[1], dz=gap[2], ap_auc=u / (len(post) * len(ant))))
    c, a = pd.DataFrame(categories), pd.DataFrame(attributes)
    contrasts = {}
    for effect in ("primary", "secondary", "vs_baseline"):
        contrasts[effect] = family(c.pivot(index="subject", columns="target", values=effect), CATEGORIES)
    contrasts["opa_generated"] = family(a[a.source == "generated"], ATTRIBUTES)
    cs = json.loads((RUNS / "cross_subject/summary.json").read_text())
    for group, records in (("all_encoders", cs["records"]),
                           ("held_out_encoders", [r for r in cs["records"] if r["subject"] != "sub-01"])):
        effects = pd.DataFrame([{k: r[k]["mean"] for k in cs["all_five"]} for r in records])
        contrasts[group] = family(effects, effects.columns)
    for fname, frame in (("category", c), ("opa_attributes", a), ("opa_anatomy", pd.DataFrame(anatomy)),
                         ("predicted_gains", pd.DataFrame(response_matrix))):
        frame.to_csv(out / f"{fname}.csv", index=False, mode="x")
    write_json(out / "subject_statistics.json", contrasts)


def panel(path, groups, natural, generated, stimuli, count):
    tile, label = 108, 140
    sheet = Image.new("RGB", (label + count * tile, 24 + len(groups) * 2 * tile), "white")
    draw = ImageDraw.Draw(sheet)
    draw.text((8, 5), path.stem, fill="black")
    for i, target in enumerate(groups):
        subset = generated[generated.target == target]
        for j, (kind, frame) in enumerate((("Measured", natural), ("Generated", subset))):
            y = 24 + tile * (2 * i + j)
            draw.text((8, y + 40), f"{target}\n{kind}", fill="black")
            ids = top(frame, target, 1).image[:count]
            for k, key in enumerate(ids):
                im = stimuli.images.get(key) if j == 0 else Image.open(key).convert("RGB")
                sheet.paste(ImageOps.contain(im, (tile - 2, tile - 2)), (label + k * tile, y))
    with path.open("xb") as out:
        sheet.save(out, format="JPEG", quality=88)


def maps(plans, out):
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    with PdfPages(out / "voxel_maps.pdf") as pdf:
        for name in SUBJECTS:
            sub = laion_fmri.load_subject(name)
            xyz = sub.get_voxel_coordinates(mask=higher_visual_mask(sub), mask_source=MASK_SOURCE)
            columns = plans[name]["columns"]
            r2 = np.load(RUNS / name / "full100/real/voxel_r2.npy")
            fig, axes = plt.subplots(3, 2, figsize=(9, 10), layout="constrained")
            for col, (x, y) in enumerate(((0, 1), (1, 2))):
                for row, targets in enumerate((CATEGORIES, OPA)):
                    ax = axes[row, col]
                    for target in targets:
                        points = xyz[columns[target]]
                        ax.scatter(points[:, x], points[:, y], s=2, alpha=.55, label=target, rasterized=True)
                    ax.legend(markerscale=3, fontsize=8)
                artist = axes[2, col].scatter(xyz[:, x], xyz[:, y], c=r2, cmap="viridis",
                                               vmin=0, vmax=1, s=2, rasterized=True)
                for ax in axes[:, col]:
                    ax.set_aspect("equal")
                    ax.set_xlabel(("Right", "Anterior")[col] + " (mm)")
                    ax.set_ylabel(("Anterior", "Superior")[col] + " (mm)")
            fig.colorbar(artist, ax=list(axes[2]), label="Shared-test voxel Pearson r²", shrink=.8)
            fig.suptitle(f"{name}  |  Native T1w voxel projections\nCategory masks, OPA weight clusters, encoder performance")
            pdf.savefig(fig)
            plt.close(fig)


def main():
    natural = pd.read_csv(ROOT / "natural.csv")
    generated = pd.read_csv(ROOT / "generated.csv")
    plans = json.loads((ROOT / "targets.json").read_text())
    with TemporaryDirectory(dir=ROOT) as tmp:
        out = Path(tmp) / "report"
        out.mkdir()
        results(natural, generated, plans, out)
        maps(plans, out)
        stimuli = load_stimuli(laion_fmri.load_subject(SUBJECTS[0])._data_dir)
        for name in tqdm(SUBJECTS, desc="ranked panels"):
            n, g = natural[natural.subject == name], generated[generated.subject == name]
            panel(out / f"{name}_categories.jpg", CATEGORIES, n, g, stimuli, 5)
            panel(out / f"{name}_OPA.jpg", OPA, n, g, stimuli, 10)
            if name == "sub-01":
                panel(out / f"{name}_FFA_OFA.jpg", ("FFA", "OFA"), n, g, stimuli, 5)
        out.rename(ROOT / "report")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--extension", action="store_true")
    if parser.parse_args().extension:
        extended_categories()
    else:
        main()
