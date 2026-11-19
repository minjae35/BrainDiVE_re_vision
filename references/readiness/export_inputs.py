"""Project only the fields needed for reviewer checks from the local study archive."""
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
METHOD = ROOT / "references/opa_methods/results"
RUN = ROOT / "runs/replication"
CATEGORIES = ["face", "scene", "body", "text"]


def export(out):
    out.mkdir(exist_ok=True)
    index = pd.read_csv(METHOD / "test_index.csv.gz")
    names = index[["image_name", "stim_idx"]].drop_duplicates()
    if not names.image_name.is_unique or not names.stim_idx.is_unique:
        raise ValueError("ambiguous stimulus identifier")
    ids = names.set_index("image_name").stim_idx
    natural = pd.read_csv(RUN / "natural.csv")
    natural["stim_idx"] = ids.loc[natural.image].to_numpy()
    natural["tie"] = natural.groupby("subject").image.rank(method="dense").astype(int)
    gen = pd.concat(pd.read_csv(p / "generated.csv") for p in (RUN, RUN / "body_text_100"))
    gen = gen[gen.target.isin(CATEGORIES)]
    robust = pd.read_csv(ROOT / "references/opa_robustness/results/image_index.csv")
    if not (ids.loc[robust.image_name].to_numpy() == robust.stim_idx).all():
        raise ValueError("stimulus releases differ")
    fixed = robust.query("dataset == 'OOD'")
    cap = pd.read_csv(METHOD / "caption_index.csv.gz")
    test = index.merge(cap[["image_name", "I", "N", "n_captions", "dataset"]], on="image_name", validate="many_to_one")
    tables = {
        "natural": natural[["subject", "stim_idx", "tie", "label", *CATEGORIES]],
        "generated": gen[["subject", "target", "seed", "label", *CATEGORIES]],
        "test_indices": test.drop(columns="image_name"),
        "ood": fixed[["stim_idx", "I", "N", *fixed.filter(regex=r"^sub-").columns]],
    }
    for name, table in tables.items():
        table.to_csv(out / (name + ".csv.gz"), index=False, compression={"method": "gzip", "mtime": 0})
    face = RUN / "ffa_ofa_transfer/report"
    for name, directory in (("encoder_pairs", face), ("coca_by_guide", face), ("opa_attributes", RUN / "report")):
        table = pd.read_csv(directory / (name + ".csv"))
        table.to_csv(out / (name + ".csv"), index=False)
    pilot = json.loads((ROOT / "runs/sub-01/ffa_union_guidance/summary.json").read_text())
    stats = pd.DataFrame.from_dict(pilot["clip_ffa_minus_ofa"], orient="index")
    stats[["n", "mean", "p_raw", "p_holm"]].rename_axis("attribute").to_csv(out / "sub01_clip_pilot.csv")
    rows = []
    for subject in sorted(natural.subject.unique()):
        record = json.loads((ROOT / "runs" / subject / "full100/metrics.json").read_text())
        rows.append((subject, record["models"]["real"]["test_r2"]["mean_r2"]))
    pd.DataFrame(rows, columns=["subject", "pearson_r2"]).to_csv(out / "replication_encoder.csv", index=False)


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("new_directory", type=Path)
    dest = p.parse_args().new_directory
    if dest.exists():
        raise FileExistsError(dest)
    export(dest)
