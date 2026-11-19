"""Build the reviewed source and numerical snapshot with per-file hashes."""
import argparse
import hashlib
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def build(destination):
    names = (HERE / "files.txt").read_text().splitlines()
    files = [ROOT / name for name in names]
    if len(set(names)) != len(names) or any(p.resolve() != p or not p.is_relative_to(ROOT) or not p.is_file() for p in files):
        raise ValueError("invalid review manifest")
    sums = []
    with ZipFile(destination, "x") as archive:
        for name, path in zip(names, files):
            payload = path.read_bytes()
            archive.writestr(ZipInfo(name), payload, compress_type=ZIP_DEFLATED)
            sums.append(f"{hashlib.sha256(payload).hexdigest()}  {name}\n")
        archive.writestr(ZipInfo("SHA256SUMS"), "".join(sums), compress_type=ZIP_DEFLATED)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("destination", type=Path)
    build(parser.parse_args().destination)
