# Running BrainDiVE on a second server

The pipeline is in `laion_pipeline/`. The independent full-fLoc workflow, evaluation and three-GPU benchmark are in `research/perf/`. The Axon supplement transfer, Range cache, recovery and finalization tools are in `tools/supplement/`.

## What is pinned

| Input | Identity |
| --- | --- |
| Historical study | Engram commit `a9f208d1a664406759ee636de6da09400d27b45b`. The pinned Table 1 worker and source manifest belong to this revision. |
| Loader and splits | LAION-fMRI loader 0.2.0, commit `cf5f97404f654410db75964210cefe5fa04f9d77`. `loader_tree.tsv` lists Git blob IDs. `splits-and-axes.tsv` binds the ordering of 65 splits, voxel indices and geometry. |
| Dataset | `config/dataset-lock.tsv` maps the 753 base-v1 and 1,357 research view names to relative physical paths, origin, version, byte length and SHA-256. Both views share physical objects. The four base embedding files and their corrected versions have distinct identities. |
| Supplement | The active list is `tools/supplement/targets.2026-12-05T1549Z.tsv`, 808 objects and 149,067,259,553 bytes. `targets.tsv` preserves the older 149,067,259,362-byte inventory. Only the dated list matches the completed transfer. |
| Generation and model inputs | `references/generation_audit/` contains the source, checkpoint and model digest lists. Obtain frozen project outputs from the study archive. The dataset bucket does not contain those private outputs. |

## Existing Axon installation

Run from the repository root. The Axon profile references the deployed runtime, both existing storage roots and the original namespace pins. Its `verify` path checks the signed-off ledger digests, file identities and Loader tree without hashing all betas again.

```bash
export BRAINDIVE_CONFIG="$PWD/config/axon.json"
research/axon-python research/integrate.py verify base-v1
research/axon-python research/integrate.py verify research
```

The Axon-specific transfer entry point is `python3 tools/supplement/download_pipeline.py` with `check`, `download`, `verify` or `finalize`. It uses the registered NFS export, group identity, existing staging directory and the private namespace pin from the site profile. The existing installation has already completed this transfer.

## Fresh private Linux server

1. Use a full clone of this repository. Copy `config/private.example.json` to `config/site.local.json`; set its archive, base, supplement, private runtime, Loader, original code, model cache and Python paths. Use absolute paths or leading `~`. Set `BRAINDIVE_CONFIG="$PWD/config/site.local.json"`. Give the account exclusive write access to the download and runtime directories and keep them outside the code checkout. Use an independent workspace per installation.
2. Provision CPython 3.11, compatible PyTorch/torchvision (Axon used 2.4.1+cu121 / 0.19.1), and the scientific libraries recorded in the research audit (NumPy 1.24.3, pandas 2.0.3, SciPy 1.10.1, h5py 3.7.0 and NiBabel 5.2.1). Provide Pillow, tqdm and pytest for image processing and tests. The pinned encoder and benchmark package lists are in `encoder-requirements.txt` and `perf/gpu-requirements.txt`. `perf/check_env.py` checks actual runtime compatibility. Historical vast.ai package versions remain in `references/readiness/`.
3. Obtain the upstream source trees at the configured locations. Use the loader checkout directly on the launcher's Python path. Record its package metadata in the environment if installing the loader. Provide the original encoder and guidance modules beneath the configured `original` directory, following the upstream layout and digests below.

```bash
git clone https://github.com/ViCCo-Group/LAION-fMRI.git "$HOME/src/LAION-fMRI"
(cd "$HOME/src/LAION-fMRI" && git checkout --detach cf5f97404f654410db75964210cefe5fa04f9d77)
git clone https://github.com/aluo-x/BrainDiVE.git "$HOME/src/BrainDiVE"
(cd "$HOME/src/BrainDiVE" && git checkout --detach 1a42c6e2e2b534b8a28ef2a968fd6ffe1ea4cd37)
```

4. Respect source dataset access agreements. Provision the archived `dataset_description.json` and `participants.tsv` in the base root. These two local metadata files lack a verified bucket URI. The content lock gives their exact hashes. For all other entries, a private installation can acquire missing objects from S3. Existing objects must match their pinned digest. Requests pin the ETag, interrupted transfers can resume from their partial file, and publication refuses to replace a file. If S3 returns 412 or a digest fails, recover the exact bytes from a verified historical mirror. Preserve the lock.
5. Build loader views. The first build hashes each distinct physical input once, creates symlinks and writes a local receipt with the device, inode, size and timestamps. The research profile checks this receipt on subsequent runs. A deliberate restore or filesystem move requires a fresh runtime and receipt.

```bash
export BRAINDIVE_CONFIG="$PWD/config/site.local.json"
research/axon-python research/portable_data.py fetch
research/axon-python research/integrate.py build
research/axon-python research/integrate.py verify base-v1
research/axon-python research/integrate.py verify research
research/axon-python research/freeze_axes.py
```

6. For historical replay, use a separate checkout of the frozen commit with the original read-only inputs, outputs and matching module digests. For prospective runs, keep new outputs in the configured workspace. Where historical benchmark fixtures are required, set `study` to the verified archive and restore the model files listed in the generation audit. `research/perf/python research/perf/benchmark.py --preflight` checks these dependencies before allocation. On a Slurm host, `research/perf/submit` accepts site-specific `sbatch` options (account, partition, GPU resource). Direct submission of the example job files requires exporting `BRAINDIVE_RESEARCH_ROOT="$PWD/research"` first.

The split table retains the original Axon catalog digest as provenance. Fresh servers reproduce and compare the image IDs, voxel ordering, loader revision and split hashes before fitting. New local receipts do not enter Git.

## Research records

The following reports document the state at the time of their audits. Absolute paths in them identify evidence on the original host.

- [Research audit and leakage analysis](RESEARCH_RESTART.md)
- [Generation pool and benchmark protocol](A40_EXECUTION.md)
- [Readiness, tests and Slurm](A40_READINESS.md)
- [Supplement transfer audit](../tools/supplement/REVIEW.md)
