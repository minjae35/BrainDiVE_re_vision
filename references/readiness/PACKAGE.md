# Reviewer package

The reviewer candidate is a private source snapshot. For an author-approved, access-controlled copy, run `build_package.py NEW.zip` inside the study checkout. The builder uses the reviewed file list and adds content hashes. [Package allowlist](files.txt)

## Offline numerical replay

Use Python 3.12.16 and the three pinned dependencies. Run the hash check and replay from the extracted package root. [Pinned dependencies](requirements-replay.txt)

```bash
sha256sum -c SHA256SUMS
/venv/braindive/bin/python -IB references/readiness/replay.py
```

On a reviewer machine, install dependencies with `python -m pip install -r references/readiness/requirements-replay.txt` in the chosen Python 3.12 environment. Use that interpreter in the replay command. We tested a fresh extraction in braindive. Installation on other platforms remains unverified.

Replay reconstructs ranks, participant contrasts, the 20 transfer pairs, H3 image eligibility and fold availability, intervals, and exact and Holm p-values. It uses the archived numerical outputs on CPU, offline and without a data account, stimulus pixels, or a model cache. Earlier pilot seed tests have a separate sampling unit from participant-level inference. [Archive schema and checks](replay.py)

The compact inputs are `data/natural.csv.gz`, `generated.csv.gz`, `test_indices.csv.gz`, and `ood.csv.gz`. They store release stimulus indices, classifications or cue counts, and derived scores. The zero-based `stim_idx` joins to an independently authorized stimulus release.

## Host reconstruction

The reconstruction commands use the study host paths below. The requirements record the observed software versions and loader revision. CUDA, hardware, and transitive versions remain unspecified. [Analysis requirements](requirements-analysis.txt)

| Input | Path |
|---|---|
| Project checkout | `/workspace/BrainDiVE_re_vision` |
| Original implementation at `1a42c6e2e2b534b8a28ef2a968fd6ffe1ea4cd37` | `/workspace/BrainDiVE_original` |
| Dataset | `/workspace/datasets/LAION-fMRI` |
| Interpreter | `/venv/braindive/bin/python` |

```bash
/venv/braindive/bin/python -Bm laion_pipeline.semantic_audit cache/submission_audit/stimuli/task-images_desc-captions.csv references/submission_audit/reviewer_results
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 /venv/braindive/bin/python -Bm laion_pipeline.opa_methods references/opa_methods/reviewer_results
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 /venv/braindive/bin/python -Bm laion_pipeline.cluster_review references/final_report/reviewer_results
```

- Semantic audit uses archived ranking tables, captions, and ROI/beta caches.
- Fold-local analysis uses checkpoints, the target manifest, cache and configuration records, and stimulus metadata.
- Cluster review also needs the original GLMsingle bundles, fold masks, and local caption and image indices.

Use authorized inputs at the fixed paths. Full reconstruction on a separate reviewer host remains untested. [Dataset access](https://laion-fmri.hebartlab.com/laion_fmri_package/access.html) · [Download paths](https://laion-fmri.hebartlab.com/laion_fmri_package/download.html)

## Release scope

Distribute only approved allowlist entries. Keep original fMRI and anatomy, stimulus archives and companion metadata, verbatim captions and authors, image pixels, checkpoints, run logs, credentials, and Git history outside the package. The provider terms distinguish CC0 non-pixel derivatives from restricted stimulus assets. [Stimulus terms](https://laion-fmri.hebartlab.com/terms) · [Public derivatives](https://laion-fmri.hebartlab.com/stimulus_derivatives.html)

Preserve the project license and Apache-2.0 upstream notices. Verify hashes, document properties, and institutional clearance before handoff. [Upstream source](https://github.com/aluo-x/BrainDiVE/tree/1a42c6e2e2b534b8a28ef2a968fd6ffe1ea4cd37)

[Full audit and supporting detail](https://github.com/minjae35/BrainDiVE_re_vision/blob/81d4a51b6ec98e2e2a0234899a68d4f212f77a44/references/readiness/PACKAGE.md)
