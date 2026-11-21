# Reviewer package

The candidate is a private, local source snapshot. An author-approved, access-controlled copy can be built from the exact paths in [files.txt](files.txt) using `build_package.py NEW.zip` inside the study checkout. The builder adds content hashes. A whole-tree copy would include material outside the reviewed allowlist.

## Offline numerical replay

Use Python 3.12.16 and the three pinned versions in [requirements-replay.txt](requirements-replay.txt). Run from the extracted package root.

```bash
sha256sum -c SHA256SUMS
/venv/braindive/bin/python -IB references/readiness/replay.py
```

On a reviewer machine, use `python -m pip install -r references/readiness/requirements-replay.txt` in the chosen Python 3.12 environment, then use that interpreter in the replay command. Replay reconstructs ranks, participant contrasts, the 20 transfer pairs, H3 image eligibility and fold availability, intervals, and exact and Holm p-values from archived numerical outputs. It requires no GPU, network, data account, stimulus pixels, or model cache. It was tested from a fresh extraction in braindive. Dependency installation on another platform remains unverified.

The compact inputs include `data/natural.csv.gz`, `generated.csv.gz`, `test_indices.csv.gz`, and `ood.csv.gz`. They carry release stimulus indices, classifications or cue counts, and derived scores. The zero-based `stim_idx` joins to the independently authorized stimulus release. Earlier pilot seed tests are separate from participant-level inference. See the [archive schema and checks](replay.py).

## Host reconstruction

The pipeline expects `/workspace/BrainDiVE_re_vision`, `/workspace/BrainDiVE_original` at `1a42c6e2e2b534b8a28ef2a968fd6ffe1ea4cd37`, `/workspace/datasets/LAION-fMRI`, and `/venv/braindive/bin/python`. [Analysis requirements](requirements-analysis.txt) record observed versions and loader revision. CUDA, hardware, and transitive versions are outside that specification.

```bash
/venv/braindive/bin/python -Bm laion_pipeline.semantic_audit cache/submission_audit/stimuli/task-images_desc-captions.csv references/submission_audit/reviewer_results
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 /venv/braindive/bin/python -Bm laion_pipeline.opa_methods references/opa_methods/reviewer_results
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 /venv/braindive/bin/python -Bm laion_pipeline.cluster_review references/final_report/reviewer_results
```

The semantic command needs archived ranking tables, captions, and ROI/beta caches. The fold-local analysis needs the checkpoints, target manifest, cache/configuration records, and stimulus metadata. Cluster review additionally needs original GLMsingle bundles, fold masks, and local caption and image indices. These commands use fixed paths and authorized inputs. Full reconstruction has not been tested on a separate reviewer host. [Dataset access](https://laion-fmri.hebartlab.com/laion_fmri_package/access.html) · [Download paths](https://laion-fmri.hebartlab.com/laion_fmri_package/download.html)

## Release scope

Distribute only approved allowlist entries. Original fMRI or anatomical files, stimulus archives and companion metadata, verbatim captions and authors, image pixels, checkpoints, run logs, credentials, and Git history are outside the candidate. Provider terms distinguish CC0 non-pixel derivatives from restricted stimulus assets. Preserve the project license and Apache-2.0 upstream notices. Verify hashes, document properties, and institutional clearance before handoff. [Stimulus terms](https://laion-fmri.hebartlab.com/terms) · [Public derivatives](https://laion-fmri.hebartlab.com/stimulus_derivatives.html) · [Upstream source](https://github.com/aluo-x/BrainDiVE/tree/1a42c6e2e2b534b8a28ef2a968fd6ffe1ea4cd37)

[Full audit and supporting detail](https://github.com/minjae35/BrainDiVE_re_vision/blob/81d4a51b6ec98e2e2a0234899a68d4f212f77a44/references/readiness/PACKAGE.md)
