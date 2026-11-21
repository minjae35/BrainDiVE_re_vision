# Reviewer package and release decision

This file is the entry point for the private, local reviewer package. The allowlist defines a proposed source snapshot for author review. An offline handoff or access-controlled copy requires author approval. Preserve the private repository and its history.

### Quick numerical replay

Use Python 3.12.16 and the three versions in `references/readiness/requirements-replay.txt`. On the research host, or with the same environment on a reviewer machine, run from the extracted root:

```bash
sha256sum -c SHA256SUMS
/venv/braindive/bin/python -IB references/readiness/replay.py
```

On another machine, install the three recorded versions in a Python 3.12 environment with `python -m pip install -r references/readiness/requirements-replay.txt` and substitute that interpreter above. Replay runs without network access, GPU, data account, sibling repository, image pixels, or project cache. It sorts per-image scores, reconstructs the ranking fractions, checks the 20 transfer pairs, derives H3 cue counts from caption mention counts, checks measured fold effects and missing cells, and reproduces the fixed OOD contrast, participant intervals, and exact/Holm p-values. Replay recomputes statistics from archived scores. Fitting, diffusion sampling, and CoCa inference are outside this replay. We tested it from a fresh extraction in braindive. Dependency installation on another platform remains unverified.

### What is in the candidate

- `files.txt` lists exact paths. `build_package.py NEW.zip` (run inside the checkout with the paths in place) packages those files and adds content hashes. Do not replace this with a whole-tree zip. `LICENSE` covers original project software. BrainDiVE's separately obtained upstream code is Apache-2.0 at commit `1a42c6e2e2b534b8a28ef2a968fd6ffe1ea4cd37`. Its license accompanies the computational source, including adaptation points in the guidance code. Preserve applicable notices and review third-party code before releasing. [Upstream repository](https://github.com/aluo-x/BrainDiVE/tree/1a42c6e2e2b534b8a28ef2a968fd6ffe1ea4cd37)
- `data/natural.csv.gz` gives one row per participant and natural image: release stimulus index, lexical tie-break ordinal, five-way winner and four measured ROI scores. `generated.csv.gz` gives participant, target, seed, winner and four scores (some non-target columns were unavailable in the body/text extension). Seeds are within-target identifiers. Image-level scores are archived outputs. `test_indices.csv.gz` gives participant, split, integer stimulus index, shared flag, source, cue and human caption counts (I/N and total). One image can occur in several partitions or people. `ood.csv.gz` gives release indices, cue counts and five fixed-mask ROI differences for the common OOD images. Zero-based `stim_idx` joins to the authorized stimulus release. No verbatim caption or source image filename is needed for replay.
- The Sub-01 pilot CSV preserves all six previously reported raw and Holm p-values, conditional on paired seeds. The small replication CSVs contain the five per-person readout scores, CoCa attributes, 20 encoder pairs and original category gains calculated from S.1–S.4. The earlier subject, group, fold and robustness summaries are identified by their existing project paths. Reports link to vector or raster **statistical plots**. Historical linked documents describe some additional host-only files. The reviewed allowlist, not every link in historical notes, defines archive membership.
- Model inputs, raw or anatomical fMRI, participant registry, stimulus HDF5/companion metadata, caption text/annotator IDs, natural or generated image files, retrieval panels, paper PDF, logs, keys, access records, local paths to individual PNGs, checkpoints and Git history are excluded from the distributable snapshot. The compact tables retain published pseudonymous imaging-subject numbers and study indices. These are derived research records, not a claim of universal anonymity.

### Full computational reconstruction

The historical pipeline assumes `/workspace/BrainDiVE_re_vision`, `/workspace/BrainDiVE_original` at the commit above, `/workspace/datasets/LAION-fMRI` configured for the official loader and Python at `/venv/braindive/bin/python`. The analysis dependency file records observed direct versions and the installed LAION-fMRI source revision. It is not a complete hardware, CUDA or transitive environment lock. A reviewer with independently obtained inputs and the matching private computation archive can run, into new paths:

```bash
/venv/braindive/bin/python -Bm laion_pipeline.semantic_audit cache/submission_audit/stimuli/task-images_desc-captions.csv references/submission_audit/reviewer_results
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 /venv/braindive/bin/python -Bm laion_pipeline.opa_methods references/opa_methods/reviewer_results
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 /venv/braindive/bin/python -Bm laion_pipeline.cluster_review references/final_report/reviewer_results
```

The semantic audit needs ranked natural/generated tables, ROI and beta caches, and the official captions. The fold-local OPA analysis needs epoch-100 checkpoints, cache and configuration records, the frozen target manifest, and stimulus metadata. The Cluster review needs the session GLMsingle bundles, fold caches, frozen fold masks, full local test-name and caption indices, and the caption release. These commands use fixed paths to earlier outputs. Numerical replay is the verified standalone route. Full reconstruction at a new site requires documentation and verification of host-only inputs under a separate authorized account. Upstream packages and model cards retain their terms. [Dataset access](https://laion-fmri.hebartlab.com/laion_fmri_package/access.html) · [Download paths](https://laion-fmri.hebartlab.com/laion_fmri_package/download.html)

### Release review

| Material | Rights and privacy assessment | Proposed treatment |
|---|---|---|
| Non-pixel fMRI, derivatives and public metadata | Provider describes these under CC0. Whole anatomical and trial files are unnecessary for the compact replay. | Supply acquisition instructions. Candidate contains only the named derived variables and numeric indices. |
| Stimulus pixels and companion files | DUA §§2–5 restrict outside redistribution of stimulus HDF5/metadata and reserve underlying rights. Public derivative metadata are documented separately. §5 has limited publication-thumbnail conditions; §4 prohibits individual face extraction. | Do not distribute the original stimulus metadata CSV or grids. Use independent institutional access for original materials. Have the PI check the derivative schema and scope before any handoff. |
| Captions, model weights, diffusion outputs | Public caption derivative available separately. Captions may include names or protected expressions. Model weights and generated assets have separate provenance. | Only aggregate lexical counts, indices and numeric outputs included. Obtain weights upstream and adjudicate image display rights separately. |
| Credentials, identities and history | Pattern screening and schema review are bounded checks. Author names as citations and source-license attribution remain. No observer data have been collected here. | Ship only allowlisted files, verify hashes, inspect document properties/embedded assets, and run institutional secret/privacy checks. Never share the DUA request ID or the working directory. |

[Provider access and license statement](https://laion-fmri.hebartlab.com/laion_fmri_package/access.html) · [Controlling stimulus terms](https://laion-fmri.hebartlab.com/terms) · [Public derivative documentation](https://laion-fmri.hebartlab.com/stimulus_derivatives.html)
