# BrainDiVE_re_vision
BrainDiVE re:vision initiative

## Project structure

```text
BrainDiVE_re_vision/
├── laion_pipeline/    # Experiment code
├── references/        # Protocols and analyses
├── tests/             # Automated tests
└── runs/              # Experiment outputs and checkpoints
```

`runs/` stores experimental results and model checkpoints locally and is not included in the GitHub repository.

## Original BrainDiVE code

The authors provide the original implementation in the [official BrainDiVE repository](https://github.com/aluo-x/BrainDiVE).
This study used commit `1a42c6e2e2b534b8a28ef2a968fd6ffe1ea4cd37`.

### Setup

Run the following commands from this repository's root.

```sh
git clone https://github.com/aluo-x/BrainDiVE.git ../BrainDiVE_original
git -C ../BrainDiVE_original checkout --detach 1a42c6e2e2b534b8a28ef2a968fd6ffe1ea4cd37
```

For the integrated dataset, independent voxel selection, Axon tools and installation on another GPU server, see [research setup and reproducibility](research/README.md).
