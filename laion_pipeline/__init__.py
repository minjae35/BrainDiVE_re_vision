"""LAION-fMRI loader for the BrainDiVE replication on sub-01.

The readout and the loss stay the original ones: a linear map from a
normalized OpenCLIP embedding onto higher-visual voxels, trained with MSE.
``laion_pipeline.train`` fits that readout. This package does not run diffusion.
"""

from laion_pipeline.dataset import (
    HigherVisualDataset,
    ReplicationArrays,
    build_higher_readout,
    load_replication_arrays,
    voxel_mse,
)

__all__ = [
    "HigherVisualDataset",
    "ReplicationArrays",
    "build_higher_readout",
    "load_replication_arrays",
    "voxel_mse",
]
