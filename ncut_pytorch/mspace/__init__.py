"""M-space: a learned low-dimensional map of the features that keeps their
spectral structure, including the empty space between the data.

Main entry points:

- :func:`train_mspace_model` trains the encoder/decoder pair.
- :func:`ritz_extrapolate` computes Ncut eigenvectors at new points by
  appending each point to the graph (append-one).
"""

from .affinity import find_affinity_sigma, make_affinity_fn, mix_affinity
from .grad import eigh_outerproduct_batched
from .ritz import ritz_extrapolate
from .toy_data import make_cube_points, make_sidebyside_points, make_tetrahedron_points
from .train import MspaceAutoEncoder, MspaceTrainConfig, train_mspace_model

__all__ = [
    "train_mspace_model",
    "MspaceTrainConfig",
    "MspaceAutoEncoder",
    "ritz_extrapolate",
    "eigh_outerproduct_batched",
    "mix_affinity",
    "make_affinity_fn",
    "find_affinity_sigma",
    "make_cube_points",
    "make_tetrahedron_points",
    "make_sidebyside_points",
]
