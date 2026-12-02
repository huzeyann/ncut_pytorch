# Feature Alignment

Features from two layers, or from two models, live in different spaces and cannot be compared directly. Feature alignment describes every point by its affinity to the same set of points. Two feature sets computed on the same points then land in one shared space.

The idea comes from [Representational Similarity Analysis (RSA)](https://www.frontiersin.org/journals/systems-neuroscience/articles/10.3389/neuro.06.004.2008/full): the coordinates differ between spaces, but which points are similar to which stays largely the same.

## Quick Start

Both feature sets must describe the same N points in the same order, for example the same image patches seen by two layers.

```python
import torch
from ncut_pytorch import Ncut
from ncut_pytorch.utils.math import rbf_affinity
from ncut_pytorch.utils.sigma import find_sigma

# replace with your features: the same 1000 points from two layers or two models
features_A = torch.randn(1000, 768)
features_B = torch.randn(1000, 1024)

def affinity_features(X, A_degree=0.3):
    # sigma is searched so that the mean affinity is A_degree, whatever the scale of X
    sigma = find_sigma(X, A_degree=A_degree)
    return rbf_affinity(X, sigma=sigma)  # (N, N), row i describes point i

aligned_A = affinity_features(features_A)  # (1000, 1000)
aligned_B = affinity_features(features_B)  # (1000, 1000)

# both sets now have N dimensions and can go into one Ncut
aligned = torch.cat([aligned_A, aligned_B])        # (2000, 1000)
eigvecs = Ncut(n_eig=20).fit_transform(aligned)   # (2000, 20)
eigvecs_A, eigvecs_B = eigvecs[:1000], eigvecs[1000:]
```

Searching sigma separately for each set, with the same target mean affinity, removes the difference in scale between the two spaces.

For many points, use a fixed subset as the columns: `rbf_affinity(X, X[ref_idx], sigma=sigma)`, with the same `ref_idx` for every set.

## Example: layers 6 to 11 of SAM and DINOv3

Rows are layers 6 to 11 of one model, columns are six images.

| Model | Before Alignment | After Alignment |
| --- | --- | --- |
| **SAM** | ![before](../images/tutorials_05_feature_alignment/02_sam_original_ncut.png) | ![after](../images/tutorials_05_feature_alignment/02_sam_affinity_ncut.png) |
| **DINO v3** | ![before](../images/tutorials_05_feature_alignment/05_dinov3_original_ncut.png) | ![after](../images/tutorials_05_feature_alignment/04_dinov3_affinity_ncut.png) |

Before alignment, the colors follow the layer more than the content. In SAM, layers 6 and 7 are mostly green and layers 10 and 11 mostly magenta. After alignment, the same content keeps its color through the layers: the head of the person is green in every SAM layer and every image. In DINOv3, the colors drift from layer 7 to layer 11 before alignment and are nearly identical in those layers after.
