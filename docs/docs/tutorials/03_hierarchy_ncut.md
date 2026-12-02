# Tutorial 3: Hierarchy in NCut

Running k-way Ncut with several values of `k` on the same eigenvectors gives segmentations from coarse to fine. A small `k` gives whole objects, and a larger `k` splits them into parts.

## Quick Start

```python
from ncut_pytorch.predictor import NcutDinov3Predictor
from PIL import Image

predictor = NcutDinov3Predictor(model_cfg="dinov3_vitl16")
predictor = predictor.to('cuda')

images = [Image.open("example.jpg")]
predictor.set_images(images)

# one column per value of k
image = predictor.summary(n_segments=[10, 25, 50, 100], draw_border=True)
image.save("summary.jpg")
```

Each level is computed separately from the first `k` eigenvectors, so the levels are not guaranteed to nest exactly.

## Interactive Demo

<video src="../images/tutorials_03_hierarchy_ncut/hierarchy_ncut.mp4" controls playsinline muted loop style="width:100%; max-width:960px; height:auto; display:block; margin:0 auto;"></video>

Six views of one scene share a single graph. Hovering over a point highlights the segments that contain it at every level, from the largest (orange) to the smallest (blue), in all six views at once.

## DINO and SAM features

The hierarchy depends on the features. Both figures use the same images and k = 16, 32, 64, 128, 256.

![DINO Features K-Way Segmentation](../images/tutorials_03_hierarchy_ncut/dino_feature.png)

With DINO features, the segments at k = 16 are whole things: the head, the jacket, the shorts, the floor. Larger k splits them into parts.

![SAM Features K-Way Segmentation](../images/tutorials_03_hierarchy_ncut/sam_feature.png)

With SAM features, thin structures and edges already get their own segments at k = 16: the guitar neck, the legs of the chair and the tripod, the outlines of the desks.

## Ncut hierarchy and attention maps

![NCut vs Attention Comparison](../images/tutorials_03_hierarchy_ncut/ncut_attention.png)

Each row is one clicked point (red cross). The middle column shows the Ncut segments that contain the point at every level, from the largest (orange) to the smallest (dark blue). The right column shows the attention map for the same point, which is a set of scattered hot spots and not a region.

## Without the predictor

Compute the eigenvectors once with the largest `k`, then run k-way Ncut on the first `k` of them for each level.

```python
import torch
from ncut_pytorch import Ncut, kway_ncut

features = torch.rand(10000, 768)  # replace with your (N, D) features

k_values = [16, 32, 64, 128, 256]
eigvecs = Ncut(n_eig=max(k_values)).fit_transform(features)  # (N, 256)

segments = {}
for k in k_values:
    segments[k] = kway_ncut(eigvecs[:, :k]).argmax(dim=1)  # (N,), values in 0..k-1
```
