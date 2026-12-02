# Inference and Extrapolation

A fitted `Ncut` can give eigenvectors to new data without solving again: `ncut.transform(new_features)`. The new nodes are treated like nodes that were not sampled, and they get their eigenvectors by Nyström propagation from the fitted nodes. This works when the new data is similar to the data the model was fitted on.

## Fit on 100 images

<details>
<summary>Feature extractor code</summary>

```python
import torchvision
import torch
from torchvision import transforms
from PIL import Image
import numpy as np
from einops import rearrange
from torch import nn

# Load Dataset
dataset_voc = torchvision.datasets.VOCSegmentation(
    "/data/pascal_voc/",
    year="2012",
    download=True,
    image_set="val",
)
print("Number of images in the dataset:", len(dataset_voc))

def feature_extractor(images, resolution=(448, 448), layer=11):
    if isinstance(images, list):
        assert isinstance(images[0], Image.Image), "Input must be a list of PIL images."
    else:
        assert isinstance(images, Image.Image), "Input must be a PIL image."
        images = [images]

    transform = transforms.Compose(
        [
            transforms.Resize(resolution),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )

    # DINOv2 features from one layer
    class DiNOv2Feature(torch.nn.Module):
        def __init__(self, ver="dinov2_vitb14_reg", layer=11):
            super().__init__()
            self.dinov2 = torch.hub.load("facebookresearch/dinov2", ver)
            self.dinov2.requires_grad_(False)
            self.dinov2.eval()
            self.dinov2 = self.dinov2.cuda()
            self.layer = layer

        def forward(self, x):
            out = self.dinov2.get_intermediate_layers(x, reshape=True, n=np.arange(12))[
                self.layer
            ]
            return out

    feat_extractor = DiNOv2Feature(layer=layer)

    feats = []
    for i, image in enumerate(images):
        torch_image = transform(image)
        feat = feat_extractor(torch_image.unsqueeze(0).cuda()).cpu()
        feat = feat.squeeze(0).permute(1, 2, 0)
        feats.append(feat)
    feats = torch.stack(feats).squeeze(0)
    return feats
```
</details>

```python
images = [dataset_voc[i][0] for i in range(100)]
feats = feature_extractor(images, resolution=(448, 448), layer=9)
print("Feature shape for 100 images:", feats.shape)
num_nodes = np.prod(feats.shape[:3])
print("Number of nodes for 100 images:", num_nodes)

# Sample Output:
# Feature shape for 100 images: torch.Size([100, 32, 32, 768])
# Number of nodes for 100 images: 102400
```

Keep the `ncut_model` instance. It is used again for the new images.

```python
from ncut_pytorch import Ncut

input_feats = feats.flatten(0, 2)

ncut_model = Ncut(n_eig=20)
eigenvectors = ncut_model.fit_transform(input_feats)
```

<details>
<summary>Plotting code</summary>

```python
import matplotlib.pyplot as plt
from PIL import Image

def plot_images(images, rgb, title):
    fig, axs = plt.subplots(4, 8, figsize=(10, 4))
    for i_row in range(0, 4, 2):
        for i_col in range(8):
            ax = axs[i_row, i_col]
            image = images[i_row * 4 + i_col]
            image = image.resize((224, 224), Image.BILINEAR)
            ax.imshow(image)
            ax.axis("off")
        for i_col in range(8):
            ax = axs[i_row + 1, i_col]
            ax.imshow(rgb[i_row * 4 + i_col])
            ax.axis("off")
    plt.suptitle(title, fontsize=16)
    plt.show()
```
</details>

```python
from ncut_pytorch.color import tsne_color

rgb = tsne_color(
    eigenvectors[:, :20], perplexity=100, device="cuda:0",
)

image_rgb = rgb.reshape(feats.shape[:3] + (3,))
plot_images(images, image_rgb, "NCUT, Original Images")
```

<div style="text-align: center;">
<img src="../images/tutorials_08_add_nodes/add_nodes_original.png" alt="Original Images NCUT" style="width:100%;">
</div>

## Transform 100 new images

```python
new_images = [dataset_voc[i][0] for i in range(1000, 1100)]
new_feats = feature_extractor(new_images, resolution=(448, 448), layer=9)
print("Feature shape for new images:", new_feats.shape)
```

`transform` gives the eigenvectors of the new nodes. The colors are propagated the same way, from the original nodes to the new nodes, with the eigenvectors as features.

```python
from ncut_pytorch.ncuts import nystrom_propagate

new_eigenvectors = ncut_model.transform(new_feats.reshape(-1, new_feats.shape[-1]))

# each new node takes its color from its nearest original nodes in eigenvector space
new_rgb = nystrom_propagate(
    nystrom_out=rgb,
    X=new_eigenvectors[:, :20],
    nystrom_X=eigenvectors[:, :20],
    n_neighbors=10,
    device="cuda:0"
)

plot_images(
    new_images,
    new_rgb.reshape(new_feats.shape[:3] + (3,)).cpu(),
    "NCUT, Added Images (Propagated)",
)
```

<div style="text-align: center;">
<img src="../images/tutorials_08_add_nodes/add_nodes_propagate.png" alt="Propagated NCUT" style="width:100%;">
</div>

The new images have the same colors as the original ones: purple ground, yellow and light green objects.

## Recomputing instead

Solving Ncut again on the new images alone gives eigenvectors that fit those images, but they are a different embedding, so the colors can no longer be compared with the original images.

```python
recomputed_eigenvectors = Ncut(n_eig=50).fit_transform(new_feats.reshape(-1, new_feats.shape[-1]))

recomputed_rgb = tsne_color(
    recomputed_eigenvectors[:, :20], perplexity=100, device="cuda:0",
)

plot_images(
    new_images,
    recomputed_rgb.reshape(new_feats.shape[:3] + (3,)),
    "NCUT, Added Images (Recomputed)",
)
```

<div style="text-align: center;">
<img src="../images/tutorials_08_add_nodes/add_nodes_recompute.png" alt="Recomputed NCUT" style="width:100%;">
</div>

Recomputed, the objects are red and the background is blue. The same content had other colors in the original images.
