# Channel Tracing and Attribution

Channel tracing answers which feature channels a k-way Ncut segment depends on most. It takes the gradient of the segment's score with respect to the input features, as Grad-CAM does, and ranks the channels by that gradient.

## Quick Start

```python
import torch
from ncut_pytorch import Ncut, kway_ncut

# replace with the features of your image, shape (H*W, C)
features = torch.randn(1024, 768).requires_grad_(True)

# eigenvectors and k-way channels with gradients, both (H*W, 4)
eigvecs = Ncut(n_eig=4, exact_gradient=True).fit_transform(features)
kway_eigvecs = kway_ncut(eigvecs)
cluster_assign = kway_eigvecs.argmax(1)  # (H*W,)

# score of one cluster: its k-way channel, averaged over its own pixels
cluster_idx = 0
mask = cluster_assign == cluster_idx
loss = -kway_eigvecs[mask, cluster_idx].abs().mean()
loss.backward()

# one value per feature channel: the gradient averaged over the cluster
grad = features.grad[mask].mean(0)  # (C,)
top_channels = grad.abs().topk(5).indices
```

## Examples

Each example is one cluster. Columns: the image, the mask of the cluster, and the feature maps of the five top-ranked channels. The cluster is the background in example 1, the instrument in example 2, and the arms and hands in example 3.

<div class="ct-tabs" style="text-align:center;">
  <input type="radio" id="ct-ex1" name="ct" checked>
  <label for="ct-ex1" class="ctbtn">Example 1</label>
  <input type="radio" id="ct-ex2" name="ct">
  <label for="ct-ex2" class="ctbtn">Example 2</label>
  <input type="radio" id="ct-ex3" name="ct">
  <label for="ct-ex3" class="ctbtn">Example 3</label>

<div class="ct-img ct-img-ex1">
  <img src="../images/tutorials_04_channel_tracing/grad_exmaple_1.png" alt="Channel tracing - Example 1" style="width:100%; height:auto; display:block; margin:0 auto;" />
</div>

<div class="ct-img ct-img-ex2">
  <img src="../images/tutorials_04_channel_tracing/grad_exmaple_2.png" alt="Channel tracing - Example 2" style="width:100%; height:auto; display:block; margin:0 auto;" />
</div>

<div class="ct-img ct-img-ex3">
  <img src="../images/tutorials_04_channel_tracing/grad_exmaple_3.png" alt="Channel tracing - Example 3" style="width:100%; height:auto; display:block; margin:0 auto;" />
</div>

</div>
<style>
.ct-tabs input[type="radio"]{display:none;}
.ct-tabs .ct-img{display:none;}
#ct-ex1:checked ~ .ct-img-ex1{display:block;}
#ct-ex2:checked ~ .ct-img-ex2{display:block;}
#ct-ex3:checked ~ .ct-img-ex3{display:block;}
.ctbtn{display:inline-block; padding:6px 12px; border:1px solid var(--md-default-fg-color--lighter, #ccc); border-radius:6px; margin:0 4px; cursor:pointer;}
#ct-ex1:checked + label.ctbtn, #ct-ex2:checked + label.ctbtn, #ct-ex3:checked + label.ctbtn{background: var(--md-primary-fg-color, #3f51b5); color:#fff; border-color: transparent;}
.ct-img img{max-width:100%; height:auto; display:block; margin:8px auto;}
</style>

## Method

1. Run k-way Ncut. Every pixel gets one score per cluster, and the argmax assigns it to a cluster.
2. For the target cluster, average its score over the pixels assigned to it. This is the objective.
3. Backpropagate the objective to the input features. The gradient says how much each channel at each pixel changes the score.
4. Average the gradient over the pixels of the cluster to get one value per channel.
5. Rank the channels by that value.

`exact_gradient=True` makes `Ncut` use the exact eigensolver, which gives a stable backward pass ([Gradient Computation](gradient_of_ncut.md)).

## All clusters

To rank channels for every cluster, compute `features`, `eigvecs` and `kway_eigvecs` as in the Quick Start, then replace its last two blocks with this loop.

```python
def channel_gradient_from_cluster(features, cluster_mask, kway_eigvec, cluster_idx):
    """Gradient of one cluster's score, averaged over the cluster. Returns shape (C,)."""
    if features.grad is not None:
        features.grad.zero_()

    loss = -kway_eigvec[cluster_mask, cluster_idx].abs().mean()
    loss.backward(retain_graph=True)  # the graph is reused for the next cluster

    return features.grad[cluster_mask].mean(0).clone()


cluster_assign = kway_eigvecs.argmax(1)

all_cluster_grads = {}
for k in range(kway_eigvecs.shape[1]):
    mask_k = cluster_assign == k
    if mask_k.sum() == 0:
        continue
    all_cluster_grads[k] = channel_gradient_from_cluster(features, mask_k, kway_eigvecs, k)
```

For several images, flatten the features of all images to `(B*H*W, C)` before calling `Ncut`, so that one cluster covers the same content in every image, as in the examples above.
