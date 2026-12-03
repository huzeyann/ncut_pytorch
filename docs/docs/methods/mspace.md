# M-space

M-space draws your features as a map you can look at, 2D by default, and keeps their Ncut structure everywhere on the map, including the empty space between the data. It is a small autoencoder: the encoder places every feature on the map, and the decoder turns any position on the map back into a feature.

<div style="text-align: center;">
<img src="../images/methods_mspace/overview.png" style="width:100%;">
</div>

*Toy example: 3,600 points on the edges of a cube and a tetrahedron, with the middle third of every edge removed. Left: the input. Middle: the M-space map, with the data in black and a grid over the whole map. Right: the grid decoded back to 3D. Color is position on the map.*

## Quick start

```python
import torch
from ncut_pytorch.mspace import train_mspace_model, make_sidebyside_points

# replace with your features, shape (N, D)
X = torch.from_numpy(make_sidebyside_points(3600)).float()

model = train_mspace_model(X)  # 2D map, 10,000 steps by default
with torch.no_grad():
    z = model.encoder(X)       # (N, 2) position of every point on the map
    X_back = model.decoder(z)  # (N, D) features again
```

With the default settings, training on these 3,600 points took 59 minutes on a 4-core CPU. A GPU is used when one is available.

## Why the empty space matters

Most of a map is empty: positions where no data point lands. Two things go wrong there.

**Eigenvectors are not defined in the empty space.** Ncut computes eigenvectors on the data. For a point outside the graph, Nyström propagation, which `Ncut` uses for unsampled nodes, takes a weighted average of the nearest sampled nodes. Away from the data the nearest sample dominates that average, so every point copies one sample and the map splits into flat patches with sharp edges (Voronoi cells). M-space instead appends the new point to the graph as one more node and solves the eigenvectors again (append-one). The solve is restricted to the top eigenvectors plus the new node, so each point costs one small eigendecomposition.

<div style="text-align: center;">
<img src="../images/methods_mspace/eigvecs.png" style="width:100%;">
</div>

*Eigenvectors 2, 3, 4 and 6 of the toy example, computed at a grid of decoded map positions. Top: Nyström propagation; the empty space breaks into flat patches with sharp edges. Bottom: append-one; values change smoothly between the groups. Each panel has its own color scale.*

**A map trained on the data alone bends the empty space.** When only data points enter the loss, nothing holds the map in place between them, and the structure there comes out distorted. M-space adds negative samples: it picks random positions on the map, most of which are empty, decodes them into features, and puts one into every training subgraph. The map then has to keep the Ncut structure of graphs that contain these in-between points too.

## How training works

Every step takes 512 random points and draws 32 random subgraphs of 256 points from them. For each subgraph, M-space computes the Ncut eigenvectors twice, once from the features and once from the map positions, and the loss asks the two sets to span the same subspace. A reconstruction loss trains the decoder at the same time.

- **Stage 1**, the first half of the steps, matches eigenvectors 2 to 4, the coarse structure.
- **Stage 2** also matches eigenvectors 2 to 16, and replaces one point of every subgraph with a negative sample. The negative samples are refreshed every 10 steps.
- The returned model is a moving average of the weights, taken at the stage-2 checkpoint with the lowest reconstruction loss.

The gradient of an eigenvector contains $1/(\lambda_i - \lambda_j)$, which blows up when two eigenvalues are close. The backward pass uses $(\lambda_i - \lambda_j) / ((\lambda_i - \lambda_j)^2 + \tau^2)$ instead: almost the same for large gaps, bounded for small ones.

For experts: the subspace loss is $1 - \operatorname{tr}(P_X P_z) / r$ for projectors $P$ of rank $r$; the feature affinity is half Gaussian, half Laplacian, with $\sigma$ set so that the mean affinity is 0.75.

## Eigenvectors at new points

`ritz_extrapolate` is the append-one step on its own. It works for any new points, not only decoded ones.

```python
from ncut_pytorch.mspace import ritz_extrapolate, find_affinity_sigma, make_affinity_fn

sigma = find_affinity_sigma(X, target_degree=0.75, affinity_fn=make_affinity_fn(0.5))
new_points = torch.rand(1000, 3)  # replace with your new points, shape (M, D)
eigvecs = ritz_extrapolate(X, new_points, n_eig=16, sigma=sigma)  # (M, 16)
```

It builds the full affinity of `X` and its eigendecomposition, so keep `X` to a few thousand points. A new point with almost no affinity to any data point becomes a graph component of its own, and its values are not meaningful.

## Settings

All settings are fields of `MspaceTrainConfig` and can be passed to `train_mspace_model` directly, for example `train_mspace_model(X, z_dim=3)`.

| Setting | Default | Meaning |
| --- | --- | --- |
| `z_dim` | 2 | dimension of the map |
| `total_steps` | 10000 | training steps, both stages |
| `stage1_ratio` | 0.5 | share of the steps in stage 1 |
| `projector_slices` | `((1, 4), (1, 16))` | eigenvectors matched in stage 1 and stage 2, counted from 0, end excluded |
| `batch_size` | 512 | points per step |
| `batch_subgraphs`, `subgraph_size` | 32, 256 | subgraphs per step, points per subgraph |
| `sigma_degree` | 0.75 | mean feature affinity that sets $\sigma$ |
| `negsamp_mode` | `"random"` | `"random"` draws negative samples anywhere in the map's bounding box, enlarged by 1.2. `"ritz"` draws them where the append-one eigenvectors are close to zero, which is on the boundaries between groups. |

## M-space and `mspace_color`

`ncut_pytorch.color.mspace_color`, which colors the output of the predictors, still uses an earlier version of M-space that is trained on the data points only. It is unchanged.
