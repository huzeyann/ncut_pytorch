# Nyström Ncut (Complexity)

Nyström Ncut solves Ncut on a small sample of the nodes, then propagates the solution to all the other nodes. The sample has a fixed maximum size, so the cost of solving stops growing with the graph, and the propagation is linear in the number of nodes.

## Step 1: sub-sample and solve

<div style="text-align: center;">
<img src="../images/methods_02a_nystrom_ncut_complexity/subsample.png" style="width:80%;">
</div>

Order the nodes so that the $n$ sampled nodes come first. The affinity matrix of the full graph with $N$ nodes is then

$$
W = \begin{pmatrix}
A & B \\
B^\top & C
\end{pmatrix}
$$

- $A \in \mathbb{R}^{n \times n}$: weights among the sampled nodes
- $B \in \mathbb{R}^{n \times (N-n)}$: weights between sampled and unsampled nodes
- $C \in \mathbb{R}^{(N-n) \times (N-n)}$: weights among the unsampled nodes

$C$ is the expensive block, and it is never computed. Ncut is solved on $A$ alone ([Basic Ncut](01_basic_ncut.md)), which gives eigenvectors $\mathbf{X}' \in \mathbb{R}^{n \times k}$ for the sampled nodes.

The nodes are selected by farthest point sampling (FPS), using [fpsample](https://github.com/leonardodalinky/fpsample). FPS spreads the sample evenly over the feature space, and [the next page](02b_nystrom_ncut_quality.md) explains why that matters. The sample size is $n = \min(10240, N/4)$. A graph with $N \le 8192$ is solved directly, without sampling.

## Step 2: propagate to all nodes

<div style="text-align: center;">
<img src="../images/methods_02a_nystrom_ncut_complexity/knn_propagate.png" style="width:80%;">
</div>

Every node of the full graph gets its eigenvector values from the solved nodes nearest to it. To keep this step cheap, only 1,024 of the $n$ solved nodes are used as landmarks, again selected by FPS.

Let $\mathcal{K}_i$ be the $K = 32$ landmarks nearest to node $i$, and $w_{ik}$ the RBF affinity between node $i$ and landmark $k$. The propagated eigenvector is a weighted sum:

$$
\mathbf{\tilde{X}}_i = \frac{\sum_{k \in \mathcal{K}_i} w_{ik} \, \mathbf{X}'_k}{\sum_{k \in \mathcal{K}_i} d_k}
$$

where $d_k$ is the mean affinity of landmark $k$ to all landmarks. The result $\mathbf{\tilde{X}} \in \mathbb{R}^{N \times k}$ approximates the eigenvectors of the full graph.

## Cost

| Step | Work | Grows with $N$? |
|---|---|---|
| Solve | affinity and eigenvectors of at most 10,240 nodes | no |
| Propagate | distances from $N$ nodes to 1,024 landmarks | linearly |

The weights between all nodes and the landmarks would be an $N \times 1024$ matrix, too large to store for a large graph. The propagation runs in chunks of 65,536 nodes, and the weights of each chunk are discarded after use. This keeps GPU memory bounded. Measured times are on the [benchmark page](../how_fast_is_ncut.md).
