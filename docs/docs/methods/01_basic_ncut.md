# Basic Ncut

Normalized Cut splits a graph into groups by cutting weak edges while keeping the groups balanced. The best split is hard to find exactly, but a relaxed version is solved by the eigenvectors of the normalized graph Laplacian. This page derives that result.

<div style="text-align: center;">
<img src="../images/methods_01_basic_ncut/graph_cut.png" style="width:100%;">
</div>
The minimum cut removes the least edge weight, which often just isolates one node. The normalized cut also asks for balanced groups. Image from [Spectral Clustering: Step-by-step derivation of the spectral clustering algorithm including an implementation in Python](https://medium.com/@roiyeho/spectral-clustering-50aee862d300).

## The graph

Let $F \in \mathbb{R}^{N \times C}$ be the input features, for example $N$ image patches with $C = 768$ channels from a backbone model. Every feature $f_i$ is a node. The affinity matrix $W \in \mathbb{R}^{N \times N}$ holds the similarity of every pair of nodes. The default in `ncut-pytorch` is the RBF affinity

$$
W_{ij} = \exp\left(-\frac{\|f_i - f_j\|^2}{2\sigma^2}\right)
$$

with $\sigma$ set to the median pairwise distance. `cosine_affinity` is also available through the `affinity_fn` argument.

<div style="text-align: center;">
    <img src="../images/methods_01_basic_ncut/affinity_patch.jpg" style="width:75%;">
</div>
Each row and each column of $W$ is one image patch.

The degree matrix $D$ is diagonal, and $D_{ii}$ is the total affinity of node $i$:

$$
D_{ii} = \sum_{j=1}^{N} W_{ij}
$$

The unnormalized [graph Laplacian](https://en.wikipedia.org/wiki/Laplacian_matrix) is

$$
L = D - W
$$

and the symmetric normalized Laplacian is

$$
L_{\text{sym}} = D^{-1/2} L D^{-1/2} = I - D^{-1/2} W D^{-1/2}
$$

## The Ncut criterion

For two disjoint groups $A$ and $B$ that together contain all nodes $V$:

$$
\text{Ncut}(A, B) = \frac{\text{cut}(A, B)}{\text{assoc}(A, V)} + \frac{\text{cut}(A, B)}{\text{assoc}(B, V)}
$$

$\text{cut}(A, B)$ is the total weight of the edges between the two groups:

$$
\text{cut}(A, B) = \sum_{i \in A, j \in B} W_{ij}
$$

$\text{assoc}(A, V)$ is the total weight of all edges attached to nodes in $A$:

$$
\text{assoc}(A, V) = \sum_{i \in A, j \in V} W_{ij} = \sum_{i \in A} D_{ii}
$$

A small group has a small $\text{assoc}$, which makes its term large. This is what stops Ncut from cutting off a single node.

## Solving Ncut with eigenvectors

Describe a split by a vector $\mathbf{y}$ with one entry per node:

$$
y_i =
\begin{cases}
1 & \text{if node } i \in A \\
-b & \text{if node } i \in B
\end{cases}
\qquad
b = \frac{\text{assoc}(A, V)}{\text{assoc}(B, V)}
$$

With this choice of $b$, $\mathbf{y}^\top D \mathbf{1} = \text{assoc}(A, V) - b \, \text{assoc}(B, V) = 0$, and

$$
\mathbf{y}^\top L \mathbf{y} = \frac{1}{2} \sum_{i,j} W_{ij} (y_i - y_j)^2 = (1 + b)^2 \, \text{cut}(A, B)
$$

$$
\mathbf{y}^\top D \mathbf{y} = \text{assoc}(A, V) + b^2 \, \text{assoc}(B, V) = (1 + b) \, \text{assoc}(A, V)
$$

Dividing the two gives exactly the Ncut value ([Shi & Malik, 2000](https://people.eecs.berkeley.edu/~malik/papers/SM-ncut.pdf)):

$$
\frac{\mathbf{y}^\top L \mathbf{y}}{\mathbf{y}^\top D \mathbf{y}}
= \frac{(1 + b) \, \text{cut}(A, B)}{\text{assoc}(A, V)}
= \text{Ncut}(A, B)
$$

Minimizing this over vectors that only take the two values $1$ and $-b$ is NP-hard. If $\mathbf{y}$ is allowed to take any real values, the expression is a [Rayleigh quotient](https://en.wikipedia.org/wiki/Rayleigh_quotient), and it is minimized by an eigenvector of the generalized eigenvalue problem

$$
L \mathbf{y} = \lambda D \mathbf{y}
$$

The smallest eigenvalue is $\lambda = 0$ with $\mathbf{y} = \mathbf{1}$, which puts every node in one group. The constraint $\mathbf{y}^\top D \mathbf{1} = 0$ rules it out, so the solution is the eigenvector of the second smallest eigenvalue.

Substituting $\mathbf{z} = D^{1/2} \mathbf{y}$ turns this into an ordinary eigenvalue problem of the normalized Laplacian:

$$
D^{-1/2} L D^{-1/2} \mathbf{z} = \lambda \mathbf{z}
$$

### Laplacian or affinity

$D^{-1/2} W D^{-1/2}$ has the same eigenvectors as $D^{-1/2} L D^{-1/2}$, with eigenvalues $1 - \lambda$:

$$\begin{aligned}
D^{-1/2} (D - W) D^{-1/2} &= Z \Lambda Z^\top \\
I - D^{-1/2} W D^{-1/2} &= Z \Lambda Z^\top \\
D^{-1/2} W D^{-1/2} &= Z (I - \Lambda) Z^\top
\end{aligned}$$

The smallest eigenvalues of the Laplacian are the largest eigenvalues of the normalized affinity. `ncut-pytorch` computes the top $k$ eigenvectors of $D^{-1/2} W D^{-1/2}$ and returns them.

### From eigenvectors to clusters

The second eigenvector (the Fiedler vector) is the real-valued solution of the two-way cut. Thresholding it splits the graph in two. For $k$ clusters, take the first $k$ eigenvectors as a $k$-dimensional embedding of every node and cluster the rows, with k-means as in the example below or with [k-way Ncut](03_kway_ncut.md).

<div style="text-align: center;">
<img src="../images/methods_01_basic_ncut/spectral_tsne_how.png" style="width:80%;">
</div>
Left: input image. Right: the eigenvectors of every patch, shown as color.

## Example

Four clusters of 2D points, solved with NumPy and SciPy.

```python
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs
from scipy.linalg import eigh
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.cluster import KMeans

# 4 clusters of 2D points
X, y = make_blobs(n_samples=400, centers=4, cluster_std=0.60, random_state=0)

# RBF affinity
sigma = 1.0
W = rbf_kernel(X, gamma=1/(2*sigma**2))

# degree matrix and Laplacian
D = np.diag(np.sum(W, axis=1))
L = D - W

# symmetric normalized Laplacian
D_inv_sqrt = np.linalg.inv(np.sqrt(D))
L_sym = np.dot(np.dot(D_inv_sqrt, L), D_inv_sqrt)

# eigenvalues in ascending order
eigvals, eigvecs = eigh(L_sym)

k = 4
for i in range(1, k+1):
    plt.figure()
    plt.scatter(X[:, 0], X[:, 1], c=eigvecs[:, i-1], s=50, cmap='coolwarm')
    plt.title(f"Eigenvector {i} - Dividing the Graph")
    plt.colorbar()
    plt.show()

# k-means on the row-normalized first k eigenvectors
U = eigvecs[:, :k]
U_norm = U / np.linalg.norm(U, axis=1, keepdims=True)
kmeans = KMeans(n_clusters=k, random_state=0)
labels = kmeans.fit_predict(U_norm)

plt.scatter(X[:, 0], X[:, 1], c=labels, s=50, cmap='viridis')
plt.title("Spectral Clustering: Clusters Found")
plt.show()
```

<div style="text-align: center;">
<img src="../images/methods_01_basic_ncut/dots_eig.jpg.png" style="width:100%;">
</div>

Eigenvector 1 is the trivial solution and separates nothing. Eigenvector 2 separates the top cluster from the other three. Eigenvectors 3 and 4 separate the remaining three from each other.

<div style="text-align: center;">
<img src="../images/methods_01_basic_ncut/dots_kmeans.png" style="width:60%;">
</div>

## Eigenvector solver

A full eigendecomposition of an $N \times N$ matrix costs $O(N^3)$. Only the top $k$ eigenvectors are needed, and randomized methods compute them much faster. `ncut-pytorch` uses [svd_lowrank](https://pytorch.org/docs/stable/generated/torch.svd_lowrank.html).

Reference: Nathan Halko, Per-Gunnar Martinsson, and Joel Tropp, *Finding structure with randomness: probabilistic algorithms for constructing approximate matrix decompositions*, 2009.

Even with a fast solver, the $N \times N$ affinity matrix has to be built first. [Nyström Ncut](02a_nystrom_ncut_complexity.md) removes that cost.
