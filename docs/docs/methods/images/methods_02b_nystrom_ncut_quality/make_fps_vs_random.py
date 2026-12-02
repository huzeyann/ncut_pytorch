"""Makes fps_vs_random.png: random sampling vs farthest point sampling on imbalanced data."""
import os

import numpy as np
import matplotlib.pyplot as plt

N_SAMPLE = 40
rng = np.random.default_rng(0)

# one large cluster and two small ones
sizes = [3000, 100, 100]
centers = np.array([[0.0, 0.0], [5.0, 2.5], [5.0, -2.5]])
stds = [1.2, 0.5, 0.5]
X = np.concatenate([c + s * rng.standard_normal((n, 2)) for n, c, s in zip(sizes, centers, stds)])
labels = np.concatenate([np.full(n, i) for i, n in enumerate(sizes)])


def farthest_point_sampling(X, n_sample, start=0):
    idx = [start]
    dist = np.linalg.norm(X - X[start], axis=1)
    for _ in range(n_sample - 1):
        idx.append(int(dist.argmax()))
        dist = np.minimum(dist, np.linalg.norm(X - X[idx[-1]], axis=1))
    return np.array(idx)


random_idx = rng.choice(len(X), N_SAMPLE, replace=False)
fps_idx = farthest_point_sampling(X, N_SAMPLE)

fig, axes = plt.subplots(1, 2, figsize=(8, 3.4))
for ax, idx, name in zip(axes, [random_idx, fps_idx], ["Random sampling", "Farthest point sampling"]):
    in_small = int((labels[idx] > 0).sum())
    ax.scatter(X[:, 0], X[:, 1], s=12, c="lightgray", alpha=0.6)
    ax.scatter(X[idx, 0], X[idx, 1], s=40, c="red", edgecolors="black", linewidths=1)
    ax.set_title(f"{name}\n{in_small} of {N_SAMPLE} samples in the two small clusters", fontsize=10)
    ax.set_xlabel("X1")
    ax.set_ylabel("X2")
    ax.set_xticks([])
    ax.set_yticks([])
    print(name, "samples in small clusters:", in_small)
fig.tight_layout()
fig.savefig(os.path.join(os.path.dirname(os.path.abspath(__file__)), "fps_vs_random.png"), dpi=110)
