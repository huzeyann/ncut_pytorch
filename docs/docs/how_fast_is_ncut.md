# How Fast is Ncut?

On one RTX 4090, `Ncut` computes 10 eigenvectors for 1 million points in 0.8 seconds. Time grows linearly with the number of points and GPU memory stays bounded, because the eigenvectors are solved on a sample of at most 10,240 points and then propagated to the rest ([how it works](methods/02a_nystrom_ncut_complexity.md)).

The numbers below were measured in October 2025 with version 2.1.1, on an Intel Core i9-13900K with 128 GiB of RAM and an NVIDIA RTX 4090 (24 GiB), running Ubuntu 22.04.3 LTS.

## Speed

```shell
pytest unit_tests/bench_speed.py --benchmark-columns=mean,stddev --benchmark-sort=mean
```

All tests use random 768-dimensional features. Times are means over repeated runs.

### GPU, number of points

10 eigenvectors, `Ncut(n_eig=10, device='cuda')`.

| Points | Time (ms) |
|---:|---:|
| 100 | 3.0 |
| 10,000 | 68.0 |
| 100,000 | 397.0 |
| 1,000,000 | 798.5 |

From 100,000 to 1 million points the time only doubles. Both sizes solve the same 10,240-point sample, and only the propagation step grows with the number of points.

### GPU, number of eigenvectors

10,000 points.

| Eigenvectors | Time (ms) |
|---:|---:|
| 10 | 68.0 |
| 100 | 74.0 |
| 1,000 | 179.9 |

### CPU, against scikit-learn

10 eigenvectors, `Ncut(n_eig=10, device='cpu')` against `sklearn.manifold.SpectralEmbedding(n_components=10, affinity='rbf')`.

| Points | `Ncut` (ms) | scikit-learn (ms) | Ratio |
|---:|---:|---:|---:|
| 100 | 2.6 | 4.1 | 1.6× |
| 300 | 4.9 | 10.2 | 2.1× |
| 1,000 | 11.2 | 193.6 | 17× |
| 3,000 | 38.6 | 1,246.4 | 32× |

Version 2.1.1 sampled a quarter of the points at every size. The current version solves graphs of 8,192 points or fewer without sampling, so this table will change when it is measured again. The scikit-learn time at 3,000 points also varied a lot between runs (standard deviation 1,047 ms).

## Memory

GPU memory does not depend on the number of points once the graph is large:

- The eigenvectors are solved on at most 10,240 sampled points, so the largest matrix is 10,240 × 10,240, about 400 MB in float32.
- The remaining points are processed in chunks of 65,536, and each chunk is compared with 1,024 landmarks.

The input features and the output eigenvectors stay on the device of the input. With a CPU tensor as input, 1 million 768-dimensional points take about 3 GB of RAM for the features themselves.

To measure peak GPU memory on your machine:

```shell
python unit_tests/bench_memory.py
```
