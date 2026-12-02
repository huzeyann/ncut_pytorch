# What is Normalized Cut?

Normalized Cut (Ncut), also called spectral clustering, treats data as a graph. Every data point is a node (for an image, every pixel or patch feature), and the edge between two nodes is weighted by how similar they are. Ncut cuts the graph into groups so that the edges it cuts are weak and no group is left tiny.

The solution comes from the eigenvectors of the normalized graph Laplacian ([derivation](methods/01_basic_ncut.md)). The eigenvectors are an embedding of the data: strongly connected nodes get similar values. Ncut was introduced for image segmentation by [Shi & Malik (2000)](https://people.eecs.berkeley.edu/~malik/papers/SM-ncut.pdf).

![summary](https://github.com/user-attachments/assets/a5d8a966-990b-4f6d-be10-abb00291bee2)

*Ncut on DINOv3 features of four images. Columns: input, then 10, 25, 50 and 100 segments, then the eigenvectors shown as color.*

The eigenvectors are used in two ways. Rotating the first k eigenvectors and taking the argmax gives k segments ([Tutorial 2](tutorials/02_discrete_ncut.md)). Projecting them to 3D gives every node an RGB color, and nodes that belong together get the same color ([Tutorial 1](tutorials/01_tutorials.md)).

## Why it needs an approximation

Ncut needs the similarity between every pair of nodes, an N × N matrix. One image has about 4,000 patch tokens, which is manageable. 250 images, or a video, have about 1 million, and the matrix would have 10¹² entries, about 4 TB.

`ncut-pytorch` never builds the full matrix. It uses a Nyström approximation:

1. Sample at most 10,240 nodes with farthest point sampling.
2. Solve Ncut on the sampled nodes.
3. Propagate the eigenvectors to every other node from its nearest sampled nodes.

Time grows linearly with N and GPU memory stays bounded. 1 million nodes take under a second on one GPU ([benchmarks](how_fast_is_ncut.md)). The method pages explain [the approximation](methods/02a_nystrom_ncut_complexity.md) and [why farthest point sampling matters for quality](methods/02b_nystrom_ncut_quality.md).

<div style="text-align: center;">
<video width="90%" controls muted autoplay loop>
  <source src="../images/index/Ncut_video_sam_264_small.mp4" type="video/mp4">
</video>
<p>Ncut on image encoder features from the Segment Anything Model. The color is a 3D embedding of the eigenvectors.</p>
</div>
