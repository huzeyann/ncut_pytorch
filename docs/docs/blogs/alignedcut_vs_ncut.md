# Co-segmentation

Co-segmentation puts the nodes of all images into one graph and solves Ncut once. The same eigenvector, and so the same color, then means the same thing in every image.

<div style="text-align: center;">
    <img src="../images/alignedcut_vs_ncut/affinity_aligned.jpg" style="width:75%;">
    <p><i>Co-segmentation: one 3n × 3n affinity matrix for three images. The colored blocks are the affinities within each image, and the rest connects different images.</i></p>
</div>

<div style="text-align: center;">
    <img src="../images/alignedcut_vs_ncut/affinity_not_aligned.jpg" style="width:50%;">
    <p><i>Each image on its own: three n × n affinity matrices. The colors of one image are unrelated to the others.</i></p>
</div>

In code, co-segmentation means concatenating the features of all images before calling `Ncut`. `predictor.set_images(images)` does this for a list of images. The graph grows with the number of images, and the [Nyström approximation](../methods/02a_nystrom_ncut_complexity.md) keeps it tractable.

## Example: 12 face images

<div style="text-align: center;">
<p><b>With co-segmentation</b>: hair, face and background have the same colors in all 12 images.
    <img src="../images/alignedcut_vs_ncut/face_aligned.jpg" style="width:100%;">
</p>
</div>

<div style="text-align: center;">
<p><b>Without co-segmentation</b>: every image has its own colors.
    <img src="../images/alignedcut_vs_ncut/face_not_aligned.jpg" style="width:100%;">
</p>
</div>

Because all images share the eigenvectors, the distance between two patches in eigenvector space is meaningful across images. This gives correspondences between regions of different images.
