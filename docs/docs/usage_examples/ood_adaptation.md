---
hide:
  - toc
---

# Out-of-Distribution Adaptation

Ncut needs no training on new data. The graph is built from the images it is given, so the segments come from how those images compare with each other, and the backbone stays frozen (DINO in the examples below).

Each example is one set of images solved together. Left: the input images and their Ncut colors. Right: single clusters, one per column, highlighted on the images.

---

##### Example 1: egocentric photos
<div style="display: flex; justify-content: center; align-items: center;">
    <img src="../images/gallery_gallery_dataset/dataset1_left.jpg" style="width:60%; object-fit: contain;">
    <img src="../images/gallery_gallery_dataset/dataset1_right.jpg" style="width:40%; object-fit: contain;">
</div>

##### Example 2: faces
<div style="display: flex; justify-content: center; align-items: center;">
    <img src="../images/gallery_gallery_dataset/dataset2_left.jpg" style="width:60%; object-fit: contain;">
    <img src="../images/gallery_gallery_dataset/dataset2_right.jpg" style="width:40%; object-fit: contain;">
</div>

##### Example 3: fashion photos
<div style="display: flex; justify-content: center; align-items: center;">
    <img src="../images/gallery_gallery_dataset/dataset3_left.jpg" style="width:60%; object-fit: contain;">
    <img src="../images/gallery_gallery_dataset/dataset3_right.jpg" style="width:40%; object-fit: contain;">
</div>

##### Example 4: chest X-rays
<div style="display: flex; justify-content: center; align-items: center;">
    <img src="../images/gallery_gallery_dataset/dataset4_left.jpg" style="width:60%; object-fit: contain;">
    <img src="../images/gallery_gallery_dataset/dataset4_right.jpg" style="width:40%; object-fit: contain;">
</div>

##### Example 5: written characters
<div style="display: flex; justify-content: center; align-items: center;">
    <img src="../images/gallery_gallery_dataset/dataset5_left.jpg" style="width:60%; object-fit: contain;">
    <img src="../images/gallery_gallery_dataset/dataset5_right.jpg" style="width:40%; object-fit: contain;">
</div>