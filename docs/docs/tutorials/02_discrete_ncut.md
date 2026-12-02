# Tutorial 2: Discrete NCut

Ncut gives continuous eigenvectors. [k-way Ncut](../methods/03_kway_ncut.md) rotates the first `k` eigenvectors so that each channel responds to one cluster, and the argmax over channels gives `k` discrete segments.

## Quick Start

```python
from ncut_pytorch.predictor import NcutDinov3Predictor
from PIL import Image

predictor = NcutDinov3Predictor(model_cfg="dinov3_vitl16")
predictor = predictor.to('cuda')

# a list with one or more images
images = [Image.open("example.jpg")]
predictor.set_images(images)

# cluster index of every patch, shape (n_images, h, w)
segments = predictor.generate(n_segment=20)

# one PIL image per input image
color = predictor.color_discrete(segments, draw_border=True)
color[0].save("segments.jpg")
```

## Choosing k

Seven images segmented together, with DINOv3 (ViT-H/16+) features. Rows: input, cluster assignment, cluster centers. A larger `k` gives finer segments.

<div class="kway-tabs" style="text-align:center;">
  <input type="radio" id="k5" name="k" checked>
  <label for="k5" class="kbtn">k=8</label>
  <input type="radio" id="k6" name="k">
  <label for="k6" class="kbtn">k=9</label>
  <input type="radio" id="k7" name="k">
  <label for="k7" class="kbtn">k=10</label>
  <input type="radio" id="k8" name="k">
  <label for="k8" class="kbtn">k=11</label>
  <input type="radio" id="k9" name="k">
  <label for="k9" class="kbtn">k=12</label>
  <input type="radio" id="k10" name="k">
  <label for="k10" class="kbtn">k=13</label>
  <input type="radio" id="k11" name="k">
  <label for="k11" class="kbtn">k=60</label>

<div class="kway-img k-img-5">
  <img src="../images/tutorials_02_discrete_ncut/k_8.png" alt="Discrete NCut result for k=8" style="width:100%; height:auto; display:block; margin:0 auto; clip-path: inset(15% 0 0 0); -webkit-clip-path: inset(15% 0 0 0);" />
</div>
<div class="kway-img k-img-6">
  <img src="../images/tutorials_02_discrete_ncut/k_9.png" alt="Discrete NCut result for k=9" style="width:100%; height:auto; display:block; margin:0 auto; clip-path: inset(15% 0 0 0); -webkit-clip-path: inset(15% 0 0 0);" />
</div>
<div class="kway-img k-img-7">
  <img src="../images/tutorials_02_discrete_ncut/k_10.png" alt="Discrete NCut result for k=10" style="width:100%; height:auto; display:block; margin:0 auto; clip-path: inset(15% 0 0 0); -webkit-clip-path: inset(15% 0 0 0);" />
</div>
<div class="kway-img k-img-8">
  <img src="../images/tutorials_02_discrete_ncut/k_11.png" alt="Discrete NCut result for k=11" style="width:100%; height:auto; display:block; margin:0 auto; clip-path: inset(15% 0 0 0); -webkit-clip-path: inset(15% 0 0 0);" />
</div>
<div class="kway-img k-img-9">
  <img src="../images/tutorials_02_discrete_ncut/k_12.png" alt="Discrete NCut result for k=12" style="width:100%; height:auto; display:block; margin:0 auto; clip-path: inset(15% 0 0 0); -webkit-clip-path: inset(15% 0 0 0);" />
</div>
<div class="kway-img k-img-10">
  <img src="../images/tutorials_02_discrete_ncut/k_13.png" alt="Discrete NCut result for k=13" style="width:100%; height:auto; display:block; margin:0 auto; clip-path: inset(15% 0 0 0); -webkit-clip-path: inset(15% 0 0 0);" />
</div>
<div class="kway-img k-img-11">
  <img src="../images/tutorials_02_discrete_ncut/k_60.png" alt="Discrete NCut result for k=60" style="width:100%; height:auto; display:block; margin:0 auto; clip-path: inset(15% 0 0 0); -webkit-clip-path: inset(15% 0 0 0);" />
</div>
</div>
<style>
.kway-tabs input[type="radio"]{display:none;}
/* Default: hide all, show the selected image when radio works */
.kway-tabs .kway-img{display:none;}
#k5:checked ~ .k-img-5{display:block;}
#k6:checked ~ .k-img-6{display:block;}
#k7:checked ~ .k-img-7{display:block;}
#k8:checked ~ .k-img-8{display:block;}
#k9:checked ~ .k-img-9{display:block;}
#k10:checked ~ .k-img-10{display:block;}
#k11:checked ~ .k-img-11{display:block;}
.kbtn{display:inline-block; padding:6px 12px; border:1px solid var(--md-default-fg-color--lighter, #ccc); border-radius:6px; margin:0 4px; cursor:pointer;}
#k5:checked + label.kbtn, #k6:checked + label.kbtn, #k7:checked + label.kbtn, #k8:checked + label.kbtn, #k9:checked + label.kbtn, #k10:checked + label.kbtn, #k11:checked + label.kbtn{background: var(--md-primary-fg-color, #3f51b5); color: #fff; border-color: transparent;}
</style>

The left and right sides of a plain background often land in different segments. This comes from the positional encoding in DINO features, not from the image content.

## From eigenvectors to segments

```python
import torch
from ncut_pytorch import Ncut, kway_ncut

features = torch.rand(1960, 768)  # (n, d)

# continuous eigenvectors, (n, 20)
eigvecs = Ncut(n_eig=20).fit_transform(features)

# rotated so that each channel responds to one cluster, (n, 20)
kway_eigvecs = kway_ncut(eigvecs)

# cluster index of each node, (n,)
cluster_assignment = kway_eigvecs.argmax(1)
# node with the strongest response in each channel, (20,)
cluster_centroids = kway_eigvecs.argmax(0)
```

<details>
<summary><strong>Full code with DINOv3 feature extraction</strong></summary>

```python linenums="1"
import torch
from PIL import Image
import torchvision.transforms as transforms
from ncut_pytorch import Ncut, kway_ncut

# DINO v3 model weights URL
DINOV3_URL = "https://huggingface.co/huzey/mydv3/resolve/master/dinov3_vith16plus_pretrain_lvd1689m-7c1da9a5.pth"

def preprocess_image(image_path, resolution=(448, 448)):
    """Load and normalize image for model input."""
    image = Image.open(image_path).convert('RGB')
    transform = transforms.Compose([
        transforms.Resize(resolution),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    return transform(image).unsqueeze(0)  # Add batch dimension

def extract_dinov3_features(image_path, layer=11):
    """Extract features from a specific layer of DINO v3."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Load DINO v3 model
    model = torch.hub.load("facebookresearch/dinov3", "dinov3_vith16plus", weights=DINOV3_URL)
    model.eval()
    model.requires_grad_(False)
    model = model.to(device)

    # Preprocess image
    img_tensor = preprocess_image(image_path).to(device)

    # Extract features
    with torch.no_grad():
        features = model.get_intermediate_layers(img_tensor, reshape=True, 
                                                 n=list(range(12)))[layer]

    # Convert format: (1, D, H, W) -> (H, W, D)
    features = features.squeeze(0).permute(1, 2, 0).cpu()

    print(f"Feature shape: {features.shape}")
    return features

# Usage example
if __name__ == "__main__":
    # 1. Extract Features
    features = extract_dinov3_features("example.jpg", layer=11)
    h, w, d = features.shape
    flattened = features.reshape(h * w, d)
    
    # 2. Compute Continuous Eigenvectors
    eigvecs = Ncut(n_eig=20).fit_transform(flattened)
    
    # 3. Align Basis for Discretization (K-way NCut)
    kway_eigvecs = kway_ncut(eigvecs)
    
    # 4. Generate Cluster Assignments
    cluster_assignment = kway_eigvecs.argmax(dim=1).reshape(h, w)
    cluster_centroids = kway_eigvecs.argmax(dim=0)
```

</details>

The two panels show the same seven images before and after the rotation.

<div id="kway-toggle" style="text-align:center;">
  <input type="radio" id="view-before" name="kview" checked>
  <label for="view-before" class="md-button kview-btn">Before k-way</label>
  <input type="radio" id="view-after" name="kview">
  <label for="view-after" class="md-button kview-btn">After k-way</label>

<div id="kway-before" class="kview-panel">
<p><strong>Before k-way: the first 11 Ncut eigenvectors, one per row</strong></p>
<p>The first eigenvector is nearly constant. The third follows horizontal position, not content.</p>
<div style="text-align:center;">
<img src="../images/tutorials_02_discrete_ncut/ncut_batch_eigenvectors.png" alt="NCut eigenvectors (before k-way)" style="max-width:100%; height:auto; display:block; margin:0 auto; clip-path: inset(15% 0 0 0); -webkit-clip-path: inset(10% 0 0 0);" />
</div>
</div>

<div id="kway-after" class="kview-panel">
<p><strong>After k-way (k=10): the 10 rotated channels, before the argmax</strong></p>
<p>Each channel is high in one region, for example hair in the third row and faces in the last row.</p>
<div style="text-align:center;">
<img src="../images/tutorials_02_discrete_ncut/ncut_kway_all_dimensions.png" alt="K-way eigenvectors channels (k=10), before argmax" style="max-width:100%; height:auto; display:block; margin:0 auto; clip-path: inset(10% 0 0 0); -webkit-clip-path: inset(10% 0 0 0);" />
</div>
</div>
</div>
<style>
#kway-toggle input[type="radio"]{display:none;}
#kway-toggle .kview-btn{display:inline-block; padding:6px 14px; margin:0 4px 8px 4px; border:1px solid var(--md-default-fg-color--lighter, #ccc); border-radius:6px; cursor:pointer; user-select:none; min-width:140px;}
#view-before:checked + label.kview-btn{background: var(--md-primary-fg-color, #3f51b5); color:#fff; border-color: transparent;}
#view-after:checked + label.kview-btn{background: var(--md-primary-fg-color, #3f51b5); color:#fff; border-color: transparent;}
.kview-panel{display:none;}
#view-before:checked ~ #kway-before{display:block;}
#view-after:checked ~ #kway-after{display:block;}
</style>
