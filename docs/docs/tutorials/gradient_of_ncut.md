# Gradient Computation

`Ncut` is differentiable through [PyTorch autograd](https://pytorch.org/tutorials/beginner/blitz/autograd_tutorial.html): gradients flow from the eigenvectors back to the input features. Set `exact_gradient=True` when you need them.

The Nyström sampling and propagation stay the same. `exact_gradient=True` only changes the solver on the sampled graph, from the randomized low-rank SVD to a full eigendecomposition. The backward pass of the truncated solver is unreliable, and the full one is stable but slower.

```python
from ncut_pytorch import Ncut
import torch

features = torch.randn(10000, 768)
features.requires_grad = True

ncut = Ncut(n_eig=50, exact_gradient=True)
eigenvectors = ncut.fit_transform(features)

# any scalar loss on the eigenvectors
loss = eigenvectors.sum()
loss.backward()

grad = features.grad
print(f"Gradient shape: {grad.shape}")
# Gradient shape: torch.Size([10000, 768])
```
