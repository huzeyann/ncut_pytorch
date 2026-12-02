import pytest
import torch

from ncut_pytorch.mspace import (
    MspaceAutoEncoder,
    eigh_outerproduct_batched,
    find_affinity_sigma,
    make_affinity_fn,
    make_cube_points,
    make_sidebyside_points,
    make_tetrahedron_points,
    ritz_extrapolate,
    train_mspace_model,
)
from ncut_pytorch.mspace.affinity import normalize_affinity

# A tiny configuration so that training finishes in seconds on CPU.
SMALL = dict(
    total_steps=6,
    batch_size=128,
    batch_subgraphs=4,
    subgraph_size=64,
    negsamp_pool_size=16,
    negsamp_refresh_interval=1,
    best_ckpt_interval=1,
    latent_dim=32,
    progress_bar=False,
)


@pytest.fixture
def toy_points():
    torch.manual_seed(0)
    return torch.from_numpy(make_sidebyside_points(300, noise_std=0.02)).float()


def test_toy_data_shapes():
    assert make_cube_points(120).shape == (120, 3)
    assert make_tetrahedron_points(60).shape == (60, 3)
    assert make_sidebyside_points(90).shape == (90, 3)


@pytest.mark.parametrize("negsamp_mode", ["random", "ritz"])
def test_train_mspace_model(toy_points, negsamp_mode):
    model, history = train_mspace_model(
        toy_points, return_loss=True, negsamp_mode=negsamp_mode, **SMALL
    )
    assert isinstance(model, MspaceAutoEncoder)
    assert not model.training
    device = next(model.parameters()).device
    with torch.no_grad():
        z = model.encoder(toy_points.to(device))
        x = model.decoder(z)
    assert z.shape == (300, 2)
    assert x.shape == (300, 3)
    assert torch.isfinite(z).all() and torch.isfinite(x).all()
    assert len(history["loss/total"]) == SMALL["total_steps"]
    # stage 2 matches both eigenvector bands
    assert "match/overlap_band1:16" in history


def test_train_mspace_model_z_dim(toy_points):
    model = train_mspace_model(toy_points, z_dim=3, **SMALL)
    device = next(model.parameters()).device
    with torch.no_grad():
        assert model.encoder(toy_points.to(device)).shape == (300, 3)


def test_train_mspace_model_rejects_bad_config(toy_points):
    with pytest.raises(ValueError):
        train_mspace_model(toy_points, **{**SMALL, "subgraph_size": 256})


def test_ritz_extrapolate_matches_eigvecs_on_data():
    # Appending a point that is already in the graph should give back,
    # approximately, the eigenvectors of the graph itself. Compare subspaces,
    # since single eigenvectors are not unique when eigenvalues are close.
    torch.manual_seed(0)
    points = torch.rand(300, 5, dtype=torch.float64)
    affinity_fn = make_affinity_fn(0.5)
    sigma = find_affinity_sigma(points, target_degree=0.75, affinity_fn=affinity_fn)
    A = normalize_affinity(affinity_fn(points, points, sigma=sigma))
    evals, evecs = torch.linalg.eigh(A)
    evecs = evecs[:, evals.argsort(descending=True)]

    n_eig = 6
    out = ritz_extrapolate(points, points, n_eig=n_eig, sigma=sigma, l2_weight=0.5)
    assert out.shape == (300, n_eig)
    Q, _ = torch.linalg.qr(out)
    # cosines of the principal angles between the two subspaces
    cos = torch.linalg.svdvals(Q.T @ evecs[:, :n_eig])
    assert (cos > 0.95).all(), cos


def test_ritz_extrapolate_new_points(toy_points):
    new_points = torch.rand(50, 3)
    out = ritz_extrapolate(toy_points, new_points, n_eig=8, sigma=0.2)
    assert out.shape == (50, 8)
    assert torch.isfinite(out).all()


def test_eigh_outerproduct_batched_matches_autograd():
    torch.manual_seed(0)
    B, N = 2, 6
    # well-separated eigenvalues, so the exact derivative is well defined
    Q, _ = torch.linalg.qr(torch.randn(B, N, N, dtype=torch.float64))
    evals = torch.linspace(1.0, 6.0, N, dtype=torch.float64)
    A = Q @ torch.diag_embed(evals.expand(B, N)) @ Q.transpose(-1, -2)
    masks = torch.zeros(1, N, dtype=torch.bool)
    masks[0, :2] = True  # top-2 eigenvectors
    weight = torch.randn(B, 1, N, N, dtype=torch.float64)

    A1 = A.clone().requires_grad_(True)
    P = eigh_outerproduct_batched(A1, masks, gap_rel_tau=0.0, gap_abs_tau=0.0)
    (P * weight).sum().backward()

    A2 = A.clone().requires_grad_(True)
    e, U = torch.linalg.eigh(A2)
    U_top = U.flip(-1)[..., :2]
    P_ref = (U_top @ U_top.transpose(-1, -2)).unsqueeze(1)
    (P_ref * weight).sum().backward()

    assert torch.allclose(P, P_ref, atol=1e-10)
    # compare the symmetric parts: A is symmetric, so only they matter
    sym = lambda g: 0.5 * (g + g.transpose(-1, -2))
    assert torch.allclose(sym(A1.grad), sym(A2.grad), atol=1e-8)
