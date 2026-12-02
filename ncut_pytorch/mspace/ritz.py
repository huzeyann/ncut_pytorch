from __future__ import annotations

from typing import Callable

import torch

from .affinity import make_affinity_fn, normalize_affinity

__all__ = ["ritz_extrapolate"]


def _ritz_extrapolate(
    points: torch.Tensor,
    extrapolate_points: torch.Tensor,
    evals: torch.Tensor,
    evecs: torch.Tensor,
    degrees: torch.Tensor,
    *,
    affinity_fn: Callable[..., torch.Tensor],
    n_eig: int = 64,
    p_subspace: int = 128,
    p_spectral: int = 256,
    sigma: float = 1.0,
    chunk_size: int = 512,
    self_affinity: float = 1.0,
    eps: float = 1e-8,
    return_old_eigvecs: bool = False,
):
    device = points.device
    dtype = points.dtype

    idx_all = torch.argsort(evals, descending=True)

    idx_sub = idx_all[:p_subspace]
    U1 = evecs[:, idx_sub]

    idx_spec = idx_all[:p_spectral]
    lam2 = evals[idx_spec]
    U2 = evecs[:, idx_spec]

    p1 = U1.shape[1]
    new_node_outs: list[torch.Tensor] = []
    old_node_outs: list[torch.Tensor] | None = (
        [] if return_old_eigvecs else None
    )

    for start in range(0, len(extrapolate_points), chunk_size):
        x = extrapolate_points[start : start + chunk_size]
        batch_size = x.shape[0]

        K = affinity_fn(x, points, sigma=sigma)
        d_x = (self_affinity + K.sum(dim=1)).clamp_min(eps)
        d_old_aug = (degrees[None, :] + K).clamp_min(eps)

        alpha = self_affinity / d_x
        beta = K / torch.sqrt(d_x[:, None] * d_old_aug)

        R = torch.sqrt(degrees[None, :] / d_old_aug)
        z = beta @ U1
        C = torch.einsum("nr,bn,nq->brq", U2, R, U1)
        M = torch.matmul(C.transpose(1, 2), lam2[None, :, None] * C)
        M = 0.5 * (M + M.transpose(1, 2))

        T = torch.zeros((batch_size, p1 + 1, p1 + 1), device=device, dtype=dtype)
        T[:, 0, 0] = alpha
        T[:, 0, 1:] = z
        T[:, 1:, 0] = z
        T[:, 1:, 1:] = M

        theta, Qsmall = torch.linalg.eigh(T)
        order = torch.argsort(theta, dim=1, descending=True)[:, :n_eig]
        Qsel = torch.gather(Qsmall, dim=2, index=order[:, None, :].expand(-1, p1 + 1, -1))

        y = Qsel[:, 0, :]
        coeffs = Qsel[:, 1:, :]

        diag_coeffs = torch.diagonal(coeffs, dim1=1, dim2=2)
        signs = torch.where(
            diag_coeffs >= 0,
            torch.ones_like(diag_coeffs),
            -torch.ones_like(diag_coeffs),
        )

        new_node_values = y * signs
        new_node_outs.append(new_node_values)

        if old_node_outs is not None:
            old_node_values = torch.einsum("np,bpk->bnk", U1, coeffs)
            old_node_values = old_node_values * signs[:, None, :]
            old_node_outs.append(old_node_values)

    new_node_values = torch.cat(new_node_outs, dim=0)
    if old_node_outs is None:
        return new_node_values

    old_node_values = torch.cat(old_node_outs, dim=0)
    return new_node_values, old_node_values


def _check_args(
    n: int,
    n_eig: int,
    p_subspace: int | None,
    p_spectral: int | None,
) -> tuple[int, int]:
    if n_eig <= 0:
        raise ValueError(f"n_eig must be positive, got {n_eig}")
    if p_subspace is None:
        p_subspace = n_eig * 2
    if p_spectral is None:
        p_spectral = p_subspace * 2
    p_subspace = max(int(p_subspace), 2 * n_eig)
    p_spectral = max(int(p_spectral), 4 * n_eig)
    p_subspace = min(p_subspace, n)
    p_spectral = min(p_spectral, n)
    if p_subspace < n_eig or p_spectral < n_eig:
        raise ValueError(
            "p_subspace and p_spectral must be >= n_eig for output/sign "
            f"alignment; got p_subspace={p_subspace}, "
            f"p_spectral={p_spectral}, n_eig={n_eig}."
        )
    return p_subspace, p_spectral


def ritz_extrapolate(
    points: torch.Tensor,
    extrapolate_points: torch.Tensor,
    n_eig: int = 64,
    p_subspace: int | None = 127,
    p_spectral: int | None = 127,
    sigma: float = 1.0,
    chunk_size: int = 512,
    self_affinity: float = 1.0,
    eps: float = 1e-8,
    return_old_eigvecs: bool = False,
    *,
    l2_weight: float = 0.5,
    affinity_fn: Callable[..., torch.Tensor] | None = None,
):
    """Ncut eigenvectors at new points, by appending each point to the graph.

    For every point in ``extrapolate_points``, the point is added to the
    graph of ``points`` as one more node, and the eigenvectors of the
    enlarged graph are solved in a small subspace spanned by the top
    ``p_subspace`` eigenvectors plus the new node (Rayleigh-Ritz). The value
    of the new node in each eigenvector is returned. Points in the gaps
    between data therefore get values that follow the graph, instead of
    copying their nearest neighbor as Nystrom propagation does. A point with
    almost no affinity to any node becomes a component of its own, and its
    values are not meaningful.

    Args:
        points: ``(n, d)`` nodes of the graph. The full ``n x n`` affinity
            and its eigendecomposition are computed, so keep ``n`` to a few
            thousand.
        extrapolate_points: ``(m, d)`` new points.
        n_eig: number of eigenvectors to return.
        sigma: affinity bandwidth, for example from
            :func:`ncut_pytorch.mspace.find_affinity_sigma`.
        chunk_size: new points processed at a time.
        return_old_eigvecs: also return the eigenvectors on ``points``
            after each new point is appended, shape ``(m, n, n_eig)``.
        l2_weight: weight of the Gaussian term in the affinity
            ``l2_weight * exp(-d^2 / 2 sigma^2) + (1 - l2_weight) * exp(-d / sigma)``.
            The default ``0.5`` matches M-space training.
        affinity_fn: custom affinity ``f(X1, X2, sigma)``; overrides
            ``l2_weight``.

    Returns:
        torch.Tensor: ``(m, n_eig)`` eigenvector values at the new points,
            in descending eigenvalue order.
    """
    if points.ndim != 2 or extrapolate_points.ndim != 2:
        raise ValueError("points and extrapolate_points must both be [N,D]")
    if points.shape[1] != extrapolate_points.shape[1]:
        raise ValueError("point dimensions must match")

    n = points.shape[0]
    p_subspace, p_spectral = _check_args(n, n_eig, p_subspace, p_spectral)
    if affinity_fn is None:
        affinity_fn = make_affinity_fn(l2_weight)

    W = affinity_fn(points, points, sigma=sigma)
    degrees = W.sum(dim=1).clamp_min(eps)
    S = normalize_affinity(W, eps=eps)
    evals, evecs = torch.linalg.eigh(S)

    return _ritz_extrapolate(
        points,
        extrapolate_points,
        evals,
        evecs,
        degrees,
        affinity_fn=affinity_fn,
        n_eig=n_eig,
        p_subspace=p_subspace,
        p_spectral=p_spectral,
        sigma=sigma,
        chunk_size=chunk_size,
        self_affinity=self_affinity,
        eps=eps,
        return_old_eigvecs=return_old_eigvecs,
    )
