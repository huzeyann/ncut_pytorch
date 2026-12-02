from __future__ import annotations

import math
from typing import Callable, Sequence

import torch

__all__ = [
    "l1_affinity",
    "l2_affinity",
    "mix_affinity",
    "make_affinity_fn",
    "normalize_affinity",
    "projector_match_view",
    "projector_frobenius_loss",
    "projector_subspace_loss",
    "projector_overlap_score",
    "spectral_projectors",
    "find_affinity_sigma",
    "_find_sigma",
]

EPS = 1e-8
AffinityFn = Callable[[torch.Tensor, torch.Tensor | None, float], torch.Tensor]


def _validate_sigma(sigma: float | torch.Tensor) -> float | torch.Tensor:
    if isinstance(sigma, torch.Tensor):
        if not torch.isfinite(sigma).all() or (sigma <= 0).any():
            raise ValueError("sigma must be finite and strictly positive")
        return sigma
    sigma = float(sigma)
    if not math.isfinite(sigma) or sigma <= 0.0:
        raise ValueError(f"sigma must be finite and strictly positive, got {sigma}")
    return sigma


def l1_affinity(
    X1: torch.Tensor,
    X2: torch.Tensor | None = None,
    sigma: float = 1.0,
) -> torch.Tensor:
    r"""Laplacian/L2 affinity ``exp(-||x-y||_2 / sigma)``.

    ``torch.cdist`` supports both ordinary ``[N,D]`` inputs and batched
    ``[...,N,D]`` inputs, so this function can also build batched subgraphs.
    """
    sigma = _validate_sigma(sigma)
    X2 = X1 if X2 is None else X2
    dist_l2 = torch.cdist(X1, X2, p=2)
    return torch.exp(-dist_l2 / sigma)


def l2_affinity(
    X1: torch.Tensor,
    X2: torch.Tensor | None = None,
    sigma: float = 1.0,
) -> torch.Tensor:
    r"""Gaussian/L2-squared affinity ``exp(-||x-y||_2^2/(2 sigma^2))``."""
    sigma = _validate_sigma(sigma)
    X2 = X1 if X2 is None else X2
    dist_l2 = torch.cdist(X1, X2, p=2)
    return torch.exp(-dist_l2.square() / (2.0 * sigma * sigma))


def mix_affinity(
    X1: torch.Tensor,
    X2: torch.Tensor | None = None,
    sigma: float = 1.0,
    w_sq: float = 0.5,
) -> torch.Tensor:
    r"""Convex mix of Gaussian and Laplacian affinities.

    ``W = w_sq * exp(-d^2/(2 sigma^2)) + (1-w_sq) * exp(-d/sigma)``.
    """
    w_sq = float(w_sq)
    if not math.isfinite(w_sq) or not 0.0 <= w_sq <= 1.0:
        raise ValueError(f"w_sq must be in [0,1], got {w_sq}")
    if w_sq == 0.0:
        return l1_affinity(X1, X2, sigma=sigma)
    if w_sq == 1.0:
        return l2_affinity(X1, X2, sigma=sigma)
    X2 = X1 if X2 is None else X2
    dist_l2 = torch.cdist(X1, X2, p=2)
    sq = torch.exp(-dist_l2.square() / (2.0 * sigma * sigma))
    unsq = torch.exp(-dist_l2 / sigma)
    return w_sq * sq + (1.0 - w_sq) * unsq


def make_affinity_fn(w_sq: float = 0.5) -> Callable[..., torch.Tensor]:
    """Return an affinity function with the standard ``(X1,X2,sigma)`` API."""
    w_sq = float(w_sq)
    if w_sq <= 0.0:
        return l1_affinity
    if w_sq >= 1.0:
        return l2_affinity

    def affinity_fn(
        X1: torch.Tensor,
        X2: torch.Tensor | None = None,
        sigma: float = 1.0,
    ) -> torch.Tensor:
        return mix_affinity(X1, X2, sigma=sigma, w_sq=w_sq)

    return affinity_fn


def normalize_affinity(W: torch.Tensor, eps: float = EPS) -> torch.Tensor:
    r"""Symmetric NCut normalization ``D^{-1/2} W D^{-1/2}``.

    The last two axes are treated as the matrix axes; arbitrary leading batch
    axes are supported.
    """
    if W.ndim < 2 or W.shape[-1] != W.shape[-2]:
        raise ValueError(f"W must end in a square matrix, got {tuple(W.shape)}")
    degree = W.sum(dim=-1).clamp_min(eps)
    inv_sqrt = degree.rsqrt()
    return inv_sqrt.unsqueeze(-1) * W * inv_sqrt.unsqueeze(-2)


def projector_match_view(
    matrix: torch.Tensor,
    *,
    remove_diagonal: bool = True,
    eps: float = EPS,
) -> torch.Tensor:
    r"""Map an affinity or projector to a comparable signed, unit-Frobenius view.

    A positive affinity cannot directly match ``U U^T`` after the trivial
    eigenvector is excluded: the projector generally has signed off-diagonal
    entries.  Double centering applies ``H M H`` with
    ``H = I - 11^T/n``, allowing the affinity representation to be signed.

    The diagonal of an affinity is a fixed self-similarity (normally one) and
    has no useful geometric gradient, so it is removed by default.  Finally,
    every matrix is normalized to unit Frobenius norm over the remaining
    entries.  This removes the scale mismatch between an affinity and a
    rank-r projector without changing their relational pattern.
    """
    if matrix.ndim < 2 or matrix.shape[-1] != matrix.shape[-2]:
        raise ValueError(
            f"matrix must end in a square matrix, got {tuple(matrix.shape)}"
        )

    row_mean = matrix.mean(dim=-1, keepdim=True)
    col_mean = matrix.mean(dim=-2, keepdim=True)
    grand_mean = matrix.mean(dim=(-2, -1), keepdim=True)
    centered = matrix - row_mean - col_mean + grand_mean
    centered = 0.5 * (centered + centered.transpose(-1, -2))

    if remove_diagonal:
        centered = centered - torch.diag_embed(torch.diagonal(centered, dim1=-2, dim2=-1))

    fro = centered.square().sum(dim=(-2, -1), keepdim=True).sqrt()
    return centered / fro.clamp_min(eps)


def projector_frobenius_loss(
    prediction: torch.Tensor,
    target: torch.Tensor,
) -> torch.Tensor:
    r"""Half squared Frobenius distance, averaged only across batch axes.

    Unlike elementwise MSE, this loss is not divided by ``subgraph_size^2``.
    For unit-Frobenius inputs it has a stable order-one scale:
    ``0.5 ||prediction-target||_F^2``.
    """
    if prediction.shape != target.shape:
        raise ValueError(
            f"prediction shape {tuple(prediction.shape)} != target shape {tuple(target.shape)}"
        )
    per_item = 0.5 * (prediction - target).square().sum(dim=(-2, -1))
    return per_item.mean()



def _validate_projector_ranks(
    prediction_rank: int,
    target_rank: int,
) -> tuple[int, int, int]:
    prediction_rank = int(prediction_rank)
    target_rank = int(target_rank)
    if prediction_rank <= 0 or target_rank <= 0:
        raise ValueError(
            "projector ranks must be positive, got "
            f"prediction_rank={prediction_rank}, target_rank={target_rank}"
        )
    return prediction_rank, target_rank, min(prediction_rank, target_rank)


def projector_subspace_loss(
    prediction: torch.Tensor,
    target: torch.Tensor,
    prediction_rank: int,
    target_rank: int,
) -> torch.Tensor:
    r"""Containment-normalized loss for possibly unequal-rank projectors.

    The full projectors are compared, including their diagonals.  For
    orthogonal projectors ``P`` and ``Q`` with ranks ``r_p`` and ``r_q``:

        ``loss = 1 - trace(P Q) / min(r_p, r_q)``.

    Equivalently, this subtracts the unavoidable rank-mismatch floor from the
    squared Frobenius distance and normalizes the remaining orientation error:

        ``loss = (0.5 ||P-Q||_F^2 - 0.5 |r_p-r_q|) / min(r_p,r_q)``.

    The loss lies in ``[0,1]`` for exact projectors and is zero when the
    smaller subspace is contained in the larger one.  When the ranks are
    equal, it reduces to ``0.5/r * ||P-Q||_F^2``.
    """
    if prediction.shape != target.shape:
        raise ValueError(
            f"prediction shape {tuple(prediction.shape)} != target shape {tuple(target.shape)}"
        )
    _, _, min_rank = _validate_projector_ranks(prediction_rank, target_rank)
    overlap = (prediction * target).sum(dim=(-2, -1))
    return (1.0 - overlap / min_rank).mean()


def projector_overlap_score(
    prediction: torch.Tensor,
    target: torch.Tensor,
    prediction_rank: int,
    target_rank: int,
) -> torch.Tensor:
    r"""Mean normalized overlap for possibly unequal-rank projectors.

    Returns ``trace(P Q) / min(rank(P), rank(Q))`` averaged over batch axes.
    A score of one means that the smaller subspace is fully contained in the
    larger subspace; for equal ranks it means the two subspaces coincide.
    """
    if prediction.shape != target.shape:
        raise ValueError(
            f"prediction shape {tuple(prediction.shape)} != target shape {tuple(target.shape)}"
        )
    _, _, min_rank = _validate_projector_ranks(prediction_rank, target_rank)
    per_item = (prediction * target).sum(dim=(-2, -1)) / min_rank
    return per_item.mean()

def spectral_projectors(
    normalized_affinity: torch.Tensor,
    eig_slices: Sequence[tuple[int, int]] = ((1, 4), (1, 16)),
) -> torch.Tensor:
    r"""Compute fixed cumulative projectors from a normalized affinity.

    Eigenvectors are indexed in descending-eigenvalue order.  Thus ``(1,4)``
    means ``U[:,1:4] @ U[:,1:4].T`` and excludes the trivial leading mode.
    Slices may overlap; ``((1,4),(1,16))`` intentionally produces cumulative
    rank-3 and rank-15 projectors rather than disjoint bands.
    """
    if normalized_affinity.ndim < 2:
        raise ValueError("normalized_affinity must have matrix axes")
    n = normalized_affinity.shape[-1]
    if normalized_affinity.shape[-2] != n:
        raise ValueError(
            f"normalized_affinity must be square, got {tuple(normalized_affinity.shape)}"
        )
    if not eig_slices:
        raise ValueError("eig_slices must contain at least one slice")

    checked: list[tuple[int, int]] = []
    for lo, hi in eig_slices:
        lo, hi = int(lo), int(hi)
        if lo < 0 or hi <= lo or hi > n:
            raise ValueError(f"invalid eigenslice ({lo},{hi}) for matrix size {n}")
        checked.append((lo, hi))

    _, eigvecs_asc = torch.linalg.eigh(normalized_affinity)
    eigvecs_desc = eigvecs_asc.flip(-1)
    projectors = []
    for lo, hi in checked:
        U = eigvecs_desc[..., :, lo:hi]
        projectors.append(U @ U.transpose(-1, -2))
    return torch.stack(projectors, dim=-3)


def _subsample_points(anchor: torch.Tensor, n_sample: int) -> torch.Tensor:
    if anchor.shape[0] <= n_sample:
        return anchor
    # Prefer the project's FPS implementation when available, but keep this
    # utility independently usable in lightweight test environments.
    try:
        from ncut_pytorch.utils.sample import farthest_point_sampling

        indices = farthest_point_sampling(anchor, n_sample)
    except (ImportError, AttributeError):
        indices = torch.linspace(0, anchor.shape[0] - 1, n_sample, device=anchor.device).round().long()
    return anchor[indices]


def find_affinity_sigma(
    anchor: torch.Tensor,
    n_sample: int = 1000,
    target_degree: float | None = None,
    max_iter: int = 50,
    tol: float = 1e-4,
    affinity_fn: Callable[..., torch.Tensor] | None = None,
) -> float:
    """Choose sigma for the actual affinity family used downstream.

    The initial value is the median nonzero pairwise L2 distance.  When
    ``target_degree`` is supplied, log-space binary search refines sigma until
    the mean affinity is approximately that value.
    """
    if anchor.ndim != 2:
        raise ValueError(f"anchor must be [N,D], got {tuple(anchor.shape)}")
    if anchor.shape[0] < 2:
        return 1.0
    if affinity_fn is None:
        affinity_fn = l2_affinity
    if target_degree is not None:
        target_degree = float(target_degree)
        if not 0.0 < target_degree < 1.0:
            raise ValueError("target_degree must be strictly between 0 and 1")

    sub = _subsample_points(anchor, int(n_sample))
    dist = torch.cdist(sub, sub, p=2)
    triu = torch.triu_indices(dist.shape[0], dist.shape[1], offset=1, device=dist.device)
    pairwise = dist[triu[0], triu[1]]
    pairwise = pairwise[pairwise > 0]
    if pairwise.numel() == 0:
        return 1.0

    sigma = float(pairwise.median().item())
    if target_degree is None:
        return max(sigma, torch.finfo(anchor.dtype).eps)

    min_dist = float(pairwise.min().item())
    max_dist = float(pairwise.max().item())
    log_lo = math.log(max(min_dist, torch.finfo(anchor.dtype).eps)) - 2.0
    log_hi = math.log(max_dist) + 2.0

    with torch.no_grad():
        for _ in range(int(max_iter)):
            log_sigma = 0.5 * (log_lo + log_hi)
            sigma = math.exp(log_sigma)
            mean_affinity = float(affinity_fn(sub, sub, sigma=sigma).mean().item())
            if abs(mean_affinity - target_degree) < tol:
                break
            if mean_affinity > target_degree:
                log_hi = log_sigma
            else:
                log_lo = log_sigma
    return sigma


# Backward-compatible name
_find_sigma = find_affinity_sigma
