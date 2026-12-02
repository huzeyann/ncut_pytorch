from __future__ import annotations

import math
import warnings
from typing import Tuple

import torch
from torch.autograd.function import once_differentiable

__all__ = [
    "EighOuterProductBatched",
    "eigh_outerproduct_batched",
]


def _validate_regularization(
    gap_rel_tau: float,
    gap_abs_tau: float,
) -> tuple[float, float]:
    """Validate and normalize bounded-inverse regularization parameters."""
    gap_rel_tau = float(gap_rel_tau)
    gap_abs_tau = float(gap_abs_tau)

    if not math.isfinite(gap_rel_tau) or gap_rel_tau < 0.0:
        raise ValueError(
            "gap_rel_tau must be a finite non-negative number, "
            f"got {gap_rel_tau}."
        )
    if not math.isfinite(gap_abs_tau) or gap_abs_tau < 0.0:
        raise ValueError(
            "gap_abs_tau must be a finite non-negative number, "
            f"got {gap_abs_tau}."
        )

    return gap_rel_tau, gap_abs_tau


def _validate_adapt_mask_shift(adapt_mask_shift: int) -> int:
    adapt_mask_shift = int(adapt_mask_shift)
    if adapt_mask_shift < 0:
        raise ValueError(
            f"adapt_mask_shift must be a non-negative integer, got {adapt_mask_shift}."
        )
    return adapt_mask_shift


def _infer_band_limits(masks: torch.Tensor) -> tuple[list[int], list[int]]:
    if masks.ndim != 2 or masks.dtype != torch.bool:
        raise ValueError(
            f"masks must be [M,N] bool for adaptive shifting, got {tuple(masks.shape)} {masks.dtype}."
        )

    band_los: list[int] = []
    band_his: list[int] = []
    for i, mask in enumerate(masks):
        idx = torch.nonzero(mask, as_tuple=False).squeeze(-1)
        if idx.numel() == 0:
            raise ValueError(f"mask {i} is empty; adaptive shifting requires non-empty contiguous bands.")

        lo = int(idx[0].item())
        hi = int(idx[-1].item()) + 1
        expected = torch.arange(lo, hi, device=idx.device)
        if not torch.equal(idx, expected):
            raise ValueError(
                f"mask {i} must be contiguous for adaptive shifting, got indices {idx.tolist()}."
            )
        band_los.append(lo)
        band_his.append(hi)

    for i in range(len(band_his) - 1):
        if band_his[i] != band_los[i + 1]:
            raise ValueError(
                "adaptive shifting requires adjacent band masks with shared boundaries; "
                f"got band {i} hi={band_his[i]} and band {i+1} lo={band_los[i + 1]}."
            )

    return band_los, band_his


def _adapt_band_masks_from_descending_evals(
    evals_desc: torch.Tensor,
    masks: torch.Tensor,
    adapt_mask_shift: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    batch_size, n = evals_desc.shape
    band_los, band_his = _infer_band_limits(masks)
    internal_cuts = band_his[:-1]

    if len(internal_cuts) == 0 or adapt_mask_shift == 0:
        expanded_masks = masks.unsqueeze(0).expand(batch_size, -1, -1)
        boundary_cuts = torch.empty(
            batch_size, len(internal_cuts),
            device=evals_desc.device, dtype=evals_desc.dtype,
        )
        for i, cut in enumerate(internal_cuts):
            boundary_cuts[:, i] = float(cut)
        return expanded_masks, boundary_cuts

    chosen_cuts = []
    for i, base_cut in enumerate(internal_cuts):
        prev_lo = band_los[i]
        next_hi = band_his[i + 1]
        lo_candidate = max(prev_lo + 1, base_cut - adapt_mask_shift)
        hi_candidate = min(next_hi - 1, base_cut + adapt_mask_shift)
        candidates = torch.arange(
            lo_candidate,
            hi_candidate + 1,
            device=evals_desc.device,
            dtype=torch.long,
        )

        gaps = torch.stack(
            [evals_desc[:, cut - 1] - evals_desc[:, cut] for cut in candidates.tolist()],
            dim=1,
        )
        best_gap = gaps.max(dim=1, keepdim=True).values
        distances = (candidates - base_cut).abs().to(gaps.dtype).unsqueeze(0).expand_as(gaps)
        masked_distances = torch.where(
            gaps == best_gap,
            distances,
            torch.full_like(distances, float("inf")),
        )
        best_idx = masked_distances.argmin(dim=1)
        chosen_cuts.append(candidates[best_idx])

    adapted_masks = torch.zeros(
        batch_size, masks.shape[0], n,
        dtype=torch.bool, device=evals_desc.device,
    )
    starts = [
        torch.full((batch_size,), band_los[0], device=evals_desc.device, dtype=torch.long)
    ] + chosen_cuts
    ends = chosen_cuts + [
        torch.full((batch_size,), band_his[-1], device=evals_desc.device, dtype=torch.long)
    ]
    for b in range(batch_size):
        for band_idx, (lo_t, hi_t) in enumerate(zip(starts, ends)):
            lo = int(lo_t[b].item())
            hi = int(hi_t[b].item())
            adapted_masks[b, band_idx, lo:hi] = True

    boundary_cuts = torch.stack(chosen_cuts, dim=1).to(evals_desc.dtype)
    return adapted_masks, boundary_cuts


def _bounded_inverse_eigengap(
    evals: torch.Tensor,
    *,
    gap_rel_tau: float,
    gap_abs_tau: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    r"""Compute a bounded, smooth inverse of every pairwise eigengap.

    For each batch item, let

        gap[i, j] = evals[i] - evals[j]

    and choose

        tau = max(
            gap_rel_tau * (max(evals) - min(evals)),
            gap_abs_tau,
        ).

    The ordinary inverse ``1 / gap`` is replaced by

        bounded_inverse(gap) = gap / (gap**2 + tau**2).

    Its magnitude is globally bounded:

        abs(bounded_inverse(gap)) <= 1 / (2 * tau).

    Exact ties map to zero instead of producing an infinite or arbitrary
    gradient.  The spectral-span scale is invariant to adding ``c * I`` to
    the input matrix.

    Args:
        evals:
            ``[B, N]`` real eigenvalues. Their order does not matter here.
        gap_rel_tau:
            Relative damping scale multiplied by each batch item's spectral
            span. ``1e-3`` is a reasonable starting point for normalized
            affinity matrices.
        gap_abs_tau:
            Absolute lower bound for ``tau`` in eigenvalue units. Use this
            when the spectrum can be nearly flat or when a fixed physical
            scale is known.

    Returns:
        inv_gap:
            ``[B, N, N]`` bounded inverse eigengaps.
        tau:
            ``[B]`` damping scale used for each batch item.
    """
    if evals.ndim != 2:
        raise ValueError(f"evals must be [B,N], got {tuple(evals.shape)}")
    if not evals.is_floating_point() or evals.is_complex():
        raise ValueError(
            "evals must be a real floating-point tensor, "
            f"got dtype={evals.dtype}."
        )

    gap_rel_tau, gap_abs_tau = _validate_regularization(
        gap_rel_tau,
        gap_abs_tau,
    )

    spectral_span = evals.amax(dim=-1) - evals.amin(dim=-1)  # [B]
    tau = spectral_span * gap_rel_tau
    tau = torch.maximum(tau, tau.new_full((), gap_abs_tau))

    # Keep the denominator nonzero even when both user-provided damping
    # parameters are zero and the spectrum is exactly flat. This floor is
    # only a numerical guard; it is far below practical eigengap scales.
    numerical_floor = math.sqrt(torch.finfo(evals.dtype).tiny)
    tau = tau.clamp_min(numerical_floor)

    eig_gap = evals[:, :, None] - evals[:, None, :]  # [B,N,N]
    tau_3d = tau[:, None, None]

    # Stable evaluation of gap / (gap^2 + tau^2).
    #
    # Directly squaring a very large gap can overflow. The two algebraically
    # equivalent branches keep ratios at most one before squaring:
    #
    #   |gap| >= tau:
    #       (1/gap) / (1 + (tau/gap)^2)
    #
    #   |gap| < tau:
    #       (gap/tau^2) / (1 + (gap/tau)^2)
    abs_gap = eig_gap.abs()
    large_gap = abs_gap >= tau_3d

    safe_gap = torch.where(large_gap, eig_gap, torch.ones_like(eig_gap))
    inv_large = (1.0 / safe_gap) / (
        1.0 + (tau_3d / safe_gap).square()
    )

    gap_over_tau = eig_gap / tau_3d
    inv_small = (gap_over_tau / tau_3d) / (
        1.0 + gap_over_tau.square()
    )

    inv_gap = torch.where(large_gap, inv_large, inv_small)

    # Make the mathematical zero explicit on the diagonal. This also avoids
    # retaining tiny signed-zero artifacts in debugging output.
    n = evals.shape[-1]
    diagonal = torch.eye(n, dtype=torch.bool, device=evals.device)[None]
    inv_gap = inv_gap.masked_fill(diagonal, 0.0)

    return inv_gap, tau


class EighOuterProductBatched(torch.autograd.Function):
    r"""Batched eigenspace projectors with a bounded first-order backward.

    Given ``B`` real symmetric matrices and ``M`` boolean masks shared across
    the batch, compute

        P[b, m] = U[b] diag(masks[m]) U[b].T,

    where eigenvectors in ``U`` are ordered by DESCENDING eigenvalue.

    The exact projector derivative contains factors

        1 / (lambda_i - lambda_j)

    between selected and unselected eigenvectors. Near a selected/unselected
    eigenvalue tie, that derivative is unbounded and the index-defined
    projector is not reliably identifiable. This implementation uses the
    smooth surrogate

        (lambda_i - lambda_j)
        ---------------------
        (lambda_i - lambda_j)^2 + tau^2

    in backward. Large, well-separated gaps retain the ordinary derivative;
    tiny gaps are suppressed instead of dominating the entire minibatch.

    Inputs:
        A:
            ``[B, N, N]`` real symmetric matrices.
        masks:
            ``[M, N]`` boolean masks in DESCENDING eigenvalue order.
        gap_rel_tau:
            Relative bounded-inverse damping, scaled by each matrix's
            spectral span. Recommended starting value: ``1e-3``.
        gap_abs_tau:
            Absolute damping floor in eigenvalue units.

    Output:
        ``P`` with shape ``[B, M, N, N]``.

    Notes:
        * This is a first-order custom backward. Double backward is disabled.
        * For positive ``tau``, backward is intentionally a regularized
          surrogate and therefore is not the exact derivative of forward at
          near-degenerate eigengaps.
        * Peak backward memory includes ``[B, M, N, N]`` for the upstream
          gradients transformed into the eigenbasis.
    """

    @staticmethod
    def forward(
        ctx,
        A: torch.Tensor,
        masks: torch.Tensor,
        gap_rel_tau: float = 1e-3,
        gap_abs_tau: float = 0.0,
        adapt_mask_shift: int = 0,
        return_boundary_cuts: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if A.ndim != 3 or A.shape[-1] != A.shape[-2]:
            raise ValueError(f"A must be [B,N,N], got {tuple(A.shape)}")
        if A.is_complex() or not A.is_floating_point():
            raise ValueError(
                "A must be a real floating-point tensor, "
                f"got dtype={A.dtype}."
            )
        if masks.dtype != torch.bool or masks.ndim not in (2, 3):
            raise ValueError(
                "masks must be [M,N] bool or [B,M,N] bool, "
                f"got shape={tuple(masks.shape)}, dtype={masks.dtype}"
            )

        batch_size, n, _ = A.shape
        if masks.ndim == 2:
            num_masks, mask_n = masks.shape
            masks_batched = masks.unsqueeze(0).expand(batch_size, -1, -1)
        else:
            mask_batch, num_masks, mask_n = masks.shape
            if mask_batch != batch_size:
                raise ValueError(
                    f"batched masks must have leading dim B={batch_size}, got {mask_batch}"
                )
            masks_batched = masks

        if num_masks == 0:
            raise ValueError("masks must contain at least one mask.")
        if mask_n != n:
            raise ValueError(f"masks last dim {mask_n} != N={n}")
        if (masks_batched.sum(dim=-1) == 0).any():
            raise ValueError("Each mask must select at least one eigenvector.")

        gap_rel_tau, gap_abs_tau = _validate_regularization(
            gap_rel_tau,
            gap_abs_tau,
        )
        adapt_mask_shift = _validate_adapt_mask_shift(adapt_mask_shift)

        masks_batched = masks_batched.to(device=A.device)

        # torch.linalg.eigh returns eigenvalues in ascending order.
        evals_asc, U_asc = torch.linalg.eigh(A)

        # Convert to the descending order expected by masks.
        evals = evals_asc.flip(-1)  # [B,N]
        U = U_asc.flip(-1)          # [B,N,N], eigenvectors are columns

        if adapt_mask_shift > 0:
            if masks.ndim != 2:
                raise ValueError(
                    "adapt_mask_shift currently requires shared [M,N] masks, not [B,M,N] masks."
                )
            masks_batched, boundary_cuts = _adapt_band_masks_from_descending_evals(
                evals,
                masks.to(device=A.device),
                adapt_mask_shift,
            )
        else:
            boundary_cuts = torch.empty(
                batch_size,
                max(0, num_masks - 1),
                device=A.device,
                dtype=evals.dtype,
            )
            if masks.ndim == 2:
                _, band_his = _infer_band_limits(masks)
                for i, cut in enumerate(band_his[:-1]):
                    boundary_cuts[:, i] = float(cut)

        # P[b,m,i,j] = sum_k U[b,i,k] * masks[m,k] * U[b,j,k]
        mask_weights = masks_batched.to(dtype=U.dtype)
        P = torch.einsum(
            "bik,bmk,bjk->bmij",
            U,
            mask_weights,
            U,
        )

        ctx.save_for_backward(U, evals, masks_batched)
        ctx.gap_rel_tau = gap_rel_tau
        ctx.gap_abs_tau = gap_abs_tau

        if return_boundary_cuts:
            return P, boundary_cuts
        return P

    @staticmethod
    @once_differentiable
    def backward(
        ctx,
        grad_P: torch.Tensor,
        grad_boundary_cuts: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, None, None, None, None, None]:
        U, evals, masks = ctx.saved_tensors

        if grad_P.ndim != 4:
            raise RuntimeError(
                "grad_P must be [B,M,N,N], "
                f"got {tuple(grad_P.shape)}"
            )

        Ut = U.transpose(-1, -2)

        # Only the symmetric part of the upstream gradient contributes because
        # every output projector is symmetric.
        grad_P = 0.5 * (grad_P + grad_P.transpose(-1, -2))

        # Transform upstream gradients into the eigenbasis:
        # G_eig[b,m] = U[b].T @ grad_P[b,m] @ U[b].
        G_eig = (Ut[:, None] @ grad_P) @ U[:, None]  # [B,M,N,N]
        G_eig = 0.5 * (G_eig + G_eig.transpose(-1, -2))

        # mask_delta[m,i,j]:
        #   +1: i selected,   j unselected
        #   -1: i unselected, j selected
        #    0: both are on the same side of the band boundary
        mask_f = masks.to(dtype=G_eig.dtype)
        mask_delta = mask_f[:, :, :, None] - mask_f[:, :, None, :]  # [B,M,N,N]

        inv_gap, _ = _bounded_inverse_eigengap(
            evals,
            gap_rel_tau=ctx.gap_rel_tau,
            gap_abs_tau=ctx.gap_abs_tau,
        )

        # Sum all mask losses directly in the eigenbasis, avoiding a separate
        # [B,M,N,N] regularization tensor:
        #
        # K_sum[b,i,j] = sum_m G_eig[b,m,i,j] * mask_delta[m,i,j]
        #                  * bounded_inverse(eig_gap[b,i,j]).
        K_sum = torch.einsum(
            "bmij,bmij->bij",
            G_eig,
            mask_delta,
        )
        K_sum = K_sum * inv_gap

        # Transform the gradient back to the original basis.
        grad_A = (U @ K_sum) @ Ut

        # A is assumed symmetric, so return a symmetric gradient and remove
        # small floating-point asymmetry from matrix multiplications.
        grad_A = 0.5 * (grad_A + grad_A.transpose(-1, -2))

        return grad_A, None, None, None, None, None


def eigh_outerproduct_batched(
    A: torch.Tensor,
    eigval_masks: torch.Tensor,
    gap_rel_tau: float = 1e-3,
    gap_abs_tau: float = 0.0,
    adapt_mask_shift: int = 0,
    return_boundary_cuts: bool = False,
    *,
    gap_eps: float | None = None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    r"""Compute batched eigenspace projectors with bounded-inverse backward.

    Args:
        A:
            ``[B, N, N]`` real symmetric matrices.
        eigval_masks:
            ``[M, N]`` boolean masks in DESCENDING eigenvalue order.
        gap_rel_tau:
            Relative damping scale. For each batch item,

                tau_rel = gap_rel_tau * (lambda_max - lambda_min).

            ``1e-3`` is the recommended starting point for normalized
            affinity matrices.
        gap_abs_tau:
            Absolute damping floor in eigenvalue units. The actual damping is

                tau = max(tau_rel, gap_abs_tau).

        adapt_mask_shift:
            If positive, treat `eigval_masks` as fixed contiguous band masks
            and move each internal boundary within `+-adapt_mask_shift` to the
            local larger eigengap for each batch item. This uses the eigenvalues
            already computed inside the projector forward pass, avoiding a
            separate `eigvalsh` in caller code.

        return_boundary_cuts:
            If true, also return the adapted internal boundary indices as a
            tensor with shape `[B, M-1]` in descending-eigenvalue indexing.

        gap_eps:
            Deprecated compatibility keyword for the old hard-clamped
            inverse. When supplied, this wrapper disables relative damping
            and uses ``gap_eps`` as ``gap_abs_tau`` in the new smooth bounded
            inverse. New code should use ``gap_rel_tau`` and
            ``gap_abs_tau`` explicitly.

    Returns:
        Projectors with shape ``[B, M, N, N]``.

    Example:
        >>> masks = torch.zeros(2, A.shape[-1], dtype=torch.bool, device=A.device)
        >>> masks[0, :4] = True
        >>> masks[1, 4:16] = True
        >>> P = eigh_outerproduct_batched(
        ...     A,
        ...     masks,
        ...     gap_rel_tau=1e-3,
        ...     gap_abs_tau=1e-7,
        ... )
    """
    if gap_eps is not None:
        if gap_rel_tau != 1e-3 or gap_abs_tau != 0.0:
            raise ValueError(
                "Do not combine deprecated gap_eps with gap_rel_tau or "
                "gap_abs_tau."
            )

        gap_eps = float(gap_eps)
        if not math.isfinite(gap_eps) or gap_eps <= 0.0:
            raise ValueError(
                f"gap_eps must be finite and positive, got {gap_eps}."
            )

        warnings.warn(
            "gap_eps is deprecated. It now acts as gap_abs_tau for the "
            "smooth bounded inverse. Prefer gap_rel_tau=1e-3 and an optional "
            "gap_abs_tau floor.",
            DeprecationWarning,
            stacklevel=2,
        )
        gap_rel_tau = 0.0
        gap_abs_tau = gap_eps

    return EighOuterProductBatched.apply(
        A,
        eigval_masks,
        gap_rel_tau,
        gap_abs_tau,
        adapt_mask_shift,
        return_boundary_cuts,
    )
