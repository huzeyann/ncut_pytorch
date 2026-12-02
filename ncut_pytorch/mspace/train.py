from __future__ import annotations

from dataclasses import dataclass, replace
from math import isfinite, sqrt
from collections import defaultdict
from typing import Callable, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm

from ncut_pytorch.utils.device import auto_device
from .affinity import (
    find_affinity_sigma,
    l1_affinity,
    l2_affinity,
    make_affinity_fn,
    mix_affinity,
    normalize_affinity,
    projector_frobenius_loss,
    projector_match_view,
    projector_overlap_score,
    projector_subspace_loss,
    spectral_projectors,
)
from .grad import eigh_outerproduct_batched
from .ritz import ritz_extrapolate

__all__ = ["train_mspace_model", "MspaceTrainConfig"]


@dataclass
class MspaceTrainConfig:
    """Settings for :func:`train_mspace_model`.

    The ones most often changed: ``z_dim`` (output dimension),
    ``total_steps`` and ``stage1_ratio`` (length of the two stages),
    ``projector_slices`` (which eigenvectors are matched in stage 1 and
    stage 2), ``batch_subgraphs`` and ``subgraph_size`` (the random
    subgraphs every step), and ``negsamp_mode`` (``"random"`` or
    ``"ritz"``, how negative samples are picked).
    """

    z_dim: int = 2
    latent_dim: int = 512

    # Fixed cumulative X eigenspaces in descending-eigenvalue indexing:
    #   band1 = U[:,1:4]  @ U[:,1:4].T
    #   band2 = U[:,1:16] @ U[:,1:16].T
    projector_slices: tuple[tuple[int, int], ...] = ((1, 4), (1, 16))

    x_affinity_w_sq: float = 0.5
    sigma_degree: float | None = 0.75

    recon_loss_weight: float = 1.0
    flag_loss_weight: float = 1.0
    flag_loss_type: str = "z_eig"  # "z_affinity" or "z_eig"

    # Z eigenspaces paired with projector_slices. Their ranks may differ.
    # None reuses projector_slices. For example, ((1,16),(1,16)) makes both
    # stages use the same rank-15 Z projector while X uses ranks 3 and 15.
    z_eig_slices: Sequence[tuple[int, int]] | None = None

    # False preserves the old behavior: flag affinity is computed on raw
    # encoder output. True computes it on the exact bounded coordinate seen
    # by the decoder body, tanh(z / temperature).
    flag_use_decoder_input: bool = False

    # Bounded-inverse eigengap damping passed to src.grad.
    z_eig_gap_rel_tau: float = 1e-3
    z_eig_gap_abs_tau: float = 1e-3

    lr: float = 1e-3
    optimizer: str = "adamw"
    weight_decay: float = 0.0
    grad_clip: float = 0.0

    total_steps: int = 10000
    stage1_ratio: float = 0.5
    batch_size: int = 512
    batch_subgraphs: int = 32
    subgraph_size: int = 256

    negsamp_pool_size: int = 1024
    negsamp_grid_expand_ratio: float = 1.2
    negsamp_refresh_interval: int = 10
    negsamp_mode: str = "random"  # "random" or "ritz"
    negsamp_ritz_percentile: float = 0.1

    progress_bar: bool = True
    log_gradnorm: bool = False
    return_loss: bool = False
    best_ckpt_interval: int = 100
    ema_decay: float = 0.99


class BoundedDecoderInput(nn.Module):
    def __init__(self, init_temperature: float = 2.0):
        super().__init__()
        self.log_temperature = nn.Parameter(torch.tensor(init_temperature).log())

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        temperature = self.log_temperature.exp().clamp_min(1e-3)
        return torch.tanh(z / temperature)


class MspaceAutoEncoder(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, z_dim: int, latent_dim: int = 512):
        super().__init__()

        def _body(in_d: int, out_d: int) -> nn.Sequential:
            return nn.Sequential(
                nn.Linear(in_d, latent_dim),
                nn.GELU(),
                nn.Linear(latent_dim, latent_dim),
                nn.GELU(),
                nn.Linear(latent_dim, latent_dim),
                nn.GELU(),
                nn.BatchNorm1d(latent_dim),
                nn.Linear(latent_dim, latent_dim),
                nn.GELU(),
                nn.Linear(latent_dim, latent_dim),
                nn.GELU(),
                nn.BatchNorm1d(latent_dim),
                nn.Linear(latent_dim, out_d),
            )

        self.encoder = _body(in_dim, z_dim)
        self.decoder = nn.Sequential(BoundedDecoderInput(), _body(z_dim, out_dim))
        self.apply(self._init_weights)

    def decoder_input(self, z: torch.Tensor) -> torch.Tensor:
        """Return the bounded latent coordinate consumed by the decoder body."""
        return self.decoder[0](z)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.kaiming_normal_(module.weight, nonlinearity="relu", a=1.788)
            if module.bias is not None:
                nn.init.zeros_(module.bias)


def _build_subgraph_affinity(
    full_points: torch.Tensor,
    indices: torch.Tensor,
    *,
    sigma: float,
    affinity_fn: Callable[..., torch.Tensor],
    negative_points: torch.Tensor | None = None,
) -> torch.Tensor:
    """Build B subgraph affinities, replacing exactly one point when negative.

    ``indices`` is always ``[B,S]``.  Without negatives all S indexed points
    are used.  With ``negative_points[B,D]``, only ``indices[:,:S-1]`` are
    retained and each subgraph's final point is its own negative sample.
    """
    if indices.ndim != 2:
        raise ValueError(f"indices must be [B,S], got {tuple(indices.shape)}")
    batch_size, subgraph_size = indices.shape
    if subgraph_size < 2:
        raise ValueError("subgraph_size must be at least 2")

    W_full = affinity_fn(full_points, full_points, sigma=sigma)

    if negative_points is None:
        rows = indices[:, :, None]
        cols = indices[:, None, :]
        return W_full[rows, cols]

    if negative_points.ndim != 2 or negative_points.shape[0] != batch_size:
        raise ValueError(
            "negative_points must be [B,D] with B matching indices; "
            f"got {tuple(negative_points.shape)} for B={batch_size}"
        )

    real_idx = indices[:, :-1]
    batch_arange = torch.arange(batch_size, device=indices.device)
    W_cross = affinity_fn(full_points, negative_points, sigma=sigma)  # [N,B]
    W_neg = affinity_fn(negative_points, negative_points, sigma=sigma)  # [B,B]

    top_left = W_full[real_idx[:, :, None], real_idx[:, None, :]]
    cross = W_cross[real_idx, batch_arange[:, None]]
    self_affinity = torch.diagonal(W_neg, dim1=-2, dim2=-1)

    top = torch.cat([top_left, cross.unsqueeze(-1)], dim=-1)
    bottom = torch.cat([cross.unsqueeze(-2), self_affinity[:, None, None]], dim=-1)
    return torch.cat([top, bottom], dim=-2)


def _mean_active_losses(losses: Sequence[torch.Tensor]) -> torch.Tensor:
    if not losses:
        raise ValueError("at least one active loss is required")
    return torch.stack(list(losses)).mean()


@torch.no_grad()
def _init_ema_state_dict(module: nn.Module) -> dict[str, torch.Tensor]:
    """Initialize EMA from the complete module state, including buffers.

    Floating-point parameters are averaged. Buffers are copied exactly on
    every update; BatchNorm running statistics are recalibrated after loading
    the selected EMA parameters.
    """
    return {
        key: value.detach().clone()
        for key, value in module.state_dict().items()
    }


@torch.no_grad()
def _update_ema_state_dict(
    ema_state: dict[str, torch.Tensor],
    module: nn.Module,
    decay: float,
) -> None:
    """Update ``ema_state`` in place after an optimizer step."""
    one_minus_decay = 1.0 - float(decay)
    current_state = module.state_dict()
    buffer_names = {name for name, _ in module.named_buffers()}

    if ema_state.keys() != current_state.keys():
        raise RuntimeError("EMA state_dict keys no longer match the model")

    for key, current in current_state.items():
        ema_value = ema_state[key]
        current = current.detach()
        if key not in buffer_names and (
            current.is_floating_point() or current.is_complex()
        ):
            ema_value.lerp_(
                current.to(device=ema_value.device, dtype=ema_value.dtype),
                one_minus_decay,
            )
        else:
            # Buffers do not in general correspond to the EMA parameters.
            ema_value.copy_(current.to(device=ema_value.device))


def _clone_state_dict_to_cpu(
    state: dict[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    """Create an independent CPU snapshot for the best checkpoint."""
    return {
        key: value.detach().cpu().clone()
        for key, value in state.items()
    }


@torch.no_grad()
def _recalibrate_batchnorm(
    module: MspaceAutoEncoder,
    X: torch.Tensor,
    batch_size: int,
) -> None:
    """Recompute BatchNorm running statistics for the loaded EMA parameters."""
    batchnorms = [
        child
        for child in module.modules()
        if isinstance(child, nn.modules.batchnorm._BatchNorm)
        and child.track_running_stats
    ]
    if not batchnorms:
        return
    if X.ndim != 2:
        raise ValueError(f"BatchNorm calibration expects X to be 2D, got {X.ndim}D")
    if X.shape[0] == 0:
        raise ValueError("BatchNorm calibration requires at least one sample")
    if batch_size <= 0:
        raise ValueError("BatchNorm calibration batch_size must be positive")

    momenta = {batchnorm: batchnorm.momentum for batchnorm in batchnorms}
    was_training = module.training
    for batchnorm in batchnorms:
        batchnorm.reset_running_stats()
        batchnorm.momentum = None

    module.train()
    try:
        num_samples = X.shape[0]
        if num_samples == 1:
            # Training-mode BatchNorm requires more than one value per channel.
            calibration_indices = [torch.zeros(2, dtype=torch.long)]
        else:
            permutation = torch.randperm(num_samples)
            effective_batch_size = min(max(2, batch_size), num_samples)
            calibration_indices = list(permutation.split(effective_batch_size))
            if len(calibration_indices[-1]) == 1:
                calibration_indices[-2] = torch.cat(
                    [calibration_indices[-2], calibration_indices[-1]]
                )
                calibration_indices.pop()

        model_dtype = next(module.parameters()).dtype
        for indices in calibration_indices:
            x_batch = X.index_select(0, indices.to(device=X.device))
            z_batch = module.encoder(x_batch.to(dtype=model_dtype))
            module.decoder(z_batch)
    finally:
        for batchnorm, momentum in momenta.items():
            batchnorm.momentum = momentum
        module.train(was_training)


class TrainEncoder(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, sigma_x: float, cfg: MspaceTrainConfig):
        super().__init__()
        self.mspace_ae = MspaceAutoEncoder(in_dim, out_dim, cfg.z_dim, cfg.latent_dim)
        self.loss_history = defaultdict(list)

        self.projector_slices = tuple((int(lo), int(hi)) for lo, hi in cfg.projector_slices)
        self.x_affinity_w_sq = float(cfg.x_affinity_w_sq)
        self.x_affinity_fn = make_affinity_fn(self.x_affinity_w_sq)
        self.sigma_x = float(sigma_x)
        self.sigma_z = sqrt(cfg.z_dim / 2.0)

        self.flag_loss_weight = float(cfg.flag_loss_weight)
        self.recon_loss_weight = float(cfg.recon_loss_weight)
        self.flag_loss_type = cfg.flag_loss_type.strip().lower()
        self.z_eig_slices = tuple(
            (int(lo), int(hi))
            for lo, hi in (
                cfg.projector_slices if cfg.z_eig_slices is None else cfg.z_eig_slices
            )
        )
        self.flag_use_decoder_input = bool(cfg.flag_use_decoder_input)
        self.z_eig_gap_rel_tau = float(cfg.z_eig_gap_rel_tau)
        self.z_eig_gap_abs_tau = float(cfg.z_eig_gap_abs_tau)

        self.lr = float(cfg.lr)
        self.optimizer_name = cfg.optimizer
        self.weight_decay = float(cfg.weight_decay)
        self.grad_clip = float(cfg.grad_clip)

        self.total_steps = int(cfg.total_steps)
        self.stage1_steps = int(cfg.total_steps * cfg.stage1_ratio)
        self.batch_size = int(cfg.batch_size)
        self.batch_subgraphs = int(cfg.batch_subgraphs)
        self.subgraph_size = int(cfg.subgraph_size)

        z_eig_masks = torch.zeros(
            len(self.z_eig_slices), self.subgraph_size, dtype=torch.bool
        )
        for mask_idx, (z_lo, z_hi) in enumerate(self.z_eig_slices):
            z_eig_masks[mask_idx, z_lo:z_hi] = True
        self.register_buffer("_z_eig_masks", z_eig_masks, persistent=False)

        self.negsamp_pool_size = int(cfg.negsamp_pool_size)
        self.negsamp_grid_expand_ratio = float(cfg.negsamp_grid_expand_ratio)
        self.negsamp_refresh_interval = int(cfg.negsamp_refresh_interval)
        self.negsamp_mode = cfg.negsamp_mode
        self.negsamp_ritz_percentile = float(cfg.negsamp_ritz_percentile)
        self.log_gradnorm = bool(cfg.log_gradnorm)

        self.pbar = None
        self._optimizer = None
        self._step = 0
        self._stage = 1
        self._negsamp_pool = None
        self._X = None

    def forward(self, x: torch.Tensor | tuple | list) -> torch.Tensor:
        if isinstance(x, (list, tuple)):
            x = x[0]
        return self.mspace_ae.encoder(x)

    def _log_gradnorm(self, loss: torch.Tensor, key: str) -> None:
        if not self.log_gradnorm:
            return
        params = list(self.mspace_ae.parameters())
        saved_grads = [None if p.grad is None else p.grad.detach().clone() for p in params]
        self._optimizer.zero_grad()
        loss.backward(retain_graph=True)
        total = torch.tensor(0.0, device=loss.device)
        for param in params:
            if param.grad is not None:
                total += param.grad.detach().square().sum()
        self._optimizer.zero_grad()
        for param, grad in zip(params, saved_grads):
            if grad is not None:
                param.grad = grad
        self.loss_history[key].append(total.sqrt().item())

    def _flag_latent(self, z: torch.Tensor) -> torch.Tensor:
        """Select the latent coordinate used to build the Z affinity."""
        if self.flag_use_decoder_input:
            return self.mspace_ae.decoder_input(z)
        return z

    def _z_flag_prediction(
        self,
        W_z: torch.Tensor,
        projector_idx: int,
    ) -> torch.Tensor:
        """Convert a Z affinity to the configured flag-loss representation.

        ``z_affinity`` retains the old centered, diagonal-free, unit-Frobenius
        comparison because it matches an affinity to a projector. ``z_eig``
        instead returns the raw orthogonal projector with its diagonal retained.
        Its rank is configured independently by ``z_eig_slices``.
        """
        if self.flag_loss_type == "z_affinity":
            return projector_match_view(W_z, remove_diagonal=True, eps=1e-8)

        if self.flag_loss_type != "z_eig":
            raise RuntimeError(f"unsupported flag_loss_type={self.flag_loss_type!r}")

        A_z = normalize_affinity(W_z)
        mask = self._z_eig_masks[projector_idx : projector_idx + 1]
        P_z = eigh_outerproduct_batched(
            A_z,
            mask,
            gap_rel_tau=self.z_eig_gap_rel_tau,
            gap_abs_tau=self.z_eig_gap_abs_tau,
        )
        return P_z[:, 0]

    def _batched_projector_matches(
        self,
        x_in: torch.Tensor,
        z: torch.Tensor,
        stage: int,
        x_neg: torch.Tensor | None = None,
        z_neg: torch.Tensor | None = None,
    ) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        active = (0,) if stage == 1 else (0, 1)
        if len(self.projector_slices) != 2:
            raise ValueError(
                "this two-stage schedule requires exactly two projector_slices"
            )

        n = x_in.shape[0]
        if self.subgraph_size > n:
            raise ValueError(f"subgraph_size={self.subgraph_size} exceeds batch size n={n}")
        indices = torch.stack(
            [torch.randperm(n, device=x_in.device)[: self.subgraph_size] for _ in range(self.batch_subgraphs)]
        )

        with torch.no_grad():
            W_x = _build_subgraph_affinity(
                x_in,
                indices,
                sigma=self.sigma_x,
                affinity_fn=self.x_affinity_fn,
                negative_points=x_neg,
            )
            A_x = normalize_affinity(W_x)
            P_x = spectral_projectors(A_x, self.projector_slices)
            if self.flag_loss_type == "z_affinity":
                P_x = projector_match_view(P_x, remove_diagonal=True, eps=1e-8)

        z_flag = self._flag_latent(z)
        z_neg_flag = None if z_neg is None else self._flag_latent(z_neg)

        predictions: list[torch.Tensor] = []
        targets: list[torch.Tensor] = []
        for projector_idx in active:
            z_affinity_fn = l1_affinity if projector_idx == 0 else l2_affinity
            W_z = _build_subgraph_affinity(
                z_flag,
                indices,
                sigma=self.sigma_z,
                affinity_fn=z_affinity_fn,
                negative_points=z_neg_flag,
            )
            predictions.append(self._z_flag_prediction(W_z, projector_idx))
            targets.append(P_x[:, projector_idx])

        return targets, predictions

    def _refresh_negsamp_pool(self, z_batch: torch.Tensor) -> None:
        if self.negsamp_mode == "ritz":
            self._refresh_negsamp_pool_ritz(z_batch)
        elif self.negsamp_mode == "random":
            self._refresh_negsamp_pool_random(z_batch)
        else:
            raise ValueError(
                f"unknown negsamp_mode={self.negsamp_mode!r}; expected 'random' or 'ritz'"
            )

    def _latent_box(self, z_batch: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z_min = z_batch.min(dim=0).values
        z_max = z_batch.max(dim=0).values
        center = 0.5 * (z_min + z_max)
        half_range = 0.5 * (z_max - z_min)
        z_lo = center - half_range * self.negsamp_grid_expand_ratio
        z_hi = center + half_range * self.negsamp_grid_expand_ratio
        return z_lo, z_hi

    def _refresh_negsamp_pool_random(self, z_batch: torch.Tensor) -> None:
        with torch.no_grad():
            z_lo, z_hi = self._latent_box(z_batch)
            z_samp = z_lo + torch.rand(
                self.negsamp_pool_size,
                z_batch.shape[1],
                device=z_batch.device,
                dtype=z_batch.dtype,
            ) * (z_hi - z_lo)
            x_samp = self.mspace_ae.decoder(z_samp)
        self._negsamp_pool = x_samp.detach()

    def _refresh_negsamp_pool_ritz(self, z_batch: torch.Tensor) -> None:
        with torch.no_grad():
            model_dtype = next(self.mspace_ae.parameters()).dtype
            x = self._X.to(model_dtype)
            anchor = self.mspace_ae.decoder(self.mspace_ae.encoder(x)).to(torch.float32)

            z_lo, z_hi = self._latent_box(z_batch)
            n_per_dim = max(1, int(self.negsamp_pool_size ** 0.5))
            if z_batch.shape[1] == 2:
                grid_axis = torch.linspace(0, 1, n_per_dim, device=z_batch.device, dtype=z_batch.dtype)
                g0, g1 = torch.meshgrid(grid_axis, grid_axis, indexing="ij")
                z_unit = torch.stack([g0.flatten(), g1.flatten()], dim=1)
            else:
                n_total = n_per_dim ** z_batch.shape[1]
                z_unit = torch.rand(n_total, z_batch.shape[1], device=z_batch.device, dtype=z_batch.dtype)
            z_grid = z_lo + z_unit * (z_hi - z_lo)
            grid_decoded = self.mspace_ae.decoder(z_grid).to(torch.float32)

            max_eig = max(hi for _, hi in self.projector_slices)
            eigvecs = ritz_extrapolate(
                anchor,
                grid_decoded,
                n_eig=max_eig,
                sigma=self.sigma_x,
                l2_weight=self.x_affinity_w_sq,
            ).detach()

            grid_count, n_modes = eigvecs.shape
            n_select = max(1, int(grid_count * self.negsamp_ritz_percentile))
            abs_eigvecs = eigvecs.abs()
            selected = torch.zeros(grid_count, dtype=torch.bool, device=eigvecs.device)
            for k in range(n_modes):
                _, idx = torch.topk(abs_eigvecs[:, k], n_select, largest=False)
                selected[idx] = True
            neg_pts = grid_decoded[selected]

            if len(neg_pts) >= self.negsamp_pool_size:
                perm = torch.randperm(len(neg_pts), device=x.device)[: self.negsamp_pool_size]
                x_neg = neg_pts[perm].to(model_dtype)
            elif len(neg_pts) > 0:
                perm = torch.randint(0, len(neg_pts), (self.negsamp_pool_size,), device=x.device)
                x_neg = neg_pts[perm].to(model_dtype)
            else:
                perm = torch.randint(0, grid_decoded.shape[0], (self.negsamp_pool_size,), device=x.device)
                x_neg = grid_decoded[perm].to(model_dtype)

        self._negsamp_pool = x_neg.detach()

    def training_step(self, batch: tuple[torch.Tensor, torch.Tensor], stage: int = 1):
        self._stage = stage
        x_in, x_out = batch
        model_dtype = next(self.mspace_ae.parameters()).dtype
        x_in = x_in.to(model_dtype)
        x_out = x_out.to(model_dtype)

        z = self.mspace_ae.encoder(x_in)
        x_pred = self.mspace_ae.decoder(z)

        x_neg = None
        z_neg = None
        if stage == 2:
            if self._negsamp_pool is None:
                raise RuntimeError(
                    "stage2 requires an initialized negative-sample pool"
                )
            neg_idx = torch.randint(0, self._negsamp_pool.shape[0], (self.batch_subgraphs,), device=x_in.device)
            x_neg = self._negsamp_pool[neg_idx].to(model_dtype)
            z_neg = self.mspace_ae.encoder(x_neg)

        total_loss = torch.zeros((), device=x_in.device, dtype=x_in.dtype)

        if self.flag_loss_weight > 0:
            targets, predictions = self._batched_projector_matches(x_in, z, stage, x_neg=x_neg, z_neg=z_neg)
            active = (0,) if stage == 1 else (0, 1)
            flag_losses: list[torch.Tensor] = []
            match_kind = "overlap" if self.flag_loss_type == "z_eig" else "cos"
            for projector_idx, target, prediction in zip(active, targets, predictions):
                lo, hi = self.projector_slices[projector_idx]
                if self.flag_loss_type == "z_eig":
                    x_rank = hi - lo
                    z_lo, z_hi = self.z_eig_slices[projector_idx]
                    z_rank = z_hi - z_lo
                    loss_i = projector_subspace_loss(
                        prediction,
                        target,
                        prediction_rank=z_rank,
                        target_rank=x_rank,
                    )
                    match_i = projector_overlap_score(
                        prediction,
                        target,
                        prediction_rank=z_rank,
                        target_rank=x_rank,
                    )
                else:
                    loss_i = projector_frobenius_loss(prediction, target)
                    match_i = (prediction * target).sum(dim=(-2, -1)).mean()

                self.loss_history[f"loss/flag_band{lo}:{hi}"].append(loss_i.item())
                self.loss_history[f"match/{match_kind}_band{lo}:{hi}"].append(match_i.item())
                flag_losses.append(loss_i)

            nan = float("nan")
            for projector_idx in range(len(self.projector_slices)):
                if projector_idx not in active:
                    lo, hi = self.projector_slices[projector_idx]
                    self.loss_history[f"loss/flag_band{lo}:{hi}"].append(nan)
                    self.loss_history[f"match/{match_kind}_band{lo}:{hi}"].append(nan)

            flag_loss = _mean_active_losses(flag_losses)
            weighted_flag = flag_loss * self.flag_loss_weight
            total_loss = total_loss + weighted_flag
            self.loss_history["loss/flag"].append(flag_loss.item())
            self._log_gradnorm(weighted_flag, "grad/flag")

        if self.recon_loss_weight > 0:
            raw_recon = F.mse_loss(x_out, x_pred)
            self.loss_history["loss/recon"].append(raw_recon.item())
            recon_loss = raw_recon * self.recon_loss_weight
            total_loss = total_loss + recon_loss
            self._log_gradnorm(recon_loss, "grad/recon")

        self.loss_history["loss/total"].append(total_loss.item())

        self._optimizer.zero_grad()
        total_loss.backward()
        if self.grad_clip > 0:
            preclip = torch.nn.utils.clip_grad_norm_(self.mspace_ae.parameters(), self.grad_clip)
            preclip_value = float(preclip.detach().cpu())
            self.loss_history["grad/preclip"].append(preclip_value)
            self.loss_history["grad/clipped"].append(float(preclip_value > self.grad_clip))
        self._optimizer.step()

        self._step += 1
        if self.pbar:
            self.pbar.update(1)
            if self._step >= self.total_steps:
                self.pbar.close()

        stage2_local_step = self._step - self.stage1_steps
        if (
            stage == 2
            and stage2_local_step > 0
            and stage2_local_step % self.negsamp_refresh_interval == 0
        ):
            self._refresh_negsamp_pool(z.detach())

        return total_loss

    def configure_optimizers(self):
        params = [p for p in self.mspace_ae.parameters() if p.requires_grad]
        kwargs = dict(lr=self.lr, weight_decay=self.weight_decay)
        name = self.optimizer_name.lower().strip()
        if name == "adamw":
            return torch.optim.AdamW(params, **kwargs)
        if name == "nadam":
            return torch.optim.NAdam(params, **kwargs)
        if name == "sgd":
            return torch.optim.SGD(params, **kwargs)
        raise ValueError(
            f"unsupported optimizer {self.optimizer_name!r}; expected adamw, nadam, or sgd"
        )


def _validate_config(cfg: MspaceTrainConfig) -> None:
    if len(cfg.projector_slices) != 2:
        raise ValueError("projector_slices must contain exactly two cumulative slices")
    first, second = cfg.projector_slices
    if first[1] >= second[1]:
        raise ValueError("the second cumulative projector must extend beyond the first")
    max_hi = max(hi for _, hi in cfg.projector_slices)
    if max_hi > cfg.subgraph_size:
        raise ValueError(f"largest projector endpoint {max_hi} exceeds subgraph_size={cfg.subgraph_size}")
    if cfg.subgraph_size > cfg.batch_size:
        raise ValueError(f"subgraph_size={cfg.subgraph_size} exceeds batch_size={cfg.batch_size}")
    if not 0.0 <= cfg.x_affinity_w_sq <= 1.0:
        raise ValueError("x_affinity_w_sq must be in [0,1]")

    flag_loss_type = cfg.flag_loss_type.strip().lower()
    if flag_loss_type not in {"z_affinity", "z_eig"}:
        raise ValueError(
            "flag_loss_type must be 'z_affinity' or 'z_eig', "
            f"got {cfg.flag_loss_type!r}"
        )

    z_eig_slices = (
        cfg.projector_slices if cfg.z_eig_slices is None else cfg.z_eig_slices
    )
    if len(z_eig_slices) != len(cfg.projector_slices):
        raise ValueError(
            "z_eig_slices must have one slice for each projector_slices entry"
        )
    for projector_idx, ((x_lo, x_hi), (z_lo, z_hi)) in enumerate(
        zip(cfg.projector_slices, z_eig_slices)
    ):
        x_lo, x_hi = int(x_lo), int(x_hi)
        z_lo, z_hi = int(z_lo), int(z_hi)
        if x_lo < 0 or x_hi <= x_lo or x_hi > cfg.subgraph_size:
            raise ValueError(
                f"invalid projector_slices[{projector_idx}]={(x_lo, x_hi)} for "
                f"subgraph_size={cfg.subgraph_size}"
            )
        if z_lo < 0 or z_hi <= z_lo or z_hi > cfg.subgraph_size:
            raise ValueError(
                f"invalid z_eig_slices[{projector_idx}]={(z_lo, z_hi)} for "
                f"subgraph_size={cfg.subgraph_size}"
            )
    if not isfinite(float(cfg.z_eig_gap_rel_tau)) or cfg.z_eig_gap_rel_tau < 0:
        raise ValueError("z_eig_gap_rel_tau must be finite and non-negative")
    if not isfinite(float(cfg.z_eig_gap_abs_tau)) or cfg.z_eig_gap_abs_tau < 0:
        raise ValueError("z_eig_gap_abs_tau must be finite and non-negative")

    if cfg.total_steps <= 0:
        raise ValueError("total_steps must be positive")
    if not 0.0 < cfg.stage1_ratio < 1.0:
        raise ValueError("stage1_ratio must be in (0,1)")
    if cfg.negsamp_refresh_interval <= 0:
        raise ValueError("negsamp_refresh_interval must be positive")
    if not 0.0 <= cfg.ema_decay < 1.0:
        raise ValueError("ema_decay must be in [0,1)")

def train_mspace_model(
    X: torch.Tensor,
    cfg: MspaceTrainConfig | None = None,
    stage1_callback=None,
    **overrides,
):
    """Train an M-space autoencoder on features ``X``.

    Training runs ``total_steps`` steps in two stages. Stage 1 matches the
    first eigenvectors of ``X`` and ``z`` on random subgraphs. Stage 2 also
    matches the finer eigenvectors and adds, to every subgraph, one point
    decoded from an empty part of ``z`` (a negative sample).

    Args:
        X (torch.Tensor): ``(N, D)`` features. They are both encoded and
            reconstructed.
        cfg (MspaceTrainConfig, optional): training settings,
            ``MspaceTrainConfig()`` by default.
        stage1_callback (callable, optional): ``f(autoencoder, loss_history)``,
            called once when stage 2 starts.
        **overrides (Any): fields of :class:`MspaceTrainConfig` to change,
            for example ``z_dim=3`` or ``total_steps=2000``.

    Returns:
        MspaceAutoEncoder: the trained autoencoder in eval mode, on the
            training device. ``model.encoder(X)`` gives the ``(N, z_dim)``
            coordinates and ``model.decoder(z)`` maps coordinates back to
            features. With ``return_loss=True``, returns
            ``(model, loss_history)``.
    """
    cfg = cfg or MspaceTrainConfig()
    if overrides:
        cfg = replace(cfg, **overrides)
    _validate_config(cfg)

    device = auto_device(X.device)
    X = X.to(device=device)

    in_dim = out_dim = X.shape[1]
    x_affinity_fn = make_affinity_fn(cfg.x_affinity_w_sq)
    sigma_x = find_affinity_sigma(
        X.to(torch.float32),
        target_degree=cfg.sigma_degree,
        affinity_fn=x_affinity_fn,
    )

    model = TrainEncoder(in_dim, out_dim, sigma_x, cfg)
    model.to(device)
    model._X = X
    model._optimizer = model.configure_optimizers()

    total_steps = model.total_steps
    if cfg.progress_bar:
        model.pbar = tqdm(total=total_steps, desc="[M-space mkix]")
    model.train()

    ema_sd = _init_ema_state_dict(model.mspace_ae)
    best_loss = float("inf")
    best_ema_sd = None
    interval = int(cfg.best_ckpt_interval)
    stage1_callback_called = False
    stage2_start = model.stage1_steps

    while model._step < total_steps:
        stage = 1 if model._step < stage2_start else 2

        if stage == 2 and not stage1_callback_called:
            if stage1_callback is not None:
                stage1_callback(model.mspace_ae, model.loss_history)
            stage1_callback_called = True
            model_dtype = next(model.mspace_ae.parameters()).dtype
            with torch.no_grad():
                idx0 = torch.randint(0, X.shape[0], (cfg.batch_size,), device=device)
                z0 = model.mspace_ae.encoder(X[idx0].to(model_dtype))
            model._refresh_negsamp_pool(z0)

        idx = torch.randint(0, X.shape[0], (cfg.batch_size,), device=device)
        previous_step = model._step
        model.training_step((X[idx], X[idx]), stage=stage)

        if model._step > previous_step:
            _update_ema_state_dict(ema_sd, model.mspace_ae, cfg.ema_decay)

        if (
            stage == 2
            and interval > 0
            and model._step > previous_step
            and model._step % interval == 0
        ):
            recent = model.loss_history["loss/recon"][-interval:]
            avg_loss = sum(recent) / len(recent)
            if avg_loss < best_loss:
                best_loss = avg_loss
                best_ema_sd = _clone_state_dict_to_cpu(ema_sd)

    selected_ema_sd = (
        best_ema_sd
        if best_ema_sd is not None
        else _clone_state_dict_to_cpu(ema_sd)
    )
    model.mspace_ae.load_state_dict(selected_ema_sd)
    _recalibrate_batchnorm(model.mspace_ae, X, cfg.batch_size)

    model._optimizer = None
    model.eval()

    if cfg.return_loss:
        return model.mspace_ae, model.loss_history
    return model.mspace_ae
