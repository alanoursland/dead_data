"""Row-vs-column collapse diagnostics for thresholded neural layers."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Deque, Dict, Optional, Tuple, Union

import torch
from torch import Tensor


@dataclass
class ActivationAudit:
    """Batch-level row (Dead Data) vs. column (Dead Neuron) collapse diagnostics."""

    dead_neuron_mask: Tensor
    dead_data_mask: Tensor
    nearest_facet_margin: Tensor
    nearest_facet_idx: Tensor
    l0_per_sample: Tensor
    dead_neuron_frac: float
    dead_data_frac: float
    mean_l0: float
    dead_loss_share: Optional[float] = None
    dead_mean_loss: Optional[float] = None
    alive_mean_loss: Optional[float] = None
    dead_vs_alive_mse_ratio: Optional[float] = None


def _effective_preactivations(
    Z: Tensor, threshold: Union[float, Tensor] = 0.0
) -> Tensor:
    """Flatten leading batch/sequence axes into (N, K) and subtract optional firing threshold."""
    if Z.ndim < 2:
        raise ValueError(f"Expected Z with shape (..., K) and ndim >= 2, got {tuple(Z.shape)}")
    Z_2d = Z.reshape(-1, Z.shape[-1])
    if isinstance(threshold, Tensor):
        return Z_2d - threshold
    if threshold != 0.0:
        return Z_2d - float(threshold)
    return Z_2d


@torch.no_grad()
def audit_dead_data(
    Z: Tensor,
    per_sample_loss: Optional[Tensor] = None,
    threshold: Union[float, Tensor] = 0.0,
) -> ActivationAudit:
    """Compute column (Dead Neuron) and row (Dead Data) collapse statistics from pre-activations Z.

    Args:
        Z: Pre-activation tensor of shape ``(B, K)`` or ``(..., K)``.
        per_sample_loss: Optional per-row task/reconstruction loss of shape ``(B,)`` or ``(...)``.
        threshold: Firing threshold (``0.0`` for ``ReLU``, ``theta`` for ``JumpReLU``,
            or batch gate threshold for ``BatchTopK``).

    Returns:
        :class:`ActivationAudit` containing masks, margins, L0 statistics, and dead-loss shares.
    """
    Z_eff = _effective_preactivations(Z.detach(), threshold=threshold)
    n_samples, _ = Z_eff.shape

    col_max = Z_eff.max(dim=0).values
    row_max_res = Z_eff.max(dim=-1)
    row_max = row_max_res.values
    row_argmax = row_max_res.indices

    dead_neuron_mask = col_max <= 0.0
    dead_data_mask = row_max <= 0.0
    active_entries = Z_eff > 0.0
    l0_per_sample = active_entries.sum(dim=-1)

    dead_neuron_frac = float(dead_neuron_mask.to(torch.float64).mean().item())
    dead_data_frac = float(dead_data_mask.to(torch.float64).mean().item())
    mean_l0 = float(l0_per_sample.to(torch.float64).mean().item())

    dead_loss_share: Optional[float] = None
    dead_mean_loss: Optional[float] = None
    alive_mean_loss: Optional[float] = None
    dead_vs_alive_mse_ratio: Optional[float] = None

    if per_sample_loss is not None:
        losses = per_sample_loss.detach().reshape(-1).to(torch.float64)
        if losses.numel() != n_samples:
            raise ValueError(
                f"per_sample_loss has {losses.numel()} elements, expected {n_samples}"
            )
        total_loss = float(losses.sum().item())
        n_dead = int(dead_data_mask.sum().item())
        n_alive = n_samples - n_dead

        dead_loss_sum = float(losses[dead_data_mask].sum().item()) if n_dead > 0 else 0.0
        dead_loss_share = dead_loss_sum / total_loss if total_loss > 0.0 else 0.0
        dead_mean_loss = dead_loss_sum / n_dead if n_dead > 0 else 0.0
        alive_mean_loss = (
            float(losses[~dead_data_mask].mean().item()) if n_alive > 0 else 0.0
        )
        if n_dead > 0 and n_alive > 0 and alive_mean_loss > 0.0:
            dead_vs_alive_mse_ratio = dead_mean_loss / alive_mean_loss
        else:
            dead_vs_alive_mse_ratio = 0.0

    return ActivationAudit(
        dead_neuron_mask=dead_neuron_mask,
        dead_data_mask=dead_data_mask,
        nearest_facet_margin=row_max,
        nearest_facet_idx=row_argmax,
        l0_per_sample=l0_per_sample,
        dead_neuron_frac=dead_neuron_frac,
        dead_data_frac=dead_data_frac,
        mean_l0=mean_l0,
        dead_loss_share=dead_loss_share,
        dead_mean_loss=dead_mean_loss,
        alive_mean_loss=alive_mean_loss,
        dead_vs_alive_mse_ratio=dead_vs_alive_mse_ratio,
    )


class RollingActivationTracker:
    """Streaming rolling-window tracker comparing windowed Dead Latents vs. Dead Data."""

    def __init__(self, num_latents: int, window_tokens: int = 10_000) -> None:
        if num_latents <= 0:
            raise ValueError("num_latents must be positive")
        if window_tokens <= 0:
            raise ValueError("window_tokens must be positive")
        self.num_latents = num_latents
        self.window_tokens = window_tokens
        self._batches: Deque[Tuple[int, Tensor, int, float, float, float]] = deque()
        self._total_tokens: int = 0
        self._col_fire_counts = torch.zeros(num_latents, dtype=torch.int64)
        self._dead_tokens: int = 0
        self._l0_sum: float = 0.0
        self._loss_sum: float = 0.0
        self._dead_loss_sum: float = 0.0

    @torch.no_grad()
    def update(
        self,
        Z: Tensor,
        per_sample_loss: Optional[Tensor] = None,
        threshold: Union[float, Tensor] = 0.0,
    ) -> Dict[str, float]:
        """Ingest a batch of pre-activations and return updated rolling-window metrics."""
        Z_eff = _effective_preactivations(Z.detach(), threshold=threshold)
        if Z_eff.shape[-1] != self.num_latents:
            raise ValueError(
                f"Expected {self.num_latents} latents, got {Z_eff.shape[-1]}"
            )
        batch_tokens = int(Z_eff.shape[0])
        active = Z_eff > 0.0
        col_fires = active.sum(dim=0).to(dtype=torch.int64, device="cpu")
        row_l0 = active.sum(dim=-1)
        dead_mask = row_l0 == 0
        batch_dead = int(dead_mask.sum().item())
        batch_l0_sum = float(row_l0.to(torch.float64).sum().item())

        if per_sample_loss is not None:
            losses = per_sample_loss.detach().reshape(-1).to(torch.float64)
            batch_loss_sum = float(losses.sum().item())
            batch_dead_loss = (
                float(losses[dead_mask].sum().item()) if batch_dead > 0 else 0.0
            )
        else:
            batch_loss_sum = 0.0
            batch_dead_loss = 0.0

        self._batches.append(
            (
                batch_tokens,
                col_fires,
                batch_dead,
                batch_l0_sum,
                batch_loss_sum,
                batch_dead_loss,
            )
        )
        self._total_tokens += batch_tokens
        self._col_fire_counts += col_fires
        self._dead_tokens += batch_dead
        self._l0_sum += batch_l0_sum
        self._loss_sum += batch_loss_sum
        self._dead_loss_sum += batch_dead_loss

        while len(self._batches) > 1 and (
            self._total_tokens - self._batches[0][0] >= self.window_tokens
        ):
            old_tok, old_col, old_dead, old_l0, old_loss, old_dloss = (
                self._batches.popleft()
            )
            self._total_tokens -= old_tok
            self._col_fire_counts -= old_col
            self._dead_tokens -= old_dead
            self._l0_sum -= old_l0
            self._loss_sum -= old_loss
            self._dead_loss_sum -= old_dloss

        return self.summary()

    def summary(self) -> Dict[str, float]:
        """Return rolling-window Dead Latent fraction, Dead Token fraction, mean L0, and loss share."""
        if self._total_tokens == 0:
            return {
                "window_tokens": 0.0,
                "dead_latent_frac": 1.0,
                "dead_data_frac": 0.0,
                "mean_l0": 0.0,
                "dead_loss_share": 0.0,
            }
        dead_latents = float((self._col_fire_counts == 0).to(torch.float64).mean().item())
        return {
            "window_tokens": float(self._total_tokens),
            "dead_latent_frac": dead_latents,
            "dead_data_frac": self._dead_tokens / self._total_tokens,
            "mean_l0": self._l0_sum / self._total_tokens,
            "dead_loss_share": (
                self._dead_loss_sum / self._loss_sum if self._loss_sum > 0.0 else 0.0
            ),
        }
