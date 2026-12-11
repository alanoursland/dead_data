"""1-line Dead-Row Hinge rescue (Data-Side Ghost Grads) and hybrid column-to-row repivoting."""

from __future__ import annotations

from typing import Optional, Union

import torch
from torch import Tensor


def dead_row_hinge_loss(
    Z: Tensor,
    per_sample_loss: Optional[Tensor] = None,
    eps: float = 1e-3,
    normalize_loss: bool = True,
    threshold: Union[float, Tensor] = 0.0,
) -> Tensor:
    """Data-side Ghost Grads: pull the single nearest facet of P_dead toward stranded dead rows.

    For each sample ``i`` with ``max_k (Z_{ik} - threshold_k) <= 0``, applies a loss-weighted
    hinge pull ``w_i * (eps - max_k (Z_{ik} - threshold_k))`` to the single nearest hyperplane
    ``k* = argmax_k (Z_{ik} - threshold_k)``, while contributing exact ``0`` value and exact
    ``0`` gradient on every active row (``max_k (Z_{ik} - threshold_k) > 0``).

    Args:
        Z: Pre-activation tensor of shape ``(B, K)`` or ``(..., K)``.
        per_sample_loss: Optional per-sample task loss of shape ``(B,)`` or ``(...)``.
            Defaults to uniform unit weights if ``None``.
        eps: Positive target margin ``> 0`` past the firing boundary.
        normalize_loss: If ``True``, normalizes detached ``per_sample_loss`` by its batch mean
            so the rescue scale is invariant to overall loss units.
        threshold: Firing threshold (``0.0`` for ``ReLU``; detached ``theta`` for ``JumpReLU``
            or detached batch gate for ``BatchTopK``).

    Returns:
        Scalar rescue loss tensor differentiable with respect to ``Z``.
    """
    if Z.ndim < 2:
        raise ValueError(f"Expected Z with shape (..., K) and ndim >= 2, got {tuple(Z.shape)}")
    Z_2d = Z.reshape(-1, Z.shape[-1])
    if isinstance(threshold, Tensor):
        Z_eff = Z_2d - threshold.detach()
    elif threshold != 0.0:
        Z_eff = Z_2d - float(threshold)
    else:
        Z_eff = Z_2d

    max_z = Z_eff.max(dim=-1).values                  # (N,)
    dead_mask = max_z <= 0.0                          # (N,) bool

    if per_sample_loss is None:
        weights = torch.ones_like(max_z)
    else:
        weights = per_sample_loss.detach().reshape(-1).to(dtype=Z.dtype)
        if weights.numel() != max_z.numel():
            raise ValueError(
                f"per_sample_loss has {weights.numel()} elements, expected {max_z.numel()}"
            )
        if normalize_loss:
            weights = weights / (weights.mean() + 1e-8)

    return (dead_mask.to(Z.dtype) * weights * (eps - max_z)).mean()


@torch.no_grad()
def repivot_dead_columns_to_dead_rows(
    W_enc: Tensor,
    b_enc: Tensor,
    X_dead: Tensor,
    losses_dead: Tensor,
    dead_col_indices: Optional[Tensor] = None,
    W_dec: Optional[Tensor] = None,
    eps: float = 1e-3,
) -> int:
    """Re-center dead columns directly onto the highest-loss dead rows.

    Expects ``W_enc`` of shape ``(K, D)`` (such as ``nn.Linear(D, K).weight``),
    ``b_enc`` of shape ``(K,)``, ``X_dead`` of shape ``(M, D)``, and ``losses_dead`` of
    shape ``(M,)``. If ``W_dec`` is provided, supports either ``(D, K)`` (``nn.Linear(K, D).weight``)
    or ``(K, D)`` layout automatically.

    Returns:
        Number of columns repivoted.
    """
    if X_dead.numel() == 0 or losses_dead.numel() == 0:
        return 0
    K, D = W_enc.shape
    if dead_col_indices is None:
        dead_cols = torch.arange(K, device=W_enc.device)
    else:
        dead_cols = dead_col_indices.reshape(-1).to(device=W_enc.device, dtype=torch.long)

    if dead_cols.numel() == 0:
        return 0

    m_dead = X_dead.shape[0]
    n_pivot = min(int(dead_cols.numel()), int(m_dead))
    top_row_idx = torch.argsort(losses_dead.reshape(-1), descending=True)[:n_pivot]
    chosen_cols = dead_cols[:n_pivot]

    pivots = X_dead[top_row_idx]  # (n_pivot, D)
    norms = pivots.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    unit_dirs = pivots / norms    # (n_pivot, D)

    W_enc[chosen_cols] = unit_dirs
    # Set b_k = -w_k^T x_i + eps so w_k^T x_i + b_k == +eps > 0 immediately
    proj = (unit_dirs * pivots).sum(dim=-1)
    b_enc[chosen_cols] = -proj + eps

    if W_dec is not None:
        if W_dec.shape == (D, K):
            W_dec[:, chosen_cols] = unit_dirs.T
        elif W_dec.shape == (K, D):
            W_dec[chosen_cols] = unit_dirs
        else:
            raise ValueError(
                f"W_dec shape {tuple(W_dec.shape)} does not match (D, K)=({D}, {K}) or (K, D)=({K}, {D})"
            )

    return n_pivot
