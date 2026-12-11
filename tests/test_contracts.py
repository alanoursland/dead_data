"""Float64 autograd and geometric contract tests for dead_data."""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn.functional as F

from dead_data import (
    RollingActivationTracker,
    audit_dead_data,
    dead_row_hinge_loss,
    repivot_dead_columns_to_dead_rows,
)


def test_row_column_transpose_duality_and_independence_witness() -> None:
    """Verify exact matrix-transpose duality and 0% Dead Neurons with M Dead Data rows."""
    torch.manual_seed(0)
    K, M = 8, 5
    tau = 0.25

    W = torch.eye(K, dtype=torch.float64)
    b = torch.full((K,), -tau, dtype=torch.float64)

    # K unit-sphere active cluster points (e_k) + M unit-sphere dead tail points (-e_0)
    X_active = torch.eye(K, dtype=torch.float64)
    e0 = torch.zeros(K, dtype=torch.float64)
    e0[0] = 1.0
    X_dead = -e0.unsqueeze(0).repeat(M, 1)
    X = torch.cat([X_active, X_dead], dim=0)  # (K + M, K)

    Z = X @ W.T + b  # (K + M, K)
    losses = torch.cat(
        [
            torch.full((K,), 0.1, dtype=torch.float64),
            torch.full((M,), 10.0, dtype=torch.float64),
        ]
    )

    audit = audit_dead_data(Z, per_sample_loss=losses)
    assert audit.dead_neuron_frac == 0.0
    assert not bool(audit.dead_neuron_mask.any())
    assert int(audit.dead_data_mask.sum().item()) == M
    assert math.isclose(audit.dead_data_frac, M / (K + M), rel_tol=0.0, abs_tol=1e-15)
    assert audit.dead_vs_alive_mse_ratio is not None
    assert math.isclose(audit.dead_vs_alive_mse_ratio, 100.0, rel_tol=0.0, abs_tol=1e-12)

    # Exact transpose duality: DeadSample(Z) == DeadNeuron(Z.T)
    audit_T = audit_dead_data(Z.T)
    assert torch.equal(audit.dead_data_mask, audit_T.dead_neuron_mask)
    assert torch.equal(audit.dead_neuron_mask, audit_T.dead_data_mask)


def test_exact_zero_gradient_in_relu_and_jumprelu_sae_interior() -> None:
    """Theorem 2a: Interior points of P_dead transmit exact 0.0 gradient to W_enc, b_enc, W_dec."""
    torch.manual_seed(42)
    B, D, K = 6, 16, 32
    X = torch.randn(B, D, dtype=torch.float64)
    X = X / X.norm(dim=-1, keepdim=True)

    W_enc = torch.randn(K, D, dtype=torch.float64)
    W_enc = (W_enc / W_enc.norm(dim=-1, keepdim=True)).detach().requires_grad_(True)
    # Bias strictly below -1 guarantees w_k^T x_i + b_k < 0 everywhere on S^{D-1}
    b_enc = torch.full((K,), -1.25, dtype=torch.float64, requires_grad=True)
    W_dec = torch.randn(D, K, dtype=torch.float64, requires_grad=True)
    b_dec = torch.randn(D, dtype=torch.float64, requires_grad=True)

    # 1. ReLU SAE
    Z = F.linear(X, W_enc, b_enc)
    assert bool((Z < 0.0).all()), "All samples must lie strictly inside int(P_dead)"
    acts = F.relu(Z)
    X_hat = F.linear(acts, W_dec, b_dec)
    assert torch.equal(X_hat, b_dec.unsqueeze(0).expand_as(X))

    per_sample_mse = ((X_hat - X) ** 2).sum(dim=-1)
    assert bool((per_sample_mse > 0.1).all())
    loss = per_sample_mse.mean()
    loss.backward()

    assert W_enc.grad is not None and float(W_enc.grad.abs().max().item()) == 0.0
    assert b_enc.grad is not None and float(b_enc.grad.abs().max().item()) == 0.0
    assert W_dec.grad is not None and float(W_dec.grad.abs().max().item()) == 0.0
    # Static bias b_dec DOES receive gradient while features remain completely blind
    assert b_dec.grad is not None and float(b_dec.grad.abs().max().item()) > 0.0

    # 2. JumpReLU SAE with positive thresholds theta >= 0 (STE gating)
    W_enc.grad = None
    b_enc.grad = None
    W_dec.grad = None
    theta = torch.full((K,), 0.3, dtype=torch.float64)
    Z2 = F.linear(X, W_enc, b_enc)
    jump_acts = Z2 * (Z2 > theta).to(torch.float64)
    X_hat2 = F.linear(jump_acts, W_dec, b_dec)
    loss2 = ((X_hat2 - X) ** 2).sum(dim=-1).mean()
    loss2.backward()

    assert W_enc.grad is not None and float(W_enc.grad.abs().max().item()) == 0.0
    assert b_enc.grad is not None and float(b_enc.grad.abs().max().item()) == 0.0
    assert W_dec.grad is not None and float(W_dec.grad.abs().max().item()) == 0.0


def test_residual_ffn_layer_local_identity_and_zero_grad() -> None:
    """Theorem 2b: Residual FFN collapses to exact identity and receives 0.0 local gradient."""
    torch.manual_seed(7)
    B, D, K = 4, 12, 24
    X = torch.randn(B, D, dtype=torch.float64)
    X = X / X.norm(dim=-1, keepdim=True)

    W1 = (torch.randn(K, D, dtype=torch.float64) * 0.2).detach().requires_grad_(True)
    b1 = torch.full((K,), -2.0, dtype=torch.float64, requires_grad=True)
    W2 = torch.randn(D, K, dtype=torch.float64, requires_grad=True)
    W_head = torch.randn(5, D, dtype=torch.float64, requires_grad=True)

    Z = F.linear(X, W1, b1)
    assert bool((Z < 0.0).all())
    Y_block = X + F.linear(F.relu(Z), W2)
    assert torch.equal(Y_block, X)

    logits = F.linear(Y_block, W_head)
    targets = torch.tensor([0, 1, 2, 3], dtype=torch.long)
    loss = F.cross_entropy(logits, targets)
    loss.backward()

    assert W1.grad is not None and float(W1.grad.abs().max().item()) == 0.0
    assert b1.grad is not None and float(b1.grad.abs().max().item()) == 0.0
    assert W2.grad is not None and float(W2.grad.abs().max().item()) == 0.0
    assert W_head.grad is not None and float(W_head.grad.abs().max().item()) > 0.0


def test_dead_row_hinge_exact_zero_interference_on_alive_rows() -> None:
    """Theorem 3b-i: Adding dead_row_hinge_loss produces exact 0.0 gradient difference on alive rows."""
    torch.manual_seed(123)
    B, D, K = 16, 10, 20
    X = torch.randn(B, D, dtype=torch.float64)
    W0 = torch.randn(K, D, dtype=torch.float64)
    b0 = torch.full((K,), 0.5, dtype=torch.float64)  # Ensures every row has max_k Z_{ik} > 0
    W_dec0 = torch.randn(D, K, dtype=torch.float64)

    # Baseline task loss only
    W1 = W0.clone().requires_grad_(True)
    b1 = b0.clone().requires_grad_(True)
    Wd1 = W_dec0.clone().requires_grad_(True)
    Z1 = F.linear(X, W1, b1)
    assert bool((Z1.max(dim=-1).values > 0.0).all()), "All rows must be alive"
    err1 = ((F.linear(F.relu(Z1), Wd1) - X) ** 2).sum(dim=-1)
    err1.mean().backward()

    # Baseline + Dead-Row Hinge
    W2 = W0.clone().requires_grad_(True)
    b2 = b0.clone().requires_grad_(True)
    Wd2 = W_dec0.clone().requires_grad_(True)
    Z2 = F.linear(X, W2, b2)
    err2 = ((F.linear(F.relu(Z2), Wd2) - X) ** 2).sum(dim=-1)
    rescue = dead_row_hinge_loss(Z2, err2, eps=1e-3, normalize_loss=True)
    assert float(rescue.item()) == 0.0
    (err2.mean() + rescue).backward()

    assert W1.grad is not None and W2.grad is not None
    assert b1.grad is not None and b2.grad is not None
    assert Wd1.grad is not None and Wd2.grad is not None
    assert float((W1.grad - W2.grad).abs().max().item()) == 0.0
    assert float((b1.grad - b2.grad).abs().max().item()) == 0.0
    assert float((Wd1.grad - Wd2.grad).abs().max().item()) == 0.0


@pytest.mark.parametrize("normalize_loss", [False, True])
def test_exact_one_step_margin_gain_float64(normalize_loss: bool) -> None:
    """Theorem 3b-ii: 1-step margin gain matches eta * c_i * (||x_i||^2 + 1) / B to < 1e-12."""
    torch.manual_seed(999)
    B, D, K = 5, 8, 12
    eta = 0.05
    eps = 1e-3

    # Construct B samples: row 0 is dead with unique nearest facet k*, rows 1..B-1 are alive
    X = torch.randn(B, D, dtype=torch.float64)
    W = torch.randn(K, D, dtype=torch.float64) * 0.1
    b = torch.zeros(K, dtype=torch.float64)

    # Force row 0 into int(P_dead) with unique nearest facet k_star = 3
    k_star = 3
    z0_vals = torch.linspace(-0.8, -0.2, K, dtype=torch.float64)
    z0_vals[k_star] = -0.05  # unique maximum, still < 0
    # Adjust b so that W @ X[0] + b == z0_vals, and set X[1:] so max_k Z[i, k] > 0.5
    b = z0_vals - (W @ X[0])
    for i in range(1, B):
        k_alive = i % K
        # Shift X[i] along W[k_alive] so W[k_alive]^T X[i] + b[k_alive] > 0.5
        w_dir = W[k_alive] / W[k_alive].norm()
        X[i] = X[i] + (2.0 / W[k_alive].norm()) * w_dir

    W_param = W.clone().detach().requires_grad_(True)
    b_param = b.clone().detach().requires_grad_(True)

    Z_before = F.linear(X, W_param, b_param)
    assert float(Z_before[0].max().item()) < 0.0
    assert int(Z_before[0].argmax().item()) == k_star
    assert bool((Z_before[1:].max(dim=-1).values > 0.0).all())

    raw_losses = torch.tensor([2.5, 1.0, 0.7, 1.3, 0.5], dtype=torch.float64)
    rescue = dead_row_hinge_loss(
        Z_before, raw_losses, eps=eps, normalize_loss=normalize_loss
    )
    rescue.backward()

    assert W_param.grad is not None and b_param.grad is not None
    with torch.no_grad():
        W_next = W_param - eta * W_param.grad
        b_next = b_param - eta * b_param.grad
        Z_after = F.linear(X, W_next, b_next)

    if normalize_loss:
        c_0 = float((raw_losses[0] / (raw_losses.mean() + 1e-8)).item())
    else:
        c_0 = float(raw_losses[0].item())

    expected_gain = eta * c_0 * (float((X[0] ** 2).sum().item()) + 1.0) / B
    actual_gain = float((Z_after[0, k_star] - Z_before[0, k_star]).item())
    assert abs(actual_gain - expected_gain) < 1e-12

    # Non-winning facets k != k_star must be completely unperturbed on dead sample 0
    other_mask = torch.ones(K, dtype=torch.bool)
    other_mask[k_star] = False
    max_other_diff = float((Z_after[0, other_mask] - Z_before[0, other_mask]).abs().max().item())
    assert max_other_diff == 0.0


def test_repivot_and_rolling_tracker() -> None:
    """Verify hybrid repivoting and rolling-window column-vs-row death tracking."""
    torch.manual_seed(314)
    D, K = 6, 4
    W_enc = torch.eye(K, D, dtype=torch.float64)
    b_enc = torch.full((K,), -0.5, dtype=torch.float64)
    W_dec = torch.zeros(D, K, dtype=torch.float64)

    X_dead = torch.tensor(
        [
            [-1.0, -2.0, 0.0, 0.0, 0.5, -0.5],
            [-3.0, 0.0, -1.0, 0.0, 0.0, 1.0],
        ],
        dtype=torch.float64,
    )
    losses_dead = torch.tensor([1.2, 9.8], dtype=torch.float64)
    dead_cols = torch.tensor([2], dtype=torch.long)

    eps = 1e-3
    n_pivoted = repivot_dead_columns_to_dead_rows(
        W_enc, b_enc, X_dead, losses_dead, dead_col_indices=dead_cols, W_dec=W_dec, eps=eps
    )
    assert n_pivoted == 1
    Z_new = F.linear(X_dead, W_enc, b_enc)
    # Highest-loss dead row (index 1) should now fire column 2 at exact +eps
    assert abs(float(Z_new[1, 2].item()) - eps) < 1e-12

    # RollingActivationTracker window eviction check
    tracker = RollingActivationTracker(num_latents=K, window_tokens=10)
    # Batch 1 (6 rows): all 4 columns fire on first 4 rows, last 2 rows dead
    Z_b1 = torch.cat(
        [torch.eye(K, dtype=torch.float64), torch.full((2, K), -1.0, dtype=torch.float64)],
        dim=0,
    )
    s1 = tracker.update(Z_b1, per_sample_loss=torch.ones(6, dtype=torch.float64))
    assert s1["dead_latent_frac"] == 0.0
    assert math.isclose(s1["dead_data_frac"], 2.0 / 6.0, abs_tol=1e-12)

    # Batch 2 (10 rows): only column 0 fires on 5 rows, 5 rows dead -> evicts Batch 1
    Z_b2 = torch.full((10, K), -1.0, dtype=torch.float64)
    Z_b2[:5, 0] = 1.0
    s2 = tracker.update(Z_b2, per_sample_loss=torch.ones(10, dtype=torch.float64))
    assert s2["window_tokens"] == 10.0
    assert math.isclose(s2["dead_latent_frac"], 3.0 / 4.0, abs_tol=1e-12)
    assert math.isclose(s2["dead_data_frac"], 0.5, abs_tol=1e-12)
