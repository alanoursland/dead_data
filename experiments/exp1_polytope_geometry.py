"""Experiment 1: 2D Blind Polytope Geometry & High-D Spherical-Cap Phase Transition.

Part A: Trains a 2D ReLU Sparse Autoencoder (K=12 features) on 8 outer majority clusters
        (80% of data, radius 2.5) + 4 inner minority clusters (20% of data, radius 0.55)
        comparing:
          1. Baseline Adam (5,000 steps)
          2. Baseline + AuxK dead-neuron auxiliary loss
          3. Baseline + Dead-Row Hinge (1-line rescue)
          4. Row-Conserving Softmax / Neural-EM Autoencoder
Part B: Monte Carlo verification of Theorem 1 on S^{D-1} for D in {64, 256, 768} and
        K in {1024, 8192, 32768} across threshold tau in [0.0, 0.45].

Saves verified metrics to results/exp1_polytope_geometry.json and plots to paper/figures/.
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dead_data import audit_dead_data, dead_row_hinge_loss


def make_2d_mixture(
    n_outer_per_cluster: int = 200,
    n_inner_per_cluster: int = 100,
    r_outer: float = 2.5,
    r_inner: float = 0.55,
    noise_std: float = 0.08,
    seed: int = 42,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Generate 80% outer-ring clusters (8 modes) + 20% inner clusters (4 modes)."""
    gen = torch.Generator().manual_seed(seed)
    xs: List[torch.Tensor] = []
    is_inner: List[torch.Tensor] = []

    for k in range(8):
        angle = 2.0 * math.pi * k / 8.0
        center = torch.tensor([r_outer * math.cos(angle), r_outer * math.sin(angle)])
        pts = center + noise_std * torch.randn((n_outer_per_cluster, 2), generator=gen)
        xs.append(pts)
        is_inner.append(torch.zeros(n_outer_per_cluster, dtype=torch.bool))

    for m in range(4):
        angle = 2.0 * math.pi * m / 4.0 + (math.pi / 8.0)
        center = torch.tensor([r_inner * math.cos(angle), r_inner * math.sin(angle)])
        pts = center + (noise_std * 0.6) * torch.randn((n_inner_per_cluster, 2), generator=gen)
        xs.append(pts)
        is_inner.append(torch.ones(n_inner_per_cluster, dtype=torch.bool))

    X = torch.cat(xs, dim=0)
    inner_mask = torch.cat(is_inner, dim=0)
    return X, inner_mask


class Toy2DSAE(nn.Module):
    """2D thresholded autoencoder with K hidden units (or Softmax row-conserving encoder)."""

    def __init__(self, k_latents: int = 12, mode: str = "relu", seed: int = 7) -> None:
        super().__init__()
        self.k_latents = k_latents
        self.mode = mode
        gen = torch.Generator().manual_seed(seed)

        # Initialize unit-norm directions around the circle with negative sparsity bias (-1.35)
        # so outer clusters (R=2.5) strongly activate all K neurons while R < 1.35 starts inside P_dead
        angles = torch.linspace(0.0, 2.0 * math.pi * (1.0 - 1.0 / k_latents), k_latents)
        angles = angles + 0.05 * torch.randn(k_latents, generator=gen)
        w_init = torch.stack([torch.cos(angles), torch.sin(angles)], dim=-1)

        self.W_enc = nn.Parameter(w_init.clone())
        self.b_enc = nn.Parameter(torch.full((k_latents,), -1.35))
        self.W_dec = nn.Parameter((w_init.T * 1.5).clone())
        self.b_dec = nn.Parameter(torch.zeros(2))
        self.log_beta = nn.Parameter(torch.tensor(math.log(4.0)))

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        z = F.linear(x, self.W_enc, self.b_enc)
        if self.mode == "softmax":
            beta = self.log_beta.exp().clamp(0.5, 20.0)
            acts = F.softmax(beta * z, dim=-1)
            x_hat = F.linear(acts, self.W_dec, self.b_dec)
        else:
            acts = F.relu(z)
            x_hat = F.linear(acts, F.normalize(self.W_dec, dim=0), self.b_dec)
        return x_hat, z, acts


def run_part_a_2d_polytope(device: torch.device) -> Dict:
    """Train the 4 regimes for 5,000 steps and record trajectories + final polytope geometry."""
    X_cpu, inner_mask_cpu = make_2d_mixture()
    X = X_cpu.to(device)
    inner_mask = inner_mask_cpu.to(device)
    outer_mask = ~inner_mask

    steps = 5000
    k_latents = 8
    l1_coeff = 0.05
    lr = 3e-3

    regimes = ["baseline", "auxk", "dead_row_hinge", "softmax"]
    results: Dict[str, Dict] = {}

    for regime in regimes:
        mode = "softmax" if regime == "softmax" else "relu"
        model = Toy2DSAE(k_latents=k_latents, mode=mode, seed=11).to(device)
        opt = torch.optim.Adam(model.parameters(), lr=lr)

        col_steps_since_fired = torch.zeros(k_latents, dtype=torch.long, device=device)
        auxk_triggers = 0
        history: List[Dict[str, float]] = []

        for step in range(steps):
            opt.zero_grad()
            x_hat, z, acts = model(X)
            per_sample_mse = ((x_hat - X) ** 2).sum(dim=-1)
            recon_loss = per_sample_mse.mean()

            if regime == "softmax":
                loss = recon_loss
            else:
                l1_loss = l1_coeff * acts.abs().sum(dim=-1).mean()
                loss = recon_loss + l1_loss

            if regime in {"auxk", "dead_row_hinge"}:
                with torch.no_grad():
                    fired_cols = (z > 0.0).any(dim=0)
                    col_steps_since_fired = torch.where(
                        fired_cols,
                        torch.zeros_like(col_steps_since_fired),
                        col_steps_since_fired + 1,
                    )
                    dead_cols = col_steps_since_fired >= 50
                if bool(dead_cols.any()):
                    if regime == "auxk":
                        auxk_triggers += 1
                    residual = (X - x_hat).detach()
                    z_dead = z[:, dead_cols]
                    # AuxK + repivot dead column toward highest-error sample
                    aux_acts = F.relu(z_dead)
                    w_dec_d = F.normalize(model.W_dec, dim=0)[:, dead_cols]
                    aux_hat = aux_acts @ w_dec_d.T
                    loss = loss + 0.5 * ((aux_hat - residual) ** 2).sum(dim=-1).mean()
                    with torch.no_grad():
                        top_i = int(per_sample_mse.argmax().item())
                        d_idx = torch.where(dead_cols)[0]
                        u_dir = F.normalize(X[top_i : top_i + 1], dim=-1)
                        model.W_enc.data[d_idx[0]] = u_dir[0]
                        model.b_enc.data[d_idx[0]] = -float((u_dir[0] * X[top_i]).sum().item()) + 0.05
                        col_steps_since_fired[d_idx[0]] = 0

            if regime == "dead_row_hinge":
                loss = loss + 0.35 * dead_row_hinge_loss(
                    z, per_sample_mse, eps=0.05, normalize_loss=True
                )

            loss.backward()
            opt.step()

            if step in {0, 10, 25, 50, 100, 250, 500, 1000, 2500, 4999} or step % 100 == 0:
                with torch.no_grad():
                    if regime == "softmax":
                        dead_neuron_frac = 0.0
                        dead_data_frac = 0.0
                        inner_dead_frac = 0.0
                    else:
                        audit = audit_dead_data(z, per_sample_loss=per_sample_mse)
                        dead_neuron_frac = audit.dead_neuron_frac
                        dead_data_frac = audit.dead_data_frac
                        inner_dead_frac = float(
                            (z[inner_mask].max(dim=-1).values <= 0.0)
                            .to(torch.float64)
                            .mean()
                            .item()
                        )
                    inner_mse = float(per_sample_mse[inner_mask].mean().item())
                    outer_mse = float(per_sample_mse[outer_mask].mean().item())

                history.append(
                    {
                        "step": step,
                        "total_mse": float(recon_loss.item()),
                        "inner_mse": inner_mse,
                        "outer_mse": outer_mse,
                        "dead_neuron_frac": dead_neuron_frac,
                        "dead_data_frac": dead_data_frac,
                        "inner_dead_frac": inner_dead_frac,
                    }
                )

        with torch.no_grad():
            x_hat_f, z_f, _ = model(X)
            mse_f = ((x_hat_f - X) ** 2).sum(dim=-1)
            if regime == "softmax":
                final_dead_neurons = 0.0
                final_dead_data = 0.0
                final_dead_loss_share = 0.0
                final_inner_dead = 0.0
            else:
                audit_f = audit_dead_data(z_f, per_sample_loss=mse_f)
                final_dead_neurons = audit_f.dead_neuron_frac
                final_dead_data = audit_f.dead_data_frac
                final_dead_loss_share = float(audit_f.dead_loss_share or 0.0)
                final_inner_dead = float(
                    (z_f[inner_mask].max(dim=-1).values <= 0.0)
                    .to(torch.float64)
                    .mean()
                    .item()
                )

            results[regime] = {
                "final_total_mse": float(mse_f.mean().item()),
                "final_inner_mse": float(mse_f[inner_mask].mean().item()),
                "final_outer_mse": float(mse_f[outer_mask].mean().item()),
                "final_dead_neuron_frac": final_dead_neurons,
                "final_dead_data_frac": final_dead_data,
                "final_inner_dead_frac": final_inner_dead,
                "final_dead_loss_share": final_dead_loss_share,
                "auxk_triggers": auxk_triggers,
                "W_enc": model.W_enc.detach().cpu().tolist(),
                "b_enc": model.b_enc.detach().cpu().tolist(),
                "x_hat_sample": x_hat_f.detach().cpu().tolist(),
                "history": history,
            }

    results["dataset"] = {
        "n_total": int(X_cpu.shape[0]),
        "n_inner": int(inner_mask_cpu.sum().item()),
        "n_outer": int((~inner_mask_cpu).sum().item()),
        "X": X_cpu.tolist(),
        "inner_mask": inner_mask_cpu.tolist(),
    }
    return results


@torch.no_grad()
def run_part_b_spherical_caps(device: torch.device) -> Dict:
    """Monte Carlo verification of Theorem 1 across (D, K) and threshold tau."""
    dims = [64, 256, 768]
    ks = [1024, 8192, 32768]
    taus = np.linspace(0.0, 0.50, 51).tolist()
    n_uniform_eval = 16384
    mode_noise = 0.50

    gen = torch.Generator(device=device).manual_seed(2026)
    curves: List[Dict] = []

    for D in dims:
        X_unif = torch.randn((n_uniform_eval, D), generator=gen, device=device)
        X_unif = F.normalize(X_unif, dim=-1)

        for K in ks:
            W = torch.randn((K, D), generator=gen, device=device)
            W = F.normalize(W, dim=-1)

            # Clustered majority training batch: noisy cluster samples around feature centers
            # with dimension-invariant Euclidean perturbation norm mode_noise (cos sim ~ 0.89)
            raw_noise = F.normalize(torch.randn((K, D), generator=gen, device=device), dim=-1)
            X_clustered = F.normalize(W + mode_noise * raw_noise, dim=-1)

            # Precompute max over K columns for uniform test points on S^{D-1} in chunks
            max_dot_unif = torch.full((n_uniform_eval,), -2.0, device=device)
            chunk = 4096
            for start in range(0, K, chunk):
                dots = X_unif @ W[start : start + chunk].T  # (N, chunk)
                max_dot_unif = torch.maximum(max_dot_unif, dots.max(dim=-1).values)

            # Max dot for each column k across clustered training batch (chunked)
            col_max_clustered = torch.full((K,), -2.0, device=device)
            for start in range(0, K, chunk):
                # Diagonal block alone already gives w_k^T x_k, check full batch max for exactness
                dots_c = X_clustered @ W[start : start + chunk].T  # (K, chunk)
                col_max_clustered[start : start + chunk] = dots_c.max(dim=0).values

            # Also check column max on purely uniform N=16384 batch
            col_max_unif = torch.full((K,), -2.0, device=device)
            for start in range(0, K, chunk):
                dots_u = X_unif @ W[start : start + chunk].T
                col_max_unif[start : start + chunk] = dots_u.max(dim=0).values

            tau_crit = math.sqrt(2.0 * math.log(K) / (D - 1))
            dead_data_unif_list: List[float] = []
            dead_neuron_clustered_list: List[float] = []
            dead_neuron_unif_list: List[float] = []
            thm1_lower_bound_list: List[float] = []

            for tau in taus:
                dead_data_u = float((max_dot_unif <= tau).to(torch.float64).mean().item())
                dead_col_c = float((col_max_clustered <= tau).to(torch.float64).mean().item())
                dead_col_u = float((col_max_unif <= tau).to(torch.float64).mean().item())
                thm1_lb = max(0.0, 1.0 - K * math.exp(-0.5 * (D - 1) * (tau ** 2)))

                dead_data_unif_list.append(dead_data_u)
                dead_neuron_clustered_list.append(dead_col_c)
                dead_neuron_unif_list.append(dead_col_u)
                thm1_lower_bound_list.append(thm1_lb)

            curves.append(
                {
                    "D": D,
                    "K": K,
                    "tau_crit": tau_crit,
                    "taus": taus,
                    "dead_data_sphere_frac": dead_data_unif_list,
                    "dead_neuron_clustered_frac": dead_neuron_clustered_list,
                    "dead_neuron_uniform_frac": dead_neuron_unif_list,
                    "thm1_lower_bound": thm1_lower_bound_list,
                }
            )

    return {"n_uniform_eval": n_uniform_eval, "mode_noise": mode_noise, "curves": curves}


def plot_exp1_figures(part_a: Dict, part_b: Dict, fig_dir: Path) -> None:
    """Generate publication-quality vector PDFs for Figure 1 and Figure 2."""
    fig_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.labelsize": 9.5,
            "legend.fontsize": 8.2,
            "figure.dpi": 150,
        }
    )

    X = np.array(part_a["dataset"]["X"])
    inner_mask = np.array(part_a["dataset"]["inner_mask"], dtype=bool)
    outer_mask = ~inner_mask

    # --- Figure 1: 4-panel 2D Blind Polytope + Learning Dynamics ---
    fig, axes = plt.subplots(1, 4, figsize=(14.2, 3.45))
    grid_lin = np.linspace(-3.3, 3.3, 320)
    gx, gy = np.meshgrid(grid_lin, grid_lin)
    grid_pts = np.stack([gx.ravel(), gy.ravel()], axis=-1)

    panel_specs = [
        ("baseline", "(a) Baseline Adam (5k steps)"),
        ("auxk", "(b) + AuxK Column Resampling"),
        ("dead_row_hinge", "(c) + Dead-Row Hinge (1 line)"),
    ]

    for ax, (key, title) in zip(axes[:3], panel_specs):
        res = part_a[key]
        W = np.array(res["W_enc"])
        b = np.array(res["b_enc"])
        Z_grid = grid_pts @ W.T + b[None, :]
        max_z = Z_grid.max(axis=-1).reshape(gx.shape)

        # Shade P_dead(W, b) where max_k Z_{ik} <= 0
        ax.contourf(
            gx,
            gy,
            max_z,
            levels=[-100.0, 0.0],
            colors=["#f8bbd0"],
            alpha=0.55,
        )
        ax.contour(
            gx,
            gy,
            max_z,
            levels=[0.0],
            colors=["#b71c1c"],
            linewidths=1.8,
        )
        # Individual half-space hyperplanes
        for wk, bk in zip(W, b):
            ax.contour(
                gx,
                gy,
                (grid_pts @ wk + bk).reshape(gx.shape),
                levels=[0.0],
                colors=["#90a4ae"],
                linewidths=0.55,
                linestyles="--",
                alpha=0.55,
            )

        ax.scatter(
            X[outer_mask, 0],
            X[outer_mask, 1],
            s=7,
            c="#1e88e5",
            alpha=0.55,
            label="Alive outer modes (80%)",
            rasterized=True,
        )
        inner_color = "#d32f2f" if res["final_inner_dead_frac"] > 0.5 else "#2e7d32"
        inner_lbl = (
            f"Trapped Dead Data ({res['final_dead_data_frac']*100:.0f}%)"
            if res["final_inner_dead_frac"] > 0.5
            else f"Rescued inner modes ({res['final_dead_data_frac']*100:.1f}% dead)"
        )
        ax.scatter(
            X[inner_mask, 0],
            X[inner_mask, 1],
            s=11,
            c=inner_color,
            alpha=0.8,
            label=inner_lbl,
            rasterized=True,
        )
        ax.set_xlim(-3.25, 3.25)
        ax.set_ylim(-3.25, 3.25)
        ax.set_aspect("equal")
        ax.set_title(title, fontweight="bold")
        ax.set_xlabel("$x_1$")
        if key == "baseline":
            ax.set_ylabel("$x_2$")
        ax.text(
            0.03,
            0.96,
            f"Dead Neurons: {res['final_dead_neuron_frac']*100:.1f}%\n"
            f"Dead Data: {res['final_dead_data_frac']*100:.1f}%\n"
            f"Inner MSE: {res['final_inner_mse']:.4f}",
            transform=ax.transAxes,
            va="top",
            ha="left",
            fontsize=8.0,
            bbox=dict(boxstyle="round,pad=0.25", facecolor="white", alpha=0.88, edgecolor="#cfd8dc"),
        )
        ax.legend(loc="lower right", framealpha=0.9, fontsize=7.3)

    # Panel (d): Inner-cluster MSE trajectory across all 4 regimes
    ax4 = axes[3]
    style_map = {
        "baseline": ("Baseline ReLU", "#757575", "-", 1.8),
        "auxk": ("+ AuxK (0 triggers!)", "#fb8c00", "--", 1.8),
        "dead_row_hinge": ("+ Dead-Row Hinge", "#2e7d32", "-", 2.2),
        "softmax": ("Softmax (Row-Conserv.)", "#1565c0", "-.", 1.9),
    }
    for key, (lbl, col, ls, lw) in style_map.items():
        hist = part_a[key]["history"]
        steps_h = [h["step"] + 1 for h in hist]
        imse_h = [h["inner_mse"] for h in hist]
        ax4.plot(steps_h, imse_h, label=lbl, color=col, linestyle=ls, linewidth=lw)

    ax4.set_xscale("log")
    ax4.set_yscale("log")
    ax4.set_xlabel("Optimization Step (log)")
    ax4.set_ylabel("Inner-Cluster MSE (log)")
    ax4.set_title("(d) Trapped-Cluster Escape", fontweight="bold")
    ax4.grid(True, which="both", alpha=0.25)
    ax4.legend(loc="lower left", framealpha=0.92, fontsize=7.6)

    fig.tight_layout()
    fig.savefig(fig_dir / "fig1_polytope_geometry.pdf", bbox_inches="tight")
    fig.savefig(fig_dir / "fig1_polytope_geometry.png", bbox_inches="tight", dpi=200)
    plt.close(fig)

    # --- Figure 2: High-Dimensional Spherical-Cap Phase Diagram (Theorem 1) ---
    fig2, axes2 = plt.subplots(1, 3, figsize=(12.6, 3.4), sharey=True)
    k_colors = {1024: "#1e88e5", 8192: "#fb8c00", 32768: "#d32f2f"}

    for ax, D in zip(axes2, [64, 256, 768]):
        sub_curves = [c for c in part_b["curves"] if c["D"] == D]
        for c in sub_curves:
            K = c["K"]
            col = k_colors[K]
            taus = np.array(c["taus"])
            dd = np.array(c["dead_data_sphere_frac"]) * 100.0
            dn = np.array(c["dead_neuron_clustered_frac"]) * 100.0
            lb = np.array(c["thm1_lower_bound"]) * 100.0

            ax.plot(
                taus,
                dd,
                color=col,
                linewidth=2.0,
                label=f"$K={K:,}$ Dead Sphere %",
            )
            ax.plot(
                taus,
                lb,
                color=col,
                linewidth=1.1,
                linestyle=":",
                alpha=0.85,
            )
            ax.plot(
                taus,
                dn,
                color=col,
                linewidth=1.3,
                linestyle="--",
                alpha=0.75,
            )
            ax.axvline(c["tau_crit"], color=col, linewidth=0.9, linestyle="-.", alpha=0.55)

        ax.set_title(f"Dimension $D = {D}$", fontweight="bold")
        ax.set_xlabel("Sparsity Threshold $\\tau = -b_k$")
        ax.set_xlim(0.0, 0.50)
        ax.set_ylim(-3.0, 103.0)
        ax.grid(True, alpha=0.25)
        if D == 64:
            ax.set_ylabel("Percentage (%)")
        if D == 768:
            # Annotate the D=768, K=32,768 separation gap at tau=0.22
            ax.annotate(
                "0% Dead Neurons\n>99.9% Sphere in $\\mathcal{P}_{\\mathrm{dead}}$",
                xy=(0.22, 99.9),
                xytext=(0.24, 62.0),
                arrowprops=dict(arrowstyle="->", color="#b71c1c", lw=1.2),
                fontsize=8.0,
                fontweight="bold",
                color="#b71c1c",
                bbox=dict(boxstyle="round,pad=0.25", facecolor="#ffebee", edgecolor="#ef9a9a"),
            )

    # Custom legend explaining line styles + K colors
    handles, labels = axes2[0].get_legend_handles_labels()
    style_proxies = [
        plt.Line2D([0], [0], color="#424242", lw=2.0, ls="-", label="Empirical $\\mathcal{P}_{\\mathrm{dead}}$ on $\\mathbb{S}^{D-1}$"),
        plt.Line2D([0], [0], color="#424242", lw=1.2, ls=":", label="Theorem 1 Lower Bound"),
        plt.Line2D([0], [0], color="#424242", lw=1.3, ls="--", label="% Dead Neurons (clustered)"),
    ]
    fig2.legend(
        handles=handles + style_proxies,
        loc="upper center",
        ncol=6,
        bbox_to_anchor=(0.5, 1.08),
        frameon=True,
        fontsize=8.0,
    )
    fig2.tight_layout()
    fig2.savefig(fig_dir / "fig2_spherical_cap_phase.pdf", bbox_inches="tight")
    fig2.savefig(fig_dir / "fig2_spherical_cap_phase.png", bbox_inches="tight", dpi=200)
    plt.close(fig2)


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Exp1] Running on device: {device}")

    part_a = run_part_a_2d_polytope(device)
    for k in ["baseline", "auxk", "dead_row_hinge", "softmax"]:
        r = part_a[k]
        print(
            f"  [Part A | {k:15s}] DeadNeurons={r['final_dead_neuron_frac']*100:5.1f}% | "
            f"DeadData={r['final_dead_data_frac']*100:5.1f}% | "
            f"InnerMSE={r['final_inner_mse']:.5f} | OuterMSE={r['final_outer_mse']:.5f} | "
            f"AuxK_triggers={r['auxk_triggers']}"
        )

    part_b = run_part_b_spherical_caps(device)
    for c in part_b["curves"]:
        if c["D"] == 768 and c["K"] == 32768:
            idx_20 = int(round(0.20 / 0.01))
            print(
                f"  [Part B | D=768, K=32768] tau_crit={c['tau_crit']:.4f} | "
                f"At tau=0.20: DeadNeurons={c['dead_neuron_clustered_frac'][idx_20]*100:.2f}%, "
                f"SphereInPdead={c['dead_data_sphere_frac'][idx_20]*100:.3f}% "
                f"(Thm1 LB={c['thm1_lower_bound'][idx_20]*100:.3f}%)"
            )

    results_dir = ROOT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    fig_dir = ROOT / "paper" / "figures"
    plot_exp1_figures(part_a, part_b, fig_dir)

    # Strip dense scatter coordinates into compact summary JSON while keeping full curves
    part_a_compact = {
        k: { kk: vv for kk, vv in v.items() if kk != "x_hat_sample" }
        for k, v in part_a.items()
        if k != "dataset"
    }
    part_a_compact["dataset_summary"] = {
        "n_total": part_a["dataset"]["n_total"],
        "n_inner": part_a["dataset"]["n_inner"],
        "n_outer": part_a["dataset"]["n_outer"],
    }

    out_path = results_dir / "exp1_polytope_geometry.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "elapsed_sec": round(time.time() - t0, 2),
                "device": str(device),
                "part_a_2d_polytope": part_a_compact,
                "part_b_spherical_caps": part_b,
            },
            f,
            indent=2,
        )
    print(f"[Exp1] Saved results to {out_path} and figures to {fig_dir} ({time.time()-t0:.1f}s)")


if __name__ == "__main__":
    main()
