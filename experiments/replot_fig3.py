"""Re-render Figure 3 from verified results/exp2_sae_dark_matter.json with Rarity-Quartile Panel (d)."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    data_path = ROOT / "results" / "exp2_sae_dark_matter.json"
    with open(data_path, "r", encoding="utf-8") as f:
        payload = json.load(f)

    summaries = payload["summaries"]
    fig_dir = ROOT / "paper" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update(
        {
            "font.size": 9.2,
            "axes.titlesize": 10.0,
            "axes.labelsize": 9.2,
            "legend.fontsize": 7.4,
            "figure.dpi": 150,
        }
    )

    sub_8x = [s for s in summaries if s["k_latents"] == 6144]
    sub_32x = [s for s in summaries if s["k_latents"] == 24576]

    method_styles = {
        "l1_relu": ("L1-ReLU + Resample", "#d32f2f", "o", "--"),
        "l1_relu_hinge": ("L1-ReLU + Dead-Row Hinge", "#2e7d32", "o", "-"),
        "jumprelu": ("JumpReLU + Resample", "#fb8c00", "s", "--"),
        "jumprelu_hinge": ("JumpReLU + Dead-Row Hinge", "#ef6c00", "s", "-"),
        "batch_topk": ("BatchTopK + Resample", "#7b1fa2", "^", "--"),
        "batch_topk_hinge": ("BatchTopK + Dead-Row Hinge", "#4a148c", "^", "-"),
        "topk": ("Per-Token TopK (Row-Conserv.)", "#1565c0", "D", "-"),
        "lse_softmax": ("Softmax-LSE (Row-Conserv.)", "#00897b", "P", "-."),
    }

    fig, axes = plt.subplots(1, 4, figsize=(14.6, 3.65))

    # Panel (a): Dead Tokens vs Target Sparsity Level (sorted monotonically by target_l0)
    for exp_sub, exp_tag, alpha_v in [(sub_8x, "8x", 1.0), (sub_32x, "32x", 0.80)]:
        for m_key in ["l1_relu", "l1_relu_hinge", "topk", "batch_topk"]:
            if exp_tag == "32x" and m_key not in {"l1_relu", "l1_relu_hinge"}:
                continue
            base_lbl, col, mk, ls = method_styles[m_key]
            if exp_tag == "32x":
                col = "#8e0000" if m_key == "l1_relu" else "#1b5e20"
                mk = "v"
            pts = sorted(
                [s for s in exp_sub if s["method_name"] == m_key],
                key=lambda x: x["target_l0"],
            )
            if not pts:
                continue
            lbl_a = f"{base_lbl} ({exp_tag})" if m_key.startswith("l1_relu") else base_lbl
            axes[0].plot(
                [p["target_l0"] for p in pts],
                [p["dead_token_frac_mean"] * 100.0 for p in pts],
                label=lbl_a,
                color=col,
                marker=mk,
                linestyle=ls,
                linewidth=2.0 if "hinge" in m_key else 1.6,
                markersize=4.8,
                alpha=alpha_v,
            )

    # Panels (b) & (c): P99 Tail FVU & Spliced GPT-2 Rare-5% Token KL vs Empirical Mean L0 (8x)
    for m_key, (lbl, col, mk, ls) in method_styles.items():
        pts = sorted(
            [s for s in sub_8x if s["method_name"] == m_key],
            key=lambda x: x["target_l0"],
        )
        if not pts:
            continue
        l0s = [p["mean_l0_mean"] for p in pts]
        p99_fvu = [p["fvu_p99_mean"] for p in pts]
        kl_rare = [p["kl_rare5_mean"] for p in pts]

        lw = 2.1 if ("hinge" in m_key or m_key in {"topk", "lse_softmax"}) else 1.5
        axes[1].plot(l0s, p99_fvu, label=lbl, color=col, marker=mk, linestyle=ls, linewidth=lw, markersize=4.6)
        axes[2].plot(l0s, kl_rare, label=lbl, color=col, marker=mk, linestyle=ls, linewidth=lw, markersize=4.6)

    axes[0].set_title("(a) Dead Tokens (<1.3% Dead Latents at 8x)", fontweight="bold")
    axes[0].set_xlabel("Sparsity Schedule Target $L_0$")
    axes[0].set_ylabel("Dead Tokens ($L_0(x_i)=0$) [%]")
    axes[0].set_xscale("log", base=2)
    axes[0].set_xticks([8, 16, 32, 64])
    axes[0].set_xticklabels(["8", "16", "32", "64"])
    axes[0].grid(True, alpha=0.25)
    axes[0].legend(loc="upper right", fontsize=6.8)

    axes[1].set_title("(b) Tail 'Dark Matter' (P99 Token FVU, 8x)", fontweight="bold")
    axes[1].set_xlabel("Empirical Mean $L_0$")
    axes[1].set_ylabel("99th-Percentile Token FVU")
    axes[1].set_xscale("log", base=2)
    axes[1].grid(True, alpha=0.25)

    axes[2].set_title("(c) Spliced GPT-2 KL (Rarest 5% Tokens)", fontweight="bold")
    axes[2].set_xlabel("Empirical Mean $L_0$")
    axes[2].set_ylabel("Downstream KL Divergence (nats)")
    axes[2].set_xscale("log", base=2)
    axes[2].grid(True, alpha=0.25)

    # Panel (d): Unigram Token Rarity Quartile Skew (Q1 Common -> Q4 Rare)
    ax4 = axes[3]
    q_labels = ["Q1\n(Common)", "Q2", "Q3", "Q4\n(Rarest 25%)"]
    x_pos = np.arange(4)
    bar_specs = [
        (sub_32x, 8, "l1_relu", "32x Base ($\\lambda=0.64$)", "#b71c1c"),
        (sub_32x, 8, "l1_relu_hinge", "32x + Hinge", "#2e7d32"),
        (sub_8x, 8, "l1_relu", "8x Base ($\\lambda=0.64$)", "#ef5350"),
        (sub_8x, 8, "l1_relu_hinge", "8x + Hinge", "#81c784"),
    ]
    width = 0.20
    for idx_m, (b_sub, tgt_v, m_key, blbl, bcol) in enumerate(bar_specs):
        cand = [s for s in b_sub if s["method_name"] == m_key and s["target_l0"] == tgt_v]
        if cand:
            q_vals = np.array(cand[0]["dead_by_rarity_quartile_mean"]) * 100.0
            ax4.bar(
                x_pos + (idx_m - 1.5) * width,
                q_vals,
                width=width,
                label=blbl,
                color=bcol,
                edgecolor="#37474f",
                linewidth=0.45,
            )

    ax4.set_xticks(x_pos)
    ax4.set_xticklabels(q_labels)
    ax4.set_ylabel("Dead Tokens [%]")
    ax4.set_xlabel("Corpus Unigram Rarity Quartile")
    ax4.set_title("(d) Rare Tokens Silenced Most", fontweight="bold")
    ax4.set_ylim(0, 86)
    ax4.grid(True, axis="y", alpha=0.25)
    ax4.legend(loc="upper left", fontsize=7.0)

    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=4,
        bbox_to_anchor=(0.5, 1.14),
        frameon=True,
        fontsize=7.7,
    )
    fig.tight_layout()
    fig.savefig(fig_dir / "fig3_sae_dark_matter.pdf", bbox_inches="tight")
    fig.savefig(fig_dir / "fig3_sae_dark_matter.png", bbox_inches="tight", dpi=200)
    plt.close(fig)
    print("Re-rendered fig3_sae_dark_matter.{pdf,png}")


if __name__ == "__main__":
    main()
