"""Experiment 4: Off-the-Shelf Pretrained ReLU Transformer FFN Audit.

Pure inference audit across 500,000 tokens of WikiText-103 on pretrained OPT models
(`facebook/opt-125m`, 12 layers, D=768, FFN K=3072; and `facebook/opt-350m`, 24 layers,
FFN K=4096), which use genuine ReLU FFN blocks:
    y = x + W_2 * ReLU(W_1 * LN(x) + b_1).

Records per layer l in {0, ..., L-1}:
  - % Dead Neurons across 500k tokens (max_i Z_{ik}^{(l)} <= 0)
  - % Layer-Local Dead Tokens (max_k Z_{ik}^{(l)} <= 0, where the entire K-wide FFN outputs
    the exact zero vector 0 and collapses locally to the identity map!)
  - % Near-Dead Tokens (L0(x_i) <= 2 out of 3072/4096 neurons)
  - Token-position & token-category forensics (BOS/special sinks vs. punctuation vs.
    common words vs. rare content tokens, plus top concrete zero-FFN token examples).
"""

from __future__ import annotations

import json
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def load_wikitext_sequences(
    tokenizer, total_tokens: int = 500_224, seq_len: int = 256
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Tokenize 500k WikiText-103 tokens into (N_seqs, seq_len) with BOS prepended per chunk."""
    try:
        ds = load_dataset("wikitext", "wikitext-103-raw-v1", split="validation")
        if len(ds) < 1000:
            ds = load_dataset("wikitext", "wikitext-103-raw-v1", split="train")
    except Exception:
        ds = load_dataset("wikitext", "wikitext-2-raw-v1", split="train")

    n_seqs = total_tokens // seq_len
    bos_id = tokenizer.bos_token_id if tokenizer.bos_token_id is not None else 2

    raw_ids: List[int] = []
    for row in ds:
        txt = row["text"].strip()
        if len(txt) > 25:
            ids = tokenizer.encode(txt, add_special_tokens=False)
            raw_ids.extend(ids)
            if len(raw_ids) >= n_seqs * (seq_len - 1) + 4096:
                break

    # If validation split had < 500k tokens, top up from train split
    if len(raw_ids) < n_seqs * (seq_len - 1):
        ds_train = load_dataset("wikitext", "wikitext-103-raw-v1", split="train")
        for row in ds_train:
            txt = row["text"].strip()
            if len(txt) > 25:
                raw_ids.extend(tokenizer.encode(txt, add_special_tokens=False))
                if len(raw_ids) >= n_seqs * (seq_len - 1) + 4096:
                    break

    content = torch.tensor(raw_ids[: n_seqs * (seq_len - 1)], dtype=torch.long).reshape(
        n_seqs, seq_len - 1
    )
    bos_col = torch.full((n_seqs, 1), bos_id, dtype=torch.long)
    seqs = torch.cat([bos_col, content], dim=-1)  # (n_seqs, seq_len)
    unigram_counts = torch.bincount(seqs.reshape(-1), minlength=tokenizer.vocab_size)
    return seqs, unigram_counts


@torch.no_grad()
def audit_opt_model(
    model_name: str,
    total_tokens: int,
    seq_len: int,
    device: torch.device,
) -> Dict:
    """Run 500k-token pure inference FFN audit on an off-the-shelf OPT checkpoint."""
    print(f"[Exp4] Loading {model_name}...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name, torch_dtype=torch.float16
    ).to(device)
    model.eval()

    seqs, unigram_counts = load_wikitext_sequences(
        tokenizer, total_tokens=total_tokens, seq_len=seq_len
    )
    actual_tokens = int(seqs.numel())
    n_seqs = seqs.shape[0]

    layers = model.model.decoder.layers
    n_layers = len(layers)
    ffn_dim = layers[0].fc1.out_features

    col_fire_counts = torch.zeros((n_layers, ffn_dim), dtype=torch.int64, device=device)
    dead_tok_counts = torch.zeros(n_layers, dtype=torch.int64, device=device)
    dead_bos_counts = torch.zeros(n_layers, dtype=torch.int64, device=device)
    dead_nonbos_counts = torch.zeros(n_layers, dtype=torch.int64, device=device)
    neardead_le2_counts = torch.zeros(n_layers, dtype=torch.int64, device=device)
    neardead_le10_counts = torch.zeros(n_layers, dtype=torch.int64, device=device)
    min_l0_per_layer = torch.full((n_layers,), ffn_dim, dtype=torch.int64, device=device)
    l0_sums = torch.zeros(n_layers, dtype=torch.float64, device=device)
    min_margin_per_layer = torch.full((n_layers,), 1e9, dtype=torch.float32, device=device)

    dead_token_id_counters: List[Counter] = [Counter() for _ in range(n_layers)]
    dead_nonbos_id_counters: List[Counter] = [Counter() for _ in range(n_layers)]
    any_layer_dead_tokens = 0
    any_layer_dead_nonbos = 0

    current_batch_ids: List[torch.Tensor] = []
    batch_layer_dead_masks: Dict[int, torch.Tensor] = {}

    def make_hook(l_idx: int):
        def hook(_module, _inp, out: torch.Tensor):
            # out is pre-ReLU Z of shape (B, S, K) or (B*S, K)
            ids_b = current_batch_ids[0]
            b_sz, s_len = ids_b.shape
            z = out.reshape(b_sz, s_len, ffn_dim)
            active = z > 0
            col_fire_counts[l_idx] += active.reshape(-1, ffn_dim).sum(dim=0).to(torch.int64)

            row_l0 = active.sum(dim=-1)  # (B, S)
            l0_sums[l_idx] += row_l0.to(torch.float64).sum()
            neardead_le2_counts[l_idx] += (row_l0 <= 2).sum().to(torch.int64)
            neardead_le10_counts[l_idx] += (row_l0 <= 10).sum().to(torch.int64)
            min_l0_per_layer[l_idx] = torch.minimum(
                min_l0_per_layer[l_idx], row_l0.min().to(torch.int64)
            )

            row_max = z.max(dim=-1).values
            min_margin_per_layer[l_idx] = torch.minimum(
                min_margin_per_layer[l_idx], row_max.min().to(torch.float32)
            )

            dead_mask = row_l0 == 0  # (B, S) exact zero-FFN output!
            batch_layer_dead_masks[l_idx] = dead_mask
            n_dead = int(dead_mask.sum().item())
            if n_dead > 0:
                dead_tok_counts[l_idx] += n_dead
                dead_bos_counts[l_idx] += dead_mask[:, 0].sum().to(torch.int64)
                dead_nonbos_counts[l_idx] += dead_mask[:, 1:].sum().to(torch.int64)

                dead_ids_cpu = ids_b[dead_mask].detach().cpu().tolist()
                dead_token_id_counters[l_idx].update(dead_ids_cpu)

                nonbos_mask = dead_mask.clone()
                nonbos_mask[:, 0] = False
                if bool(nonbos_mask.any()):
                    nb_ids_cpu = ids_b[nonbos_mask].detach().cpu().tolist()
                    dead_nonbos_id_counters[l_idx].update(nb_ids_cpu)

        return hook

    handles = [layers[l].fc1.register_forward_hook(make_hook(l)) for l in range(n_layers)]

    batch_size = 32
    print(f"[Exp4] Auditing {actual_tokens:,} tokens across {n_layers} ReLU FFN layers ({ffn_dim} units/layer)...")
    for start in range(0, n_seqs, batch_size):
        ids_b = seqs[start : start + batch_size].to(device)
        current_batch_ids = [ids_b]
        batch_layer_dead_masks.clear()
        _ = model.model.decoder(input_ids=ids_b)

        # Tokens that experience layer-local FFN death in AT LEAST ONE layer
        union_dead = torch.zeros_like(ids_b, dtype=torch.bool)
        for l_idx in range(n_layers):
            union_dead |= batch_layer_dead_masks[l_idx]
        any_layer_dead_tokens += int(union_dead.sum().item())
        any_layer_dead_nonbos += int(union_dead[:, 1:].sum().item())

    for h in handles:
        h.remove()

    n_nonbos_tokens = int(n_seqs * (seq_len - 1))
    n_bos_tokens = int(n_seqs)

    per_layer_stats: List[Dict] = []
    for l in range(n_layers):
        dead_neurons = int((col_fire_counts[l] == 0).sum().item())
        dead_toks = int(dead_tok_counts[l].item())
        dead_bos = int(dead_bos_counts[l].item())
        dead_nonbos = int(dead_nonbos_counts[l].item())
        neardead = int(neardead_le2_counts[l].item())
        neardead10 = int(neardead_le10_counts[l].item())
        min_l0_val = int(min_l0_per_layer[l].item())
        mean_l0 = float(l0_sums[l].item() / actual_tokens)
        fc1_b = layers[l].fc1.bias.detach().to(torch.float32)
        pos_bias_frac = float((fc1_b > 0.0).to(torch.float32).mean().item())
        max_bias_val = float(fc1_b.max().item())

        top_all = [
            {
                "token_id": tid,
                "token_str": repr(tokenizer.decode([tid])),
                "dead_count": cnt,
                "corpus_freq": int(unigram_counts[tid].item()),
            }
            for tid, cnt in dead_token_id_counters[l].most_common(6)
        ]
        top_nonbos = [
            {
                "token_id": tid,
                "token_str": repr(tokenizer.decode([tid])),
                "dead_count": cnt,
                "corpus_freq": int(unigram_counts[tid].item()),
            }
            for tid, cnt in dead_nonbos_id_counters[l].most_common(6)
        ]

        per_layer_stats.append(
            {
                "layer": l,
                "ffn_dim": ffn_dim,
                "dead_neurons": dead_neurons,
                "dead_neuron_frac": dead_neurons / ffn_dim,
                "dead_tokens": dead_toks,
                "dead_token_frac": dead_toks / actual_tokens,
                "dead_bos_tokens": dead_bos,
                "dead_bos_frac": dead_bos / max(n_bos_tokens, 1),
                "dead_nonbos_tokens": dead_nonbos,
                "dead_nonbos_frac": dead_nonbos / max(n_nonbos_tokens, 1),
                "neardead_le2_tokens": neardead,
                "neardead_le2_frac": neardead / actual_tokens,
                "neardead_le10_tokens": neardead10,
                "neardead_le10_frac": neardead10 / actual_tokens,
                "min_token_l0": min_l0_val,
                "pos_bias_frac": pos_bias_frac,
                "max_fc1_bias": max_bias_val,
                "mean_l0": mean_l0,
                "mean_l0_frac": mean_l0 / ffn_dim,
                "min_nearest_facet_margin": float(min_margin_per_layer[l].item()),
                "top_dead_tokens_all": top_all,
                "top_dead_tokens_nonbos": top_nonbos,
            }
        )
        print(
            f"  [{model_name} | Layer {l:2d}] "
            f"DeadNeurons={dead_neurons:4d}/{ffn_dim} ({dead_neurons/ffn_dim*100:5.2f}%) | "
            f"DeadTokens={dead_toks:5d} ({dead_toks/actual_tokens*100:4.2f}%) | "
            f"MinL0={min_l0_val:3d} | MeanL0={mean_l0:5.1f} | PosBias={pos_bias_frac*100:4.1f}% (max_b={max_bias_val:+.2f})"
        )

    del model
    torch.cuda.empty_cache()

    return {
        "model_name": model_name,
        "n_layers": n_layers,
        "ffn_dim": ffn_dim,
        "total_tokens": actual_tokens,
        "seq_len": seq_len,
        "any_layer_dead_tokens": any_layer_dead_tokens,
        "any_layer_dead_token_frac": any_layer_dead_tokens / actual_tokens,
        "any_layer_dead_nonbos_tokens": any_layer_dead_nonbos,
        "any_layer_dead_nonbos_frac": any_layer_dead_nonbos / max(n_nonbos_tokens, 1),
        "layers": per_layer_stats,
    }


def plot_exp4_figure(audits: List[Dict], fig_dir: Path) -> None:
    fig_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 9.2, "axes.titlesize": 10.2, "figure.dpi": 150})

    n_models = len(audits)
    fig, axes = plt.subplots(1, n_models + 1, figsize=(4.3 * (n_models + 1), 3.45))
    if n_models == 1:
        axes = [axes[0], axes[1]]

    for idx, aud in enumerate(audits):
        ax = axes[idx]
        layers = [r["layer"] for r in aud["layers"]]
        dn = [r["dead_neuron_frac"] * 100.0 for r in aud["layers"]]
        dt_all = [r["dead_token_frac"] * 100.0 for r in aud["layers"]]
        nd_le10 = [r["neardead_le10_frac"] * 100.0 for r in aud["layers"]]
        pos_b = [r["pos_bias_frac"] * 100.0 for r in aud["layers"]]

        x = np.arange(len(layers))
        ax.bar(x - 0.18, dn, width=0.36, color="#1976d2", alpha=0.88, label="Dead Neurons (500k tok)")
        ax.bar(x + 0.18, dt_all, width=0.36, color="#d32f2f", alpha=0.88, label="Dead Tokens ($L_0 = 0$)")
        ax.plot(x, nd_le10, color="#fb8c00", marker="s", lw=1.6, ls="--", markersize=3.6, label="Sparse Tail ($L_0 \\leq 10$)")
        ax.plot(x, pos_b, color="#2e7d32", marker="o", lw=1.5, ls=":", markersize=3.4, label="Positive Bias ($b_1 > 0$) %")

        short_name = aud["model_name"].split("/")[-1]
        ax.set_title(f"({chr(97+idx)}) {short_name} FFN Audit (500k tok)", fontweight="bold")
        ax.set_xlabel("Transformer Layer $\\ell$")
        ax.set_ylabel("Percentage (%)")
        ax.set_xticks(x[:: max(1, len(x) // 12)])
        ax.set_xticklabels([str(layers[i]) for i in range(0, len(x), max(1, len(x) // 12))])
        ax.grid(True, axis="y", alpha=0.25)
        ax.legend(loc="upper right", fontsize=7.4)

    # Final panel: Mean FFN L0 % vs Layer-Local Identity Collapse % across depth
    ax_last = axes[-1]
    colors_m = ["#1565c0", "#2e7d32"]
    for idx, aud in enumerate(audits):
        short_name = aud["model_name"].split("/")[-1]
        norm_depth = np.linspace(0.0, 1.0, aud["n_layers"])
        l0_pct = [r["mean_l0_frac"] * 100.0 for r in aud["layers"]]
        ax_last.plot(
            norm_depth,
            l0_pct,
            marker="o",
            lw=2.0,
            markersize=4.0,
            color=colors_m[idx % len(colors_m)],
            label=f"{short_name} Active FFN %",
        )
    ax_last.set_title(f"({chr(97+n_models)}) FFN Active Density Across Depth", fontweight="bold")
    ax_last.set_xlabel("Normalized Depth $\\ell / (L - 1)$")
    ax_last.set_ylabel("Mean Active FFN Neurons (%)")
    ax_last.grid(True, alpha=0.25)
    ax_last.legend(loc="upper right", fontsize=8.0)

    fig.tight_layout()
    fig.savefig(fig_dir / "fig5_opt_ffn_audit.pdf", bbox_inches="tight")
    fig.savefig(fig_dir / "fig5_opt_ffn_audit.png", bbox_inches="tight", dpi=200)
    plt.close(fig)


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Exp4] Running on device: {device}")

    audits: List[Dict] = []
    for model_name in ["facebook/opt-125m", "facebook/opt-350m"]:
        aud = audit_opt_model(
            model_name=model_name,
            total_tokens=500_224,
            seq_len=256,
            device=device,
        )
        audits.append(aud)
        print(
            f"[Exp4 | {model_name}] Any-layer exact FFN=0 tokens: "
            f"{aud['any_layer_dead_tokens']:,}/{aud['total_tokens']:,} "
            f"({aud['any_layer_dead_token_frac']*100:.2f}% | "
            f"Non-BOS: {aud['any_layer_dead_nonbos_frac']*100:.2f}%)"
        )

    out_path = ROOT / "results" / "exp4_pretrained_ffn_audit.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "elapsed_sec": round(time.time() - t0, 2),
                "device": str(device),
                "audits": audits,
            },
            f,
            indent=2,
        )
    plot_exp4_figure(audits, ROOT / "paper" / "figures")
    print(f"[Exp4] Saved FFN audit results to {out_path} ({time.time()-t0:.1f}s)")


if __name__ == "__main__":
    main()
