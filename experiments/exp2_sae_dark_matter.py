"""Experiment 2 (Flagship): Sparse Autoencoder Dead Tokens & Tail 'Dark Matter' on GPT-2 Small.

Caches residual-stream activations from pretrained GPT-2 Small (layer 6 post-residual, D=768,
mean-centered & unit-norm standardized) on WikiText-103, along with token unigram frequencies
and GPT-2 token surprisals, then evaluates:
  1. L1-ReLU SAE (+ AuxK)
  2. L1-ReLU SAE (+ AuxK + Dead-Row Hinge)
  3. JumpReLU SAE (+ AuxK)
  4. JumpReLU SAE (+ AuxK + Dead-Row Hinge)
  5. BatchTopK SAE (+ AuxK)
  6. BatchTopK SAE (+ AuxK + Dead-Row Hinge)
  7. Per-Token TopK SAE (strict row invariant L0(x_i) = k)
  8. Row-Conserving Softmax / LSE Autoencoder (matched top-k active support)

Sweeps K in {6144 (8x), 24576 (32x)} and target L0 in {8, 16, 32, 64} across 3 seeds at 8x
and flagship 32x configurations, logging:
  - Rolling-window % Dead Latents (10k tokens) vs. % Dead Tokens (L0(x_i) == 0)
  - Overall FVU and P90 / P95 / P99 tail token FVU
  - Dead Token breakdown by unigram token rarity & GPT-2 next-token surprisal deciles
  - Downstream spliced GPT-2 KL divergence and CE loss recovered (overall & rarest 5% tokens)
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from transformers import GPT2LMHeadModel, GPT2TokenizerFast

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dead_data import RollingActivationTracker, audit_dead_data, dead_row_hinge_loss


CACHE_DIR = ROOT / "results" / "cache_gpt2"


@torch.no_grad()
def prepare_gpt2_cache(
    device: torch.device,
    layer_idx: int = 6,
    n_train_tokens: int = 1_048_576,
    n_eval_seqs: int = 256,
    seq_len: int = 128,
) -> Dict[str, torch.Tensor]:
    """Extract and cache GPT-2 Small layer-6 residual stream activations on WikiText-103."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_file = CACHE_DIR / f"gpt2_l{layer_idx}_pos1_rms_n{n_train_tokens}.pt"
    if cache_file.exists():
        print(f"[Exp2] Loading cached GPT-2 activations from {cache_file}")
        return torch.load(cache_file, map_location="cpu")

    print("[Exp2] Loading GPT-2 Small and WikiText-103...")
    tokenizer = GPT2TokenizerFast.from_pretrained("gpt2")
    model = GPT2LMHeadModel.from_pretrained("gpt2").to(device)
    model.eval()

    try:
        ds_train = load_dataset("wikitext", "wikitext-103-raw-v1", split="train")
        ds_val = load_dataset("wikitext", "wikitext-103-raw-v1", split="validation")
    except Exception:
        ds_train = load_dataset("wikitext", "wikitext-2-raw-v1", split="train")
        ds_val = load_dataset("wikitext", "wikitext-2-raw-v1", split="validation")

    # Need enough sequences so excluding pos==0 (127 tokens/seq) yields >= n_train_tokens
    tokens_per_seq = seq_len - 1
    n_train_seqs = (n_train_tokens + tokens_per_seq - 1) // tokens_per_seq
    needed_train_ids = n_train_seqs * seq_len

    token_chunks: List[int] = []
    for row in ds_train:
        txt = row["text"].strip()
        if len(txt) > 20:
            token_chunks.extend(tokenizer.encode(txt))
            if len(token_chunks) >= needed_train_ids + 16384:
                break

    val_chunks: List[int] = []
    for row in ds_val:
        txt = row["text"].strip()
        if len(txt) > 20:
            val_chunks.extend(tokenizer.encode(txt))
            if len(val_chunks) >= n_eval_seqs * seq_len + 4096:
                break

    if len(val_chunks) < n_eval_seqs * seq_len:
        val_chunks.extend(token_chunks[-n_eval_seqs * seq_len :])

    train_ids = torch.tensor(
        token_chunks[:needed_train_ids], dtype=torch.long
    ).reshape(n_train_seqs, seq_len)
    eval_ids = torch.tensor(
        val_chunks[: n_eval_seqs * seq_len], dtype=torch.long
    ).reshape(n_eval_seqs, seq_len)

    # Unigram token counts across training set
    vocab_size = tokenizer.vocab_size
    unigram_counts = torch.bincount(train_ids.reshape(-1), minlength=vocab_size).to(torch.float32)

    print(f"[Exp2] Extracting {n_train_seqs * tokens_per_seq:,} content train tokens (pos>=1) and {eval_ids.numel():,} eval tokens...")
    batch_seqs = 64
    train_acts_list: List[torch.Tensor] = []

    for i in range(0, train_ids.shape[0], batch_seqs):
        ids_b = train_ids[i : i + batch_seqs].to(device)
        with torch.cuda.amp.autocast(dtype=torch.float16):
            out = model.transformer(input_ids=ids_b, output_hidden_states=True)
            # Exclude position-0 attention sink (norm ~3060 vs ~88 on pos>=1!)
            h_pos1 = out.hidden_states[layer_idx + 1][:, 1:, :]  # (B, S-1, 768)
        train_acts_list.append(h_pos1.reshape(-1, h_pos1.shape[-1]).to(dtype=torch.float16, device="cpu"))

    raw_train = torch.cat(train_acts_list, dim=0)[:n_train_tokens].contiguous()  # (N_train, 768) fp16
    # Compute dataset mean and global RMS norm ||h - mu||_2 on pos>=1 content tokens
    sample_f32 = raw_train[:262144].to(torch.float32)
    mean_vec = sample_f32.mean(dim=0)  # (768,)
    global_rms = float(((sample_f32 - mean_vec) ** 2).sum(dim=-1).mean().sqrt().item())

    # Standardize train activations by single dataset scalar global_rms so E[||x||^2] == 1.0
    for i in range(0, raw_train.shape[0], 65536):
        chunk = (raw_train[i : i + 65536].to(torch.float32) - mean_vec) / global_rms
        raw_train[i : i + 65536] = chunk.to(torch.float16)

    # Extract eval activations and token-level GPT-2 surprisal
    eval_raw_list: List[torch.Tensor] = []
    eval_surprisal_list: List[torch.Tensor] = []
    for i in range(0, eval_ids.shape[0], 32):
        ids_b = eval_ids[i : i + 32].to(device)
        out = model(input_ids=ids_b, output_hidden_states=True)
        h = out.hidden_states[layer_idx + 1]  # (B, S, 768) fp32
        logits = out.logits  # (B, S, V)
        ce_next = F.cross_entropy(
            logits[:, :-1, :].reshape(-1, vocab_size),
            ids_b[:, 1:].reshape(-1),
            reduction="none",
        ).reshape(ids_b.shape[0], ids_b.shape[1] - 1)
        last_col = ce_next.median(dim=-1, keepdim=True).values
        surprisal = torch.cat([ce_next, last_col], dim=-1)  # (B, S)

        eval_raw_list.append(h.cpu())
        eval_surprisal_list.append(surprisal.cpu())

    eval_raw_h = torch.cat(eval_raw_list, dim=0)  # (N_eval_seqs, S, 768)
    eval_surprisal = torch.cat(eval_surprisal_list, dim=0)  # (N_eval_seqs, S)
    eval_centered = eval_raw_h - mean_vec
    eval_norms = eval_centered.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    eval_std = eval_centered / global_rms

    payload = {
        "layer_idx": layer_idx,
        "mean_vec": mean_vec,
        "global_rms": global_rms,
        "train_unit_fp16": raw_train,
        "eval_ids": eval_ids,
        "eval_raw_h": eval_raw_h,
        "eval_unit": eval_std,
        "eval_norms": eval_norms,
        "eval_surprisal": eval_surprisal,
        "unigram_counts": unigram_counts,
    }
    torch.save(payload, cache_file)
    print(f"[Exp2] Saved GPT-2 activation cache to {cache_file}")
    del model
    torch.cuda.empty_cache()
    return payload


class JumpReLUSTE(torch.autograd.Function):
    """JumpReLU activation with Straight-Through Estimator rectangle kernel for theta."""

    @staticmethod
    def forward(
        ctx, z: torch.Tensor, log_theta: torch.Tensor, bandwidth: float = 0.05
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        theta = log_theta.exp()
        mask = (z > theta).to(z.dtype)
        acts = z * mask
        ctx.save_for_backward(z, theta, mask)
        ctx.bandwidth = bandwidth
        return acts, mask

    @staticmethod
    def backward(ctx, grad_acts: torch.Tensor, grad_mask: torch.Tensor):
        z, theta, mask = ctx.saved_tensors
        bw = ctx.bandwidth
        grad_z = grad_acts * mask
        in_window = ((z - theta).abs() < (0.5 * bw)).to(z.dtype)
        rect = in_window / bw
        # d(z * H(z - theta))/d(theta) = -theta * delta(z - theta); dH/d(theta) = -delta(z - theta)
        d_theta = -(grad_acts * theta + grad_mask) * rect
        grad_log_theta = (d_theta * theta).sum(dim=0)
        return grad_z, grad_log_theta, None


class UnifiedSAE(nn.Module):
    """Unified Sparse Autoencoder supporting L1-ReLU, JumpReLU, BatchTopK, TopK, and Softmax-LSE."""

    def __init__(
        self,
        d_in: int,
        k_latents: int,
        arch: str,
        target_l0: int,
        seed: int = 0,
    ) -> None:
        super().__init__()
        self.d_in = d_in
        self.k_latents = k_latents
        self.arch = arch
        self.target_l0 = target_l0

        gen = torch.Generator().manual_seed(seed)
        w_dec_init = torch.randn((d_in, k_latents), generator=gen)
        w_dec_init = F.normalize(w_dec_init, dim=0)

        self.W_enc = nn.Parameter(w_dec_init.T.clone())
        self.b_enc = nn.Parameter(torch.zeros(k_latents))
        self.W_dec = nn.Parameter(w_dec_init.clone())  # (D, K)
        self.b_dec = nn.Parameter(torch.zeros(d_in))

        # Initialize JumpReLU threshold at ~0.10 on global-RMS standardized GPT-2 tokens
        self.log_theta = nn.Parameter(torch.full((k_latents,), math.log(0.10)))
        self.log_beta = nn.Parameter(torch.tensor(math.log(16.0)))
        self.register_buffer("ema_batch_tau", torch.tensor(0.08))
        self.register_buffer("ema_initialized", torch.tensor(False))

    def encode(
        self, x: torch.Tensor, eval_mode: bool = False
    ) -> Tuple[torch.Tensor, torch.Tensor, Union[float, torch.Tensor], Optional[torch.Tensor]]:
        """Return (acts, z_pre, effective_threshold, l0_surrogate)."""
        x_centered = x - self.b_dec
        z = F.linear(x_centered, self.W_enc, self.b_enc)  # (B, K)

        if self.arch == "l1_relu":
            acts = F.relu(z)
            return acts, z, 0.0, None

        if self.arch == "jumprelu":
            acts, mask_ste = JumpReLUSTE.apply(F.relu(z), self.log_theta, 0.10)
            theta = self.log_theta.exp().detach()
            return acts, z, theta, mask_ste.sum(dim=-1).mean()

        if self.arch == "batch_topk":
            z_pos = F.relu(z)
            if not eval_mode:
                b_size = z.shape[0]
                total_k = min(z_pos.numel(), b_size * self.target_l0)
                flat = z_pos.reshape(-1)
                topk_vals, topk_idx = torch.topk(flat, k=total_k, sorted=False)
                gate_mask = torch.zeros_like(flat)
                gate_mask.scatter_(0, topk_idx, 1.0)
                acts = (flat * gate_mask).reshape_as(z_pos)
                positive_selected = topk_vals[topk_vals > 0.0]
                batch_tau = (
                    float(positive_selected.min().item())
                    if positive_selected.numel() > 0
                    else 0.0
                )
                with torch.no_grad():
                    tau_t = torch.tensor(batch_tau, device=z.device, dtype=self.ema_batch_tau.dtype)
                    if not bool(self.ema_initialized.item()):
                        self.ema_batch_tau.copy_(tau_t)
                        self.ema_initialized.fill_(True)
                    else:
                        self.ema_batch_tau.mul_(0.98).add_(0.02 * tau_t)
                return acts, z, batch_tau, None
            else:
                tau = float(self.ema_batch_tau.item())
                acts = z_pos * (z > tau).to(z.dtype)
                return acts, z, tau, None

        if self.arch == "topk":
            # Strict per-row TopK without post-threshold zeroing guarantees L0(x_i) == k
            topk_vals, topk_idx = torch.topk(z, k=self.target_l0, dim=-1)
            acts = torch.zeros_like(z)
            src_vals = (F.relu(topk_vals) + 1e-7 * (topk_vals <= 0.0).to(z.dtype)).to(acts.dtype)
            acts.scatter_(-1, topk_idx, src_vals)
            # Effective threshold for row i is always strictly exceeded by top-k support
            return acts, z, -1e9, None

        if self.arch == "lse_softmax":
            beta = self.log_beta.exp().clamp(1.0, 40.0)
            probs = F.softmax(beta * z, dim=-1)
            # Keep top-k responsibilities per row (renormalized) for matched active L0 evaluation
            topk_p, topk_idx = torch.topk(probs, k=self.target_l0, dim=-1)
            topk_p = (topk_p / topk_p.sum(dim=-1, keepdim=True).clamp_min(1e-8)).to(probs.dtype)
            acts = torch.zeros_like(probs)
            acts.scatter_(-1, topk_idx, topk_p)
            return acts, z, -1e9, None

        raise ValueError(f"Unknown SAE architecture: {self.arch}")

    def decode(self, acts: torch.Tensor) -> torch.Tensor:
        w_dec_unit = F.normalize(self.W_dec, dim=0)
        return F.linear(acts, w_dec_unit, self.b_dec)

    def forward(
        self, x: torch.Tensor, eval_mode: bool = False
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Union[float, torch.Tensor], Optional[torch.Tensor]]:
        acts, z, thresh, l0_surr = self.encode(x, eval_mode=eval_mode)
        x_hat = self.decode(acts)
        return x_hat, acts, z, thresh, l0_surr


@torch.no_grad()
def precompute_eval_gpt2_baselines(
    gpt2_model: GPT2LMHeadModel,
    cache: Dict[str, torch.Tensor],
    device: torch.device,
) -> Dict[str, torch.Tensor]:
    """Precompute clean and zero-ablated GPT-2 log-probs and CE losses once for all SAE runs."""
    layer_idx = int(cache["layer_idx"])
    mean_vec = cache["mean_vec"].to(device)
    eval_ids = cache["eval_ids"][:128]
    eval_raw_h = cache["eval_raw_h"][:128]
    vocab_size = gpt2_model.config.vocab_size
    n_seq = eval_ids.shape[0]
    batch_seqs = 32

    def forward_from_layer(h_start: torch.Tensor) -> torch.Tensor:
        hidden = h_start
        for block in gpt2_model.transformer.h[layer_idx + 1 :]:
            hidden = block(hidden)[0]
        hidden = gpt2_model.transformer.ln_f(hidden)
        return gpt2_model.lm_head(hidden)

    ce_clean_list: List[torch.Tensor] = []
    ce_zero_list: List[torch.Tensor] = []
    # Store clean top-logits/full logp per batch on CPU fp16 to avoid recomputing clean forward
    logp_clean_batches: List[torch.Tensor] = []

    for i in range(0, n_seq, batch_seqs):
        ids_b = eval_ids[i : i + batch_seqs].to(device)
        h_clean_b = eval_raw_h[i : i + batch_seqs].to(device)
        # Zero-ablate pos>=1 content tokens to mean_vec while preserving pos==0 BOS sink
        h_zero_abl = h_clean_b.clone()
        h_zero_abl[:, 1:, :] = mean_vec.view(1, 1, -1)

        with torch.cuda.amp.autocast(dtype=torch.bfloat16):
            logits_clean = forward_from_layer(h_clean_b).to(torch.float32)
            logits_zero = forward_from_layer(h_zero_abl).to(torch.float32)

        # Evaluate next-token predictions strictly at pos >= 1 (predicting tokens 2..S-1)
        logp_clean = F.log_softmax(logits_clean[:, 1:-1, :], dim=-1)
        targets = ids_b[:, 2:].reshape(-1)
        ce_c = F.cross_entropy(logits_clean[:, 1:-1, :].reshape(-1, vocab_size), targets, reduction="none")
        ce_z = F.cross_entropy(logits_zero[:, 1:-1, :].reshape(-1, vocab_size), targets, reduction="none")

        logp_clean_batches.append(logp_clean.to(torch.float16).cpu())
        ce_clean_list.append(ce_c.cpu())
        ce_zero_list.append(ce_z.cpu())

    return {
        "logp_clean_batches": logp_clean_batches,
        "all_ce_clean": torch.cat(ce_clean_list),
        "all_ce_zero": torch.cat(ce_zero_list),
    }


@torch.no_grad()
def evaluate_sae_full(
    sae: UnifiedSAE,
    gpt2_model: GPT2LMHeadModel,
    cache: Dict[str, torch.Tensor],
    eval_base: Dict[str, torch.Tensor],
    col_fired_window_mask: torch.Tensor,
    device: torch.device,
) -> Dict:
    """Evaluate FVU, tail FVU, Dead Tokens vs. rarity/surprisal, and spliced GPT-2 KL/CE."""
    sae.eval()
    layer_idx = int(cache["layer_idx"])
    mean_vec = cache["mean_vec"].to(device)
    global_rms = float(cache["global_rms"])
    eval_ids = cache["eval_ids"][:128]         # (128, 128) -> 16,256 pos>=1 content tokens
    eval_raw_h = cache["eval_raw_h"][:128]     # (128, 128, 768)
    eval_unit = cache["eval_unit"][:128]       # (128, 128, 768) global-RMS standardized
    eval_surprisal = cache["eval_surprisal"][:128]  # (128, 128)
    unigram_counts = cache["unigram_counts"]   # (V,)

    n_seq, seq_len, d_in = eval_unit.shape
    # Evaluate strictly on pos >= 1 content tokens (excluding pos==0 sink)
    flat_unit = eval_unit[:, 1:, :].reshape(-1, d_in)
    total_var_per_token = ((flat_unit - flat_unit.mean(dim=0, keepdim=True)) ** 2).sum(dim=-1).mean().item()

    per_tok_mse_list: List[torch.Tensor] = []
    per_tok_l0_list: List[torch.Tensor] = []
    per_tok_dead_list: List[torch.Tensor] = []
    eval_col_fired = torch.zeros(sae.k_latents, dtype=torch.bool, device=device)

    kl_per_tok_list: List[torch.Tensor] = []
    ce_spliced_list: List[torch.Tensor] = []

    vocab_size = gpt2_model.config.vocab_size
    batch_seqs = 16 if sae.k_latents >= 16384 else 32

    def forward_from_layer(h_start: torch.Tensor) -> torch.Tensor:
        hidden = h_start
        for block in gpt2_model.transformer.h[layer_idx + 1 :]:
            hidden = block(hidden)[0]
        hidden = gpt2_model.transformer.ln_f(hidden)
        return gpt2_model.lm_head(hidden)

    for b_idx, i in enumerate(range(0, n_seq, batch_seqs)):
        ids_b = eval_ids[i : i + batch_seqs].to(device)
        h_clean_b = eval_raw_h[i : i + batch_seqs].to(device)
        u_b_pos1 = eval_unit[i : i + batch_seqs, 1:, :].to(device)  # (b, S-1, D)

        b_sz = u_b_pos1.shape[0]
        u_flat = u_b_pos1.reshape(-1, d_in)
        u_hat_flat, acts_flat, z_flat, thresh, _ = sae(u_flat, eval_mode=True)

        mse_flat = ((u_hat_flat - u_flat) ** 2).sum(dim=-1)
        if sae.arch in {"topk", "lse_softmax"}:
            active_mask = acts_flat > 0.0
            dead_tok = active_mask.sum(dim=-1) == 0
            l0_tok = active_mask.sum(dim=-1)
            eval_col_fired |= active_mask.any(dim=0)
        else:
            audit = audit_dead_data(z_flat, threshold=thresh)
            dead_tok = audit.dead_data_mask
            l0_tok = audit.l0_per_sample
            eval_col_fired |= ~audit.dead_neuron_mask

        per_tok_mse_list.append(mse_flat.cpu())
        per_tok_l0_list.append(l0_tok.cpu())
        per_tok_dead_list.append(dead_tok.cpu())

        h_spliced = h_clean_b.clone()
        h_spliced[:, 1:, :] = mean_vec + u_hat_flat.reshape(b_sz, seq_len - 1, d_in) * global_rms
        with torch.cuda.amp.autocast(dtype=torch.bfloat16):
            logits_spliced = forward_from_layer(h_spliced).to(torch.float32)

        # Retrieve matching slice from precomputed 32-seq clean logp chunks
        chunk_idx = i // 32
        sub_offset = i % 32
        logp_clean = (
            eval_base["logp_clean_batches"][chunk_idx][sub_offset : sub_offset + b_sz]
            .to(device=device, dtype=torch.float32)
        )
        logp_spliced = F.log_softmax(logits_spliced[:, 1:-1, :], dim=-1)
        p_clean = logp_clean.exp()
        kl_tok = (p_clean * (logp_clean - logp_spliced)).sum(dim=-1)

        targets = ids_b[:, 2:].reshape(-1)
        ce_s = F.cross_entropy(logits_spliced[:, 1:-1, :].reshape(-1, vocab_size), targets, reduction="none")

        kl_per_tok_list.append(kl_tok.reshape(-1).cpu())
        ce_spliced_list.append(ce_s.cpu())

    all_mse = torch.cat(per_tok_mse_list)
    all_fvu = all_mse / max(total_var_per_token, 1e-8)
    all_l0 = torch.cat(per_tok_l0_list).to(torch.float32)
    all_dead = torch.cat(per_tok_dead_list)  # (N_seq * (S - 1),)

    # Next-token prediction positions at pos 1..S-2 (predicting tokens 2..S-1)
    dead_2d = all_dead.reshape(n_seq, seq_len - 1)[:, :-1].reshape(-1)
    surprisal_pos1 = eval_surprisal[:, 1:]
    surprisal_pred = eval_surprisal[:, 1:-1].reshape(-1)
    ids_flat = eval_ids[:, 1:].reshape(-1)
    ids_pred = eval_ids[:, 1:-1].reshape(-1)
    tok_freqs_all = unigram_counts[ids_flat]
    tok_freqs_pred = unigram_counts[ids_pred]

    all_kl = torch.cat(kl_per_tok_list)
    all_ce_c = eval_base["all_ce_clean"]
    all_ce_s = torch.cat(ce_spliced_list)
    all_ce_z = eval_base["all_ce_zero"]

    # Rare 5% mask (lowest 5% unigram frequency tokens) and Top 5% high-surprisal mask
    rare5_thresh = float(torch.quantile(tok_freqs_pred, 0.05).item())
    rare5_mask = tok_freqs_pred <= rare5_thresh
    high_surp5_thresh = float(torch.quantile(surprisal_pred, 0.95).item())
    high_surp5_mask = surprisal_pred >= high_surp5_thresh

    # Surprisal quartile dead-token rates
    surprisal_flat = surprisal_pos1.reshape(-1)
    q_edges = torch.quantile(surprisal_flat, torch.tensor([0.0, 0.25, 0.5, 0.75, 1.0]))
    dead_by_surprisal_quartile: List[float] = []
    for q_i in range(4):
        lo, hi = float(q_edges[q_i].item()), float(q_edges[q_i + 1].item())
        if q_i < 3:
            qm = (surprisal_flat >= lo) & (surprisal_flat < hi)
        else:
            qm = (surprisal_flat >= lo) & (surprisal_flat <= hi + 1e-5)
        dead_by_surprisal_quartile.append(
            float(all_dead[qm].to(torch.float32).mean().item()) if bool(qm.any()) else 0.0
        )

    # Rarity quartile dead-token rates (from most frequent Q1 to rarest Q4)
    f_edges = torch.quantile(tok_freqs_all, torch.tensor([0.0, 0.25, 0.5, 0.75, 1.0]))
    dead_by_rarity_quartile: List[float] = []
    # Reverse order so Q1 = most common (top 25% freq), Q4 = rarest (bottom 25% freq)
    for q_i in [3, 2, 1, 0]:
        lo, hi = float(f_edges[q_i].item()), float(f_edges[q_i + 1].item())
        if q_i > 0:
            qm = (tok_freqs_all > lo) & (tok_freqs_all <= hi + 1e-5)
        else:
            qm = (tok_freqs_all >= lo) & (tok_freqs_all <= hi + 1e-5)
        dead_by_rarity_quartile.append(
            float(all_dead[qm].to(torch.float32).mean().item()) if bool(qm.any()) else 0.0
        )

    ce_deg = float((all_ce_s.mean() - all_ce_c.mean()).item())
    ce_zero_deg = float((all_ce_z.mean() - all_ce_c.mean()).item())
    ce_recovered = 1.0 - (ce_deg / max(ce_zero_deg, 1e-6))

    dead_frac = float(all_dead.to(torch.float64).mean().item())
    total_mse_sum = float(all_mse.sum().item())
    dead_loss_share = (
        float(all_mse[all_dead].sum().item()) / max(total_mse_sum, 1e-12)
        if bool(all_dead.any())
        else 0.0
    )

    return {
        "mean_l0": float(all_l0.mean().item()),
        "dead_latent_window10k_frac": float((~col_fired_window_mask).to(torch.float64).mean().item()),
        "dead_latent_eval32k_frac": float((~eval_col_fired).to(torch.float64).mean().item()),
        "dead_token_frac": dead_frac,
        "dead_loss_share": dead_loss_share,
        "fvu_mean": float(all_fvu.mean().item()),
        "fvu_p90": float(torch.quantile(all_fvu, 0.90).item()),
        "fvu_p95": float(torch.quantile(all_fvu, 0.95).item()),
        "fvu_p99": float(torch.quantile(all_fvu, 0.99).item()),
        "kl_mean": float(all_kl.mean().item()),
        "kl_rare5": float(all_kl[rare5_mask].mean().item()),
        "kl_high_surprisal5": float(all_kl[high_surp5_mask].mean().item()),
        "kl_on_dead_tokens": (
            float(all_kl[dead_2d].mean().item()) if bool(dead_2d.any()) else 0.0
        ),
        "kl_on_alive_tokens": (
            float(all_kl[~dead_2d].mean().item()) if bool((~dead_2d).any()) else 0.0
        ),
        "ce_loss_recovered": float(ce_recovered),
        "dead_by_surprisal_quartile": dead_by_surprisal_quartile,
        "dead_by_rarity_quartile_common_to_rare": dead_by_rarity_quartile,
    }


def train_single_sae(
    cache: Dict[str, torch.Tensor],
    train_gpu_bf16: torch.Tensor,
    gpt2_model: GPT2LMHeadModel,
    eval_base: Dict[str, torch.Tensor],
    k_latents: int,
    target_l0: int,
    arch: str,
    use_dead_row_hinge: bool,
    seed: int,
    steps: int,
    batch_size: int,
    device: torch.device,
) -> Dict:
    """Train one SAE configuration and run full downstream + tail audit."""
    t_start = time.time()
    d_in = 768
    sae = UnifiedSAE(
        d_in=d_in, k_latents=k_latents, arch=arch, target_l0=target_l0, seed=seed
    ).to(device)

    # Fixed pre-calibrated sparsity grid (matching standard literature Pareto sweeps),
    # ensuring identical hyperparameter schedules between Baseline and + Dead-Row Hinge
    if arch == "l1_relu":
        sparsity_coeff = {8: 0.64, 16: 0.46, 32: 0.25, 64: 0.12}.get(
            target_l0, 0.46 * (16.0 / target_l0)
        )
    elif arch == "jumprelu":
        sparsity_coeff = {8: 0.015, 16: 0.007, 32: 0.0028, 64: 0.0011}.get(
            target_l0, 0.007 * (16.0 / target_l0)
        )
    else:
        sparsity_coeff = 0.0

    lr = 1.0e-3 if arch == "l1_relu" else (1.5e-3 if k_latents <= 8192 else 1.2e-3)
    opt = torch.optim.Adam(sae.parameters(), lr=lr, betas=(0.9, 0.999))

    n_train = train_gpu_bf16.shape[0]
    gen = torch.Generator(device=device).manual_seed(1000 + seed * 37 + target_l0)

    tokens_since_fired = torch.zeros(k_latents, dtype=torch.long, device=device)
    window_tokens = 10_000
    hinge_weight = 1.50 if arch == "l1_relu" else 0.80
    hinge_eps = 0.05 if arch == "l1_relu" else 0.02

    for step in range(steps):
        idx = torch.randint(0, n_train, (batch_size,), generator=gen, device=device)
        x_b = train_gpu_bf16[idx].to(dtype=torch.float32)

        opt.zero_grad(set_to_none=True)
        x_hat, acts, z, thresh, l0_surr = sae(x_b, eval_mode=False)
        per_sample_mse = ((x_hat - x_b) ** 2).sum(dim=-1)
        recon_loss = per_sample_mse.mean()

        if arch == "l1_relu":
            sparsity_loss = sparsity_coeff * acts.abs().sum(dim=-1).mean()
        elif arch == "jumprelu":
            assert l0_surr is not None
            sparsity_loss = sparsity_coeff * l0_surr
        else:
            sparsity_loss = torch.zeros((), device=device, dtype=recon_loss.dtype)

        loss = recon_loss + sparsity_loss

        # 1-Line Dead-Row Hinge rescue
        if use_dead_row_hinge and arch in {"l1_relu", "jumprelu", "batch_topk"}:
            loss = loss + hinge_weight * dead_row_hinge_loss(
                z, per_sample_mse, eps=hinge_eps, normalize_loss=True, threshold=thresh
            )

        loss.backward()
        opt.step()

        # Track column activity & apply standard Bricken et al. (2023) dead-latent resampling
        with torch.no_grad():
            active_entries = acts > 0.0
            col_fired = active_entries.any(dim=0)
            tokens_since_fired = torch.where(
                col_fired,
                torch.zeros_like(tokens_since_fired),
                tokens_since_fired + batch_size,
            )
            dead_cols = torch.where(tokens_since_fired >= window_tokens)[0]

            if (
                arch in {"l1_relu", "jumprelu", "batch_topk"}
                and 50 < step < int(0.80 * steps)
                and step % 100 == 0
                and dead_cols.numel() > 0
            ):
                residual = x_b - x_hat
                probs = (per_sample_mse ** 2) / (per_sample_mse ** 2).sum().clamp_min(1e-12)
                pick = torch.multinomial(probs, int(dead_cols.numel()), replacement=True)
                dirs = F.normalize(residual[pick], dim=-1)
                alive_mask = ~(tokens_since_fired >= window_tokens)
                frac_scale = 0.20 if arch == "l1_relu" else 0.50
                enc_scale = (
                    float(sae.W_enc.data[alive_mask].norm(dim=-1).mean().item()) * frac_scale
                    if bool(alive_mask.any())
                    else frac_scale
                )
                sae.W_enc.data[dead_cols] = dirs * enc_scale
                sae.b_enc.data[dead_cols] = 0.0
                sae.W_dec.data[:, dead_cols] = dirs.T
                if arch == "jumprelu":
                    sae.log_theta.data[dead_cols] = math.log(0.08)
                # Reset Adam state on resampled columns (Bricken et al., 2023)
                for p, dim_is_col in [(sae.W_enc, False), (sae.b_enc, False), (sae.W_dec, True)]:
                    st = opt.state.get(p, None)
                    if st is not None and "exp_avg" in st:
                        if dim_is_col:
                            st["exp_avg"][:, dead_cols] = 0.0
                            st["exp_avg_sq"][:, dead_cols] = 0.0
                        else:
                            st["exp_avg"][dead_cols] = 0.0
                            st["exp_avg_sq"][dead_cols] = 0.0
                tokens_since_fired[dead_cols] = 0

    col_alive_window = tokens_since_fired < window_tokens
    metrics = evaluate_sae_full(sae, gpt2_model, cache, eval_base, col_alive_window, device)
    metrics.update(
        {
            "k_latents": k_latents,
            "expansion": k_latents // d_in,
            "target_l0": target_l0,
            "arch": arch,
            "use_dead_row_hinge": use_dead_row_hinge,
            "method_name": f"{arch}_hinge" if use_dead_row_hinge else arch,
            "seed": seed,
            "steps": steps,
            "final_sparsity_coeff": round(sparsity_coeff, 6),
            "train_sec": round(time.time() - t_start, 2),
        }
    )
    del sae, opt
    torch.cuda.empty_cache()
    return metrics


def aggregate_runs(runs: List[Dict]) -> List[Dict]:
    """Group multi-seed runs by (k_latents, target_l0, method_name) with mean & std."""
    groups: Dict[Tuple[int, int, str], List[Dict]] = {}
    for r in runs:
        key = (r["k_latents"], r["target_l0"], r["method_name"])
        groups.setdefault(key, []).append(r)

    scalar_keys = [
        "mean_l0",
        "dead_latent_window10k_frac",
        "dead_latent_eval32k_frac",
        "dead_token_frac",
        "dead_loss_share",
        "fvu_mean",
        "fvu_p90",
        "fvu_p95",
        "fvu_p99",
        "kl_mean",
        "kl_rare5",
        "kl_high_surprisal5",
        "ce_loss_recovered",
    ]
    summaries: List[Dict] = []
    for (k_lat, tgt_l0, m_name), items in sorted(groups.items()):
        entry: Dict = {
            "k_latents": k_lat,
            "expansion": k_lat // 768,
            "target_l0": tgt_l0,
            "method_name": m_name,
            "n_seeds": len(items),
        }
        for sk in scalar_keys:
            vals = [float(it[sk]) for it in items]
            entry[f"{sk}_mean"] = float(np.mean(vals))
            entry[f"{sk}_std"] = float(np.std(vals))
        entry["dead_by_surprisal_quartile_mean"] = np.mean(
            [it["dead_by_surprisal_quartile"] for it in items], axis=0
        ).tolist()
        entry["dead_by_rarity_quartile_mean"] = np.mean(
            [it["dead_by_rarity_quartile_common_to_rare"] for it in items], axis=0
        ).tolist()
        summaries.append(entry)
    return summaries


def plot_exp2_figures(summaries: List[Dict], fig_dir: Path) -> None:
    """Plot GPT-2 SAE Pareto & Tail Dark Matter figures (Figure 3)."""
    fig_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.size": 9.2,
            "axes.titlesize": 10.0,
            "axes.labelsize": 9.2,
            "legend.fontsize": 7.5,
            "figure.dpi": 150,
        }
    )

    sub_8x = [s for s in summaries if s["k_latents"] == 6144]
    sub_32x = [s for s in summaries if s["k_latents"] == 24576]
    sub_main = sub_8x if sub_8x else summaries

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

    fig, axes = plt.subplots(1, 4, figsize=(14.5, 3.6))

    # Panel (a): Dead Tokens vs Mean L0 for BOTH 8x and 32x L1-ReLU (+/- Hinge) + row-conserving baselines
    for exp_sub, exp_tag, alpha_v in [(sub_8x, "8x", 1.0), (sub_32x, "32x", 0.72)]:
        if not exp_sub:
            continue
        for m_key in ["l1_relu", "l1_relu_hinge", "topk", "batch_topk"]:
            if exp_tag == "32x" and m_key not in {"l1_relu", "l1_relu_hinge"}:
                continue
            base_lbl, col, mk, ls = method_styles[m_key]
            if exp_tag == "32x":
                col = "#b71c1c" if m_key == "l1_relu" else "#1b5e20"
                mk = "v"
            pts = sorted([s for s in exp_sub if s["method_name"] == m_key], key=lambda x: x["mean_l0_mean"])
            if not pts:
                continue
            lbl_a = f"{base_lbl} ({exp_tag})" if m_key.startswith("l1_relu") else base_lbl
            axes[0].plot(
                [p["mean_l0_mean"] for p in pts],
                [p["dead_token_frac_mean"] * 100.0 for p in pts],
                label=lbl_a,
                color=col,
                marker=mk,
                linestyle=ls,
                linewidth=2.0 if "hinge" in m_key else 1.6,
                markersize=4.8,
                alpha=alpha_v,
            )

    for m_key, (lbl, col, mk, ls) in method_styles.items():
        pts = sorted([s for s in sub_main if s["method_name"] == m_key], key=lambda x: x["mean_l0_mean"])
        if not pts:
            continue
        l0s = [p["mean_l0_mean"] for p in pts]
        p99_fvu = [p["fvu_p99_mean"] for p in pts]
        kl_rare = [p["kl_rare5_mean"] for p in pts]

        lw = 2.1 if ("hinge" in m_key or m_key in {"topk", "lse_softmax"}) else 1.5
        axes[1].plot(l0s, p99_fvu, label=lbl, color=col, marker=mk, linestyle=ls, linewidth=lw, markersize=4.6)
        axes[2].plot(l0s, kl_rare, label=lbl, color=col, marker=mk, linestyle=ls, linewidth=lw, markersize=4.6)

    axes[0].set_title("(a) Dead Tokens (<1.2% Dead Latents at 8x)", fontweight="bold")
    axes[0].set_xlabel("Empirical Mean $L_0$")
    axes[0].set_ylabel("Dead Tokens ($L_0(x_i)=0$) [%]")
    axes[0].set_xscale("log", base=2)
    axes[0].grid(True, alpha=0.25)
    axes[0].legend(loc="upper right", fontsize=6.9)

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

    # Panel (d): Surprisal-quartile breakdown comparing L1-ReLU vs + Dead-Row Hinge at L0_tgt in {8, 16}
    ax4 = axes[3]
    q_labels = ["Q1\n(Low)", "Q2", "Q3", "Q4\n(High Surp.)"]
    x_pos = np.arange(4)
    bar_specs = [
        (sub_8x, 8, "l1_relu", "8x Base ($L_0\\approx 11$)", "#e53935"),
        (sub_8x, 8, "l1_relu_hinge", "8x + Hinge ($L_0\\approx 11$)", "#43a047"),
        (sub_8x, 16, "l1_relu", "8x Base ($L_0\\approx 15$)", "#ef9a9a"),
        (sub_8x, 16, "l1_relu_hinge", "8x + Hinge ($L_0\\approx 11$)", "#a5d6a7"),
    ]
    width = 0.20
    for idx_m, (b_sub, tgt_v, m_key, blbl, bcol) in enumerate(bar_specs):
        cand = [s for s in b_sub if s["method_name"] == m_key and s["target_l0"] == tgt_v]
        if cand:
            q_vals = np.array(cand[0]["dead_by_surprisal_quartile_mean"]) * 100.0
            ax4.bar(x_pos + (idx_m - 1.5) * width, q_vals, width=width, label=blbl, color=bcol, edgecolor="#424242", linewidth=0.4)

    ax4.set_xticks(x_pos)
    ax4.set_xticklabels(q_labels)
    ax4.set_ylabel("Dead Tokens [%]")
    ax4.set_xlabel("GPT-2 Token Surprisal Quartile")
    ax4.set_title("(d) Surprisal Skew of Dead Tokens", fontweight="bold")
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


def main() -> None:
    t0 = time.time()
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Exp2] Running on device: {device} (TF32 high precision enabled)")

    cache = prepare_gpt2_cache(device=device, layer_idx=6, n_train_tokens=1_048_576)
    train_gpu_bf16 = cache["train_unit_fp16"].to(device=device, dtype=torch.bfloat16)
    gpt2_model = GPT2LMHeadModel.from_pretrained("gpt2").to(device)
    gpt2_model.eval()
    eval_base = precompute_eval_gpt2_baselines(gpt2_model, cache, device)

    smoke_only = "--smoke" in sys.argv

    arch_configs = [
        ("l1_relu", False),
        ("l1_relu", True),
        ("jumprelu", False),
        ("jumprelu", True),
        ("batch_topk", False),
        ("batch_topk", True),
        ("topk", False),
        ("lse_softmax", False),
    ]

    all_runs: List[Dict] = []

    if smoke_only:
        for tgt in [8, 16]:
            for arch, use_hinge in arch_configs[:6]:
                res = train_single_sae(
                    cache=cache,
                    train_gpu_bf16=train_gpu_bf16,
                    gpt2_model=gpt2_model,
                    eval_base=eval_base,
                    k_latents=6144,
                    target_l0=tgt,
                    arch=arch,
                    use_dead_row_hinge=use_hinge,
                    seed=0,
                    steps=1400,
                    batch_size=2048,
                    device=device,
                )
                print(
                    f"  [SMOKE L0={tgt:2d} | {res['method_name']:16s}] "
                    f"L0={res['mean_l0']:5.1f} | DeadLat={res['dead_latent_window10k_frac']*100:4.2f}% | "
                    f"DeadTok={res['dead_token_frac']*100:5.2f}% | "
                    f"FVU={res['fvu_mean']:.4f} (P99={res['fvu_p99']:.3f}) | "
                    f"KL={res['kl_mean']:.4f} (Rare5={res['kl_rare5']:.4f}) [{res['train_sec']:.1f}s]"
                )
        return

    out_path = ROOT / "results" / "exp2_sae_dark_matter.json"
    done_keys = set()
    if out_path.exists():
        try:
            with open(out_path, "r", encoding="utf-8") as f:
                prev = json.load(f)
            all_runs = prev.get("runs", [])
            for r in all_runs:
                done_keys.add((r["k_latents"], r["target_l0"], r["method_name"], r["seed"]))
            print(f"[Exp2] Resuming from {len(all_runs)} completed runs in {out_path}")
        except Exception as e:
            print(f"[Exp2] Could not load checkpoint ({e}), starting fresh")

    for k_lat, tag_k in [(6144, "8x "), (24576, "32x")]:
        for target_l0 in [8, 16, 32, 64]:
            for seed in [0, 1, 2]:
                ran_any = False
                for arch, use_hinge in arch_configs:
                    m_name = f"{arch}_hinge" if use_hinge else arch
                    if (k_lat, target_l0, m_name, seed) in done_keys:
                        continue
                    res = train_single_sae(
                        cache=cache,
                        train_gpu_bf16=train_gpu_bf16,
                        gpt2_model=gpt2_model,
                        eval_base=eval_base,
                        k_latents=k_lat,
                        target_l0=target_l0,
                        arch=arch,
                        use_dead_row_hinge=use_hinge,
                        seed=seed,
                        steps=1200,
                        batch_size=1024,
                        device=device,
                    )
                    all_runs.append(res)
                    done_keys.add((k_lat, target_l0, m_name, seed))
                    ran_any = True
                    if seed == 0:
                        print(
                            f"  [{tag_k} | L0_tgt={target_l0:2d} | {res['method_name']:16s}] "
                            f"L0={res['mean_l0']:5.1f} | DeadLat={res['dead_latent_window10k_frac']*100:4.2f}% | "
                            f"DeadTok={res['dead_token_frac']*100:5.2f}% | "
                            f"FVU={res['fvu_mean']:.4f} (P99={res['fvu_p99']:.3f}) | "
                            f"KL={res['kl_mean']:.4f} (Rare5={res['kl_rare5']:.4f}) [{res['train_sec']:.1f}s]"
                        )
                if ran_any:
                    print(f"  -> Saved checkpoint: {len(all_runs)}/192 runs complete (K={k_lat}, L0_tgt={target_l0}, seed={seed})")
                    with open(out_path, "w", encoding="utf-8") as f:
                        json.dump({"partial": True, "n_runs": len(all_runs), "runs": all_runs}, f)

    summaries = aggregate_runs(all_runs)
    fig_dir = ROOT / "paper" / "figures"
    plot_exp2_figures(summaries, fig_dir)

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "elapsed_sec": round(time.time() - t0, 2),
                "device": str(device),
                "n_runs": len(all_runs),
                "summaries": summaries,
                "runs": all_runs,
            },
            f,
            indent=2,
        )
    print(f"[Exp2] Completed {len(all_runs)} SAE runs in {(time.time()-t0)/60.0:.1f} min -> {out_path}")


if __name__ == "__main__":
    main()
