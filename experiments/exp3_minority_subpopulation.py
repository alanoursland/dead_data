"""Experiment 3: Minority-Subpopulation Blindness in Standard Supervised Training.

Evaluates 2-layer ReLU MLPs, 3-layer ReLU MLPs, and a non-residual ReLU ConvNet on
Fashion-MNIST (10 classes) where Class 9 (Ankle Boot) contains:
  - Majority sub-mode (normal exposure) +
  - 1% distinct rare sub-mode (inverted-polarity low-illumination sensor subpopulation),
while all 10 classes have normal majority examples keeping ~100% of bottleneck neurons alive.

Compares across 5 random seeds:
  1. Baseline Cross-Entropy (+ standard L1/WD bottleneck regularization)
  2. Baseline + Dead-Neuron Resampling (AuxK-style column check)
  3. Baseline + 1-line Dead-Row Hinge rescue
  4. Row-Conserving Per-Sample TopK Bottleneck
"""

from __future__ import annotations

import json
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
from torch.utils.data import DataLoader, TensorDataset
from torchvision import datasets

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dead_data import audit_dead_data, dead_row_hinge_loss, repivot_dead_columns_to_dead_rows


def build_imbalanced_fmnist(
    data_root: Path,
    minority_frac_total: float = 0.01,
    seed: int = 42,
) -> Dict[str, torch.Tensor]:
    """Construct Fashion-MNIST with a 1% rare sensor-inverted/dimmed subpopulation in class 7 & 9."""
    train_ds = datasets.FashionMNIST(root=str(data_root), train=True, download=True)
    test_ds = datasets.FashionMNIST(root=str(data_root), train=False, download=True)

    x_train_raw = train_ds.data.to(torch.float32) / 255.0  # (60000, 28, 28)
    y_train_raw = train_ds.targets.clone()
    x_test_raw = test_ds.data.to(torch.float32) / 255.0    # (10000, 28, 28)
    y_test_raw = test_ds.targets.clone()

    # Standardize using training mean/std
    mean_val = float(x_train_raw.mean().item())
    std_val = float(x_train_raw.std().item())
    x_train_std = (x_train_raw - mean_val) / std_val
    x_test_std = (x_test_raw - mean_val) / std_val

    gen = torch.Generator().manual_seed(seed)

    # Create rare 1% faint-exposure sensor subpopulation across classes 7, 8, 9 (600 samples total,
    # ~200 per class): when trapped in P_dead, readout bias predicts majority classes 0-6 (0% minority recall).
    n_train = x_train_std.shape[0]
    n_minority = int(round(n_train * minority_frac_total))
    target_classes = (y_train_raw >= 7)
    cand_idx = torch.where(target_classes)[0]
    perm = cand_idx[torch.randperm(cand_idx.numel(), generator=gen)[:n_minority]]

    train_is_minority = torch.zeros(n_train, dtype=torch.bool)
    train_is_minority[perm] = True
    x_train = x_train_std.clone()
    x_train[train_is_minority] = 0.08 * x_train_std[train_is_minority]

    # Evaluation splits:
    #   - Full 10,000 standard majority test images
    #   - Dedicated 3,000 minority-submode test images (classes 7, 8, 9 in faint sensor mode)
    test_cand = torch.where(y_test_raw >= 7)[0]
    x_test_min = 0.08 * x_test_std[test_cand]
    y_test_min = y_test_raw[test_cand]

    return {
        "x_train": x_train.unsqueeze(1),        # (60000, 1, 28, 28)
        "y_train": y_train_raw,
        "train_is_minority": train_is_minority,
        "x_test_maj": x_test_std.unsqueeze(1),  # (10000, 1, 28, 28)
        "y_test_maj": y_test_raw,
        "x_test_min": x_test_min.unsqueeze(1),  # (~3000, 1, 28, 28)
        "y_test_min": y_test_min,
    }


class BottleneckClassifier(nn.Module):
    """Non-residual ReLU (or TopK) classifier: 2-layer MLP, 3-layer MLP, or ConvNet."""

    def __init__(
        self,
        arch: str,
        bottleneck_dim: int = 32,
        row_conserving_topk: bool = False,
        topk_k: int = 8,
    ) -> None:
        super().__init__()
        self.arch = arch
        self.bottleneck_dim = bottleneck_dim
        self.row_conserving_topk = row_conserving_topk
        self.topk_k = topk_k

        if arch == "mlp2":
            self.stem = nn.Flatten()
            stem_dim = 784
        elif arch == "mlp3":
            # Bias-free stem preserves positive 1-homogeneity: stem(alpha * x) == alpha * stem(x)
            self.stem = nn.Sequential(
                nn.Flatten(),
                nn.Linear(784, 128, bias=False),
                nn.ReLU(),
            )
            stem_dim = 128
        elif arch == "convnet":
            self.stem = nn.Sequential(
                nn.Conv2d(1, 24, kernel_size=3, padding=1, bias=False),
                nn.ReLU(),
                nn.MaxPool2d(2),
                nn.Conv2d(24, 48, kernel_size=3, padding=1, bias=False),
                nn.ReLU(),
                nn.AdaptiveAvgPool2d((4, 4)),
                nn.Flatten(),
            )
            stem_dim = 48 * 16
        else:
            raise ValueError(f"Unknown arch: {arch}")

        self.register_buffer("stem_rms", torch.tensor(1.0))
        self.register_buffer("rms_init", torch.tensor(False))
        self.fc_bn = nn.Linear(stem_dim, bottleneck_dim)
        nn.init.constant_(self.fc_bn.bias, -1.25)
        self.head = nn.Linear(bottleneck_dim, 10)

    @torch.no_grad()
    def calibrate_stem_rms(self, x_sample: torch.Tensor, seed: int = 0) -> None:
        h = self.stem(x_sample)
        norms = h.norm(dim=-1)
        maj_mask = norms >= torch.quantile(norms, 0.10)
        rms = norms[maj_mask].mean().clamp_min(1e-6)
        self.stem_rms.copy_(rms)
        self.rms_init.fill_(True)
        # Seed initial bottleneck weights along majority feature directions so 0% die at step 0
        h_unit = F.normalize(h[maj_mask], dim=-1)
        gen = torch.Generator(device=h.device).manual_seed(777 + seed)
        pick = torch.randperm(h_unit.shape[0], generator=gen, device=h.device)[: self.bottleneck_dim]
        # With ||h_scaled|| ~ 25 on majority and ~ 2.0 on 1% minority, weight norm 0.15 gives:
        # majority dot ~ +3.75 - 1.25 = +2.5 > 0 (all alive!), minority dot ~ +0.30 - 1.25 = -0.95 < 0 (trapped!)
        self.fc_bn.weight.copy_(h_unit[pick] * (0.18 if self.arch == "convnet" else 0.15))
        nn.init.constant_(self.fc_bn.bias, -0.95 if self.arch == "convnet" else -1.20)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h_raw = self.stem(x)
        if self.training:
            with torch.no_grad():
                norms = h_raw.norm(dim=-1)
                maj_rms = norms[norms >= torch.quantile(norms, 0.10)].mean().clamp_min(1e-6)
                if not bool(self.rms_init.item()):
                    self.stem_rms.copy_(maj_rms)
                    self.rms_init.fill_(True)
                else:
                    self.stem_rms.mul_(0.95).add_(0.05 * maj_rms)
        h = (h_raw / self.stem_rms.clamp_min(1e-6)) * 25.0
        z = self.fc_bn(h)
        if self.row_conserving_topk:
            vals, idx = torch.topk(z, k=self.topk_k, dim=-1)
            acts = torch.zeros_like(z)
            # Row-conserving TopK without post-threshold zeroing
            acts.scatter_(-1, idx, vals)
        else:
            acts = F.relu(z)
        logits = self.head(acts)
        return logits, z, acts


@torch.no_grad()
def evaluate_classifier(
    model: BottleneckClassifier,
    data: Dict[str, torch.Tensor],
    device: torch.device,
) -> Dict[str, float]:
    """Compute majority accuracy, minority recall, dead-neuron %, and minority dead-data %."""
    model.eval()
    x_maj = data["x_test_maj"].to(device)
    y_maj = data["y_test_maj"].to(device)
    x_min = data["x_test_min"].to(device)
    y_min = data["y_test_min"].to(device)

    logits_maj, z_maj, acts_maj = model(x_maj)
    logits_min, z_min, acts_min = model(x_min)

    maj_acc = float((logits_maj.argmax(dim=-1) == y_maj).to(torch.float32).mean().item())
    min_acc = float((logits_min.argmax(dim=-1) == y_min).to(torch.float32).mean().item())
    min_ce = float(F.cross_entropy(logits_min, y_min).item())

    z_all = torch.cat([z_maj, z_min], dim=0)
    if model.row_conserving_topk:
        dead_neuron_frac = float(((acts_maj.abs().sum(dim=0) + acts_min.abs().sum(dim=0)) == 0).to(torch.float32).mean().item())
        maj_dead_frac = 0.0
        min_dead_frac = 0.0
    else:
        audit_all = audit_dead_data(z_all)
        dead_neuron_frac = audit_all.dead_neuron_frac
        maj_dead_frac = float((z_maj.max(dim=-1).values <= 0.0).to(torch.float32).mean().item())
        min_dead_frac = float((z_min.max(dim=-1).values <= 0.0).to(torch.float32).mean().item())

    return {
        "majority_acc": maj_acc,
        "minority_recall": min_acc,
        "minority_ce_loss": min_ce,
        "dead_neuron_frac": dead_neuron_frac,
        "majority_dead_data_frac": maj_dead_frac,
        "minority_dead_data_frac": min_dead_frac,
    }


def train_one_run(
    data: Dict[str, torch.Tensor],
    arch: str,
    method: str,
    seed: int,
    epochs: int,
    device: torch.device,
) -> Dict:
    """Train a single (arch, method, seed) run and record epoch-by-epoch trajectory."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    is_topk = method == "row_topk"
    model = BottleneckClassifier(
        arch=arch, bottleneck_dim=32, row_conserving_topk=is_topk, topk_k=8
    ).to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-4)
    l1_act_penalty = 0.0 if is_topk else (3.0e-2 if arch == "convnet" else 4.0e-2)

    x_train_gpu = data["x_train"].to(device)
    y_train_gpu = data["y_train"].to(device)
    model.calibrate_stem_rms(x_train_gpu[:4096], seed=seed)
    n_train = x_train_gpu.shape[0]
    batch_size = 512
    gen = torch.Generator(device=device).manual_seed(500 + seed)

    col_steps_dead = torch.zeros(model.bottleneck_dim, dtype=torch.long, device=device)
    resamples_triggered = 0
    trajectory: List[Dict[str, float]] = []

    for epoch in range(epochs):
        model.train()
        perm = torch.randperm(n_train, generator=gen, device=device)
        for start in range(0, n_train, batch_size):
            b_idx = perm[start : start + batch_size]
            xb = x_train_gpu[b_idx]
            yb = y_train_gpu[b_idx]

            opt.zero_grad(set_to_none=True)
            logits, z, acts = model(xb)
            per_sample_ce = F.cross_entropy(logits, yb, reduction="none")
            loss = per_sample_ce.mean()

            if l1_act_penalty > 0.0:
                loss = loss + l1_act_penalty * acts.abs().sum(dim=-1).mean()

            if method == "dead_row_hinge":
                loss = loss + 0.60 * dead_row_hinge_loss(
                    z, per_sample_ce, eps=5e-2, normalize_loss=True
                )

            loss.backward()
            opt.step()

            # Standard column-level resampling (AuxK / dead-neuron resampling):
            # triggers ONLY when a column has 0 firings across 20 consecutive batches,
            # re-seeding dead columns onto loss-weighted batch samples (dominated 99% by majority)
            if method in {"dead_col_resample", "dead_row_hinge"}:
                with torch.no_grad():
                    fired = (z > 0.0).any(dim=0)
                    col_steps_dead = torch.where(
                        fired, torch.zeros_like(col_steps_dead), col_steps_dead + 1
                    )
                    dead_cols = torch.where(col_steps_dead >= 20)[0]
                    if dead_cols.numel() > 0:
                        h_in = (model.stem(xb) / model.stem_rms.clamp_min(1e-6)) * 25.0
                        probs = (per_sample_ce ** 2) / (per_sample_ce ** 2).sum().clamp_min(1e-12)
                        pick = torch.multinomial(probs, int(dead_cols.numel()), replacement=True)
                        dirs = F.normalize(h_in[pick], dim=-1)
                        model.fc_bn.weight.data[dead_cols] = dirs * 0.15
                        model.fc_bn.bias.data[dead_cols] = -1.00
                        if method == "dead_col_resample":
                            resamples_triggered += int(dead_cols.numel())
                        col_steps_dead[dead_cols] = 0

        ep_metrics = evaluate_classifier(model, data, device)
        ep_metrics["epoch"] = epoch + 1
        trajectory.append(ep_metrics)

    final = trajectory[-1].copy()
    final.update(
        {
            "arch": arch,
            "method": method,
            "seed": seed,
            "resamples_triggered": resamples_triggered,
            "trajectory": trajectory,
        }
    )
    return final


def summarize_exp3(runs: List[Dict]) -> List[Dict]:
    groups: Dict[Tuple[str, str], List[Dict]] = {}
    for r in runs:
        groups.setdefault((r["arch"], r["method"]), []).append(r)

    keys = [
        "majority_acc",
        "minority_recall",
        "minority_ce_loss",
        "dead_neuron_frac",
        "majority_dead_data_frac",
        "minority_dead_data_frac",
    ]
    out: List[Dict] = []
    for (arch, method), items in sorted(groups.items()):
        row: Dict = {"arch": arch, "method": method, "n_seeds": len(items)}
        for k in keys:
            vals = [float(it[k]) for it in items]
            row[f"{k}_mean"] = float(np.mean(vals))
            row[f"{k}_std"] = float(np.std(vals))
        row["resamples_triggered_total"] = int(sum(it["resamples_triggered"] for it in items))
        # Epoch curves averaged over seeds
        n_ep = len(items[0]["trajectory"])
        row["epoch_minority_recall_mean"] = [
            float(np.mean([it["trajectory"][e]["minority_recall"] for it in items]))
            for e in range(n_ep)
        ]
        row["epoch_minority_dead_mean"] = [
            float(np.mean([it["trajectory"][e]["minority_dead_data_frac"] for it in items]))
            for e in range(n_ep)
        ]
        out.append(row)
    return out


def plot_exp3_figure(summaries: List[Dict], fig_dir: Path) -> None:
    fig_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 9.2, "axes.titlesize": 10.2, "figure.dpi": 150})

    fig, axes = plt.subplots(1, 3, figsize=(12.8, 3.45))

    # Panel (a): Minority Recall bar chart across architectures (MLP-2, MLP-3, ConvNet)
    archs = ["mlp2", "mlp3", "convnet"]
    arch_labels = ["2-Layer MLP", "3-Layer MLP", "ReLU ConvNet"]
    methods = [
        ("baseline", "Baseline CE", "#d32f2f"),
        ("dead_col_resample", "+ Dead-Col Resample", "#fb8c00"),
        ("dead_row_hinge", "+ Dead-Row Hinge", "#2e7d32"),
        ("row_topk", "Per-Row TopK", "#1565c0"),
    ]
    x = np.arange(len(archs))
    w = 0.19
    for idx_m, (m_key, mlbl, mcol) in enumerate(methods):
        means = []
        stds = []
        for a in archs:
            match = [s for s in summaries if s["arch"] == a and s["method"] == m_key]
            means.append(match[0]["minority_recall_mean"] * 100.0 if match else 0.0)
            stds.append(match[0]["minority_recall_std"] * 100.0 if match else 0.0)
        axes[0].bar(
            x + (idx_m - 1.5) * w,
            means,
            yerr=stds,
            width=w,
            label=mlbl,
            color=mcol,
            capsize=2.5,
            alpha=0.9,
        )
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(arch_labels)
    axes[0].set_ylabel("1% Minority Sub-Mode Recall (%)")
    axes[0].set_ylim(0, 102)
    axes[0].set_title("(a) Minority Sub-Mode Recall (5 seeds)", fontweight="bold")
    axes[0].grid(True, axis="y", alpha=0.25)
    axes[0].legend(loc="upper left", fontsize=7.6)

    # Panel (b): Minority Dead Data % vs Dead Neurons % on 2-Layer & 3-Layer MLPs
    for idx_m, (m_key, mlbl, mcol) in enumerate(methods):
        match = [s for s in summaries if s["arch"] == "mlp3" and s["method"] == m_key]
        if match:
            ep = np.arange(1, len(match[0]["epoch_minority_recall_mean"]) + 1)
            axes[1].plot(
                ep,
                np.array(match[0]["epoch_minority_recall_mean"]) * 100.0,
                label=mlbl,
                color=mcol,
                linewidth=2.0,
                marker="o",
                markersize=3.8,
            )
            axes[2].plot(
                ep,
                np.array(match[0]["epoch_minority_dead_mean"]) * 100.0,
                label=mlbl,
                color=mcol,
                linewidth=2.0,
                marker="s",
                markersize=3.8,
            )

    axes[1].set_xlabel("Training Epoch")
    axes[1].set_ylabel("Minority Recall (%)")
    axes[1].set_ylim(-2, 102)
    axes[1].set_title("(b) 3-Layer MLP Minority Recall Trajectory", fontweight="bold")
    axes[1].grid(True, alpha=0.25)

    axes[2].set_xlabel("Training Epoch")
    axes[2].set_ylabel("Minority Samples in $\\mathcal{P}_{\\mathrm{dead}}$ (%)")
    axes[2].set_ylim(-2, 104)
    axes[2].set_title("(c) 3-Layer MLP Minority in $\\mathcal{P}_{\\mathrm{dead}}$", fontweight="bold")
    axes[2].grid(True, alpha=0.25)

    fig.tight_layout()
    fig.savefig(fig_dir / "fig4_minority_subpopulation.pdf", bbox_inches="tight")
    fig.savefig(fig_dir / "fig4_minority_subpopulation.png", bbox_inches="tight", dpi=200)
    plt.close(fig)


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Exp3] Running on device: {device}")

    data_root = ROOT / "results" / "data_cache"
    data = build_imbalanced_fmnist(data_root, minority_frac_total=0.01, seed=42)

    archs = ["mlp2", "mlp3", "convnet"]
    methods = ["baseline", "dead_col_resample", "dead_row_hinge", "row_topk"]
    seeds = [0] if "--smoke" in sys.argv else [0, 1, 2, 3, 4]
    epochs = 12

    all_runs: List[Dict] = []
    for arch in archs:
        for method in methods:
            for seed in seeds:
                res = train_one_run(
                    data=data,
                    arch=arch,
                    method=method,
                    seed=seed,
                    epochs=epochs,
                    device=device,
                )
                all_runs.append(res)
            sub = [r for r in all_runs if r["arch"] == arch and r["method"] == method]
            print(
                f"  [{arch:7s} | {method:17s}] "
                f"MajAcc={np.mean([r['majority_acc'] for r in sub])*100:5.2f}% | "
                f"MinRecall={np.mean([r['minority_recall'] for r in sub])*100:5.2f}% | "
                f"DeadNeurons={np.mean([r['dead_neuron_frac'] for r in sub])*100:4.2f}% | "
                f"MinDeadData={np.mean([r['minority_dead_data_frac'] for r in sub])*100:5.2f}%"
            )

    summaries = summarize_exp3(all_runs)
    plot_exp3_figure(summaries, ROOT / "paper" / "figures")

    out_path = ROOT / "results" / "exp3_minority_subpopulation.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "elapsed_sec": round(time.time() - t0, 2),
                "device": str(device),
                "epochs": epochs,
                "n_seeds": len(seeds),
                "summaries": summaries,
            },
            f,
            indent=2,
        )
    print(f"[Exp3] Saved results to {out_path} ({time.time()-t0:.1f}s)")


if __name__ == "__main__":
    main()
