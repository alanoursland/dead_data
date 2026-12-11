# Nobody Needs Dead Data (But Many Models Have It)

**Row–Column Collapse Duality and Gradient-Blind Polytopes in Thresholded Neural Layers** — *Alan Oursland*

Given an input batch $X \in \mathbb{R}^{N \times D}$ and a thresholded linear layer (`ReLU`, `JumpReLU`, `BatchTopK`) with pre-activation matrix

$$Z \in \mathbb{R}^{N \times K}, \qquad Z_{ik} = w_k^\top x_i + b_k,$$

deep learning monitors and mitigates **column collapse**, while overlooking its matrix-transpose dual—**row collapse**:

| Collapse Mode | Matrix Condition | Geometric Meaning | Gradient Consequence | Caught by `AuxK` / `Ghost Grads`? |
| :--- | :--- | :--- | :--- | :--- |
| **Dead Neuron** *(Column $k$)* | $\max_{1 \le i \le N} Z_{ik} \le 0$ | Half-space $\{x : w_k^\top x + b_k > 0\}$ misses all data | $\nabla_{w_k, b_k}\mathcal{L} = \mathbf{0}$ | **Yes** |
| **Dead Data** *(Row $i$)* | $\max_{1 \le k \le K} Z_{ik} \le 0$ | Sample $x_i$ lies inside the convex **Blind Polytope** $\mathcal{P}_{\text{dead}}(W,b) = \bigcap_{k=1}^K \{x : w_k^\top x + b_k \le 0\}$ | $z(x_i) = \mathbf{0}$ and $\nabla_{W, b}\ell(x_i) = \mathbf{0}$ *(even when $\ell(x_i) \gg 0$)* | **No** *(0% columns can be dead while many rows are dead)* |

**Core Thesis:** A network can have **0% Dead Neurons**—every feature fires healthily on common clusters, so standard dead-latent monitors never trigger—while trapping rare, anomalous, or high-surprisal tail inputs inside $\mathcal{P}_{\text{dead}}(W, b)$, rendering them permanently invisible to gradient descent.

---

## Key Mathematical & Empirical Claims

1. **High-Dimensional Spherical-Cap Separation (Theorem 1):**
   On unit-normalized representations $x, w_k \in \mathbb{S}^{D-1}$ with sparsity bias $b_k = -\tau$ ($\tau \in (0, 1)$), each unit covers a spherical cap of measure at most $\exp(-(D-1)\tau^2/2)$. Whenever $\tau > \sqrt{\frac{2\ln K}{D-1}}$ (e.g., $\tau > 0.17$ at $D = 768, K = 32{,}768$), every one of the $K$ features can remain active (`0% Dead Neurons`) while $1 - K e^{-(D-1)\tau^2/2} \to 100\%$ of $\mathbb{S}^{D-1}$ lies inside $\mathcal{P}_{\text{dead}}(W, b)$.

2. **Exact Gradient Annihilation & Layer-Local Identity Collapse (Theorem 2):**
   - **Non-residual bottlenecks** (`ReLU` / `JumpReLU` / `BatchTopK` Sparse Autoencoders, MLPs, metric encoders): Any $x_i \in \mathrm{int}(\mathcal{P}_{\text{dead}})$ reconstructs only the static bias $\hat{x}_i = b_{\text{dec}}$ and transmits **exact zero gradient** to all encoder and decoder weights ($\nabla_{W_{\text{enc}}, b_{\text{enc}}, W_{\text{dec}}} \ell_i = \mathbf{0}$), acting as an irreducible tail-error sink ("SAE dark matter").
   - **Residual blocks** ($y = x + W_2\,\mathrm{ReLU}(W_1 x + b_1)$ in Transformer FFNs): Any token $x_i \in \mathcal{P}_{\text{dead}}^{(\ell)}$ is **layer-locally dead** ($\nabla_{\theta_\ell}\mathcal{L}(x_i) = \mathbf{0}$), forcing block $\ell$ to act permanently as the identity map on $x_i$.

3. **Two Provable Cures — Row Conservation vs. Data-Side Ghost Grads (Theorem 3):**
   - **Architectural Row Conservation:** Per-row competitive layers—`LogSumExp` / `Softmax` Neural EM ($\sum_{k=1}^K r_{ik} \equiv 1$) and per-token `TopK` ($L_0(x_i) = k \ge 1$)—enforce $\mathcal{P}_{\text{dead}} = \emptyset$ identically, explaining from first principles why per-token `TopK` avoids the low-$L_0$ tail breakdown of $L_1$-`ReLU`, `JumpReLU`, and `BatchTopK` SAEs.
   - **1-Line Drop-In Rescue (`Dead-Row Hinge` = Data-Side Ghost Grads):**
     $$\mathcal{L}_{\text{rescue}}(x_i) \;=\; \mathbf{1}\!\Big[\max_k Z_{ik} \le 0\Big] \cdot \mathrm{stopgrad}(\ell_i) \cdot \Big(\epsilon - \max_{1 \le k \le K}(w_k^\top x_i + b_k)\Big)$$
     contributes **exact zero** on every active sample (zero shrinkage bias) while routing a loss-weighted pull to the single nearest facet $k^* = \arg\max_k Z_{ik}$ of $\mathcal{P}_{\text{dead}}$ for every stranded Dead Data point until that hyperplane crosses $x_i$.

---

## Research Lineage

This project isolates and formalizes a thread spanning four repositories:
- **`tr_xor`** (Summer 2025): First identified `Dead Data` as convex zero-output regions in `ReLU` networks that stall optimization independently of dead neurons.
- **`mesa_gaussian`** (Dec 2025): Showed the benign dual—when $\mathcal{P}_{\text{dead}}$ encloses *zero-error* class prototypes under non-negative distance aggregation, it forms an interpretable polyhedral prototype plateau ("Mesa Gaussian").
- **`Decoder-Free SAEs` (`arXiv:2601.06478`) & `em_implicit_to_explicit`** (2026): Replaced hard independent thresholds with `LogSumExp` responsibilities ($\sum_k r_{ik} = 1$, eliminating row collapse) paired with $1/(2\beta N_k)$ closed-form EM preconditioning (eliminating column collapse).

---

## Verified Results Summary

- **Lean 4 Formalization (`lean/DeadData/`, Lean 4.36.0):** Machine-checked proofs of transpose duality & unit-sphere independence (`DeadPolytope.lean`), sub-Gaussian spherical-cap phase transition (`SphericalCapBound.lean`), open-ball Fréchet gradient annihilation for `ReLU`/`JumpReLU` bottlenecks & layer-local residual FFN identity collapse (`GradientBlindness.lean`), and architectural row conservation + one-step `Dead-Row Hinge` facet pull (`RowCures.lean`). Compiles cleanly via `lake build` with **zero `sorry`** and **zero custom `axiom`**.
- **2D Polytope & Spherical-Cap Phase Transition (`experiments/exp1_polytope_geometry.py`):** In 2D (`K = 8`), `0.0%` Dead Neurons coexist with `20.0%` trapped Dead Data (`AuxK` triggers `0` times); one-line `Dead-Row Hinge` eliminates Dead Data (`0.0%`) and lowers trapped-mode MSE by `248x` (`0.3097 -> 0.0013`). On $\mathbb{S}^{767}$ ($D = 768, K = 32{,}768, \tau = 0.20$), `0.00%` Dead Neurons coexist with **99.963%** of the sphere inside $\mathcal{P}_{\text{dead}}$.
- **GPT-2 Small SAE "Dark Matter" & Rare-Token Silencing (`experiments/exp2_sae_dark_matter.py`, 192 SAEs):** Despite Bricken residual dead-column resampling keeping Dead Latents below `1.3%` at `8x` ($K = 6{,}144$), $L_1$-`ReLU` SAEs silence `5.09%–30.83%` of WikiText-103 content tokens at `8x` and `51.05%` at `32x` ($K = 24{,}576$)—erasing **55.00%–78.81%** of rarest-quartile (`Q4`) tokens. Adding `dead_row_hinge_loss` cuts Dead Tokens by `4.8x–17.0x`, reduces Rarest-5% spliced GPT-2 KL by `0.67` nats (`4.543 -> 3.869`), and lifts CE Loss Recovered from `26.2%` to `37.2%` at `27%` sparser $L_0$ (`10.0` vs. `13.6`). Row-conserving `Per-Token TopK` and `Softmax-LSE` maintain `0.00%` Dead Tokens everywhere.
- **Supervised Minority Blindness (`experiments/exp3_minority_subpopulation.py`, 60 runs):** On Fashion-MNIST with a `1%` low-illumination subpopulation (`0.08x` contrast), column resampling revives `85%–97%` of MLP neurons yet leaves `99.9%–100.0%` of minority inputs trapped in $\mathcal{P}_{\text{dead}}$ (`0.0%–26.7%` recall). `Dead-Row Hinge` drains $\mathcal{P}_{\text{dead}}$ below `1.0%` and lifts minority recall to **74.0%–75.3%** across 2-layer MLPs, 3-layer MLPs, and `ReLU` ConvNets.
- **500k-Token Pretrained `OPT` FFN Audit (`experiments/exp4_pretrained_ffn_audit.py`):** Off-the-shelf `facebook/opt-125m` and `facebook/opt-350m` exhibit the exact matrix-transpose collapse mode—up to **40.62% Dead Neurons** in `OPT-125M` Layer 3 alongside **0.00% Dead Tokens** across `500,224` tokens, protected by `2.1%–51.3%` positive `fc1` biases ($b_1 > 0$).

---

## Repository Structure

```text
dead_data/
├── README.md                 # Project overview, mathematical summary, and verified results
├── PROJECT_PLAN.md           # Phased execution plan, Lean 4 targets, pre-registered experiments
├── pyproject.toml            # Minimal torch-only package configuration
├── lean/                     # Phase 1: Lean 4 (v4.36.0) formalization of Theorems 1–4 (0 sorry)
│   ├── DeadData.lean
│   └── DeadData/
│       ├── Basic.lean
│       ├── DeadPolytope.lean
│       ├── SphericalCapBound.lean
│       ├── GradientBlindness.lean
│       └── RowCures.lean
├── src/
│   └── dead_data/            # Phase 2: PyTorch diagnostics & 1-line Dead-Row Hinge rescue
│       ├── __init__.py
│       ├── metrics.py
│       └── rescue.py
├── tests/                    # Float64 autograd & 1-step margin-increase contract suite (7/7 passing)
│   └── test_contracts.py
├── experiments/              # Phase 3: Single-GPU reproducible experiments
│   ├── exp1_polytope_geometry.py
│   ├── exp2_sae_dark_matter.py
│   ├── exp3_minority_subpopulation.py
│   ├── exp4_pretrained_ffn_audit.py
│   └── replot_fig3.py
├── results/                  # Verified multi-seed JSON outputs from Experiments 1–4
└── paper/                    # Phase 4: Compiled LaTeX manuscript (main.pdf) & vector figures
    ├── main.tex
    ├── main.pdf
    ├── references.bib
    └── figures/
```

## Quickstart Verification

```bash
# 1. Verify Lean 4 formal proofs (zero sorry, zero custom axioms)
cd lean && lake build && cd ..

# 2. Run float64 PyTorch gradient & margin contract suite
pytest -v tests/test_contracts.py
```

See [PROJECT_PLAN.md](PROJECT_PLAN.md) for the full execution roadmap and [paper/main.pdf](paper/main.pdf) for the compiled manuscript.
