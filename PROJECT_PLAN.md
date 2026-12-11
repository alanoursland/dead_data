# Project Plan — `dead_data`

**Working Title:** *Dead Data: Row–Column Collapse Duality and Gradient-Blind Polytopes in Thresholded Neural Layers*  
**Target Length & Venues:** 8-page main paper (TMLR, NeurIPS, ICML, or ICLR) + Lean 4 artifact & reproducible single-GPU codebase.

---

## 0. Positioning Against Prior Literature (Avoiding Reviewer Confusion)

Before writing code or prose, keep three sharp distinctions front and center:

1. **Not "Dying ReLU" whole-network collapse (Lu et al., 2019; Shin & Karniadakis, 2020):**
   Prior "Dying ReLU" theory analyzes the probability that *all neurons die on all inputs at initialization* ($f(x) \equiv \text{const}$), where columns and rows collapse together. **Dead Data** occurs inside *healthy, trained* networks with **0% Dead Neurons**, where every column of $Z$ is active on majority modes while a non-empty subset of inputs sits inside $\mathcal{P}_{\text{dead}}(W, b) = \bigcap_{k=1}^K \{x : w_k^\top x + b_k \le 0\}$.
2. **Not caught by `Ghost Grads` / `AuxK` / dead-latent resampling (Bricken et al., 2023; Gao et al., 2024; Bussmann et al., 2024):**
   Every existing SAE resurrection mechanism triggers on *column* inactivity (`num_tokens_fired[k] == 0` over a window of batches). When frequent tokens keep all $K$ columns firing, column triggers evaluate to `False` even if 15% of rare/tail rows have $L_0(x_i) = 0$.
3. **Benign vs. Pathological Zero-Polytopes (`mesa_gaussian` connection):**
   A zero-output polytope $\mathcal{P}_{\text{dead}}$ is *benign* if and only if the target function is constant ($b_{\text{dec}}$) across $\mathcal{P}_{\text{dead}}$ (e.g., an interior prototype plateau in `mesa_gaussian`, or true zero-signal background noise). It is *pathological* whenever $\mathcal{P}_{\text{dead}}$ traps high-loss inputs ($\ell(x_i) \gg 0$), which cannot transmit gradients to escape it.
4. **Disarming the Hindsight-"Obviousness" Reflex ("Everyone knows `ReLU(z)=0` has zero gradient!"):**
   Simple dualities invite hindsight bias if pitched naively. Never present single-neuron `ReLU(z)=0` calculus as the contribution; apply four rhetorical rules throughout the paper:
   - *Give away the calculus in Sentence 1, drop the empirical blind spot in Sentence 2:* Concede immediately that $\nabla \mathrm{ReLU}(z) = 0$ for $z < 0$ is elementary, then point out that every major SAE pipeline (`Ghost Grads`, `AuxK`, `SAELens`, `JumpReLU`, `BatchTopK`) monitors `Z` strictly along `axis=0` (columns) and leaves `axis=1` (rows) unmonitored.
   - *Lead with the counter-intuitive high-D numbers (Theorem 1):* In $D = 768$ with a `42x` overcomplete dictionary ($K = 32{,}768$) and `0%` dead neurons, human intuition expects $32{,}768$ active half-spaces at bias $b = -0.20$ to cover nearly the whole sphere; Lévy concentration proves they cover $< 0.1\%$ and leave $> 99.9\%$ inside $\mathcal{P}_{\text{dead}}$.
   - *Bring code & checkpoint receipts:* Show concrete `% Dead Tokens` and tail-MSE shares on real GPT-2 SAEs and off-the-shelf `facebook/opt-125m` checkpoints where `% Dead Latents` is near zero.
   - *Move a real Pareto curve in 1 line:* Pair the diagnosis with `dead_row_hinge_loss` improving tail FVU / downstream KL at matched $L_0$ and zero extra matmuls—turning "simple" from a dismissal into a strength (the *Attention Sinks* / *QK-Norm* template).

---

## Phase 1: Lean 4 Formalization (`lean/`)

Reuse the local Lean 4 + Mathlib toolchain (as configured in `E:\Projects\em_implicit_to_explicit\lean\` and `E:\Projects\arithmetic_ddnnf\lean\`) to certify the exact structural claims before running empirical sweeps.

### Target Modules & Theorems
1. **`DeadData/DeadPolytope.lean` — Row–Column Duality & Convex Geometry**
   - Define `preActMatrix (X : Fin N → E) (W : Fin K → E) (b : Fin K → ℝ) : Matrix (Fin N) (Fin K) ℝ`.
   - Define `DeadNeuron Z k ↔ ∀ i, Z i k ≤ 0` and `DeadSample Z i ↔ ∀ k, Z i k ≤ 0`, proving `DeadSample Z i ↔ DeadNeuron Zᵀ i` (exact matrix-transpose duality).
   - Define `deadPolytope W b = {x | ∀ k, ⟪w k, x⟫ + b k ≤ 0}` and prove `Convex ℝ (deadPolytope W b)` and `IsClosed (deadPolytope W b)`.
   - **Theorem 1a (Constructive Independence Witness):** For any $K \ge 2$ and arbitrarily large dead-data count $M$, construct $(X, W, b)$ such that `∀ k, ¬ DeadNeuron Z k` (`0%` dead neurons) while `M` samples lie strictly inside `deadPolytope W b` with arbitrarily large task loss.

2. **`DeadData/SphericalCapBound.lean` — High-Dimensional Concentration Separation**
   - Formalize the union-bound measure separation on any probability space $(\Omega, \mu)$ modeling $\mathbb{S}^{D-1}$: if each active cap $C_k = \{x : w_k^\top x - \tau > 0\}$ is non-empty (witnessed by training point $x_k = w_k \in C_k$, so `0` dead neurons) and satisfies $\mu(C_k) \le \alpha(\tau, D)$, then
     $$\mu\big(\mathcal{P}_{\text{dead}}(W, -\tau\mathbf{1})\big) \;\ge\; 1 - K\,\alpha(\tau, D).$$
   - Instantiate with the sub-Gaussian / spherical-cap bound $\alpha(\tau, D) = \exp(-(D-1)\tau^2 / 2)$ to verify the explicit threshold $\tau > \sqrt{\frac{2\ln(K/\delta)}{D-1}} \implies \mu(\mathcal{P}_{\text{dead}}) \ge 1 - \delta$.

3. **`DeadData/GradientBlindness.lean` — Bottleneck & Residual Gradient Annihilation**
   - **Theorem 2a (Bottleneck Zero-Gradient Trap):** For any prediction head $g(\mathrm{ReLU}(Wx + b))$ and differentiable per-sample loss $\ell_i$, if $x_i \in \mathrm{int}(\mathcal{P}_{\text{dead}}(W, b))$ (i.e. $\forall k,\; w_k^\top x_i + b_k < 0$), then the Fréchet derivative of $\ell_i$ with respect to $(W, b)$ (and with respect to linear decoder weights $W_{\text{dec}}$ in $\hat{x} = W_{\text{dec}}\,\mathrm{ReLU}(Wx+b) + b_{\text{dec}}$) is **identically zero**.
   - **Theorem 2b (Residual Block Layer-Local Blindness):** For $f_\ell(x) = x + W_2\,\mathrm{ReLU}(W_1 x + b_1)$ composed with any downstream differentiable network $H$, if $x_i \in \mathrm{int}(\mathcal{P}_{\text{dead}}(W_1, b_1))$, then $f_\ell(x_i) = x_i$ and $\nabla_{(W_1, b_1, W_2)} (H \circ f_\ell)(x_i) = \mathbf{0}$.

4. **`DeadData/RowCures.lean` — Architectural Conservation & 1-Step Hinge Rescue**
   - **Theorem 3a (Row-Conservation Implies Zero Dead Data):** Prove that `softmax` responsibilities $r_{ik} = \exp(Z_{ik}) / \sum_j \exp(Z_{ij})$ satisfy $r_{ik} > 0$ and $\sum_k r_{ik} = 1$ everywhere, and per-row `TopK` ($k \ge 1$) activates at least one coordinate whenever $\max_j Z_{ij}$ is selected without post-threshold zeroing.
   - **Theorem 3b (Dead-Row Hinge Facet Pull):** For a dead sample $x_i$ ($\max_k Z_{ik} \le 0$) with unique nearest facet $k^* = \arg\max_k (w_k^\top x_i + b_k)$ and positive loss weight $c_i > 0$, one gradient descent step of step size $\eta > 0$ on $\mathcal{L}_{\text{rescue}}(x_i) = c_i (\epsilon - Z_{i,k^*})$ yields
     $$Z_{i,k^*}^{(t+1)} - Z_{i,k^*}^{(t)} \;=\; \eta\, c_i \big(\|x_i\|_2^2 + 1\big) \;>\; 0,$$
     strictly moving facet $k^*$ toward $x_i$ while leaving all active samples ($\max_k Z_{ik} > 0$) completely unperturbed.

**Phase 1 Exit Gate:** `lake build` succeeds with zero `sorry` across all four files.

---

## Phase 2: Core PyTorch Package & Contract Tests (`src/dead_data/`, `tests/`)

Keep the core library minimal (`torch` only) so anyone can drop `audit_dead_data(Z)` or `dead_row_hinge_loss(Z, per_sample_loss)` into an existing SAE or MLP training loop in two lines.

### 1. `src/dead_data/metrics.py`
- `ActivationAudit` dataclass computed from `Z: Tensor` `(B, K)` and optional `per_sample_loss: Tensor` `(B,)`:
  - `dead_neuron_mask`: `(Z.max(dim=0).values <= 0)` (batch-level; plus streaming `RollingActivationTracker` over $W$ steps for epoch/window-level column vs. row death).
  - `dead_data_mask`: `(Z.max(dim=-1).values <= 0)` — exact $L_0(x_i) = 0$ indicator.
  - `nearest_facet_margin`: `Z.max(dim=-1).values` — signed algebraic distance to $\partial \mathcal{P}_{\text{dead}}$ (negative inside $\mathcal{P}_{\text{dead}}$, positive outside).
  - `dead_loss_share`: $\sum_{i : \text{dead}} \ell_i / \sum_{i=1}^B \ell_i$ and `dead_vs_alive_mse_ratio`: $\mathbb{E}[\ell_i \mid \text{dead}] / \mathbb{E}[\ell_i \mid \text{alive}]$.

### 2. `src/dead_data/rescue.py`
- **`dead_row_hinge_loss(Z, per_sample_loss, eps=1e-3, normalize_loss=True)`:**
  ```python
  max_z = Z.max(dim=-1).values                     # (B,)
  dead_mask = (max_z <= 0.0)                       # (B,) bool
  weights = per_sample_loss.detach()
  if normalize_loss:
      weights = weights / (weights.mean() + 1e-8)
  return (dead_mask.to(Z.dtype) * weights * (eps - max_z)).mean()
  ```
  - **Properties:** Zero gradient on alive rows; `O(BK)` reuse of already-computed `Z`; pulls `(w_{k*}, b_{k*})` directly toward high-error dead inputs.
- **`repivot_dead_columns_to_dead_rows(W, b, X_dead, losses_dead)`** *(optional hybrid companion to `AuxK`)*: When a layer has *both* dead neurons and dead data, re-center dead neurons directly onto high-loss dead samples ($w_k \leftarrow x_i / \|x_i\|,\; b_k \leftarrow -w_k^\top x_i + \epsilon$).

### 3. `tests/test_contracts.py` (`float64` Invariant Suite)
- Assert exact `0.0` `autograd` gradients on `W_enc`, `b_enc`, `W_dec` for interior points of $\mathcal{P}_{\text{dead}}$ in `ReLU` and `JumpReLU` SAEs.
- Assert exact `0.0` gradient difference on alive rows when `dead_row_hinge_loss` is added (`max_err == 0.0`).
- Assert exact 1-step margin gain $\Delta Z_{i,k^*} = \eta c_i (\|x_i\|_2^2 + 1) / B$ to `< 1e-12` in `float64`.

---

## Phase 3: Reproducible Single-GPU Experiments (`experiments/`)

All four experiments are designed to run comfortably on a single consumer GPU in hours, with **pre-registered falsification gates**.

### Experiment 1: 2D Polytope Geometry & Spherical-Cap Phase Diagram (`exp1_polytope_geometry.py`)
- **Part A (Figure 1 Visual):** Train a `ReLU` autoencoder / classifier on a 2D multi-cluster mixture with a small center/tail cluster trapped inside $\mathcal{P}_{\text{dead}}(W, b)$ while outer clusters keep all $K$ neurons alive (`0% Dead Neurons`, `20% Dead Data`). Plot:
  1. Baseline Adam for 5,000 steps (inner cluster stays 100% frozen inside shaded $\mathcal{P}_{\text{dead}}$).
  2. Baseline + `AuxK` dead-neuron resampling (never triggers because all $K$ columns fire!).
  3. Baseline + `Dead-Row Hinge` (nearest polytope facet snaps across the trapped cluster within tens of steps).
  4. `LogSumExp` / `Softmax` row-conserving encoder (`0%` Dead Data at step 0 and throughout training).
- **Part B (Theorem 1 Verification):** Empirical Monte Carlo check on $\mathbb{S}^{D-1}$ ($D \in \{64, 256, 768\}$, $K \in \{1024, 8192, 32768\}$) plotting `% Dead Neurons` vs. `% Dead Data` as threshold $\tau$ sweeps across $\tau_{\text{crit}} = \sqrt{(2\ln K)/(D-1)}$.

### Experiment 2: Sparse Autoencoder Dead Tokens & Tail "Dark Matter" on GPT-2 Small (`exp2_sae_dark_matter.py`) — *Flagship Experiment*
- **Setup:** Cache ~2M–5M residual-stream token activations from `gpt2` (`blocks.6.hook_resid_post` and `blocks.8.hook_resid_post`, $D = 768$, `RMSNorm`/unit-norm standardized) on WikiText-103 / OpenWebText validation & training splits.
- **Dictionary Sizes & Sparsity Sweep:** $K \in \{6144\ (8\times),\; 24576\ (32\times)\}$, target average $L_0 \in \{8, 16, 32, 64\}$, 3 seeds per configuration.
- **Architectures Compared:**
  1. `L1-ReLU SAE` (standard + `AuxK` dead-latent auxiliary loss)
  2. `JumpReLU SAE` (STE threshold learning + `AuxK`)
  3. `BatchTopK SAE` (batch-level top-$B\cdot k$ gating, which allows per-row $L_0(x_i) = 0$!)
  4. `Per-Token TopK SAE` (strict row invariant $L_0(x_i) = k$)
  5. `L1-ReLU + Dead-Row Hinge`, `JumpReLU + Dead-Row Hinge`, `BatchTopK + Dead-Row Hinge`
  6. `Decoder-Free LSE` reference at matched effective active support
- **Primary Metrics Logged:**
  - Windowed `% Dead Latents` (columns with 0 firings over 10k tokens) vs. `% Dead Tokens` (rows with $L_0(x_i) = 0$).
  - Overall normalized MSE (Fraction of Variance Unexplained, FVU) **and** P90 / P95 / P99 tail token FVU.
  - Breakdown of Dead Tokens by **unigram token rarity** and **GPT-2 next-token cross-entropy surprisal** (testing whether Dead Data selectively silences rare/high-information tokens!).
  - Downstream KL divergence when splicing SAE reconstructions back into GPT-2 (`CE loss recovered`), overall and on the top-5% rarest tokens.
- **Pre-Registered Falsification Gate:**
  - *Strong confirmation:* At $L_0 \in [8, 24]$, `L1-ReLU`, `JumpReLU`, or `BatchTopK` exhibit `< 2%` Dead Latents (with `AuxK`) alongside `> 2%` Dead Tokens carrying disproportionately high MSE/KL degradation, and `Dead-Row Hinge` reduces Dead Tokens to `< 0.1%` while improving P95/P99 tail FVU and spliced KL at matched mean $L_0$.
  - *Boundary outcome (if natural GPT-2 token norms keep Dead Tokens `< 0.5%` at $L_0 = 32$):* Report the exact empirical `(L_0, K/D)` phase boundary where Dead Tokens emerge (`L_0 = 4, 8, 12, 16`), rather than cherry-picking ultra-low $L_0$ without disclosure.

### Experiment 3: Minority-Subpopulation Blindness in Standard Supervised Training (`exp3_minority_subpopulation.py`)
- **Setup:** 2-layer and 3-layer non-residual `ReLU` MLPs (and a small non-residual ConvNet) trained with `CrossEntropyLoss` on an imbalanced benchmark (e.g., MNIST / Fashion-MNIST / CIFAR-10 where one digit/class contains a `1%` distinct sub-mode or rare style).
- **Hypothesis:** Early gradient updates driven by the `99%` majority push biases negative ($b_k < 0$) to suppress false positives; if the `1%` sub-mode falls into $\mathcal{P}_{\text{dead}}$ during those early epochs, its recall freezes permanently near `0%` despite huge cross-entropy loss. Test whether adding `+ dead_row_hinge_loss` unfreezes minority recall with zero majority-class accuracy drop.

### Experiment 4: Off-the-Shelf Pretrained `ReLU` Transformer FFN Audit (`exp4_pretrained_ffn_audit.py`)
- **Setup:** Pure inference pass (no training, ~15 minutes runtime) on `facebook/opt-125m` (and `facebook/opt-1.3b` if VRAM permits), which uses genuine `ReLU` FFN blocks $y = x + W_2\,\mathrm{ReLU}(W_1\,\mathrm{LN}(x) + b_1)$.
- **Measurement:** Across 500k tokens of WikiText-103, record per layer $\ell \in \{0, \dots, L-1\}$:
  - `% Dead Neurons` ($\max_i Z_{ik}^{(\ell)} \le 0$) vs. `% Layer-Local Dead Tokens` ($\max_k Z_{ik}^{(\ell)} \le 0$, where the entire 3,072-wide FFN outputs the exact zero vector $\mathbf{0}$!).
  - Which tokens trigger exact-zero FFN rows (BOS/punctuation sinks vs. rare content tokens).

---

## Phase 4: Paper Outline (`paper/main.tex`)

1. **Introduction (1.25 pp.)** — The $Z$ vs. $Z^\top$ table; why `0% Dead Neurons` hides `Dead Data`; Figure 1 (matrix + convex Blind Polytope $\mathcal{P}_{\text{dead}}$ + SAE Dead Token preview); 4 bullet contributions (Duality & high-D concentration theorem, gradient annihilation & `AuxK` invisibility, 1-line `Dead-Row Hinge` + row-conservation unification, empirical audit of SAEs, minority classification, and OPT FFNs).
2. **Geometry & Optimization Theory of Dead Data (2.25 pp.)** — Definitions of $\mathcal{P}_{\text{dead}}(W, b)$ and nearest-facet margin $m(x) = \max_k (w_k^\top x + b_k)$; Theorems 1, 2a/2b, and 3a/3b (with pointers to Lean 4 proofs); benign prototype plateaus (`mesa_gaussian`) vs. high-loss traps.
3. **Dead Data in Sparse Autoencoders (2.25 pp.)** — Why $L_1$, `JumpReLU`, and `BatchTopK` inflate $\mathcal{P}_{\text{dead}}$ while per-token `TopK` and `LogSumExp` (`Decoder-Free SAEs`) forbid it; GPT-2 Small Pareto curves, P99 tail MSE ("dark matter"), token surprisal skew, and `Dead-Row Hinge` rescue results.
4. **Supervised Minority Blindness & Pretrained FFN Audits (1.25 pp.)** — Experiment 3 (minority sub-mode recovery) and Experiment 4 (layer-local dead tokens in OPT).
5. **Related Work & Discussion (1.0 p.)** — Dying ReLU initialization theory (Lu et al. 2019), SAE resampling (`Ghost Grads`, `AuxK`, `BatchTopK`, `JumpReLU`), polyhedral neural geometry (`mesa_gaussian`), and implicit EM row conservation (`em_implicit_to_explicit`).

---

## Execution Checklist (Suggested Order in a Fresh Session)

- [ ] **Step 1:** Scaffold `lean/` and prove `DeadPolytope.lean`, `SphericalCapBound.lean`, `GradientBlindness.lean`, and `RowCures.lean` (`lake build` clean).
- [ ] **Step 2:** Implement `src/dead_data/{metrics,rescue}.py` and pass `tests/test_contracts.py` in `float64`.
- [ ] **Step 3:** Run `exp1_polytope_geometry.py` (takes <2 minutes) to generate Figure 1 and verify the spherical-cap phase transition curve.
- [ ] **Step 4:** Run `exp2_sae_dark_matter.py` on cached GPT-2 Small activations (first at $8\times$ expansion for rapid 20-minute iteration, then $32\times$ across 3 seeds).
- [ ] **Step 5:** Run `exp3_minority_subpopulation.py` and `exp4_pretrained_ffn_audit.py` (~30 minutes total).
- [ ] **Step 6:** Draft `paper/main.tex` directly from verified JSON result artifacts.
