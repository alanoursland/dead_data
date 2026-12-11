/-
  DeadData.RowCures
  Formalizes Theorems 3a & 3b (Architectural Row Conservation & Dead-Row Hinge Rescue):
    1. Theorem 3a (Row-Conservation Implies Zero Dead Data):
       - `Softmax` / `LogSumExp` responsibilities satisfy `r_{ik} > 0` and `∑_k r_{ik} = 1`,
         rendering row collapse algebraically impossible.
       - Per-row `TopK` (`k ≥ 1`, without post-threshold zeroing) always includes `argMax_k Z_{ik}`,
         guaranteeing non-empty row support, whereas `BatchTopK` can starve entire rows.
    2. Theorem 3b (Dead-Row Hinge Facet Pull & Alive-Row Non-Interference):
       - On any alive sample (`∃ k₀, Z_{i, k₀} > 0`), `deadRowHingeSample` vanishes on an open
         Euclidean parameter ball around `(W, b)`, yielding exact zero value, zero Fréchet
         derivative, and zero coordinate partial derivatives (zero shrinkage bias).
       - On an interior dead sample with unique nearest facet `k* = argMax_k Z_{ik}`,
         `deadRowHingeSample` locally equals `c_i (ε - Z_{i, k*})` on an open Euclidean ball,
         and one gradient descent step of learning rate `η > 0` with `c_i > 0` leaves all
         facets `k ≠ k*` unchanged while strictly pulling facet `k*` toward `x_i` by:
           `Z_{i, k*}^{(t+1)} - Z_{i, k*}^{(t)} = η · c_i · (‖x_i‖₂² + 1) > 0`.
-/
import DeadData.GradientBlindness

namespace DeadData

/-! ## Theorem 3a: Architectural Row Conservation -/

section SoftmaxConservation
variable {F : Type} [Lean.Grind.Field F] [LinearOrderedField F] [OrderedExpLog F]

/-- **Theorem 3a-i (Softmax / Neural-EM Row Conservation):**
    For `K + 1 ≥ 1` features and any pre-activation vector `z : Fin (K + 1) → F`:
      1. `0 < partitionFn z`,
      2. `∀ k, 0 < softmax z k`,
      3. `finSum (fun k => softmax z k) = 1`, and
      4. Row death is impossible: `¬ (∀ k, softmax z k ≤ 0)`. -/
theorem softmax_row_conservation {K : Nat} (z : Fin (K + 1) → F) :
    (0 : F) < partitionFn z ∧
    (∀ k : Fin (K + 1), (0 : F) < softmax z k) ∧
    finSum (fun k => softmax z k) = 1 ∧
    ¬ (∀ k : Fin (K + 1), softmax z k ≤ 0) := by
  have hpart : (0 : F) < partitionFn z := by
    unfold partitionFn
    exact finSum_pos_of_all_pos (fun k => OrderedExpLog.exp_pos (z k))
  have hpart_ne : partitionFn z ≠ 0 := (ne_of_lt hpart).symm
  have hpos : ∀ k : Fin (K + 1), (0 : F) < softmax z k := by
    intro k
    unfold softmax
    exact div_pos (OrderedExpLog.exp_pos (z k)) hpart
  have hsum : finSum (fun k => softmax z k) = 1 := by
    unfold softmax
    rw [finSum_div_right]
    unfold partitionFn at *
    grind
  have hnodead : ¬ (∀ k : Fin (K + 1), softmax z k ≤ 0) := by
    intro hall
    exact not_le_of_lt (hpos ⟨0, Nat.zero_lt_succ K⟩) (hall ⟨0, Nat.zero_lt_succ K⟩)
  exact ⟨hpart, hpos, hsum, hnodead⟩

end SoftmaxConservation

section TopKAndArgMax
variable {F : Type} [Lean.Grind.Field F] [LinearOrderedField F]

/--Computable `argMax` over non-empty `Fin K`. -/
def argMaxFin : {K : Nat} → (hK : 0 < K) → (Fin K → F) → Fin K
  | 0, hK, _ => absurd hK (Nat.not_lt_zero 0)
  | 1, _, _ => ⟨0, Nat.zero_lt_one⟩
  | K + 2, _, z =>
      let head : Fin (K + 2) := ⟨0, Nat.zero_lt_succ (K + 1)⟩
      let tailIdxBest : Fin (K + 1) :=
        argMaxFin (Nat.zero_lt_succ K) (fun i => z ⟨i.val + 1, Nat.succ_lt_succ i.isLt⟩)
      let tailBest : Fin (K + 2) := ⟨tailIdxBest.val + 1, Nat.succ_lt_succ tailIdxBest.isLt⟩
      if z tailBest ≤ z head then head else tailBest

theorem le_argMaxFin :
    ∀ {K : Nat} (hK : 0 < K) (z : Fin K → F) (k : Fin K), z k ≤ z (argMaxFin hK z)
  | 0, hK, _, _ => absurd hK (Nat.not_lt_zero 0)
  | 1, _, z, ⟨0, _⟩ => by
    simp only [argMaxFin]
    exact LinearOrderedField.le_refl _
  | K + 2, _, z, ⟨0, _⟩ => by
    simp only [argMaxFin]
    split
    · exact LinearOrderedField.le_refl _
    · next hnot => exact le_of_lt (lt_of_not_le hnot)
  | K + 2, _, z, ⟨j + 1, hj⟩ => by
    simp only [argMaxFin]
    let tailFn : Fin (K + 1) → F := fun i => z ⟨i.val + 1, Nat.succ_lt_succ i.isLt⟩
    have hih : tailFn ⟨j, Nat.lt_of_succ_lt_succ hj⟩ ≤
               tailFn (argMaxFin (Nat.zero_lt_succ K) tailFn) :=
      le_argMaxFin (Nat.zero_lt_succ K) tailFn ⟨j, Nat.lt_of_succ_lt_succ hj⟩
    dsimp only [tailFn] at hih
    split
    · next hle => exact LinearOrderedField.le_trans hih hle
    · exact hih

/-- Maximum value `max_{k ∈ Fin K} z_k`. -/
def maxFin {K : Nat} (hK : 0 < K) (z : Fin K → F) : F :=
  z (argMaxFin hK z)

theorem le_maxFin {K : Nat} (hK : 0 < K) (z : Fin K → F) (k : Fin K) :
    z k ≤ maxFin hK z :=
  le_argMaxFin hK z k

/-- If `kStar` is strictly greater than all other coordinates, `argMaxFin` uniquely selects `kStar`. -/
theorem argMaxFin_eq_of_strictMax {K : Nat} (hK : 0 < K) (z : Fin K → F) (kStar : Fin K)
    (hstrict : ∀ k : Fin K, k ≠ kStar → z k < z kStar) :
    argMaxFin hK z = kStar := by
  by_cases heq : argMaxFin hK z = kStar
  · exact heq
  · exfalso
    have hlt : z (argMaxFin hK z) < z kStar := hstrict (argMaxFin hK z) heq
    have hle : z kStar ≤ z (argMaxFin hK z) := le_argMaxFin hK z kStar
    exact not_le_of_lt hlt hle

/-- Per-row `TopK` activation without post-threshold zeroing for a support mask `S` containing `argMax`. -/
def perRowTopKAct {K : Nat} (S : Fin K → Bool) (z : Fin K → F) (k : Fin K) : F :=
  if S k then z k else 0

/-- **Theorem 3a-ii (Per-Row TopK Support Conservation vs. BatchTopK Starvation):**
    1. Every per-row `TopK` (`k ≥ 1`) mask `S` containing `argMaxFin hK z` has non-empty active
       support and preserves `z_{k*}` without post-threshold zeroing.
    2. By contrast, `BatchTopK` with batch threshold `τ_batch ≥ 0` outputs the exact zero vector
       on any row `x_i` whose maximum pre-activation satisfies `max_k Z_{ik} ≤ τ_batch`. -/
theorem perRowTopK_vs_batchTopK {K : Nat} (hK : 0 < K)
    (z : Fin K → F) (S : Fin K → Bool)
    (hTop1 : S (argMaxFin hK z) = true)
    (tau_batch : F) (hstarved : maxFin hK z ≤ tau_batch) :
    (∃ k : Fin K, S k = true ∧ perRowTopKAct S z k = maxFin hK z) ∧
    (∀ k : Fin K, jumpRelu tau_batch (z k) = 0) := by
  refine ⟨⟨argMaxFin hK z, hTop1, ?_⟩, ?_⟩
  · unfold perRowTopKAct maxFin
    simp [hTop1]
  · intro k
    exact jumpRelu_of_le (LinearOrderedField.le_trans (le_maxFin hK z k) hstarved)

end TopKAndArgMax

/-! ## Theorem 3b: Dead-Row Hinge Rescue (Alive Non-Interference & 1-Step Facet Pull) -/

section DeadRowHinge
variable {F : Type} [Lean.Grind.Field F] [LinearOrderedField F]

/-- Per-sample `Dead-Row Hinge` loss:
    `L_rescue(x_i; W, b) = 1[max_k Z_{ik} ≤ 0] · c_i · (ε - max_k (⟨w_k, x_i⟩ + b_k))`. -/
def deadRowHingeSample {K D : Nat} (hK : 0 < K)
    (eps c_i : F) (x_i : Vec F D) (θ : EncParams F K D) : F :=
  let m := maxFin hK (fun k => vdot (θ.1 k) x_i + θ.2 k)
  if m ≤ 0 then c_i * (eps - m) else 0

omit [LinearOrderedField F] in
theorem sqNorm_vsub_symm {D : Nat} (u v : Vec F D) :
    sqNorm (vsub u v) = sqNorm (vsub v u) := by
  unfold sqNorm vdot vsub
  apply finSum_congr; intro d; grind

/-- **Theorem 3b-i (Exact Zero Interference on Alive Samples):**
    If sample `x_i` is alive (`∃ k₀, 0 < ⟨w_{k₀}, x_i⟩ + b_{k₀}`), then `deadRowHingeSample`
    vanishes identically on an open Euclidean ball around `θ = (W, b)`, so its value,
    Fréchet derivative, and all coordinate partial derivatives are identically zero. -/
theorem deadRowHinge_alive_zero_and_zero_grad {Idx : Type} {K D : Nat}
    (hK : 0 < K) (eps c_i : F) (x_i : Vec F D) (θ : EncParams F K D)
    (D_op : PartialDerivOp Idx (EncParams F K D) F encDistSq)
    (k₀ : Fin K) (halive : (0 : F) < vdot (θ.1 k₀) x_i + θ.2 k₀) :
    deadRowHingeSample hK eps c_i x_i θ = 0 ∧
    HasZeroFrechetDerivAt encDistSq (deadRowHingeSample hK eps c_i x_i) θ ∧
    (∀ idx : Idx, D_op.pd idx (deadRowHingeSample hK eps c_i x_i) θ = 0) := by
  let m0 : F := vdot (θ.1 k₀) x_i + θ.2 k₀
  let rSq : F := (m0 * m0) / (sqNorm x_i + 1)
  have hr_pos : (0 : F) < rSq := div_pos (mul_pos halive halive) (sqNorm_add_one_pos x_i)
  have hval0 : deadRowHingeSample hK eps c_i x_i θ = 0 := by
    unfold deadRowHingeSample
    have hmax_pos : (0 : F) < maxFin hK (fun k => vdot (θ.1 k) x_i + θ.2 k) :=
      lt_of_lt_of_le halive (le_maxFin hK (fun k => vdot (θ.1 k) x_i + θ.2 k) k₀)
    have hnot : ¬(maxFin hK (fun k => vdot (θ.1 k) x_i + θ.2 k) ≤ 0) := not_le_of_lt hmax_pos
    simp [hnot]
  have hball_zero : ∀ θ' : EncParams F K D, encDistSq θ' θ < rSq →
      deadRowHingeSample hK eps c_i x_i θ' = 0 := by
    intro θ' hball
    have hterm_le : sqNorm (vsub (θ'.1 k₀) (θ.1 k₀)) + (θ'.2 k₀ - θ.2 k₀) * (θ'.2 k₀ - θ.2 k₀) ≤
                    encDistSq θ' θ :=
      term_le_finSum_of_nonneg _ (encDistSq_term_nonneg θ' θ) k₀
    have hterm_lt : sqNorm (vsub (θ.1 k₀) (θ'.1 k₀)) + (θ.2 k₀ - θ'.2 k₀) * (θ.2 k₀ - θ'.2 k₀) < rSq := by
      rw [sqNorm_vsub_symm]
      have hsq : (θ.2 k₀ - θ'.2 k₀) * (θ.2 k₀ - θ'.2 k₀) =
                 (θ'.2 k₀ - θ.2 k₀) * (θ'.2 k₀ - θ.2 k₀) := by grind
      rw [hsq]
      exact lt_of_le_of_lt hterm_le hball
    have hpert := affine_perturbation_lt_margin
      (vsub (θ.1 k₀) (θ'.1 k₀)) x_i (θ.2 k₀ - θ'.2 k₀) m0 halive hterm_lt
    rw [vdot_sub_left] at hpert
    have hpos' : (0 : F) < vdot (θ'.1 k₀) x_i + θ'.2 k₀ := by
      have hsub := sub_pos_of_lt hpert
      have heq : m0 - (vdot (θ.1 k₀) x_i - vdot (θ'.1 k₀) x_i + (θ.2 k₀ - θ'.2 k₀)) =
                 vdot (θ'.1 k₀) x_i + θ'.2 k₀ := by
        dsimp only [m0]; grind
      rw [heq] at hsub; exact hsub
    unfold deadRowHingeSample
    have hmax_pos : (0 : F) < maxFin hK (fun k => vdot (θ'.1 k) x_i + θ'.2 k) :=
      lt_of_lt_of_le hpos' (le_maxFin hK (fun k => vdot (θ'.1 k) x_i + θ'.2 k) k₀)
    have hnot : ¬(maxFin hK (fun k => vdot (θ'.1 k) x_i + θ'.2 k) ≤ 0) := not_le_of_lt hmax_pos
    simp [hnot]
  refine ⟨hval0, ⟨rSq, hr_pos, ?_⟩, ?_⟩
  · intro θ' hball
    rw [hball_zero θ' hball, hval0]; grind
  · intro idx
    apply D_op.pd_zero_of_ball_const idx (deadRowHingeSample hK eps c_i x_i) θ rSq hr_pos
    intro θ' hball
    rw [hball_zero θ' hball, hval0]

/-- Encoder coordinate index: `Sum.inl (k, d)` for `W_{k, d}`, `Sum.inr k` for `b_k`. -/
abbrev EncCoordIdx (K D : Nat) := (Fin K × Fin D) ⊕ Fin K

/-- Standard coordinate derivative axioms on encoder parameter space `(W, b)`. -/
def IsEncCoordDeriv {K D : Nat}
    (D_op : PartialDerivOp (EncCoordIdx K D) (EncParams F K D) F encDistSq) : Prop :=
  (∀ (k k' : Fin K) (d d' : Fin D) (θ : EncParams F K D),
    D_op.pd (Sum.inl (k, d)) (fun t => t.1 k' d') θ = (if k' = k ∧ d' = d then 1 else 0)) ∧
  (∀ (k k' : Fin K) (d : Fin D) (θ : EncParams F K D),
    D_op.pd (Sum.inl (k, d)) (fun t => t.2 k') θ = 0) ∧
  (∀ (k k' : Fin K) (d' : Fin D) (θ : EncParams F K D),
    D_op.pd (Sum.inr k) (fun t => t.1 k' d') θ = 0) ∧
  (∀ (k k' : Fin K) (θ : EncParams F K D),
    D_op.pd (Sum.inr k) (fun t => t.2 k') θ = (if k' = k then 1 else 0))

/-- Single-facet linear hinge functional `θ ↦ c_i · (ε - (⟨w_{k*}, x_i⟩ + b_{k*}))`. -/
def singleFacetHinge {K D : Nat}
    (eps c_i : F) (x_i : Vec F D) (kStar : Fin K) (θ : EncParams F K D) : F :=
  c_i * (eps - (vdot (θ.1 kStar) x_i + θ.2 kStar))

theorem pd_singleFacetHinge_weight {K D : Nat}
    (D_op : PartialDerivOp (EncCoordIdx K D) (EncParams F K D) F encDistSq)
    (hCoord : IsEncCoordDeriv D_op)
    (eps c_i : F) (x_i : Vec F D) (kStar k : Fin K) (d : Fin D) (θ : EncParams F K D) :
    D_op.pd (Sum.inl (k, d)) (singleFacetHinge eps c_i x_i kStar) θ =
      (if k = kStar then -c_i * x_i d else 0) := by
  unfold singleFacetHinge vdot
  rw [D_op.pd_const_mul, D_op.pd_sub, D_op.pd_const, D_op.pd_add, D_op.pd_finSum, hCoord.2.1 k kStar d θ]
  have hsum_term :
      (fun d' : Fin D => D_op.pd (Sum.inl (k, d)) (fun t => t.1 kStar d' * x_i d') θ) =
      (fun d' : Fin D => if d' = d then (if kStar = k then x_i d' else 0) else 0) := by
    funext d'
    have hcomm : (fun t : EncParams F K D => t.1 kStar d' * x_i d') =
                 (fun t : EncParams F K D => x_i d' * t.1 kStar d') := by funext t; grind
    rw [hcomm, D_op.pd_const_mul, hCoord.1 k kStar d d' θ]
    by_cases hk : kStar = k
    · by_cases hd : d' = d
      · simp [hk, hd]; grind
      · simp [hk, hd]; grind
    · by_cases hd : d' = d
      · simp [hk, hd]; grind
      · simp [hk, hd]; grind
  rw [hsum_term, finSum_ite_eq d]
  by_cases hkk : k = kStar
  · subst hkk; simp; grind
  · have hkk' : kStar ≠ k := fun h => hkk h.symm
    simp [hkk, hkk']; grind

theorem pd_singleFacetHinge_bias {K D : Nat}
    (D_op : PartialDerivOp (EncCoordIdx K D) (EncParams F K D) F encDistSq)
    (hCoord : IsEncCoordDeriv D_op)
    (eps c_i : F) (x_i : Vec F D) (kStar k : Fin K) (θ : EncParams F K D) :
    D_op.pd (Sum.inr k) (singleFacetHinge eps c_i x_i kStar) θ =
      (if k = kStar then -c_i else 0) := by
  unfold singleFacetHinge vdot
  rw [D_op.pd_const_mul, D_op.pd_sub, D_op.pd_const, D_op.pd_add, D_op.pd_finSum, hCoord.2.2.2 k kStar θ]
  have hsum_zero :
      (fun d' : Fin D => D_op.pd (Sum.inr k) (fun t => t.1 kStar d' * x_i d') θ) =
      (fun _ => 0) := by
    funext d'
    have hcomm : (fun t : EncParams F K D => t.1 kStar d' * x_i d') =
                 (fun t : EncParams F K D => x_i d' * t.1 kStar d') := by funext t; grind
    rw [hcomm, D_op.pd_const_mul, hCoord.2.2.1 k kStar d' θ]
    grind
  rw [hsum_zero, finSum_zero]
  by_cases hkk : k = kStar
  · subst hkk; simp; grind
  · have hkk' : kStar ≠ k := fun h => hkk h.symm
    simp [hkk, hkk']; grind

/-- One gradient descent update step on encoder parameters `(W, b)` for objective `L`. -/
def gdStepEnc {K D : Nat}
    (D_op : PartialDerivOp (EncCoordIdx K D) (EncParams F K D) F encDistSq)
    (eta : F) (L : EncParams F K D → F) (θ : EncParams F K D) : EncParams F K D :=
  (fun k d => θ.1 k d - eta * D_op.pd (Sum.inl (k, d)) L θ,
   fun k   => θ.2 k   - eta * D_op.pd (Sum.inr k)      L θ)

/-- **Theorem 3b-ii (Dead-Row Hinge Local Equivalence, Exact Gradients, and 1-Step Facet Pull):**
    Let `x_i` be an interior dead sample with unique nearest facet `kStar`:
      - `⟨w_{kStar}, x_i⟩ + b_{kStar} < 0`, and
      - `∀ k ≠ kStar, ⟨w_k, x_i⟩ + b_k < ⟨w_{kStar}, x_i⟩ + b_{kStar}`.
    Then:
      1. `deadRowHingeSample` equals `singleFacetHinge` on a positive-radius open Euclidean ball;
      2. Its partial derivatives route exclusively to facet `kStar` (`-c_i x_i` and `-c_i`);
      3. One gradient descent step `θ_next = gdStepEnc D_op eta (deadRowHingeSample ...) θ`
         with `η > 0` and `c_i > 0` leaves all other facets `k ≠ kStar` unperturbed and
         strictly increases the nearest-facet pre-activation by:
           `(⟨w'_{kStar}, x_i⟩ + b'_{kStar}) - (⟨w_{kStar}, x_i⟩ + b_{kStar}) = η · c_i · (‖x_i‖₂² + 1) > 0`. -/
theorem deadRowHinge_one_step_facet_pull {K D : Nat}
    (hK : 0 < K)
    (D_op : PartialDerivOp (EncCoordIdx K D) (EncParams F K D) F encDistSq)
    (hCoord : IsEncCoordDeriv D_op)
    (eps c_i eta : F) (hc_pos : (0 : F) < c_i) (heta_pos : (0 : F) < eta)
    (x_i : Vec F D) (θ : EncParams F K D) (kStar : Fin K)
    (hdeadStar : vdot (θ.1 kStar) x_i + θ.2 kStar < 0)
    (hunique : ∀ k : Fin K, k ≠ kStar → vdot (θ.1 k) x_i + θ.2 k < vdot (θ.1 kStar) x_i + θ.2 kStar) :
    let L := deadRowHingeSample hK eps c_i x_i
    let θ' := gdStepEnc D_op eta L θ
    (∀ (k : Fin K) (d : Fin D),
      D_op.pd (Sum.inl (k, d)) L θ = (if k = kStar then -c_i * x_i d else 0)) ∧
    (∀ (k : Fin K),
      D_op.pd (Sum.inr k) L θ = (if k = kStar then -c_i else 0)) ∧
    (∀ (k : Fin K), k ≠ kStar →
      vdot (θ'.1 k) x_i + θ'.2 k = vdot (θ.1 k) x_i + θ.2 k) ∧
    ((vdot (θ'.1 kStar) x_i + θ'.2 kStar) - (vdot (θ.1 kStar) x_i + θ.2 kStar) =
      eta * c_i * (sqNorm x_i + 1)) ∧
    ((0 : F) < (vdot (θ'.1 kStar) x_i + θ'.2 kStar) - (vdot (θ.1 kStar) x_i + θ.2 kStar)) := by
  intro L θ'
  -- Step 1: Construct explicit open Euclidean ball around θ on which kStar stays unique argmax < 0
  have h2_pos : (0 : F) < 2 := by
    have h := add_lt_add_both (zero_lt_one (F := F)) zero_lt_one
    have h0 : (0 : F) + 0 = 0 := by grind
    have h2 : (1 : F) + 1 = 2 := by grind
    rw [h0, h2] at h; exact h
  let m0 : F := -(vdot (θ.1 kStar) x_i + θ.2 kStar)
  have hm0_pos : (0 : F) < m0 := neg_pos_of_neg hdeadStar
  let r0 : F := (m0 * m0) / (sqNorm x_i + 1)
  have hr0_pos : (0 : F) < r0 := div_pos (mul_pos hm0_pos hm0_pos) (sqNorm_add_one_pos x_i)
  let gapRad : Fin K → F := fun k =>
    if h : k = kStar then r0
    else
      let gk := ((vdot (θ.1 kStar) x_i + θ.2 kStar) - (vdot (θ.1 k) x_i + θ.2 k)) / 2
      (gk * gk) / (sqNorm x_i + 1)
  have hgap_pos : ∀ k : Fin K, (0 : F) < gapRad k := by
    intro k
    dsimp only [gapRad]
    by_cases hk : k = kStar
    · simp [hk]; exact hr0_pos
    · simp [hk]
      have hdiff_pos : (0 : F) < (vdot (θ.1 kStar) x_i + θ.2 kStar) - (vdot (θ.1 k) x_i + θ.2 k) :=
        sub_pos_of_lt (hunique k hk)
      have hgk_pos : (0 : F) < ((vdot (θ.1 kStar) x_i + θ.2 kStar) - (vdot (θ.1 k) x_i + θ.2 k)) / 2 :=
        div_pos hdiff_pos h2_pos
      exact div_pos (mul_pos hgk_pos hgk_pos) (sqNorm_add_one_pos x_i)
  let rBall : F := if r0 ≤ minPosFin gapRad then r0 else minPosFin gapRad
  have hrBall_pos : (0 : F) < rBall := by
    dsimp only [rBall]
    split
    · exact hr0_pos
    · exact minPosFin_pos gapRad hgap_pos
  have hrBall_le_r0 : rBall ≤ r0 := by
    dsimp only [rBall]
    split
    · exact LinearOrderedField.le_refl r0
    · next hnot => exact le_of_lt (lt_of_not_le hnot)
  have hrBall_le_gap : ∀ k : Fin K, rBall ≤ gapRad k := by
    intro k
    have hmin_le : minPosFin gapRad ≤ gapRad k := minPosFin_le gapRad k
    dsimp only [rBall]
    split
    · next hle => exact LinearOrderedField.le_trans hle hmin_le
    · exact hmin_le
  -- Prove L = singleFacetHinge everywhere on encDistSq ψ θ < rBall
  have hlocal_eq : ∀ ψ : EncParams F K D, encDistSq ψ θ < rBall →
      L ψ = singleFacetHinge eps c_i x_i kStar ψ := by
    intro ψ hball
    -- 1. Show z_ψ(kStar) < 0
    have hball_r0 : encDistSq ψ θ < r0 := lt_of_lt_of_le hball hrBall_le_r0
    have hterm_star_le : sqNorm (vsub (ψ.1 kStar) (θ.1 kStar)) +
                         (ψ.2 kStar - θ.2 kStar) * (ψ.2 kStar - θ.2 kStar) ≤ encDistSq ψ θ :=
      term_le_finSum_of_nonneg _ (encDistSq_term_nonneg ψ θ) kStar
    have hpert_star0 := affine_perturbation_lt_margin
      (vsub (ψ.1 kStar) (θ.1 kStar)) x_i (ψ.2 kStar - θ.2 kStar) m0 hm0_pos
      (lt_of_le_of_lt hterm_star_le hball_r0)
    rw [vdot_sub_left] at hpert_star0
    have hz_star_neg : vdot (ψ.1 kStar) x_i + ψ.2 kStar < 0 := by
      have hsub := sub_pos_of_lt hpert_star0
      apply neg_of_neg_pos
      have heq : -(vdot (ψ.1 kStar) x_i + ψ.2 kStar) =
                 m0 - (vdot (ψ.1 kStar) x_i - vdot (θ.1 kStar) x_i + (ψ.2 kStar - θ.2 kStar)) := by
        dsimp only [m0]; grind
      rw [heq]; exact hsub
    -- 2. Show ∀ k ≠ kStar, z_ψ(k) < z_ψ(kStar)
    have hstrict_ψ : ∀ k : Fin K, k ≠ kStar →
        vdot (ψ.1 k) x_i + ψ.2 k < vdot (ψ.1 kStar) x_i + ψ.2 kStar := by
      intro k hk
      let gk : F := ((vdot (θ.1 kStar) x_i + θ.2 kStar) - (vdot (θ.1 k) x_i + θ.2 k)) / 2
      have hgk_pos : (0 : F) < gk :=
        div_pos (sub_pos_of_lt (hunique k hk)) h2_pos
      have hball_gk : encDistSq ψ θ < (gk * gk) / (sqNorm x_i + 1) := by
        have hle_gap := hrBall_le_gap k
        dsimp only [gapRad] at hle_gap
        simp only [hk, ↓reduceDIte] at hle_gap
        exact lt_of_lt_of_le hball hle_gap
      -- Upper bound perturbation on facet k
      have hterm_k_le : sqNorm (vsub (ψ.1 k) (θ.1 k)) + (ψ.2 k - θ.2 k) * (ψ.2 k - θ.2 k) ≤
                        encDistSq ψ θ :=
        term_le_finSum_of_nonneg _ (encDistSq_term_nonneg ψ θ) k
      have hpert_k := affine_perturbation_lt_margin
        (vsub (ψ.1 k) (θ.1 k)) x_i (ψ.2 k - θ.2 k) gk hgk_pos
        (lt_of_le_of_lt hterm_k_le hball_gk)
      rw [vdot_sub_left] at hpert_k
      -- Lower bound perturbation on facet kStar
      have hterm_star_rev : sqNorm (vsub (θ.1 kStar) (ψ.1 kStar)) +
                            (θ.2 kStar - ψ.2 kStar) * (θ.2 kStar - ψ.2 kStar) <
                            (gk * gk) / (sqNorm x_i + 1) := by
        rw [sqNorm_vsub_symm]
        have hsq : (θ.2 kStar - ψ.2 kStar) * (θ.2 kStar - ψ.2 kStar) =
                   (ψ.2 kStar - θ.2 kStar) * (ψ.2 kStar - θ.2 kStar) := by grind
        rw [hsq]
        exact lt_of_le_of_lt hterm_star_le hball_gk
      have hpert_star_low := affine_perturbation_lt_margin
        (vsub (θ.1 kStar) (ψ.1 kStar)) x_i (θ.2 kStar - ψ.2 kStar) gk hgk_pos hterm_star_rev
      rw [vdot_sub_left] at hpert_star_low
      have hsum_pert := add_lt_add_both hpert_k hpert_star_low
      have h2_ne : (2 : F) ≠ 0 := (ne_of_lt h2_pos).symm
      apply lt_of_sub_pos
      have hsub := sub_pos_of_lt hsum_pert
      have heq : (gk + gk) - ((vdot (ψ.1 k) x_i - vdot (θ.1 k) x_i + (ψ.2 k - θ.2 k)) +
                              (vdot (θ.1 kStar) x_i - vdot (ψ.1 kStar) x_i + (θ.2 kStar - ψ.2 kStar))) =
                 (vdot (ψ.1 kStar) x_i + ψ.2 kStar) - (vdot (ψ.1 k) x_i + ψ.2 k) := by
        dsimp only [gk]; grind
      rw [heq] at hsub; exact hsub
    -- 3. Evaluate argMaxFin and if-branch on ψ
    dsimp only [L]
    unfold deadRowHingeSample maxFin singleFacetHinge
    have harg : argMaxFin hK (fun k => vdot (ψ.1 k) x_i + ψ.2 k) = kStar :=
      argMaxFin_eq_of_strictMax hK _ kStar hstrict_ψ
    rw [harg]
    have hle0 : vdot (ψ.1 kStar) x_i + ψ.2 kStar ≤ 0 := le_of_lt hz_star_neg
    simp [hle0]
  -- Step 2: Compute exact partial derivatives of L at θ via pd_local_eq
  have hpd_w : ∀ (k : Fin K) (d : Fin D),
      D_op.pd (Sum.inl (k, d)) L θ = (if k = kStar then -c_i * x_i d else 0) := by
    intro k d
    rw [D_op.pd_local_eq (Sum.inl (k, d)) L (singleFacetHinge eps c_i x_i kStar) θ
        ⟨rBall, hrBall_pos, hlocal_eq⟩]
    exact pd_singleFacetHinge_weight D_op hCoord eps c_i x_i kStar k d θ
  have hpd_b : ∀ (k : Fin K),
      D_op.pd (Sum.inr k) L θ = (if k = kStar then -c_i else 0) := by
    intro k
    rw [D_op.pd_local_eq (Sum.inr k) L (singleFacetHinge eps c_i x_i kStar) θ
        ⟨rBall, hrBall_pos, hlocal_eq⟩]
    exact pd_singleFacetHinge_bias D_op hCoord eps c_i x_i kStar k θ
  -- Step 3: Verify 1-step gradient descent update on k ≠ kStar and k = kStar
  have hunpert : ∀ (k : Fin K), k ≠ kStar →
      vdot (θ'.1 k) x_i + θ'.2 k = vdot (θ.1 k) x_i + θ.2 k := by
    intro k hk
    have hw_eq : θ'.1 k = θ.1 k := by
      funext d
      dsimp only [θ', gdStepEnc]
      rw [hpd_w k d]
      simp [hk]; grind
    have hb_eq : θ'.2 k = θ.2 k := by
      dsimp only [θ', gdStepEnc]
      rw [hpd_b k]
      simp [hk]; grind
    rw [hw_eq, hb_eq]
  have hgain : (vdot (θ'.1 kStar) x_i + θ'.2 kStar) - (vdot (θ.1 kStar) x_i + θ.2 kStar) =
               eta * c_i * (sqNorm x_i + 1) := by
    have hw_star : θ'.1 kStar = vadd (θ.1 kStar) (vsmul (eta * c_i) x_i) := by
      funext d
      dsimp only [θ', gdStepEnc, vadd, vsmul]
      rw [hpd_w kStar d]
      simp; grind
    have hb_star : θ'.2 kStar = θ.2 kStar + eta * c_i := by
      dsimp only [θ', gdStepEnc]
      rw [hpd_b kStar]
      simp; grind
    rw [hw_star, hb_star, vdot_add_left, vdot_smul_left]
    unfold sqNorm
    grind
  have hgain_pos : (0 : F) < (vdot (θ'.1 kStar) x_i + θ'.2 kStar) - (vdot (θ.1 kStar) x_i + θ.2 kStar) := by
    rw [hgain]
    exact mul_pos (mul_pos heta_pos hc_pos) (sqNorm_add_one_pos x_i)
  exact ⟨hpd_w, hpd_b, hunpert, hgain, hgain_pos⟩

end DeadRowHinge

end DeadData
