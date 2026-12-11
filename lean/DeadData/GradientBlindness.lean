/-
  DeadData.GradientBlindness
  Formalizes Theorems 2a & 2b (Exact Gradient Annihilation & Layer-Local Identity Collapse):
    1. Explicit Euclidean open-ball stability of `int(P_dead(W, b))`:
       using square-completion Cauchy-Schwarz, constructs a strictly positive Euclidean
       squared-distance radius `r² > 0` in parameter space around `(W, b)` throughout which
       `∀ k, ⟨w'_k, x_i⟩ + b'_k < 0`, so both `ReLU` and `JumpReLU` (`θ_k ≥ 0`) vanish identically.
    2. Theorem 2a (Bottleneck & SAE Zero-Gradient Trap):
       For any `x_i ∈ int(P_dead(W, b))`, arbitrary prediction head `g`, arbitrary loss `ℓ_i`,
       and linear SAE decoder `x̂_i = W_dec ReLU(W x_i + b) + b_dec`, the output collapses to
       `b_dec` and the loss has identically zero Fréchet derivative (`HasZeroFrechetDerivAt`)
       and zero coordinate partial derivatives with respect to `(W, b, W_dec)`.
    3. Theorem 2b (Residual FFN Layer-Local Identity Collapse & Gradient Blindness):
       For `f_ℓ(x) = x + W_2 ReLU(W_1 x + b_1)` composed with any downstream network `H`,
       any `x_i ∈ int(P_dead(W_1, b_1))` satisfies `f_ℓ(x_i) = x_i` and transmits identically
       zero Fréchet derivative and zero partial derivatives to `(W_1, b_1, W_2)`.
-/
import DeadData.DeadPolytope

namespace DeadData

section EuclideanBallStability
variable {F : Type} [Lean.Grind.Field F] [LinearOrderedField F]

/-- Minimum of `K` positive values (defaults to `1 > 0` when `K = 0`). -/
def minPosFin : {K : Nat} → (Fin K → F) → F
  | 0, _ => 1
  | K + 1, f =>
      let mHead := f ⟨0, Nat.zero_lt_succ K⟩
      let mTail := minPosFin (fun i : Fin K => f ⟨i.val + 1, Nat.succ_lt_succ i.isLt⟩)
      if mHead ≤ mTail then mHead else mTail

theorem minPosFin_pos : ∀ {K : Nat} (f : Fin K → F), (∀ k, (0 : F) < f k) → (0 : F) < minPosFin f
  | 0, _, _ => zero_lt_one
  | K + 1, f, hf => by
    simp only [minPosFin]
    split
    · exact hf ⟨0, Nat.zero_lt_succ K⟩
    · exact minPosFin_pos (fun i => f ⟨i.val + 1, Nat.succ_lt_succ i.isLt⟩)
        (fun i => hf ⟨i.val + 1, Nat.succ_lt_succ i.isLt⟩)

theorem minPosFin_le : ∀ {K : Nat} (f : Fin K → F) (k : Fin K), minPosFin f ≤ f k
  | 0, _, k => Fin.elim0 k
  | K + 1, f, ⟨0, h0⟩ => by
    simp only [minPosFin]
    split
    · exact LinearOrderedField.le_refl _
    · next hnot => exact le_of_lt (lt_of_not_le hnot)
  | K + 1, f, ⟨j + 1, hj⟩ => by
    simp only [minPosFin]
    have htail : minPosFin (fun i : Fin K => f ⟨i.val + 1, Nat.succ_lt_succ i.isLt⟩) ≤
                 f ⟨j + 1, hj⟩ :=
      minPosFin_le (fun i : Fin K => f ⟨i.val + 1, Nat.succ_lt_succ i.isLt⟩)
        ⟨j, Nat.lt_of_succ_lt_succ hj⟩
    split
    · next hle => exact LinearOrderedField.le_trans hle htail
    · exact htail

theorem term_le_finSum_of_nonneg :
    ∀ {K : Nat} (g : Fin K → F), (∀ k, (0 : F) ≤ g k) → ∀ k₀ : Fin K, g k₀ ≤ finSum g
  | 0, _, _, k₀ => Fin.elim0 k₀
  | K + 1, g, hg, ⟨0, h0⟩ => by
    simp only [finSum]
    have htail : (0 : F) ≤ finSum (fun i : Fin K => g ⟨i.val + 1, Nat.succ_lt_succ i.isLt⟩) :=
      finSum_nonneg (fun i => hg ⟨i.val + 1, Nat.succ_lt_succ i.isLt⟩)
    have hsum := add_le_add_both (LinearOrderedField.le_refl (g ⟨0, h0⟩)) htail
    have hz : g ⟨0, h0⟩ + 0 = g ⟨0, h0⟩ := by grind
    rw [hz] at hsum; exact hsum
  | K + 1, g, hg, ⟨j + 1, hj⟩ => by
    simp only [finSum]
    have hih : g ⟨j + 1, hj⟩ ≤
               finSum (fun i : Fin K => g ⟨i.val + 1, Nat.succ_lt_succ i.isLt⟩) :=
      term_le_finSum_of_nonneg
        (fun i : Fin K => g ⟨i.val + 1, Nat.succ_lt_succ i.isLt⟩)
        (fun i => hg ⟨i.val + 1, Nat.succ_lt_succ i.isLt⟩)
        ⟨j, Nat.lt_of_succ_lt_succ hj⟩
    have h0 : (0 : F) ≤ g ⟨0, Nat.zero_lt_succ K⟩ := hg ⟨0, Nat.zero_lt_succ K⟩
    have hsum := add_le_add_both h0 hih
    have hz : (0 : F) + g ⟨j + 1, hj⟩ = g ⟨j + 1, hj⟩ := by grind
    rw [hz] at hsum; exact hsum

/-- Square-completion perturbation bound:
    if `m > 0` and `‖Δw‖² + Δb² < m² / (‖x‖² + 1)`, then `⟨Δw, x⟩ + Δb < m`. -/
theorem affine_perturbation_lt_margin {D : Nat}
    (dw x : Vec F D) (db m : F) (hm : (0 : F) < m)
    (hball : sqNorm dw + db * db < (m * m) / (sqNorm x + 1)) :
    vdot dw x + db < m := by
  have hx1_pos : (0 : F) < sqNorm x + 1 := sqNorm_add_one_pos x
  have hx1_ne : sqNorm x + 1 ≠ 0 := (ne_of_lt hx1_pos).symm
  let t : F := m / (sqNorm x + 1)
  have ht_pos : (0 : F) < t := div_pos hm hx1_pos
  have h2_pos : (0 : F) < 2 := by
    have h := add_lt_add_both (zero_lt_one (F := F)) zero_lt_one
    have h0 : (0 : F) + 0 = 0 := by grind
    have h2 : (1 : F) + 1 = 2 := by grind
    rw [h0, h2] at h; exact h
  have h2t_pos : (0 : F) < 2 * t := mul_pos h2_pos ht_pos
  have h2t_ne : 2 * t ≠ 0 := (ne_of_lt h2t_pos).symm
  -- Coordinatewise `2 t (dw_d x_d) ≤ dw_d² + t² x_d²` from `(dw_d - t x_d)² ≥ 0`
  have hcoord : ∀ d : Fin D, 2 * t * (dw d * x d) ≤ dw d * dw d + (t * t) * (x d * x d) := by
    intro d
    have hsq : (0 : F) ≤ (dw d - t * x d) * (dw d - t * x d) :=
      LinearOrderedField.sq_nonneg (dw d - t * x d)
    apply le_of_sub_nonneg
    have heq : (dw d * dw d + (t * t) * (x d * x d)) - 2 * t * (dw d * x d) =
               (dw d - t * x d) * (dw d - t * x d) := by grind
    rw [heq]; exact hsq
  have hsum_coord : finSum (fun d : Fin D => 2 * t * (dw d * x d)) ≤
                    finSum (fun d : Fin D => dw d * dw d + (t * t) * (x d * x d)) :=
    finSum_le_finSum hcoord
  rw [finSum_mul_left, finSum_add, finSum_mul_left] at hsum_coord
  -- Bias `2 t db ≤ db² + t²` from `(db - t)² ≥ 0`
  have hbias : 2 * t * db ≤ db * db + t * t := by
    have hsq : (0 : F) ≤ (db - t) * (db - t) := LinearOrderedField.sq_nonneg (db - t)
    apply le_of_sub_nonneg
    have heq : (db * db + t * t) - 2 * t * db = (db - t) * (db - t) := by grind
    rw [heq]; exact hsq
  have htotal := add_le_add_both hsum_coord hbias
  unfold vdot sqNorm at *
  have hlhs : 2 * t * finSum (fun d => dw d * x d) + 2 * t * db =
              (2 * t) * (finSum (fun d => dw d * x d) + db) := by grind
  have hrhs : (finSum (fun d => dw d * dw d) + (t * t) * finSum (fun d => x d * x d)) +
              (db * db + t * t) =
              (finSum (fun d => dw d * dw d) + db * db) +
              (t * t) * (finSum (fun d => x d * x d) + 1) := by grind
  rw [hlhs, hrhs] at htotal
  have ht2 : (t * t) * (finSum (fun d => x d * x d) + 1) =
             (m * m) / (finSum (fun d => x d * x d) + 1) := by
    dsimp only [t]; unfold sqNorm vdot; grind
  rw [ht2] at htotal
  have hstrict_rhs :
      (finSum (fun d => dw d * dw d) + db * db) + (m * m) / (finSum (fun d => x d * x d) + 1) <
      (m * m) / (finSum (fun d => x d * x d) + 1) + (m * m) / (finSum (fun d => x d * x d) + 1) :=
    add_lt_add_of_lt_of_le hball (LinearOrderedField.le_refl _)
  have h2tm :
      (m * m) / (finSum (fun d => x d * x d) + 1) + (m * m) / (finSum (fun d => x d * x d) + 1) =
      (2 * t) * m := by
    dsimp only [t]; unfold sqNorm vdot; grind
  rw [h2tm] at hstrict_rhs
  have h2t_lt : (2 * t) * (finSum (fun d => dw d * x d) + db) < (2 * t) * m :=
    lt_of_le_of_lt htotal hstrict_rhs
  have hdiv := div_lt_div_of_pos_right h2t_lt h2t_pos
  have hs1 : ((2 * t) * (finSum (fun d => dw d * x d) + db)) / (2 * t) =
             finSum (fun d => dw d * x d) + db := by grind
  have hs2 : ((2 * t) * m) / (2 * t) = m := by grind
  rw [hs1, hs2] at hdiv
  exact hdiv

/-- Encoder parameter bundle `(W, b)`. -/
abbrev EncParams (F : Type) (K D : Nat) := (Fin K → Vec F D) × (Fin K → F)

/-- Squared Euclidean distance on encoder parameter space `(W, b)`. -/
def encDistSq {K D : Nat} (θ' θ : EncParams F K D) : F :=
  finSum (fun k : Fin K =>
    sqNorm (vsub (θ'.1 k) (θ.1 k)) + (θ'.2 k - θ.2 k) * (θ'.2 k - θ.2 k))

theorem encDistSq_term_nonneg {K D : Nat} (θ' θ : EncParams F K D) (k : Fin K) :
    (0 : F) ≤ sqNorm (vsub (θ'.1 k) (θ.1 k)) + (θ'.2 k - θ.2 k) * (θ'.2 k - θ.2 k) :=
  add_le_add_both (sqNorm_nonneg _) (LinearOrderedField.sq_nonneg _) |> fun h => by
    have hz : (0 : F) + 0 = 0 := by grind
    rw [hz] at h; exact h

theorem encDistSq_nonneg {K D : Nat} (θ' θ : EncParams F K D) :
    (0 : F) ≤ encDistSq θ' θ :=
  finSum_nonneg (encDistSq_term_nonneg θ' θ)

/-- Explicit positive Euclidean squared radius around `(W, b)` inside which `x` stays in `int(P_dead)`. -/
def deadBallRadiusSq {K D : Nat} (θ : EncParams F K D) (x : Vec F D) : F :=
  minPosFin (fun k : Fin K =>
    let mk := -(vdot (θ.1 k) x + θ.2 k)
    (mk * mk) / (sqNorm x + 1))

theorem deadBallRadiusSq_pos {K D : Nat} (θ : EncParams F K D) {x : Vec F D}
    (hx : deadPolytopeInt θ.1 θ.2 x) :
    (0 : F) < deadBallRadiusSq θ x := by
  apply minPosFin_pos
  intro k
  have hmk_pos : (0 : F) < -(vdot (θ.1 k) x + θ.2 k) := neg_pos_of_neg (hx k)
  exact div_pos (mul_pos hmk_pos hmk_pos) (sqNorm_add_one_pos x)

/-- Open-Ball Stability of `deadPolytopeInt`: for any `θ'` within `encDistSq θ' θ < deadBallRadiusSq θ x`,
    `x` remains strictly inside `deadPolytopeInt θ'.1 θ'.2`. -/
theorem deadPolytopeInt_open_ball {K D : Nat}
    (θ θ' : EncParams F K D) {x : Vec F D}
    (hx : deadPolytopeInt θ.1 θ.2 x)
    (hball : encDistSq θ' θ < deadBallRadiusSq θ x) :
    deadPolytopeInt θ'.1 θ'.2 x := by
  intro k
  let mk : F := -(vdot (θ.1 k) x + θ.2 k)
  have hmk_pos : (0 : F) < mk := neg_pos_of_neg (hx k)
  have hterm_le : sqNorm (vsub (θ'.1 k) (θ.1 k)) + (θ'.2 k - θ.2 k) * (θ'.2 k - θ.2 k) ≤
                  encDistSq θ' θ :=
    term_le_finSum_of_nonneg _ (encDistSq_term_nonneg θ' θ) k
  have hrad_le : deadBallRadiusSq θ x ≤ (mk * mk) / (sqNorm x + 1) :=
    minPosFin_le _ k
  have hterm_lt : sqNorm (vsub (θ'.1 k) (θ.1 k)) + (θ'.2 k - θ.2 k) * (θ'.2 k - θ.2 k) <
                  (mk * mk) / (sqNorm x + 1) :=
    lt_of_le_of_lt hterm_le (lt_of_lt_of_le hball hrad_le)
  have hpert := affine_perturbation_lt_margin (vsub (θ'.1 k) (θ.1 k)) x (θ'.2 k - θ.2 k) mk
    hmk_pos hterm_lt
  rw [vdot_sub_left] at hpert
  have hdecomp : vdot (θ'.1 k) x + θ'.2 k =
                 (vdot (θ'.1 k) x - vdot (θ.1 k) x + (θ'.2 k - θ.2 k)) - mk := by
    dsimp only [mk]; grind
  rw [hdecomp]
  have hsub := sub_pos_of_lt hpert
  apply neg_of_neg_pos
  have hneg : -((vdot (θ'.1 k) x - vdot (θ.1 k) x + (θ'.2 k - θ.2 k)) - mk) =
              mk - (vdot (θ'.1 k) x - vdot (θ.1 k) x + (θ'.2 k - θ.2 k)) := by grind
  rw [hneg]; exact hsub

end EuclideanBallStability

/-! ## Theorem 2a: Bottleneck & SAE Zero-Gradient Trap -/

section Theorem2a
variable {F : Type} [Lean.Grind.Field F] [LinearOrderedField F]

/-- Full SAE trainable weight parameter space `(W_enc, b_enc, W_dec)` (for fixed or tracked `b_dec`). -/
abbrev SAEWeights (F : Type) (K D : Nat) := EncParams F K D × (Fin K → Vec F D)

/-- Squared Euclidean distance on `(W_enc, b_enc, W_dec)`. -/
def saeDistSq {K D : Nat} (Θ' Θ : SAEWeights F K D) : F :=
  encDistSq Θ'.1 Θ.1 + finSum (fun k : Fin K => sqNorm (vsub (Θ'.2 k) (Θ.2 k)))

theorem encDistSq_le_saeDistSq {K D : Nat} (Θ' Θ : SAEWeights F K D) :
    encDistSq Θ'.1 Θ.1 ≤ saeDistSq Θ' Θ := by
  unfold saeDistSq
  have hdec : (0 : F) ≤ finSum (fun k : Fin K => sqNorm (vsub (Θ'.2 k) (Θ.2 k))) :=
    finSum_nonneg (fun k => sqNorm_nonneg _)
  have hsum := add_le_add_both (LinearOrderedField.le_refl (encDistSq Θ'.1 Θ.1)) hdec
  have hz : encDistSq Θ'.1 Θ.1 + 0 = encDistSq Θ'.1 Θ.1 := by grind
  rw [hz] at hsum; exact hsum

/-- Bottleneck composition `θ ↦ ℓ_i(g(ReLU(W x_i + b)))` for any prediction head `g` and loss `ℓ_i`. -/
def bottleneckSampleLoss {Y : Type} {K_n D_n : Nat}
    (g : Vec F K_n → Y) (ell_i : Y → F) (x_i : Vec F D_n) (θ : EncParams F K_n D_n) : F :=
  ell_i (g (fun k => relu (vdot (θ.1 k) x_i + θ.2 k)))

/-- `JumpReLU` bottleneck composition `θ ↦ ℓ_i(g(JumpReLU_ϑ(W x_i + b)))` with thresholds `ϑ_k ≥ 0`. -/
def jumpReluBottleneckSampleLoss {Y : Type} {K D : Nat}
    (vartheta : Fin K → F) (g : Vec F K → Y) (ell_i : Y → F)
    (x_i : Vec F D) (θ : EncParams F K D) : F :=
  ell_i (g (fun k => jumpRelu (vartheta k) (vdot (θ.1 k) x_i + θ.2 k)))

/-- Per-sample SAE loss `Θ ↦ ℓ_i(W_dec ReLU(W_enc x_i + b_enc) + b_dec)`. -/
def saeSampleLoss {K D : Nat}
    (b_dec : Vec F D) (ell_i : Vec F D → F) (x_i : Vec F D) (Θ : SAEWeights F K D) : F :=
  ell_i (saeReconstruct Θ.2 b_dec Θ.1.1 Θ.1.2 x_i)

/-- **Theorem 2a (Bottleneck & SAE Exact Zero-Gradient Trap):**
    Whenever `x_i ∈ int(P_dead(W_enc, b_enc))`:
      1. `saeReconstruct W_dec b_dec W_enc b_enc x_i = b_dec` (collapses to static bias),
      2. General `ReLU` and `JumpReLU` (`ϑ_k ≥ 0`) bottleneck losses have identically zero
         Fréchet derivative (`HasZeroFrechetDerivAt`) with respect to `(W_enc, b_enc)`,
      3. Full SAE loss has identically zero Fréchet derivative and zero coordinate partial
         derivatives with respect to all encoder AND decoder weights `(W_enc, b_enc, W_dec)`. -/
theorem bottleneck_and_sae_zero_gradient_trap {Idx Y : Type} {K D : Nat}
    (Θ : SAEWeights F K D) (b_dec : Vec F D)
    (vartheta : Fin K → F) (hvartheta : ∀ k, (0 : F) ≤ vartheta k)
    (g : Vec F K → Y) (ell_head : Y → F) (ell_sae : Vec F D → F)
    (D_op : PartialDerivOp Idx (SAEWeights F K D) F saeDistSq)
    {x_i : Vec F D} (hx : deadPolytopeInt Θ.1.1 Θ.1.2 x_i) :
    saeReconstruct Θ.2 b_dec Θ.1.1 Θ.1.2 x_i = b_dec ∧
    HasZeroFrechetDerivAt encDistSq (bottleneckSampleLoss g ell_head x_i) Θ.1 ∧
    HasZeroFrechetDerivAt encDistSq (jumpReluBottleneckSampleLoss vartheta g ell_head x_i) Θ.1 ∧
    HasZeroFrechetDerivAt saeDistSq (saeSampleLoss b_dec ell_sae x_i) Θ ∧
    (∀ idx : Idx, D_op.pd idx (saeSampleLoss b_dec ell_sae x_i) Θ = 0) := by
  have hr_pos : (0 : F) < deadBallRadiusSq Θ.1 x_i := deadBallRadiusSq_pos Θ.1 hx
  have hdead_base : deadPolytope Θ.1.1 Θ.1.2 x_i := deadPolytopeInt_subset_deadPolytope _ _ hx
  have hsae_base : saeReconstruct Θ.2 b_dec Θ.1.1 Θ.1.2 x_i = b_dec :=
    saeReconstruct_on_deadPolytope Θ.2 b_dec Θ.1.1 Θ.1.2 hdead_base
  refine ⟨hsae_base, ?_, ?_, ?_, ?_⟩
  · refine ⟨deadBallRadiusSq Θ.1 x_i, hr_pos, ?_⟩
    intro θ' hball
    have hx' : deadPolytopeInt θ'.1 θ'.2 x_i := deadPolytopeInt_open_ball Θ.1 θ' hx hball
    unfold bottleneckSampleLoss
    have hz1 : (fun k : Fin K => relu (vdot (θ'.1 k) x_i + θ'.2 k)) = vzero := by
      funext k; exact relu_of_neg (hx' k)
    have hz0 : (fun k : Fin K => relu (vdot (Θ.1.1 k) x_i + Θ.1.2 k)) = vzero := by
      funext k; exact relu_of_neg (hx k)
    rw [hz1, hz0]; grind
  · refine ⟨deadBallRadiusSq Θ.1 x_i, hr_pos, ?_⟩
    intro θ' hball
    have hx' : deadPolytopeInt θ'.1 θ'.2 x_i := deadPolytopeInt_open_ball Θ.1 θ' hx hball
    unfold jumpReluBottleneckSampleLoss
    have hz1 : (fun k : Fin K => jumpRelu (vartheta k) (vdot (θ'.1 k) x_i + θ'.2 k)) = vzero := by
      funext k; exact jumpRelu_of_neg (hvartheta k) (hx' k)
    have hz0 : (fun k : Fin K => jumpRelu (vartheta k) (vdot (Θ.1.1 k) x_i + Θ.1.2 k)) = vzero := by
      funext k; exact jumpRelu_of_neg (hvartheta k) (hx k)
    rw [hz1, hz0]; grind
  · refine ⟨deadBallRadiusSq Θ.1 x_i, hr_pos, ?_⟩
    intro Θ' hball
    have henc_ball : encDistSq Θ'.1 Θ.1 < deadBallRadiusSq Θ.1 x_i :=
      lt_of_le_of_lt (encDistSq_le_saeDistSq Θ' Θ) hball
    have hx' : deadPolytope Θ'.1.1 Θ'.1.2 x_i :=
      deadPolytopeInt_subset_deadPolytope _ _ (deadPolytopeInt_open_ball Θ.1 Θ'.1 hx henc_ball)
    unfold saeSampleLoss
    rw [saeReconstruct_on_deadPolytope Θ'.2 b_dec Θ'.1.1 Θ'.1.2 hx', hsae_base]
    grind
  · intro idx
    apply D_op.pd_zero_of_ball_const idx (saeSampleLoss b_dec ell_sae x_i) Θ
      (deadBallRadiusSq Θ.1 x_i) hr_pos
    intro Θ' hU'
    have henc_ball : encDistSq Θ'.1 Θ.1 < deadBallRadiusSq Θ.1 x_i :=
      lt_of_le_of_lt (encDistSq_le_saeDistSq Θ' Θ) hU'
    have hx' : deadPolytope Θ'.1.1 Θ'.1.2 x_i :=
      deadPolytopeInt_subset_deadPolytope _ _ (deadPolytopeInt_open_ball Θ.1 Θ'.1 hx henc_ball)
    unfold saeSampleLoss
    rw [saeReconstruct_on_deadPolytope Θ'.2 b_dec Θ'.1.1 Θ'.1.2 hx', hsae_base]

end Theorem2a

/-! ## Theorem 2b: Residual FFN Layer-Local Identity Collapse & Gradient Blindness -/

section Theorem2b
variable {F : Type} [Lean.Grind.Field F] [LinearOrderedField F]

/-- Residual FFN block parameters `(W_1, b_1, W_2)` where `f_ℓ(x) = x + W_2 ReLU(W_1 x + b_1)`. -/
abbrev ResidualFFNParams (F : Type) (K D : Nat) := SAEWeights F K D

/-- Residual FFN forward pass `f_ℓ(x) = x + ∑_k ReLU(⟨w_{1,k}, x⟩ + b_{1,k}) w_{2,k}`. -/
def residualFFN {K D : Nat} (Φ : ResidualFFNParams F K D) (x : Vec F D) : Vec F D :=
  fun d => x d + finSum (fun k : Fin K => relu (vdot (Φ.1.1 k) x + Φ.1.2 k) * Φ.2 k d)

theorem residualFFN_eq_id_on_deadPolytope {K D : Nat}
    (Φ : ResidualFFNParams F K D) {x : Vec F D}
    (hx : deadPolytope Φ.1.1 Φ.1.2 x) :
    residualFFN Φ x = x := by
  funext d
  unfold residualFFN
  have hz : (fun k : Fin K => relu (vdot (Φ.1.1 k) x + Φ.1.2 k) * Φ.2 k d) = (fun _ => 0) := by
    funext k
    rw [relu_of_nonpos (hx k)]
    grind
  rw [hz, finSum_zero]
  grind

/-- **Theorem 2b (Residual Block Layer-Local Blindness):**
    For `f_ℓ(x) = x + W_2 ReLU(W_1 x + b_1)` composed with any downstream network `H : Vec F D → F`,
    whenever `x_i ∈ int(P_dead(W_1, b_1))`:
      1. `f_ℓ(x_i) = x_i` (layer `ℓ` collapses locally to the exact identity map),
      2. `Φ ↦ H(f_ℓ(x_i; Φ))` has identically zero Fréchet derivative (`HasZeroFrechetDerivAt`)
         on an explicit open Euclidean ball around `Φ = (W_1, b_1, W_2)`, and
      3. All coordinate partial derivatives of `(H ∘ f_ℓ)(x_i)` w.r.t. `(W_1, b_1, W_2)` vanish. -/
theorem residual_block_layer_local_blindness {Idx : Type} {K D : Nat}
    (Φ : ResidualFFNParams F K D) (H : Vec F D → F)
    (D_op : PartialDerivOp Idx (ResidualFFNParams F K D) F saeDistSq)
    {x_i : Vec F D} (hx : deadPolytopeInt Φ.1.1 Φ.1.2 x_i) :
    residualFFN Φ x_i = x_i ∧
    HasZeroFrechetDerivAt saeDistSq (fun Φ' => H (residualFFN Φ' x_i)) Φ ∧
    (∀ idx : Idx, D_op.pd idx (fun Φ' => H (residualFFN Φ' x_i)) Φ = 0) := by
  have hr_pos : (0 : F) < deadBallRadiusSq Φ.1 x_i := deadBallRadiusSq_pos Φ.1 hx
  have hdead_base : deadPolytope Φ.1.1 Φ.1.2 x_i := deadPolytopeInt_subset_deadPolytope _ _ hx
  have hid_base : residualFFN Φ x_i = x_i := residualFFN_eq_id_on_deadPolytope Φ hdead_base
  refine ⟨hid_base, ?_, ?_⟩
  · refine ⟨deadBallRadiusSq Φ.1 x_i, hr_pos, ?_⟩
    intro Φ' hball
    dsimp only
    have henc_ball : encDistSq Φ'.1 Φ.1 < deadBallRadiusSq Φ.1 x_i :=
      lt_of_le_of_lt (encDistSq_le_saeDistSq Φ' Φ) hball
    have hx' : deadPolytope Φ'.1.1 Φ'.1.2 x_i :=
      deadPolytopeInt_subset_deadPolytope _ _ (deadPolytopeInt_open_ball Φ.1 Φ'.1 hx henc_ball)
    rw [residualFFN_eq_id_on_deadPolytope Φ' hx', hid_base]
    grind
  · intro idx
    apply D_op.pd_zero_of_ball_const idx (fun Φ' => H (residualFFN Φ' x_i)) Φ
      (deadBallRadiusSq Φ.1 x_i) hr_pos
    intro Φ' hU'
    have henc_ball : encDistSq Φ'.1 Φ.1 < deadBallRadiusSq Φ.1 x_i :=
      lt_of_le_of_lt (encDistSq_le_saeDistSq Φ' Φ) hU'
    have hx' : deadPolytope Φ'.1.1 Φ'.1.2 x_i :=
      deadPolytopeInt_subset_deadPolytope _ _ (deadPolytopeInt_open_ball Φ.1 Φ'.1 hx henc_ball)
    rw [residualFFN_eq_id_on_deadPolytope Φ' hx', hid_base]

end Theorem2b

end DeadData
