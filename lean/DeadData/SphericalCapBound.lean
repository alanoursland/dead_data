/-
  DeadData.SphericalCapBound
  Formalizes Theorem 1 (High-Dimensional Spherical-Cap Concentration Separation):
    1. Finite-union measure subadditivity derived from binary subadditivity on any
       finitely-additive probability space `(Ω, μ)`.
    2. General measure separation: if `K` unit-norm features `w_k` have bias `b_k = -τ` (`0 < τ < 1`),
       then every feature fires on `x_k = w_k` (`0%` Dead Neurons) while
       `μ(P_dead(W, -τ 1)) ≥ 1 - K α` whenever each active cap `C_k = {x : ⟨w_k, x⟩ - τ > 0}`
       has measure `μ(C_k) ≤ α`.
    3. Explicit Lévy / sub-Gaussian spherical-cap instantiation `α(τ, D) = exp(-(D-1)τ²/2)`:
       whenever `2 ln(K / δ) / (D - 1) < τ²`, `K exp(-(D-1)τ²/2) < δ` and thus
       `μ(P_dead(W, -τ 1)) > 1 - δ` simultaneously with `0%` Dead Neurons.
-/
import DeadData.DeadPolytope

namespace DeadData

section ProbabilityUnionBound
variable {Ω F : Type} [Lean.Grind.Field F] [LinearOrderedField F]

/-- Finitely-additive probability measure on `Ω` valued in an ordered field `F`. -/
structure ProbMeasure (Ω F : Type) [Lean.Grind.Field F] [LinearOrderedField F] where
  mu : Set Ω → F
  mu_congr : ∀ {A B : Set Ω}, (∀ ω, A ω ↔ B ω) → mu A = mu B
  mu_empty : mu (fun _ => False) = 0
  mu_univ : mu (fun _ => True) = 1
  mu_mono : ∀ {A B : Set Ω}, (∀ ω, A ω → B ω) → mu A ≤ mu B
  mu_compl : ∀ (A : Set Ω), mu (fun ω => ¬ A ω) = 1 - mu A
  mu_union_le : ∀ (A B : Set Ω), mu (fun ω => A ω ∨ B ω) ≤ mu A + mu B

/-- Finite union bound derived by induction on `K` from binary subadditivity and `μ(∅) = 0`. -/
theorem ProbMeasure.mu_finUnion_le (P : ProbMeasure Ω F) :
    ∀ {K : Nat} (C : Fin K → Set Ω),
      P.mu (fun ω => ∃ k : Fin K, C k ω) ≤ finSum (fun k => P.mu (C k))
  | 0, C => by
    have hempty : P.mu (fun ω => ∃ k : Fin 0, C k ω) = P.mu (fun _ => False) := by
      apply P.mu_congr
      intro ω
      constructor
      · rintro ⟨k, _⟩; exact Fin.elim0 k
      · intro hf; exact False.elim hf
    rw [hempty, P.mu_empty]
    simp only [finSum]
    exact LinearOrderedField.le_refl 0
  | K + 1, C => by
    let headSet : Set Ω := C ⟨0, Nat.zero_lt_succ K⟩
    let tailFam : Fin K → Set Ω := fun i => C ⟨i.val + 1, Nat.succ_lt_succ i.isLt⟩
    let tailUnion : Set Ω := fun ω => ∃ i : Fin K, tailFam i ω
    have hsplit : P.mu (fun ω => ∃ k : Fin (K + 1), C k ω) =
                  P.mu (fun ω => headSet ω ∨ tailUnion ω) := by
      apply P.mu_congr
      intro ω
      constructor
      · rintro ⟨⟨k, hk⟩, hCk⟩
        cases k with
        | zero => exact Or.inl hCk
        | succ m => exact Or.inr ⟨⟨m, Nat.lt_of_succ_lt_succ hk⟩, hCk⟩
      · intro hor
        cases hor with
        | inl h0 => exact ⟨⟨0, Nat.zero_lt_succ K⟩, h0⟩
        | inr htail =>
          rcases htail with ⟨i, hi⟩
          exact ⟨⟨i.val + 1, Nat.succ_lt_succ i.isLt⟩, hi⟩
    rw [hsplit]
    simp only [finSum]
    exact LinearOrderedField.le_trans
      (P.mu_union_le headSet tailUnion)
      (add_le_add_both (LinearOrderedField.le_refl (P.mu headSet)) (P.mu_finUnion_le tailFam))

end ProbabilityUnionBound

section SphericalCaps
variable {F : Type} [Lean.Grind.Field F] [LinearOrderedField F]

/-- Active spherical cap of unit feature `w` at threshold `τ`: `{x : ⟨w, x⟩ - τ > 0}`. -/
def activeCap {D : Nat} (w : Vec F D) (tau : F) : Set (Vec F D) :=
  fun x => (0 : F) < vdot w x - tau

/-- Uniform negative bias vector `-τ 1`. -/
def uniformNegBias {K : Nat} (tau : F) : Fin K → F :=
  fun _ => -tau

/-- Exact duality between the Blind Polytope `P_dead(W, -τ 1)` and the complement of `⋃_k C_k`. -/
theorem deadPolytope_iff_not_any_activeCap {K D : Nat}
    (W : Fin K → Vec F D) (tau : F) (x : Vec F D) :
    deadPolytope W (uniformNegBias tau) x ↔ ¬ (∃ k : Fin K, activeCap (W k) tau x) := by
  unfold deadPolytope uniformNegBias activeCap
  constructor
  · intro hdead ⟨k, hcap⟩
    have hle : vdot (W k) x + -tau ≤ 0 := hdead k
    have heq : vdot (W k) x - tau = vdot (W k) x + -tau := by grind
    rw [heq] at hcap
    exact not_le_of_lt hcap hle
  · intro hnot k
    apply le_of_not_lt
    intro hpos
    apply hnot
    refine ⟨k, ?_⟩
    have heq : vdot (W k) x - tau = vdot (W k) x + -tau := by grind
    rw [heq]; exact hpos

/-- Every unit-norm weight `w_k` (`‖w_k‖² = 1`) activates on `x_k = w_k` whenever `τ < 1`,
    guaranteeing `0%` Dead Neurons on any dataset containing the feature directions. -/
theorem zero_dead_neurons_of_unit_weights {K D : Nat}
    (W : Fin K → Vec F D) (tau : F)
    (hunit : ∀ k : Fin K, sqNorm (W k) = 1) (htau_lt : tau < 1) :
    ∀ k : Fin K, ¬ DeadNeuron (preActMatrix W W (uniformNegBias tau)) k := by
  intro k hdead
  have hle : preActMatrix W W (uniformNegBias tau) k k ≤ 0 := hdead k
  unfold preActMatrix uniformNegBias at hle
  have hdot : vdot (W k) (W k) = 1 := hunit k
  rw [hdot] at hle
  have hpos : (0 : F) < 1 + -tau := by
    have h1 := sub_pos_of_lt htau_lt
    have heq : (1 : F) - tau = 1 + -tau := by grind
    rw [← heq]; exact h1
  exact not_le_of_lt hpos hle

/-- **Theorem 1 (General Spherical-Cap Measure Separation):**
    If every active cap `C_k` satisfies `μ(C_k) ≤ α`, then
    `μ(P_dead(W, -τ 1)) ≥ 1 - K · α`. -/
theorem mu_deadPolytope_ge_one_sub {K D : Nat}
    (P : ProbMeasure (Vec F D) F)
    (W : Fin K → Vec F D) (tau alpha : F)
    (hcap : ∀ k : Fin K, P.mu (activeCap (W k) tau) ≤ alpha) :
    1 - natCastF K * alpha ≤ P.mu (deadPolytope W (uniformNegBias tau)) := by
  have hcompl_eq :
      P.mu (deadPolytope W (uniformNegBias tau)) =
      P.mu (fun x => ¬ (∃ k : Fin K, activeCap (W k) tau x)) :=
    P.mu_congr (deadPolytope_iff_not_any_activeCap W tau)
  rw [hcompl_eq, P.mu_compl]
  have hunion : P.mu (fun x => ∃ k : Fin K, activeCap (W k) tau x) ≤
                finSum (fun k => P.mu (activeCap (W k) tau)) :=
    P.mu_finUnion_le (fun k => activeCap (W k) tau)
  have hsum_le : finSum (fun k : Fin K => P.mu (activeCap (W k) tau)) ≤
                 finSum (fun _ : Fin K => alpha) :=
    finSum_le_finSum hcap
  rw [finSum_const_nat K alpha] at hsum_le
  exact sub_le_sub_left 1 (LinearOrderedField.le_trans hunion hsum_le)

end SphericalCaps

section LevyExponentialThreshold
variable {F : Type} [Lean.Grind.Field F] [LinearOrderedField F] [OrderedExpLog F]

/-- Sub-Gaussian / Lévy spherical-cap measure bound `α(τ, D) = exp(-(D - 1) τ² / 2)`. -/
def sphericalCapExpBound (D : Nat) (tau : F) : F :=
  OrderedExpLog.exp (-((natCastF (D - 1) * (tau * tau)) / 2))

omit [OrderedExpLog F] in
theorem two_pos : (0 : F) < 2 := by
  have h : (0 : F) + 0 < (1 : F) + 1 := add_lt_add_both zero_lt_one zero_lt_one
  have h0 : (0 : F) + 0 = 0 := by grind
  have h2 : (1 : F) + 1 = 2 := by grind
  rw [h0, h2] at h; exact h

/-- **Theorem 1b (Explicit High-Dimensional Concentration Threshold):**
    In dimension `D > 1` with `K > 0` unit-norm features (`‖w_k‖² = 1`), threshold `τ < 1`,
    and tail tolerance `δ > 0`, if every cap satisfies the Lévy concentration bound
    `μ(C_k) ≤ exp(-(D - 1) τ² / 2)` and
      `2 * ln(K / δ) / (D - 1) < τ²`,
    then simultaneously:
      1. `0%` of neurons are dead (`∀ k, ¬ DeadNeuron (preActMatrix W W (-τ 1)) k`),
      2. Total active-cap union measure satisfies `K * exp(-(D - 1) τ² / 2) < δ`, and
      3. Blind Polytope volume satisfies `1 - δ < μ(P_dead(W, -τ 1))`. -/
theorem spherical_cap_threshold_separation {K D : Nat}
    (hK : 0 < K) (hD : 1 < D)
    (P : ProbMeasure (Vec F D) F)
    (W : Fin K → Vec F D) (tau delta : F)
    (hunit : ∀ k : Fin K, sqNorm (W k) = 1)
    (htau_lt : tau < 1)
    (hdelta : (0 : F) < delta)
    (hLevy : ∀ k : Fin K, P.mu (activeCap (W k) tau) ≤ sphericalCapExpBound D tau)
    (hthresh : (2 * OrderedExpLog.log (natCastF K / delta)) / natCastF (D - 1) < tau * tau) :
    (∀ k : Fin K, ¬ DeadNeuron (preActMatrix W W (uniformNegBias tau)) k) ∧
    (natCastF K * sphericalCapExpBound D tau < delta) ∧
    (1 - delta < P.mu (deadPolytope W (uniformNegBias tau))) := by
  have hD1_nat : 0 < D - 1 := by omega
  have hD1 : (0 : F) < natCastF (D - 1) := natCastF_pos hD1_nat
  have hD1_ne : (natCastF (D - 1) : F) ≠ 0 := (ne_of_lt hD1).symm
  have h2_pos : (0 : F) < 2 := two_pos
  have h2_ne : (2 : F) ≠ 0 := (ne_of_lt h2_pos).symm
  have hK_pos : (0 : F) < natCastF K := natCastF_pos hK
  have hKdiv_pos : (0 : F) < natCastF K / delta := div_pos hK_pos hdelta
  -- Step 1: Multiply threshold inequality by (D - 1) / 2 > 0 to isolate log(K / δ)
  have hmul1 : natCastF (D - 1) * ((2 * OrderedExpLog.log (natCastF K / delta)) / natCastF (D - 1)) <
               natCastF (D - 1) * (tau * tau) :=
    mul_lt_mul_of_pos_left hD1 hthresh
  have hsimp1 : natCastF (D - 1) * ((2 * OrderedExpLog.log (natCastF K / delta)) / natCastF (D - 1)) =
                2 * OrderedExpLog.log (natCastF K / delta) := by grind
  rw [hsimp1] at hmul1
  have hdiv2 : (2 * OrderedExpLog.log (natCastF K / delta)) / 2 <
               (natCastF (D - 1) * (tau * tau)) / 2 :=
    div_lt_div_of_pos_right hmul1 h2_pos
  have hsimp2 : (2 * OrderedExpLog.log (natCastF K / delta)) / 2 =
                OrderedExpLog.log (natCastF K / delta) := by grind
  rw [hsimp2] at hdiv2
  -- Step 2: Exponentiate both sides using exp_strictMono and exp_log
  let A : F := (natCastF (D - 1) * (tau * tau)) / 2
  have hexp_lt : OrderedExpLog.exp (OrderedExpLog.log (natCastF K / delta)) < OrderedExpLog.exp A :=
    OrderedExpLog.exp_strictMono hdiv2
  rw [OrderedExpLog.exp_log hKdiv_pos] at hexp_lt
  -- Step 3: Multiply by δ > 0 and exp(-A) > 0
  have hdelta_ne : delta ≠ 0 := (ne_of_lt hdelta).symm
  have hK_lt : natCastF K < OrderedExpLog.exp A * delta := by
    have hm := mul_lt_mul_of_pos_right hdelta hexp_lt
    have hs : (natCastF K / delta) * delta = natCastF K := by grind
    rw [hs] at hm; exact hm
  have hcap_lt_delta : natCastF K * OrderedExpLog.exp (-A) < delta := by
    have hm := mul_lt_mul_of_pos_right (OrderedExpLog.exp_pos (-A)) hK_lt
    have hprod : (OrderedExpLog.exp A * delta) * OrderedExpLog.exp (-A) =
                 delta * (OrderedExpLog.exp A * OrderedExpLog.exp (-A)) := by grind
    rw [hprod, ← OrderedExpLog.exp_add A (-A)] at hm
    have hz : A + -A = 0 := by grind
    rw [hz, exp_zero] at hm
    have hd1 : delta * 1 = delta := by grind
    rw [hd1] at hm; exact hm
  refine ⟨zero_dead_neurons_of_unit_weights W tau hunit htau_lt, hcap_lt_delta, ?_⟩
  have hbase : 1 - natCastF K * sphericalCapExpBound D tau ≤
               P.mu (deadPolytope W (uniformNegBias tau)) :=
    mu_deadPolytope_ge_one_sub P W tau (sphericalCapExpBound D tau) hLevy
  have hstrict : 1 - delta < 1 - natCastF K * sphericalCapExpBound D tau :=
    sub_lt_sub_left 1 hcap_lt_delta
  exact lt_of_lt_of_le hstrict hbase

end LevyExponentialThreshold

end DeadData
