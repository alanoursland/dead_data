/-
  DeadData.DeadPolytope
  Formalizes:
    1. Pre-activation matrix `Z_{ik} = ⟨w_k, x_i⟩ + b_k`.
    2. Exact matrix-transpose duality: `DeadSample Z i ↔ DeadNeuron (transpose Z) i`.
    3. Convexity and topological limit-closedness of the Blind Polytope
       `P_dead(W, b) = {x | ∀ k, ⟨w_k, x⟩ + b_k ≤ 0}`.
    4. Theorem 1a (Constructive Unit-Sphere Independence Witness):
       For any `K ≥ 2`, arbitrarily large dead-data count `M`, `τ ∈ (0, 1)`, and arbitrarily
       large loss threshold `L_target > 0`, constructs unit-norm `(X, W)` and bias `b = -τ 1`
       with 0% Dead Neurons (`∀ k, ¬ DeadNeuron Z k`), `M` samples strictly inside
       `int(P_dead(W, b))`, and per-sample reconstruction squared loss strictly exceeding `L_target`.
-/
import DeadData.Basic

namespace DeadData

section PolytopeAndDuality
variable {F : Type} [Lean.Grind.Field F] [LinearOrderedField F]

/-- Pre-activation matrix `Z ∈ F^{N × K}` with `Z_{ik} = ⟨w_k, x_i⟩ + b_k`. -/
def preActMatrix {N K D : Nat}
    (X : Fin N → Vec F D) (W : Fin K → Vec F D) (b : Fin K → F) : Matrix N K F :=
  fun i k => vdot (W k) (X i) + b k

/-- Column collapse (`DeadNeuron`): feature `k` has non-positive pre-activation across all `N` rows. -/
def DeadNeuron {N K : Nat} (Z : Matrix N K F) (k : Fin K) : Prop :=
  ∀ i : Fin N, Z i k ≤ 0

/-- Row collapse (`DeadSample` / Dead Data): sample `i` has non-positive pre-activation across all `K` columns. -/
def DeadSample {N K : Nat} (Z : Matrix N K F) (i : Fin N) : Prop :=
  ∀ k : Fin K, Z i k ≤ 0

/-- Exact Row–Column Transpose Duality: a Dead Sample of `Z` is identically a Dead Neuron of `Zᵀ`. -/
theorem deadSample_iff_deadNeuron_transpose {N K : Nat} (Z : Matrix N K F) (i : Fin N) :
    DeadSample Z i ↔ DeadNeuron (transpose Z) i :=
  Iff.rfl

/-- Symmetric transpose duality: a Dead Neuron of `Z` is identically a Dead Sample of `Zᵀ`. -/
theorem deadNeuron_iff_deadSample_transpose {N K : Nat} (Z : Matrix N K F) (k : Fin K) :
    DeadNeuron Z k ↔ DeadSample (transpose Z) k :=
  Iff.rfl

/-- The Blind Polytope `P_dead(W, b) = ⋂_{k=1}^K {x : ⟨w_k, x⟩ + b_k ≤ 0}`. -/
def deadPolytope {K D : Nat} (W : Fin K → Vec F D) (b : Fin K → F) : Set (Vec F D) :=
  fun x => ∀ k : Fin K, vdot (W k) x + b k ≤ 0

/-- Strict interior of the Blind Polytope `int(P_dead(W, b)) = ⋂_{k=1}^K {x : ⟨w_k, x⟩ + b_k < 0}`. -/
def deadPolytopeInt {K D : Nat} (W : Fin K → Vec F D) (b : Fin K → F) : Set (Vec F D) :=
  fun x => ∀ k : Fin K, vdot (W k) x + b k < 0

theorem deadPolytopeInt_subset_deadPolytope {K D : Nat}
    (W : Fin K → Vec F D) (b : Fin K → F) {x : Vec F D}
    (hx : deadPolytopeInt W b x) : deadPolytope W b x :=
  fun k => le_of_lt (hx k)

theorem deadSample_iff_mem_deadPolytope {N K D : Nat}
    (X : Fin N → Vec F D) (W : Fin K → Vec F D) (b : Fin K → F) (i : Fin N) :
    DeadSample (preActMatrix X W b) i ↔ deadPolytope W b (X i) :=
  Iff.rfl

/-- Convexity of subsets of `F^D` over a `LinearOrderedField`. -/
def Convex {D : Nat} (S : Set (Vec F D)) : Prop :=
  ∀ x y : Vec F D, S x → S y →
    ∀ a c : F, (0 : F) ≤ a → (0 : F) ≤ c → a + c = 1 →
      S (vadd (vsmul a x) (vsmul c y))

/-- `deadPolytope W b` is a convex polyhedron for any weights `W` and biases `b`. -/
theorem convex_deadPolytope {K D : Nat} (W : Fin K → Vec F D) (b : Fin K → F) :
    Convex (F := F) (deadPolytope W b) := by
  intro x y hx hy a c ha hc hac k
  rw [vdot_add_right, vdot_smul_right, vdot_smul_right]
  have hlin :
      a * vdot (W k) x + c * vdot (W k) y + b k =
      a * (vdot (W k) x + b k) + c * (vdot (W k) y + b k) := by
    have hbk : b k = (a + c) * b k := by rw [hac]; grind
    grind
  rw [hlin]
  have h1 : a * (vdot (W k) x + b k) ≤ a * 0 := mul_le_mul_of_nonneg_left ha (hx k)
  have h2 : c * (vdot (W k) y + b k) ≤ c * 0 := mul_le_mul_of_nonneg_left hc (hy k)
  have hsum := add_le_add_both h1 h2
  have hz : a * (0 : F) + c * 0 = 0 := by grind
  rw [hz] at hsum
  exact hsum

/-- Dual-pairing convergence `x_n → x`: for every test functional `u ∈ F^D` and `ε > 0`,
    some `x_n` lies within `< ε` of `x` along `u`. -/
def ConvergesWeakly {D : Nat} (seq : Nat → Vec F D) (x : Vec F D) : Prop :=
  ∀ (u : Vec F D) (eps : F), (0 : F) < eps → ∃ n : Nat, vdot u (vsub x (seq n)) < eps

/-- Topological sequential closedness: `S` contains all limits of sequences in `S`. -/
def IsClosed {D : Nat} (S : Set (Vec F D)) : Prop :=
  ∀ (seq : Nat → Vec F D) (x : Vec F D),
    (∀ n : Nat, S (seq n)) → ConvergesWeakly seq x → S x

/-- `deadPolytope W b` is closed under limits. -/
theorem isClosed_deadPolytope {K D : Nat} (W : Fin K → Vec F D) (b : Fin K → F) :
    IsClosed (F := F) (deadPolytope W b) := by
  intro seq x hseq hconv k
  apply le_of_not_lt
  intro hpos
  obtain ⟨n, hn⟩ := hconv (W k) (vdot (W k) x + b k) hpos
  rw [vdot_sub_right] at hn
  have h_le : vdot (W k) (seq n) + b k ≤ 0 := hseq n k
  have h_pos_n : (0 : F) < vdot (W k) (seq n) + b k := by
    have hsub := sub_pos_of_lt hn
    have heq : (vdot (W k) x + b k) - (vdot (W k) x - vdot (W k) (seq n)) =
               vdot (W k) (seq n) + b k := by grind
    rw [heq] at hsub
    exact hsub
  exact not_le_of_lt h_pos_n h_le

/-! ## Theorem 1a: Constructive Unit-Sphere Independence Witness -/

/-- Encoder + linear decoder SAE reconstruction `x̂(x) = W_dec · ReLU(W x + b) + b_dec`. -/
def saeReconstruct {K D : Nat}
    (W_dec : Fin K → Vec F D) (b_dec : Vec F D)
    (W : Fin K → Vec F D) (b : Fin K → F) (x : Vec F D) : Vec F D :=
  fun d => finSum (fun k => relu (vdot (W k) x + b k) * W_dec k d) + b_dec d

theorem saeReconstruct_on_deadPolytope {K D : Nat}
    (W_dec : Fin K → Vec F D) (b_dec : Vec F D)
    (W : Fin K → Vec F D) (b : Fin K → F) {x : Vec F D}
    (hx : deadPolytope W b x) :
    saeReconstruct W_dec b_dec W b x = b_dec := by
  funext d
  unfold saeReconstruct
  have hzero : (fun k : Fin K => relu (vdot (W k) x + b k) * W_dec k d) = (fun _ => 0) := by
    funext k
    rw [relu_of_nonpos (hx k)]
    grind
  rw [hzero, finSum_zero]
  grind

/-- Index embedding of the `M` dead tail samples inside a batch of size `K + M`. -/
def tailIdx (K M : Nat) (j : Fin M) : Fin (K + M) :=
  ⟨K + j.val, Nat.add_lt_add_left j.isLt K⟩

/-- Index embedding of the `K` active cluster centers inside a batch of size `K + M`. -/
def activeIdx (K M : Nat) (k : Fin K) : Fin (K + M) :=
  ⟨k.val, Nat.lt_of_lt_of_le k.isLt (Nat.le_add_right K M)⟩

/-- Constructive batch `X : Fin (K + M) → Vec F K` on the unit sphere `S^{K-1}`:
    - First `K` points are `e_k` (`k ∈ Fin K`), keeping all `K` neurons strictly active;
    - Next `M` points are `-e_0`, trapped strictly inside `int(P_dead(W, -τ 1))`. -/
def witnessBatch (K M : Nat) (hK : 0 < K) : Fin (K + M) → Vec F K :=
  fun i =>
    if h : i.val < K then
      stdBasis ⟨i.val, h⟩
    else
      vneg (stdBasis ⟨0, hK⟩)

/-- **Theorem 1a (Constructive Independence of Dead Neurons and Dead Data):**
    For any `K ≥ 2` (indeed any `K ≥ 1`), any dead-data sample count `M`, any threshold `0 < τ < 1`,
    any decoder `(W_dec, b_dec)`, and any arbitrarily large loss threshold `L_target > 0`,
    there exist unit-norm weights `W : Fin K → Vec F K`, uniform bias `b_k = -τ`,
    unit-norm inputs `X : Fin (K + M) → Vec F K`, and targets `Y : Fin M → Vec F K` such that:
      1. `∀ k, sqNorm (W k) = 1` and `∀ i, sqNorm (X i) = 1` (exact unit-sphere geometry);
      2. `∀ k, ¬ DeadNeuron (preActMatrix X W b) k` (`0%` Dead Neurons);
      3. `∀ j : Fin M, deadPolytopeInt W b (X (tailIdx K M j))` (`M` strictly interior Dead Data rows);
      4. `∀ j : Fin M, L_target < sqDist (saeReconstruct W_dec b_dec W b (X (tailIdx K M j))) (Y j)`
         (arbitrarily large unrecovered task loss on every dead sample). -/
theorem constructive_independence_witness
    (K M : Nat) (hK : 2 ≤ K)
    (tau L_target : F) (htau_pos : (0 : F) < tau) (htau_lt : tau < 1)
    (hL_pos : (0 : F) < L_target)
    (W_dec : Fin K → Vec F K) (b_dec : Vec F K) :
    let hK0 : 0 < K := Nat.lt_of_lt_of_le (by decide : 0 < 2) hK
    let W : Fin K → Vec F K := fun k => stdBasis k
    let b : Fin K → F := fun _ => -tau
    let X : Fin (K + M) → Vec F K := witnessBatch K M hK0
    let Y : Fin M → Vec F K := fun _ => vadd b_dec (vsmul (L_target + 1) (stdBasis ⟨0, hK0⟩))
    (∀ k : Fin K, sqNorm (W k) = 1) ∧
    (∀ i : Fin (K + M), sqNorm (X i) = 1) ∧
    (∀ k : Fin K, ¬ DeadNeuron (preActMatrix X W b) k) ∧
    (∀ j : Fin M, deadPolytopeInt W b (X (tailIdx K M j))) ∧
    (∀ j : Fin M, DeadSample (preActMatrix X W b) (tailIdx K M j)) ∧
    (∀ j : Fin M,
      L_target < sqDist (saeReconstruct W_dec b_dec W b (X (tailIdx K M j))) (Y j)) := by
  intro hK0 W b X Y
  have htail_int : ∀ j : Fin M, deadPolytopeInt W b (X (tailIdx K M j)) := by
    intro j k
    dsimp only [deadPolytopeInt, X, witnessBatch, tailIdx, W, b]
    have hnotlt : ¬(K + j.val < K) := by omega
    simp only [hnotlt, ↓reduceDIte]
    rw [vdot_neg_right, vdot_stdBasis_left]
    unfold stdBasis
    by_cases hk0 : k = (⟨0, hK0⟩ : Fin K)
    · simp only [hk0, ↓reduceIte]
      have hneg1 : (-1 : F) < 0 := by
        apply neg_of_neg_pos
        have heq : -(-1 : F) = 1 := by grind
        rw [heq]; exact zero_lt_one
      have hneg_tau : -tau < 0 := by
        apply neg_of_neg_pos
        have heq : -(-tau) = tau := by grind
        rw [heq]; exact htau_pos
      have hsum := add_lt_add_both hneg1 hneg_tau
      have hz : (0 : F) + 0 = 0 := by grind
      rw [hz] at hsum
      have heq2 : -(1 : F) + -tau = -1 + -tau := by grind
      rw [heq2]; exact hsum
    · simp only [hk0, ↓reduceIte]
      have heq : -(0 : F) + -tau = -tau := by grind
      rw [heq]
      apply neg_of_neg_pos
      have heq2 : -(-tau) = tau := by grind
      rw [heq2]; exact htau_pos
  refine ⟨?_, ?_, ?_, htail_int, ?_, ?_⟩
  · intro k
    exact sqNorm_stdBasis k
  · intro i
    dsimp only [X, witnessBatch]
    split
    · exact sqNorm_stdBasis _
    · rw [sqNorm_vneg]; exact sqNorm_stdBasis _
  · intro k hdead
    have hle : preActMatrix X W b (activeIdx K M k) k ≤ 0 := hdead (activeIdx K M k)
    dsimp only [preActMatrix, X, witnessBatch, activeIdx, W, b] at hle
    have hklt : k.val < K := k.isLt
    simp only [hklt, ↓reduceDIte] at hle
    have hkeq : (⟨k.val, hklt⟩ : Fin K) = k := Fin.ext rfl
    rw [hkeq, vdot_stdBasis_left] at hle
    unfold stdBasis at hle
    simp only [↓reduceIte] at hle
    have hpos : (0 : F) < 1 + -tau := by
      have hsub := sub_pos_of_lt htau_lt
      have heq : (1 : F) - tau = 1 + -tau := by grind
      rw [← heq]; exact hsub
    exact not_le_of_lt hpos hle
  · intro j
    rw [deadSample_iff_mem_deadPolytope]
    exact deadPolytopeInt_subset_deadPolytope W b (htail_int j)
  · intro j
    have hdead_j : deadPolytope W b (X (tailIdx K M j)) :=
      deadPolytopeInt_subset_deadPolytope W b (htail_int j)
    rw [saeReconstruct_on_deadPolytope W_dec b_dec W b hdead_j]
    dsimp only [Y, sqDist]
    have hdiff : vsub b_dec (vadd b_dec (vsmul (L_target + 1) (stdBasis ⟨0, hK0⟩))) =
                 vsmul (-(L_target + 1)) (stdBasis ⟨0, hK0⟩) := by
      funext d; dsimp only [vsub, vadd, vsmul]; grind
    rw [hdiff]
    unfold sqNorm
    rw [vdot_smul_left, vdot_smul_right]
    have hbasis_dot : vdot (stdBasis (F := F) ⟨0, hK0⟩) (stdBasis ⟨0, hK0⟩) = 1 :=
      sqNorm_stdBasis ⟨0, hK0⟩
    rw [hbasis_dot]
    have hsq_eq : (-(L_target + 1)) * (-(L_target + 1) * (1 : F)) =
                  L_target + (L_target * L_target + L_target + 1) := by grind
    rw [hsq_eq]
    have h_extra_pos : (0 : F) < L_target * L_target + L_target + 1 := by
      have h1 : (0 : F) < L_target * L_target := mul_pos hL_pos hL_pos
      have h2 := add_lt_add_both h1 hL_pos
      have hz : (0 : F) + 0 = 0 := by grind
      rw [hz] at h2
      have h3 := add_lt_add_both h2 zero_lt_one
      rw [hz] at h3; exact h3
    have hfin := add_lt_add_of_le_of_lt (LinearOrderedField.le_refl L_target) h_extra_pos
    have hz2 : L_target + 0 = L_target := by grind
    rw [hz2] at hfin
    exact hfin

end PolytopeAndDuality

end DeadData
