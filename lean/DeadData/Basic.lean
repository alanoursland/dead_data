/-
  DeadData.Basic
  Self-contained algebraic, ordered-field, vector, matrix, activation, exponential,
  and calculus primitives in Lean 4.36 (`Init.Grind`), requiring zero external packages.
-/
import Init.Grind

namespace DeadData

/-! ## 1. Finite Sums and Canonical Nat Embedding -/

def natCastF {F : Type} [Lean.Grind.Field F] : Nat → F
  | 0 => 0
  | n + 1 => natCastF n + 1

@[simp] theorem natCastF_zero {F : Type} [Lean.Grind.Field F] : natCastF (0 : Nat) = (0 : F) := rfl
@[simp] theorem natCastF_succ {F : Type} [Lean.Grind.Field F] (n : Nat) :
    natCastF (n + 1) = (natCastF n : F) + 1 := rfl

def finSum {F : Type} [Lean.Grind.Field F] : {n : Nat} → (Fin n → F) → F
  | 0, _ => 0
  | n + 1, f =>
      f ⟨0, Nat.zero_lt_succ n⟩ +
      finSum (fun i : Fin n => f ⟨i.val + 1, Nat.succ_lt_succ i.isLt⟩)

theorem finSum_congr {F : Type} [Lean.Grind.Field F] {n : Nat}
    {f g : Fin n → F} (h : ∀ i, f i = g i) : finSum f = finSum g := by
  induction n with
  | zero => rfl
  | succ n ih =>
    simp only [finSum]
    rw [h ⟨0, Nat.zero_lt_succ n⟩, ih (fun i => h ⟨i.val + 1, Nat.succ_lt_succ i.isLt⟩)]

theorem finSum_zero {F : Type} [Lean.Grind.Field F] (n : Nat) :
    finSum (fun _ : Fin n => (0 : F)) = 0 := by
  induction n with
  | zero => rfl
  | succ n ih => simp only [finSum]; rw [ih]; grind

theorem finSum_add {F : Type} [Lean.Grind.Field F] {n : Nat} (f g : Fin n → F) :
    finSum (fun i => f i + g i) = finSum f + finSum g := by
  induction n with
  | zero => simp only [finSum]; grind
  | succ n ih => simp only [finSum]; rw [ih]; grind

theorem finSum_sub {F : Type} [Lean.Grind.Field F] {n : Nat} (f g : Fin n → F) :
    finSum (fun i => f i - g i) = finSum f - finSum g := by
  induction n with
  | zero => simp only [finSum]; grind
  | succ n ih => simp only [finSum]; rw [ih]; grind

theorem finSum_neg {F : Type} [Lean.Grind.Field F] {n : Nat} (f : Fin n → F) :
    finSum (fun i => -f i) = -finSum f := by
  induction n with
  | zero => simp only [finSum]; grind
  | succ n ih => simp only [finSum]; rw [ih]; grind

theorem finSum_mul_left {F : Type} [Lean.Grind.Field F] {n : Nat} (c : F) (f : Fin n → F) :
    finSum (fun i => c * f i) = c * finSum f := by
  induction n with
  | zero => simp only [finSum]; grind
  | succ n ih => simp only [finSum]; rw [ih]; grind

theorem finSum_mul_right {F : Type} [Lean.Grind.Field F] {n : Nat} (f : Fin n → F) (c : F) :
    finSum (fun i => f i * c) = finSum f * c := by
  induction n with
  | zero => simp only [finSum]; grind
  | succ n ih => simp only [finSum]; rw [ih]; grind

theorem finSum_div_right {F : Type} [Lean.Grind.Field F] {n : Nat} (f : Fin n → F) (c : F) :
    finSum (fun i => f i / c) = finSum f / c := by
  induction n with
  | zero => simp only [finSum]; grind
  | succ n ih => simp only [finSum]; rw [ih]; grind

theorem finSum_const_nat {F : Type} [Lean.Grind.Field F] (n : Nat) (c : F) :
    finSum (fun _ : Fin n => c) = natCastF n * c := by
  induction n with
  | zero => simp only [finSum, natCastF_zero]; grind
  | succ n ih => simp only [finSum, natCastF_succ, ih]; grind

theorem finSum_ite_eq {F : Type} [Lean.Grind.Field F] {n : Nat}
    (i₀ : Fin n) (val : Fin n → F) :
    finSum (fun i => if i = i₀ then val i else 0) = val i₀ := by
  induction n with
  | zero => exact Fin.elim0 i₀
  | succ n ih =>
    simp only [finSum]
    match i₀ with
    | ⟨0, h0⟩ =>
      simp only [↓reduceIte]
      have htail : (fun i : Fin n =>
          if (⟨i.val + 1, Nat.succ_lt_succ i.isLt⟩ : Fin (n + 1)) = ⟨0, h0⟩
          then val ⟨i.val + 1, Nat.succ_lt_succ i.isLt⟩ else 0) = (fun _ => 0) := by
        funext i
        have hne : (⟨i.val + 1, Nat.succ_lt_succ i.isLt⟩ : Fin (n + 1)) ≠ ⟨0, h0⟩ := by
          intro heq
          have hv : i.val + 1 = 0 := congrArg Fin.val heq
          omega
        simp only [hne, ↓reduceIte]
      rw [htail, finSum_zero]
      grind
    | ⟨k + 1, hk⟩ =>
      have hhead : (⟨0, Nat.zero_lt_succ n⟩ : Fin (n + 1)) ≠ ⟨k + 1, hk⟩ := by
        intro heq
        have hv : 0 = k + 1 := congrArg Fin.val heq
        omega
      simp only [hhead, ↓reduceIte]
      have htail : (fun i : Fin n =>
          if (⟨i.val + 1, Nat.succ_lt_succ i.isLt⟩ : Fin (n + 1)) = ⟨k + 1, hk⟩
          then val ⟨i.val + 1, Nat.succ_lt_succ i.isLt⟩ else 0) =
          (fun i : Fin n =>
          if i = ⟨k, Nat.lt_of_succ_lt_succ hk⟩
          then val ⟨i.val + 1, Nat.succ_lt_succ i.isLt⟩ else 0) := by
        funext i
        by_cases hij : i = ⟨k, Nat.lt_of_succ_lt_succ hk⟩
        · subst hij; simp
        · have hne2 : (⟨i.val + 1, Nat.succ_lt_succ i.isLt⟩ : Fin (n + 1)) ≠ ⟨k + 1, hk⟩ := by
            intro heq
            apply hij
            have hv : i.val + 1 = k + 1 := congrArg Fin.val heq
            exact Fin.ext (Nat.succ.inj hv)
          simp only [hij, hne2, ↓reduceIte]
      rw [htail, ih ⟨k, Nat.lt_of_succ_lt_succ hk⟩]
      grind

/-! ## 2. Vectors, Inner Products, Standard Basis, and Matrices -/

abbrev Vec (F : Type) (D : Nat) := Fin D → F
abbrev Matrix (N K : Nat) (F : Type) := Fin N → Fin K → F
abbrev Set (α : Type) := α → Prop

def transpose {N K : Nat} {F : Type} (Z : Matrix N K F) : Matrix K N F :=
  fun k i => Z i k

@[simp] theorem transpose_apply {N K : Nat} {F : Type} (Z : Matrix N K F) (k : Fin K) (i : Fin N) :
    transpose Z k i = Z i k := rfl

@[simp] theorem transpose_transpose {N K : Nat} {F : Type} (Z : Matrix N K F) :
    transpose (transpose Z) = Z := rfl

def vzero {F : Type} [Lean.Grind.Field F] {D : Nat} : Vec F D := fun _ => 0
def vadd {F : Type} [Lean.Grind.Field F] {D : Nat} (u v : Vec F D) : Vec F D := fun i => u i + v i
def vsub {F : Type} [Lean.Grind.Field F] {D : Nat} (u v : Vec F D) : Vec F D := fun i => u i - v i
def vneg {F : Type} [Lean.Grind.Field F] {D : Nat} (u : Vec F D) : Vec F D := fun i => -u i
def vsmul {F : Type} [Lean.Grind.Field F] {D : Nat} (c : F) (u : Vec F D) : Vec F D := fun i => c * u i
def vdot {F : Type} [Lean.Grind.Field F] {D : Nat} (u v : Vec F D) : F := finSum (fun i => u i * v i)
def sqNorm {F : Type} [Lean.Grind.Field F] {D : Nat} (u : Vec F D) : F := vdot u u
def sqDist {F : Type} [Lean.Grind.Field F] {D : Nat} (u v : Vec F D) : F := sqNorm (vsub u v)

/-- Standard basis vector `e_k` in `F^D`. -/
def stdBasis {F : Type} [Lean.Grind.Field F] {D : Nat} (k : Fin D) : Vec F D :=
  fun j => if j = k then 1 else 0

theorem vdot_comm {F : Type} [Lean.Grind.Field F] {D : Nat} (u v : Vec F D) :
    vdot u v = vdot v u := by
  unfold vdot
  apply finSum_congr; intro i; grind

theorem vdot_vzero_right {F : Type} [Lean.Grind.Field F] {D : Nat} (u : Vec F D) :
    vdot u vzero = 0 := by
  unfold vdot vzero
  have h : (fun i : Fin D => u i * (0 : F)) = (fun _ => 0) := by funext i; grind
  rw [h, finSum_zero]

theorem vdot_vzero_left {F : Type} [Lean.Grind.Field F] {D : Nat} (u : Vec F D) :
    vdot vzero u = 0 := by
  rw [vdot_comm, vdot_vzero_right]

theorem vdot_add_right {F : Type} [Lean.Grind.Field F] {D : Nat} (w u v : Vec F D) :
    vdot w (vadd u v) = vdot w u + vdot w v := by
  unfold vdot vadd
  have h : (fun i => w i * (u i + v i)) = (fun i => w i * u i + w i * v i) := by funext i; grind
  rw [h, finSum_add]

theorem vdot_add_left {F : Type} [Lean.Grind.Field F] {D : Nat} (u v w : Vec F D) :
    vdot (vadd u v) w = vdot u w + vdot v w := by
  rw [vdot_comm, vdot_add_right, vdot_comm w u, vdot_comm w v]

theorem vdot_sub_right {F : Type} [Lean.Grind.Field F] {D : Nat} (w u v : Vec F D) :
    vdot w (vsub u v) = vdot w u - vdot w v := by
  unfold vdot vsub
  have h : (fun i => w i * (u i - v i)) = (fun i => w i * u i - w i * v i) := by funext i; grind
  rw [h, finSum_sub]

theorem vdot_sub_left {F : Type} [Lean.Grind.Field F] {D : Nat} (u v w : Vec F D) :
    vdot (vsub u v) w = vdot u w - vdot v w := by
  rw [vdot_comm, vdot_sub_right, vdot_comm w u, vdot_comm w v]

theorem vdot_smul_right {F : Type} [Lean.Grind.Field F] {D : Nat} (u v : Vec F D) (c : F) :
    vdot u (vsmul c v) = c * vdot u v := by
  unfold vdot vsmul
  have h : (fun i => u i * (c * v i)) = (fun i => c * (u i * v i)) := by funext i; grind
  rw [h, finSum_mul_left]

theorem vdot_smul_left {F : Type} [Lean.Grind.Field F] {D : Nat} (c : F) (u v : Vec F D) :
    vdot (vsmul c u) v = c * vdot u v := by
  rw [vdot_comm, vdot_smul_right, vdot_comm]

theorem vdot_neg_right {F : Type} [Lean.Grind.Field F] {D : Nat} (u v : Vec F D) :
    vdot u (vneg v) = -(vdot u v) := by
  unfold vdot vneg
  have h : (fun i => u i * -(v i)) = (fun i => -(u i * v i)) := by funext i; grind
  rw [h, finSum_neg]

theorem vdot_neg_left {F : Type} [Lean.Grind.Field F] {D : Nat} (u v : Vec F D) :
    vdot (vneg u) v = -(vdot u v) := by
  rw [vdot_comm, vdot_neg_right, vdot_comm]

theorem vdot_stdBasis_left {F : Type} [Lean.Grind.Field F] {D : Nat} (k : Fin D) (x : Vec F D) :
    vdot (stdBasis k) x = x k := by
  unfold vdot stdBasis
  have h : (fun j : Fin D => (if j = k then (1 : F) else 0) * x j) =
           (fun j : Fin D => if j = k then x j else 0) := by
    funext j
    by_cases hjk : j = k
    · simp [hjk]; grind
    · simp [hjk]; grind
  rw [h, finSum_ite_eq]

theorem vdot_stdBasis_right {F : Type} [Lean.Grind.Field F] {D : Nat} (x : Vec F D) (k : Fin D) :
    vdot x (stdBasis k) = x k := by
  rw [vdot_comm, vdot_stdBasis_left]

theorem sqNorm_stdBasis {F : Type} [Lean.Grind.Field F] {D : Nat} (k : Fin D) :
    sqNorm (stdBasis (F := F) k) = 1 := by
  unfold sqNorm
  rw [vdot_stdBasis_left]
  unfold stdBasis
  simp

theorem sqNorm_vneg {F : Type} [Lean.Grind.Field F] {D : Nat} (x : Vec F D) :
    sqNorm (vneg x) = sqNorm x := by
  unfold sqNorm
  rw [vdot_neg_left, vdot_neg_right]
  grind

/-! ## 3. Linearly Ordered Fields & Activations -/

class LinearOrderedField (F : Type) [Lean.Grind.Field F] extends LE F, LT F where
  decLe : ∀ a b : F, Decidable (a ≤ b)
  decLt : ∀ a b : F, Decidable (a < b)
  le_refl : ∀ a : F, a ≤ a
  le_trans : ∀ {a b c : F}, a ≤ b → b ≤ c → a ≤ c
  le_antisymm : ∀ {a b : F}, a ≤ b → b ≤ a → a = b
  le_total : ∀ a b : F, a ≤ b ∨ b ≤ a
  lt_iff_le_not_le : ∀ a b : F, a < b ↔ a ≤ b ∧ ¬(b ≤ a)
  add_le_add_right : ∀ {a b : F}, a ≤ b → ∀ c : F, a + c ≤ b + c
  mul_nonneg : ∀ {a b : F}, (0 : F) ≤ a → (0 : F) ≤ b → (0 : F) ≤ a * b
  sq_nonneg : ∀ a : F, (0 : F) ≤ a * a
  zero_ne_one : (0 : F) ≠ 1

instance instDecidableLELinearOrderedField {F : Type} [Lean.Grind.Field F] [LinearOrderedField F] :
    DecidableRel (α := F) (· ≤ ·) :=
  LinearOrderedField.decLe

instance instDecidableLTLinearOrderedField {F : Type} [Lean.Grind.Field F] [LinearOrderedField F] :
    DecidableRel (α := F) (· < ·) :=
  LinearOrderedField.decLt

section OrderedHelpers
variable {F : Type} [Lean.Grind.Field F] [LinearOrderedField F]

theorem lt_of_le_of_ne {a b : F} (hle : a ≤ b) (hne : a ≠ b) : a < b := by
  rw [LinearOrderedField.lt_iff_le_not_le]
  refine ⟨hle, ?_⟩
  intro hba
  exact hne (LinearOrderedField.le_antisymm hle hba)

theorem ne_of_lt {a b : F} (hlt : a < b) : a ≠ b := by
  rw [LinearOrderedField.lt_iff_le_not_le] at hlt
  intro heq
  subst heq
  exact hlt.2 hlt.1

theorem le_of_lt {a b : F} (hlt : a < b) : a ≤ b :=
  ((LinearOrderedField.lt_iff_le_not_le a b).mp hlt).1

theorem not_le_of_lt {a b : F} (hlt : a < b) : ¬(b ≤ a) :=
  ((LinearOrderedField.lt_iff_le_not_le a b).mp hlt).2

theorem lt_of_not_le {a b : F} (h : ¬(b ≤ a)) : a < b := by
  cases LinearOrderedField.le_total a b with
  | inl hab => exact (LinearOrderedField.lt_iff_le_not_le a b).mpr ⟨hab, h⟩
  | inr hba => exact False.elim (h hba)

theorem le_of_not_lt {a b : F} (h : ¬(b < a)) : a ≤ b := by
  cases LinearOrderedField.le_total a b with
  | inl hab => exact hab
  | inr hba =>
    by_cases heq : a = b
    · subst heq; exact LinearOrderedField.le_refl a
    · exfalso
      apply h
      exact lt_of_le_of_ne hba (fun h' => heq h'.symm)

theorem zero_lt_one : (0 : F) < 1 := by
  have h1 : (0 : F) ≤ 1 * 1 := LinearOrderedField.sq_nonneg 1
  have h2 : (1 : F) * 1 = 1 := by grind
  rw [h2] at h1
  exact lt_of_le_of_ne h1 LinearOrderedField.zero_ne_one

theorem lt_trans {a b c : F} (hab : a < b) (hbc : b < c) : a < c := by
  apply lt_of_le_of_ne (LinearOrderedField.le_trans (le_of_lt hab) (le_of_lt hbc))
  intro heq
  subst heq
  exact not_le_of_lt hab (le_of_lt hbc)

theorem lt_of_lt_of_le {a b c : F} (hab : a < b) (hbc : b ≤ c) : a < c := by
  apply lt_of_le_of_ne (LinearOrderedField.le_trans (le_of_lt hab) hbc)
  intro heq
  subst heq
  exact not_le_of_lt hab hbc

theorem lt_of_le_of_lt {a b c : F} (hab : a ≤ b) (hbc : b < c) : a < c := by
  apply lt_of_le_of_ne (LinearOrderedField.le_trans hab (le_of_lt hbc))
  intro heq
  subst heq
  exact not_le_of_lt hbc hab

theorem sub_nonneg_of_le {a b : F} (h : a ≤ b) : (0 : F) ≤ b - a := by
  have h1 := LinearOrderedField.add_le_add_right h (-a)
  have h2 : a + -a = 0 := by grind
  have h3 : b + -a = b - a := by grind
  rw [h2, h3] at h1; exact h1

theorem le_of_sub_nonneg {a b : F} (h : (0 : F) ≤ b - a) : a ≤ b := by
  have h1 := LinearOrderedField.add_le_add_right h a
  have h2 : (0 : F) + a = a := by grind
  have h3 : (b - a) + a = b := by grind
  rw [h2, h3] at h1; exact h1

theorem sub_pos_of_lt {a b : F} (h : a < b) : (0 : F) < b - a := by
  apply lt_of_le_of_ne (sub_nonneg_of_le (le_of_lt h))
  intro heq
  apply ne_of_lt h
  grind

theorem lt_of_sub_pos {a b : F} (h : (0 : F) < b - a) : a < b := by
  apply lt_of_le_of_ne (le_of_sub_nonneg (le_of_lt h))
  intro heq
  apply ne_of_lt h
  grind

theorem neg_pos_of_neg {a : F} (h : a < 0) : (0 : F) < -a := by
  have h1 := sub_pos_of_lt h
  have h2 : (0 : F) - a = -a := by grind
  rw [h2] at h1; exact h1

theorem neg_of_neg_pos {a : F} (h : (0 : F) < -a) : a < 0 := by
  apply lt_of_sub_pos
  have h2 : (0 : F) - a = -a := by grind
  rw [h2]; exact h

theorem mul_pos {a b : F} (ha : (0 : F) < a) (hb : (0 : F) < b) : (0 : F) < a * b := by
  apply lt_of_le_of_ne (LinearOrderedField.mul_nonneg (le_of_lt ha) (le_of_lt hb))
  intro heq
  have hna := ne_of_lt ha
  have hnb := ne_of_lt hb
  grind

theorem mul_le_mul_of_nonneg_left {a b c : F} (hc : (0 : F) ≤ c) (hab : a ≤ b) :
    c * a ≤ c * b := by
  apply le_of_sub_nonneg
  have hsub : c * b - c * a = c * (b - a) := by grind
  rw [hsub]
  exact LinearOrderedField.mul_nonneg hc (sub_nonneg_of_le hab)

theorem mul_le_mul_of_nonneg_right {a b c : F} (hc : (0 : F) ≤ c) (hab : a ≤ b) :
    a * c ≤ b * c := by
  have h1 := mul_le_mul_of_nonneg_left hc hab
  have ha : c * a = a * c := by grind
  have hb : c * b = b * c := by grind
  rw [ha, hb] at h1; exact h1

theorem mul_lt_mul_of_pos_left {a b c : F} (hc : (0 : F) < c) (hab : a < b) :
    c * a < c * b := by
  apply lt_of_sub_pos
  have hsub : c * b - c * a = c * (b - a) := by grind
  rw [hsub]
  exact mul_pos hc (sub_pos_of_lt hab)

theorem mul_lt_mul_of_pos_right {a b c : F} (hc : (0 : F) < c) (hab : a < b) :
    a * c < b * c := by
  have h1 : c * a < c * b := mul_lt_mul_of_pos_left hc hab
  have hca : c * a = a * c := by grind
  have hcb : c * b = b * c := by grind
  rw [hca, hcb] at h1; exact h1

theorem inv_pos_of_pos {a : F} (ha : (0 : F) < a) : (0 : F) < 1 / a := by
  have hne : a ≠ 0 := (ne_of_lt ha).symm
  have hsq : (0 : F) ≤ (1 / a) * (1 / a) := LinearOrderedField.sq_nonneg (1 / a)
  have hmul : (0 : F) ≤ a * ((1 / a) * (1 / a)) :=
    LinearOrderedField.mul_nonneg (le_of_lt ha) hsq
  have hsimp : a * ((1 / a) * (1 / a)) = 1 / a := by grind
  rw [hsimp] at hmul
  apply lt_of_le_of_ne hmul
  intro heq
  grind

theorem div_pos {a b : F} (ha : (0 : F) < a) (hb : (0 : F) < b) : (0 : F) < a / b := by
  have h : a / b = a * (1 / b) := by grind
  rw [h]
  exact mul_pos ha (inv_pos_of_pos hb)

theorem div_lt_div_of_pos_right {a b c : F} (hab : a < b) (hc : (0 : F) < c) :
    a / c < b / c := by
  have h1 : a * (1 / c) < b * (1 / c) := mul_lt_mul_of_pos_right (inv_pos_of_pos hc) hab
  have ha : a * (1 / c) = a / c := by grind
  have hb : b * (1 / c) = b / c := by grind
  rw [ha, hb] at h1; exact h1

theorem add_le_add_both {a b c d : F} (h1 : a ≤ b) (h2 : c ≤ d) : a + c ≤ b + d := by
  have step1 : a + c ≤ b + c := LinearOrderedField.add_le_add_right h1 c
  have step2 : c + b ≤ d + b := LinearOrderedField.add_le_add_right h2 b
  have hc1 : b + c = c + b := by grind
  have hc2 : d + b = b + d := by grind
  rw [hc1] at step1; rw [hc2] at step2
  exact LinearOrderedField.le_trans step1 step2

theorem add_lt_add_of_lt_of_le {a b c d : F} (h1 : a < b) (h2 : c ≤ d) : a + c < b + d := by
  apply lt_of_sub_pos
  have hsub : (b + d) - (a + c) = (b - a) + (d - c) := by grind
  rw [hsub]
  have hba : (0 : F) < b - a := sub_pos_of_lt h1
  have hdc : (0 : F) ≤ d - c := sub_nonneg_of_le h2
  have hstep := LinearOrderedField.add_le_add_right hdc (b - a)
  have h0 : (0 : F) + (b - a) = b - a := by grind
  have hcomm : (d - c) + (b - a) = (b - a) + (d - c) := by grind
  rw [h0, hcomm] at hstep
  exact lt_of_lt_of_le hba hstep

theorem add_lt_add_of_le_of_lt {a b c d : F} (h1 : a ≤ b) (h2 : c < d) : a + c < b + d := by
  have h := add_lt_add_of_lt_of_le h2 h1
  have hc1 : c + a = a + c := by grind
  have hc2 : d + b = b + d := by grind
  rw [hc1, hc2] at h; exact h

theorem add_lt_add_both {a b c d : F} (h1 : a < b) (h2 : c < d) : a + c < b + d :=
  add_lt_add_of_lt_of_le h1 (le_of_lt h2)

theorem sub_le_sub_left {a b : F} (c : F) (h : a ≤ b) : c - b ≤ c - a := by
  apply le_of_sub_nonneg
  have hsub : (c - a) - (c - b) = b - a := by grind
  rw [hsub]
  exact sub_nonneg_of_le h

theorem sub_lt_sub_left {a b : F} (c : F) (h : a < b) : c - b < c - a := by
  apply lt_of_sub_pos
  have hsub : (c - a) - (c - b) = b - a := by grind
  rw [hsub]
  exact sub_pos_of_lt h

theorem natCastF_pos {n : Nat} (hn : 0 < n) : (0 : F) < natCastF n := by
  induction n with
  | zero => omega
  | succ m ih =>
    cases m with
    | zero =>
      simp only [natCastF_succ, natCastF_zero]
      have h01 : (0 : F) + 1 = 1 := by grind
      rw [h01]; exact zero_lt_one
    | succ k =>
      have hprev : (0 : F) < natCastF (k + 1) := ih (Nat.zero_lt_succ k)
      have hstep := add_lt_add_both hprev zero_lt_one
      have hz : (0 : F) + 0 = 0 := by grind
      rw [hz] at hstep
      simp only [natCastF_succ] at hstep ⊢
      exact hstep

theorem finSum_le_finSum {n : Nat} {f g : Fin n → F} (h : ∀ i, f i ≤ g i) :
    finSum f ≤ finSum g := by
  induction n with
  | zero => simp only [finSum]; exact LinearOrderedField.le_refl 0
  | succ n ih =>
    simp only [finSum]
    exact add_le_add_both (h ⟨0, Nat.zero_lt_succ n⟩)
      (ih (fun i => h ⟨i.val + 1, Nat.succ_lt_succ i.isLt⟩))

theorem finSum_nonneg {n : Nat} {f : Fin n → F} (h : ∀ i, (0 : F) ≤ f i) :
    (0 : F) ≤ finSum f := by
  rw [← finSum_zero n]
  exact finSum_le_finSum h

theorem finSum_pos_of_all_pos {n : Nat} {f : Fin (n + 1) → F} (h : ∀ i, (0 : F) < f i) :
    (0 : F) < finSum f := by
  simp only [finSum]
  have h0 : (0 : F) < f ⟨0, Nat.zero_lt_succ n⟩ := h ⟨0, Nat.zero_lt_succ n⟩
  have htail : (0 : F) ≤ finSum (fun i : Fin n => f ⟨i.val + 1, Nat.succ_lt_succ i.isLt⟩) :=
    finSum_nonneg (fun i => le_of_lt (h ⟨i.val + 1, Nat.succ_lt_succ i.isLt⟩))
  have hsum := add_lt_add_of_lt_of_le h0 htail
  have hz : (0 : F) + 0 = 0 := by grind
  rw [hz] at hsum; exact hsum

theorem sqNorm_nonneg {D : Nat} (u : Vec F D) : (0 : F) ≤ sqNorm u := by
  unfold sqNorm vdot
  exact finSum_nonneg (fun i => LinearOrderedField.sq_nonneg (u i))

theorem sqNorm_add_one_pos {D : Nat} (u : Vec F D) : (0 : F) < sqNorm u + 1 := by
  have h := add_lt_add_of_le_of_lt (sqNorm_nonneg u) zero_lt_one
  have hz : (0 : F) + 0 = 0 := by grind
  rw [hz] at h; exact h

/-- Thresholded `ReLU` activation: `max(0, z)`. -/
def relu (z : F) : F :=
  if z ≤ 0 then 0 else z

/-- `JumpReLU` activation with threshold `θ ≥ 0`: `0` if `z ≤ θ`, else `z`. -/
def jumpRelu (theta z : F) : F :=
  if z ≤ theta then 0 else z

theorem relu_of_nonpos {z : F} (h : z ≤ 0) : relu z = 0 := by
  unfold relu; simp [h]

theorem relu_of_neg {z : F} (h : z < 0) : relu z = 0 :=
  relu_of_nonpos (le_of_lt h)

theorem relu_of_pos {z : F} (h : 0 < z) : relu z = z := by
  unfold relu
  have hnot : ¬(z ≤ 0) := not_le_of_lt h
  simp [hnot]

theorem jumpRelu_of_le {theta z : F} (h : z ≤ theta) : jumpRelu theta z = 0 := by
  unfold jumpRelu; simp [h]

theorem jumpRelu_of_neg {theta z : F} (htheta : 0 ≤ theta) (hz : z < 0) :
    jumpRelu theta z = 0 :=
  jumpRelu_of_le (le_of_lt (lt_of_lt_of_le hz htheta))

end OrderedHelpers

/-! ## 4. Ordered Exponential & Logarithm (for Softmax and Spherical-Cap Concentration) -/

class OrderedExpLog (F : Type) [Lean.Grind.Field F] [LinearOrderedField F] where
  exp : F → F
  log : F → F
  exp_add : ∀ x y : F, exp (x + y) = exp x * exp y
  exp_pos : ∀ x : F, (0 : F) < exp x
  exp_strictMono : ∀ {x y : F}, x < y → exp x < exp y
  exp_log : ∀ {x : F}, (0 : F) < x → exp (log x) = x
  log_exp : ∀ x : F, log (exp x) = x

section ExpHelpers
variable {F : Type} [Lean.Grind.Field F] [LinearOrderedField F] [OrderedExpLog F]

theorem exp_ne_zero (x : F) : OrderedExpLog.exp x ≠ 0 :=
  (ne_of_lt (OrderedExpLog.exp_pos x)).symm

theorem exp_zero : OrderedExpLog.exp (0 : F) = 1 := by
  have h := OrderedExpLog.exp_add (0 : F) 0
  have hz : (0 : F) + 0 = 0 := by grind
  rw [hz] at h
  have hne : OrderedExpLog.exp (0 : F) ≠ 0 := exp_ne_zero 0
  grind

theorem exp_neg (x : F) : OrderedExpLog.exp (-x) = 1 / OrderedExpLog.exp x := by
  have h := OrderedExpLog.exp_add x (-x)
  have hz : x + -x = 0 := by grind
  rw [hz, exp_zero] at h
  have hne : OrderedExpLog.exp x ≠ 0 := exp_ne_zero x
  grind

def partitionFn {K : Nat} (z : Fin K → F) : F :=
  finSum (fun k => OrderedExpLog.exp (z k))

def softmax {K : Nat} (z : Fin K → F) (k : Fin K) : F :=
  OrderedExpLog.exp (z k) / partitionFn z

end ExpHelpers

/-! ## 5. Coordinate Partial Derivatives & Neighborhood Local-Constancy / Zero Fréchet Derivative -/

/-- General partial derivative operator indexed by `Idx` over metric parameter space `(Param, distSq)`.
    Locality (`pd_local_eq`) holds only on genuine positive-radius metric balls `distSq θ' θ < rSq` (`rSq > 0`). -/
structure PartialDerivOp (Idx Param F : Type) [Lean.Grind.Field F] [LinearOrderedField F]
    (distSq : Param → Param → F) where
  pd : Idx → (Param → F) → Param → F
  pd_const : ∀ idx (c : F) θ, pd idx (fun _ => c) θ = 0
  pd_add : ∀ idx f g θ, pd idx (fun t => f t + g t) θ = pd idx f θ + pd idx g θ
  pd_neg : ∀ idx f θ, pd idx (fun t => -f t) θ = -(pd idx f θ)
  pd_mul : ∀ idx f g θ, pd idx (fun t => f t * g t) θ = pd idx f θ * g θ + f θ * pd idx g θ
  pd_local_eq : ∀ idx (f g : Param → F) θ,
    (∃ rSq : F, (0 : F) < rSq ∧ ∀ θ', distSq θ' θ < rSq → f θ' = g θ') →
    pd idx f θ = pd idx g θ

theorem PartialDerivOp.pd_sub {Idx Param F : Type} [Lean.Grind.Field F] [LinearOrderedField F]
    {distSq : Param → Param → F}
    (D : PartialDerivOp Idx Param F distSq) (idx : Idx) (f g : Param → F) (θ : Param) :
    D.pd idx (fun t => f t - g t) θ = D.pd idx f θ - D.pd idx g θ := by
  have h : (fun t => f t - g t) = (fun t => f t + (-(g t))) := by funext t; grind
  rw [h, D.pd_add, D.pd_neg]; grind

theorem PartialDerivOp.pd_const_mul {Idx Param F : Type} [Lean.Grind.Field F] [LinearOrderedField F]
    {distSq : Param → Param → F}
    (D : PartialDerivOp Idx Param F distSq) (idx : Idx) (c : F) (f : Param → F) (θ : Param) :
    D.pd idx (fun t => c * f t) θ = c * D.pd idx f θ := by
  rw [D.pd_mul, D.pd_const]; grind

theorem PartialDerivOp.pd_finSum {Idx Param F : Type} [Lean.Grind.Field F] [LinearOrderedField F]
    {distSq : Param → Param → F}
    (D : PartialDerivOp Idx Param F distSq) (idx : Idx) {n : Nat}
    (fs : Fin n → Param → F) (θ : Param) :
    D.pd idx (fun t => finSum (fun m => fs m t)) θ =
      finSum (fun m => D.pd idx (fs m) θ) := by
  induction n with
  | zero => simp only [finSum]; exact D.pd_const idx 0 θ
  | succ n ih =>
    simp only [finSum]
    rw [D.pd_add, ih (fun m => fs ⟨m.val + 1, Nat.succ_lt_succ m.isLt⟩)]

theorem PartialDerivOp.pd_zero_of_ball_const {Idx Param F : Type}
    [Lean.Grind.Field F] [LinearOrderedField F]
    {distSq : Param → Param → F}
    (D : PartialDerivOp Idx Param F distSq) (idx : Idx) (f : Param → F) (θ : Param)
    (rSq : F) (hr : (0 : F) < rSq) (hconst : ∀ θ', distSq θ' θ < rSq → f θ' = f θ) :
    D.pd idx f θ = 0 := by
  rw [D.pd_local_eq idx f (fun _ => f θ) θ ⟨rSq, hr, hconst⟩]
  exact D.pd_const idx (f θ) θ

/-- Explicit metric / squared-norm ball Fréchet zero-derivative condition:
    there exists a strictly positive squared-distance radius `r² > 0` on parameter space
    (equipped with squared metric `distSq`) on which `f θ' - f θ = 0` identically,
    so the zero linear map is an exact Fréchet derivative with zero remainder! -/
def HasZeroFrechetDerivAt {Param F : Type} [Lean.Grind.Field F] [LinearOrderedField F]
    (distSq : Param → Param → F) (f : Param → F) (θ : Param) : Prop :=
  ∃ rSq : F, (0 : F) < rSq ∧ ∀ θ' : Param, distSq θ' θ < rSq → f θ' - f θ = 0

end DeadData
