/-!
# CFSD Formal Linear Algebra Core (Zero-Dependency Lean 4)

Self-contained finite-dimensional vector and matrix algebra over any ordered
commutative field `K` (instantiating directly to `ℝ` and `ℚ`). All theorems in
`CFSD` are proved purely from the field and order axioms with zero `sorry`s.
-/

namespace CFSD

class HasZero (K : Type) where
  zero : K

class HasOne (K : Type) where
  one : K

instance {K : Type} [HasZero K] : OfNat K 0 where
  ofNat := HasZero.zero

instance {K : Type} [HasOne K] : OfNat K 1 where
  ofNat := HasOne.one

/-- Minimal algebraic interface for a linearly ordered commutative field (e.g. ℝ, ℚ). -/
class OrderedField (K : Type) extends Add K, Sub K, Mul K, Neg K, Div K, HasZero K, HasOne K, LE K, LT K where
  add_assoc     : ∀ a b c : K, (a + b) + c = a + (b + c)
  add_comm      : ∀ a b : K, a + b = b + a
  zero_add      : ∀ a : K, 0 + a = a
  add_neg_cancel : ∀ a : K, a + (-a) = 0
  sub_eq_add_neg : ∀ a b : K, a - b = a + (-b)
  mul_assoc     : ∀ a b c : K, (a * b) * c = a * (b * c)
  mul_comm      : ∀ a b : K, a * b = b * a
  one_mul       : ∀ a : K, 1 * a = a
  left_distrib  : ∀ a b c : K, a * (b + c) = a * b + a * c
  div_mul_cancel : ∀ a b : K, b ≠ 0 → (a / b) * b = a
  le_refl       : ∀ a : K, a ≤ a
  le_trans      : ∀ a b c : K, a ≤ b → b ≤ c → a ≤ c
  add_le_add    : ∀ a b c d : K, a ≤ b → c ≤ d → a + c ≤ b + d
  mul_nonneg    : ∀ a b : K, 0 ≤ a → 0 ≤ b → 0 ≤ a * b
  sq_nonneg     : ∀ a : K, 0 ≤ a * a
  sq_eq_zero    : ∀ a : K, a * a = 0 → a = 0
  add_nonneg_eq_zero_left : ∀ a b : K, 0 ≤ a → 0 ≤ b → a + b = 0 → a = 0

section FieldLemmas
variable {K : Type} [OrderedField K]

theorem add_zero (a : K) : a + 0 = a := by
  rw [OrderedField.add_comm, OrderedField.zero_add]

theorem neg_add_cancel (a : K) : (-a) + a = 0 := by
  rw [OrderedField.add_comm, OrderedField.add_neg_cancel]

theorem mul_one (a : K) : a * 1 = a := by
  rw [OrderedField.mul_comm, OrderedField.one_mul]

theorem right_distrib (a b c : K) : (a + b) * c = a * c + b * c := by
  rw [OrderedField.mul_comm, OrderedField.left_distrib,
      OrderedField.mul_comm c a, OrderedField.mul_comm c b]

theorem mul_zero (a : K) : a * 0 = 0 := by
  have h : a * 0 + a * 0 = a * 0 + 0 := by
    rw [← OrderedField.left_distrib, add_zero, add_zero]
  have h2 : (- (a * 0)) + (a * 0 + a * 0) = (- (a * 0)) + (a * 0 + 0) := congrArg _ h
  rw [← OrderedField.add_assoc, ← OrderedField.add_assoc, neg_add_cancel,
      OrderedField.zero_add, OrderedField.zero_add] at h2
  exact h2

theorem zero_mul (a : K) : 0 * a = 0 := by
  rw [OrderedField.mul_comm, mul_zero]

theorem neg_eq_of_add_eq_zero {a b : K} (h : a + b = 0) : -a = b := by
  have h1 : (-a) + (a + b) = (-a) + 0 := congrArg _ h
  rw [← OrderedField.add_assoc, neg_add_cancel, OrderedField.zero_add, add_zero] at h1
  exact h1.symm

theorem neg_mul (a b : K) : (-a) * b = -(a * b) := by
  apply (neg_eq_of_add_eq_zero ?_).symm
  rw [← right_distrib, OrderedField.add_neg_cancel, zero_mul]

theorem mul_neg (a b : K) : a * (-b) = -(a * b) := by
  rw [OrderedField.mul_comm, neg_mul, OrderedField.mul_comm]

theorem neg_neg (a : K) : -(-a) = a := by
  exact neg_eq_of_add_eq_zero (neg_add_cancel a)

theorem neg_add (a b : K) : -(a + b) = (-a) + (-b) := by
  apply neg_eq_of_add_eq_zero
  rw [OrderedField.add_assoc, ← OrderedField.add_assoc b (-a), OrderedField.add_comm b (-a),
      OrderedField.add_assoc (-a) b (-b), OrderedField.add_neg_cancel, add_zero,
      OrderedField.add_neg_cancel]

theorem neg_zero : -(0 : K) = 0 := by
  exact neg_eq_of_add_eq_zero (add_zero 0)

theorem sub_self (a : K) : a - a = 0 := by
  rw [OrderedField.sub_eq_add_neg, OrderedField.add_neg_cancel]

theorem mul_sub (a b c : K) : a * (b - c) = a * b - a * c := by
  rw [OrderedField.sub_eq_add_neg, OrderedField.left_distrib, mul_neg, ← OrderedField.sub_eq_add_neg]

theorem sub_mul (a b c : K) : (a - b) * c = a * c - b * c := by
  rw [OrderedField.sub_eq_add_neg, right_distrib, neg_mul, ← OrderedField.sub_eq_add_neg]

theorem eq_of_sub_eq_zero {a b : K} (h : a - b = 0) : a = b := by
  have h1 : (a - b) + b = 0 + b := congrArg (· + b) h
  rw [OrderedField.sub_eq_add_neg, OrderedField.add_assoc, neg_add_cancel, add_zero,
      OrderedField.zero_add] at h1
  exact h1

theorem add_nonneg_eq_zero_right {a b : K} (ha : 0 ≤ a) (hb : 0 ≤ b) (hab : a + b = 0) : b = 0 := by
  rw [OrderedField.add_comm] at hab
  exact OrderedField.add_nonneg_eq_zero_left b a hb ha hab

theorem mul_le_mul_of_nonneg_right {a b c : K} (hab : a ≤ b) (hc : 0 ≤ c) : a * c ≤ b * c := by
  have h0 : 0 ≤ b - a := by
    have h1 := OrderedField.add_le_add a b (-a) (-a) hab (OrderedField.le_refl (-a))
    rw [OrderedField.add_neg_cancel, ← OrderedField.sub_eq_add_neg] at h1
    exact h1
  have h1 : 0 ≤ (b - a) * c := OrderedField.mul_nonneg _ _ h0 hc
  have h2 := OrderedField.add_le_add 0 ((b - a) * c) (a * c) (a * c) h1 (OrderedField.le_refl (a * c))
  rw [OrderedField.zero_add, sub_mul, OrderedField.sub_eq_add_neg, OrderedField.add_assoc,
      neg_add_cancel, add_zero] at h2
  exact h2

theorem sq_le_sq_of_nonneg {a b : K} (ha : 0 ≤ a) (hab : a ≤ b) : a * a ≤ b * b := by
  have hb : 0 ≤ b := OrderedField.le_trans 0 a b ha hab
  have h1 : a * a ≤ b * a := mul_le_mul_of_nonneg_right hab ha
  have h2 : a * b ≤ b * b := mul_le_mul_of_nonneg_right hab hb
  rw [OrderedField.mul_comm a b] at h2
  exact OrderedField.le_trans _ _ _ h1 h2

end FieldLemmas

/-! ### Finite Sums over `Fin n` -/

section FinSum
variable {K : Type} [OrderedField K]

/-- Sum of `f : Fin n → K` over `0, …, n-1`. -/
def finSum : {n : Nat} → (Fin n → K) → K
  | 0, _     => 0
  | n + 1, f => finSum (fun i : Fin n => f i.castSucc) + f (Fin.last n)

theorem finSum_zero {n : Nat} : finSum (fun _ : Fin n => (0 : K)) = 0 := by
  induction n with
  | zero => rfl
  | succ n ih => simp [finSum, ih, add_zero]

theorem finSum_congr {n : Nat} {f g : Fin n → K} (h : ∀ i, f i = g i) :
    finSum f = finSum g := by
  induction n with
  | zero => rfl
  | succ n ih =>
    simp only [finSum]
    rw [ih (fun i => h i.castSucc), h (Fin.last n)]

theorem finSum_add {n : Nat} (f g : Fin n → K) :
    finSum (fun i => f i + g i) = finSum f + finSum g := by
  induction n with
  | zero => simp [finSum, add_zero]
  | succ n ih =>
    simp only [finSum]
    rw [ih (fun i => f i.castSucc) (fun i => g i.castSucc)]
    rw [OrderedField.add_assoc, OrderedField.add_assoc]
    apply congrArg (finSum (fun i => f i.castSucc) + ·)
    rw [← OrderedField.add_assoc, OrderedField.add_comm (finSum (fun i => g i.castSucc)) (f (Fin.last n)),
        OrderedField.add_assoc]

theorem finSum_neg {n : Nat} (f : Fin n → K) :
    finSum (fun i => -(f i)) = -(finSum f) := by
  induction n with
  | zero => simp [finSum, neg_zero]
  | succ n ih =>
    simp only [finSum]
    rw [ih (fun i => f i.castSucc), neg_add]

theorem finSum_sub {n : Nat} (f g : Fin n → K) :
    finSum (fun i => f i - g i) = finSum f - finSum g := by
  have h1 : (fun i => f i - g i) = (fun i => f i + -(g i)) := by
    funext i; exact OrderedField.sub_eq_add_neg _ _
  rw [h1, finSum_add, finSum_neg, ← OrderedField.sub_eq_add_neg]

theorem finSum_mul_left {n : Nat} (c : K) (f : Fin n → K) :
    finSum (fun i => c * f i) = c * finSum f := by
  induction n with
  | zero => simp [finSum, mul_zero]
  | succ n ih =>
    simp only [finSum]
    rw [ih (fun i => f i.castSucc), OrderedField.left_distrib]

theorem finSum_mul_right {n : Nat} (f : Fin n → K) (c : K) :
    finSum (fun i => f i * c) = finSum f * c := by
  induction n with
  | zero => simp [finSum, zero_mul]
  | succ n ih =>
    simp only [finSum]
    rw [ih (fun i => f i.castSucc), right_distrib]

theorem finSum_comm {m n : Nat} (f : Fin m → Fin n → K) :
    finSum (fun i => finSum (fun j => f i j)) = finSum (fun j => finSum (fun i => f i j)) := by
  induction m with
  | zero => simp [finSum, finSum_zero]
  | succ m ih =>
    simp only [finSum]
    rw [ih (fun i j => f i.castSucc j), ← finSum_add]

theorem finSum_ite_eq {n : Nat} (k : Fin n) (f : Fin n → K) :
    finSum (fun i => if i = k then f i else 0) = f k := by
  induction n with
  | zero => exact Fin.elim0 k
  | succ n ih =>
    simp only [finSum]
    by_cases hk : k = Fin.last n
    · subst hk
      have hleft : finSum (fun i : Fin n => if i.castSucc = Fin.last n then f i.castSucc else (0 : K)) = 0 := by
        rw [finSum_congr (fun i => if_neg (Fin.ne_of_lt (Fin.castSucc_lt_last i))), finSum_zero]
      rw [hleft, if_pos rfl, OrderedField.zero_add]
    · have hlt : k.val < n := Nat.lt_of_le_of_ne (Nat.le_of_lt_succ k.isLt) (fun h => hk (Fin.ext h))
      let k' : Fin n := ⟨k.val, hlt⟩
      have hk_eq : k = k'.castSucc := Fin.ext rfl
      have hlast : (if Fin.last n = k then f (Fin.last n) else (0 : K)) = 0 :=
        if_neg (Ne.symm hk)
      rw [hlast, add_zero, hk_eq]
      have hcongr : ∀ i : Fin n, (if i.castSucc = k'.castSucc then f i.castSucc else (0 : K)) =
                                 (if i = k' then f i.castSucc else (0 : K)) := by
        intro i
        by_cases h : i = k'
        · subst h; simp
        · have hne : i.castSucc ≠ k'.castSucc := fun hc => h (Fin.ext (by simpa using congrArg Fin.val hc))
          simp [h, hne]
      rw [finSum_congr hcongr]
      exact ih k' (fun i => f i.castSucc)

theorem finSum_nonneg {n : Nat} (f : Fin n → K) (hf : ∀ i, 0 ≤ f i) : 0 ≤ finSum f := by
  induction n with
  | zero => exact OrderedField.le_refl 0
  | succ n ih =>
    simp only [finSum]
    have h1 := OrderedField.add_le_add 0 (finSum (fun i : Fin n => f i.castSucc)) 0 (f (Fin.last n))
                 (ih (fun i => f i.castSucc) (fun i => hf i.castSucc)) (hf (Fin.last n))
    rw [add_zero] at h1
    exact h1

theorem finSum_eq_zero_iff_all_zero {n : Nat} (f : Fin n → K) (hf : ∀ i, 0 ≤ f i)
    (hsum : finSum f = 0) : ∀ i, f i = 0 := by
  induction n with
  | zero => intro i; exact Fin.elim0 i
  | succ n ih =>
    simp only [finSum] at hsum
    have h1 : 0 ≤ finSum (fun i : Fin n => f i.castSucc) :=
      finSum_nonneg _ (fun i => hf i.castSucc)
    have h2 : 0 ≤ f (Fin.last n) := hf (Fin.last n)
    have hleft : finSum (fun i : Fin n => f i.castSucc) = 0 :=
      OrderedField.add_nonneg_eq_zero_left _ _ h1 h2 hsum
    have hright : f (Fin.last n) = 0 :=
      add_nonneg_eq_zero_right h1 h2 hsum
    intro i
    by_cases hi : i = Fin.last n
    · rw [hi]; exact hright
    · have hlt : i.val < n := Nat.lt_of_le_of_ne (Nat.le_of_lt_succ i.isLt) (fun h => hi (Fin.ext h))
      have hi_eq : i = (⟨i.val, hlt⟩ : Fin n).castSucc := Fin.ext rfl
      rw [hi_eq]
      exact ih (fun j => f j.castSucc) (fun j => hf j.castSucc) hleft ⟨i.val, hlt⟩

end FinSum

/-! ### Vectors, Matrices, Inner Products & Orthonormality -/

section MatrixDef
variable {K : Type} [OrderedField K]

abbrev Vec (K : Type) (n : Nat) := Fin n → K
abbrev Mat (K : Type) (m n : Nat) := Fin m → Fin n → K

def delta {n : Nat} (i j : Fin n) : K := if i = j then 1 else 0

def matId (n : Nat) : Mat K n n := fun i j => delta i j

def matDiag {n : Nat} (d : Vec K n) : Mat K n n := fun i j => if i = j then d i else 0

def matT {m n : Nat} (A : Mat K m n) : Mat K n m := fun i j => A j i

def matAdd {m n : Nat} (A B : Mat K m n) : Mat K m n := fun i j => A i j + B i j

def matSub {m n : Nat} (A B : Mat K m n) : Mat K m n := fun i j => A i j - B i j

def matScale {m n : Nat} (c : K) (A : Mat K m n) : Mat K m n := fun i j => c * A i j

def matMul {m p n : Nat} (A : Mat K m p) (B : Mat K p n) : Mat K m n :=
  fun i j => finSum (fun k => A i k * B k j)

def matVec {m n : Nat} (A : Mat K m n) (x : Vec K n) : Vec K m :=
  fun i => finSum (fun j => A i j * x j)

def vecAdd {n : Nat} (x y : Vec K n) : Vec K n := fun i => x i + y i
def vecSub {n : Nat} (x y : Vec K n) : Vec K n := fun i => x i - y i
def vecScale {n : Nat} (c : K) (x : Vec K n) : Vec K n := fun i => c * x i

def dot {n : Nat} (x y : Vec K n) : K := finSum (fun i => x i * y i)
def normSq {n : Nat} (x : Vec K n) : K := dot x x

def frobDot {m n : Nat} (A B : Mat K m n) : K :=
  finSum (fun i => finSum (fun j => A i j * B i j))

def frobNormSq {m n : Nat} (A : Mat K m n) : K := frobDot A A

/-- Matrix `U : Mat K m r` has orthonormal columns (`Uᵀ U = Iᵣ`). -/
def ColOrthonormal {m r : Nat} (U : Mat K m r) : Prop :=
  matMul (matT U) U = matId r

/-- Linear combination of a matrix-atom dictionary `B : Fin k → Mat K r r`. -/
def atomComb {k r : Nat} (α : Vec K k) (B : Fin k → Mat K r r) : Mat K r r :=
  fun i j => finSum (fun t => α t * B t i j)

/-- Dictionary `B` is Frobenius-orthonormal (`⟨B_a, B_b⟩_F = δ_{ab}`). -/
def FrobOrthonormal {k r : Nat} (B : Fin k → Mat K r r) : Prop :=
  ∀ a b : Fin k, frobDot (B a) (B b) = delta a b

theorem matMul_assoc {m p q n : Nat} (A : Mat K m p) (B : Mat K p q) (C : Mat K q n) :
    matMul (matMul A B) C = matMul A (matMul B C) := by
  funext i j
  simp only [matMul]
  calc
    finSum (fun k => finSum (fun l => A i l * B l k) * C k j)
        = finSum (fun k => finSum (fun l => (A i l * B l k) * C k j)) := by
            apply finSum_congr; intro k; rw [← finSum_mul_right]
    _   = finSum (fun l => finSum (fun k => (A i l * B l k) * C k j)) := finSum_comm _
    _   = finSum (fun l => finSum (fun k => A i l * (B l k * C k j))) := by
            apply finSum_congr; intro l; apply finSum_congr; intro k; exact OrderedField.mul_assoc _ _ _
    _   = finSum (fun l => A i l * finSum (fun k => B l k * C k j)) := by
            apply finSum_congr; intro l; rw [finSum_mul_left]

theorem matMul_id_left {m n : Nat} (A : Mat K m n) : matMul (matId m) A = A := by
  funext i j
  simp only [matMul, matId, delta]
  have h : (fun k => (if i = k then (1 : K) else 0) * A k j) =
           (fun k => if k = i then A k j else 0) := by
    funext k
    by_cases hk : k = i
    · subst hk; simp [OrderedField.one_mul]
    · have hne : i ≠ k := Ne.symm hk
      simp [hk, hne, zero_mul]
  rw [h, finSum_ite_eq]

theorem matMul_id_right {m n : Nat} (A : Mat K m n) : matMul A (matId n) = A := by
  funext i j
  simp only [matMul, matId, delta]
  have h : (fun k => A i k * (if k = j then (1 : K) else 0)) =
           (fun k => if k = j then A i k else 0) := by
    funext k
    by_cases hk : k = j
    · subst hk; simp [mul_one]
    · simp [hk, mul_zero]
  rw [h, finSum_ite_eq]

theorem matVec_mul {m p n : Nat} (A : Mat K m p) (B : Mat K p n) (x : Vec K n) :
    matVec (matMul A B) x = matVec A (matVec B x) := by
  funext i
  simp only [matVec, matMul]
  calc
    finSum (fun j => finSum (fun k => A i k * B k j) * x j)
        = finSum (fun j => finSum (fun k => (A i k * B k j) * x j)) := by
            apply finSum_congr; intro j; rw [← finSum_mul_right]
    _   = finSum (fun k => finSum (fun j => (A i k * B k j) * x j)) := finSum_comm _
    _   = finSum (fun k => finSum (fun j => A i k * (B k j * x j))) := by
            apply finSum_congr; intro k; apply finSum_congr; intro j; exact OrderedField.mul_assoc _ _ _
    _   = finSum (fun k => A i k * finSum (fun j => B k j * x j)) := by
            apply finSum_congr; intro k; rw [finSum_mul_left]

theorem matDiag_mul_matDiag {n : Nat} (a b : Vec K n) :
    matMul (matDiag a) (matDiag b) = matDiag (fun i => a i * b i) := by
  funext i j
  simp only [matMul, matDiag]
  have h : (fun k => (if i = k then a i else 0) * (if k = j then b k else 0)) =
           (fun k => if k = i then (if i = j then a i * b i else 0) else 0) := by
    funext k
    by_cases hki : k = i
    · subst hki
      by_cases hij : k = j
      · subst hij; simp
      · simp [hij, mul_zero]
    · have hik : i ≠ k := Ne.symm hki
      simp [hki, hik, zero_mul]
  rw [h, finSum_ite_eq]

theorem frobDot_left_ortho {m r n : Nat} (U : Mat K m r) (hU : ColOrthonormal U)
    (A B : Mat K r n) :
    frobDot (matMul U A) (matMul U B) = frobDot A B := by
  simp only [frobDot, matMul]
  calc
    finSum (fun i => finSum (fun j =>
      finSum (fun a => U i a * A a j) * finSum (fun b => U i b * B b j)))
        = finSum (fun i => finSum (fun j => finSum (fun a => finSum (fun b =>
            (U i a * U i b) * (A a j * B b j))))) := by
            apply finSum_congr; intro i; apply finSum_congr; intro j
            rw [← finSum_mul_right]
            apply finSum_congr; intro a
            rw [← finSum_mul_left]
            apply finSum_congr; intro b
            rw [OrderedField.mul_assoc (U i a), ← OrderedField.mul_assoc (A a j),
                OrderedField.mul_comm (A a j) (U i b), OrderedField.mul_assoc (U i b),
                ← OrderedField.mul_assoc (U i a)]
    _   = finSum (fun j => finSum (fun a => finSum (fun b =>
            finSum (fun i => U i a * U i b) * (A a j * B b j)))) := by
            rw [finSum_comm]
            apply finSum_congr; intro j
            rw [finSum_comm]
            apply finSum_congr; intro a
            rw [finSum_comm]
            apply finSum_congr; intro b
            rw [← finSum_mul_right]
    _   = finSum (fun j => finSum (fun a => finSum (fun b =>
            delta a b * (A a j * B b j)))) := by
            apply finSum_congr; intro j; apply finSum_congr; intro a; apply finSum_congr; intro b
            have hij : finSum (fun i => U i a * U i b) = delta a b := by
              have hc := congrFun (congrFun hU a) b
              simpa [matMul, matT, matId] using hc
            rw [hij]
    _   = finSum (fun j => finSum (fun a => A a j * B a j)) := by
            apply finSum_congr; intro j; apply finSum_congr; intro a
            have h : (fun b => delta a b * (A a j * B b j)) =
                     (fun b => if b = a then A a j * B b j else 0) := by
              funext b
              simp only [delta]
              by_cases hba : b = a
              · subst hba; simp [OrderedField.one_mul]
              · have hab : a ≠ b := Ne.symm hba
                simp [hba, hab, zero_mul]
            rw [h, finSum_ite_eq]
    _   = finSum (fun a => finSum (fun j => A a j * B a j)) := finSum_comm _

theorem frobDot_right_ortho {m r n : Nat} (V : Mat K n r) (hV : ColOrthonormal V)
    (A B : Mat K m r) :
    frobDot (matMul A (matT V)) (matMul B (matT V)) = frobDot A B := by
  simp only [frobDot, matMul, matT]
  calc
    finSum (fun i => finSum (fun j =>
      finSum (fun a => A i a * V j a) * finSum (fun b => B i b * V j b)))
        = finSum (fun i => finSum (fun j => finSum (fun a => finSum (fun b =>
            (V j a * V j b) * (A i a * B i b))))) := by
            apply finSum_congr; intro i; apply finSum_congr; intro j
            rw [← finSum_mul_right]
            apply finSum_congr; intro a
            rw [← finSum_mul_left]
            apply finSum_congr; intro b
            rw [OrderedField.mul_comm (A i a) (V j a), OrderedField.mul_assoc (V j a),
                ← OrderedField.mul_assoc (A i a), OrderedField.mul_comm (A i a) (B i b),
                OrderedField.mul_assoc (B i b), OrderedField.mul_comm (A i a) (V j b),
                ← OrderedField.mul_assoc (B i b), OrderedField.mul_comm (B i b) (V j b),
                OrderedField.mul_assoc (V j b), ← OrderedField.mul_assoc (V j a),
                OrderedField.mul_comm (B i b) (A i a)]
    _   = finSum (fun i => finSum (fun a => finSum (fun b =>
            finSum (fun j => V j a * V j b) * (A i a * B i b)))) := by
            apply finSum_congr; intro i
            rw [finSum_comm]
            apply finSum_congr; intro a
            rw [finSum_comm]
            apply finSum_congr; intro b
            rw [← finSum_mul_right]
    _   = finSum (fun i => finSum (fun a => finSum (fun b =>
            delta a b * (A i a * B i b)))) := by
            apply finSum_congr; intro i; apply finSum_congr; intro a; apply finSum_congr; intro b
            have hij : finSum (fun j => V j a * V j b) = delta a b := by
              have hc := congrFun (congrFun hV a) b
              simpa [matMul, matT, matId] using hc
            rw [hij]
    _   = finSum (fun i => finSum (fun a => A i a * B i a)) := by
            apply finSum_congr; intro i; apply finSum_congr; intro a
            have h : (fun b => delta a b * (A i a * B i b)) =
                     (fun b => if b = a then A i a * B i b else 0) := by
              funext b
              simp only [delta]
              by_cases hba : b = a
              · subst hba; simp [OrderedField.one_mul]
              · have hab : a ≠ b := Ne.symm hba
                simp [hba, hab, zero_mul]
            rw [h, finSum_ite_eq]

end MatrixDef

end CFSD
