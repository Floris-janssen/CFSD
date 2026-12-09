import CFSD.GaugeIsometry

/-!
# Theorem 2: Exact Weight-Space Convexity vs. Bilinear LoRA Cross-Term Defect

Proves:
1. CFSD canonical weight-atom interpolations are **100% exact** in weight space
   with zero cross-term defect for all `t`.
2. Bilinear LoRA (`W_base + A Bᵀ`) incurs an exact quadratic cross-term defect
   `-t (1 - t) (A₁ - A₂) (B₁ - B₂)ᵀ` on every linear interpolation.
-/

namespace CFSD

section LinearConvexity
variable {K : Type} [OrderedField K]

/-- Convex combination `(1 - t) X + t Y` of two matrices. -/
def matLerp {m n : Nat} (t : K) (X Y : Mat K m n) : Mat K m n :=
  matAdd (matScale (1 - t) X) (matScale t Y)

/-- Convex combination `(1 - t) α + t β` of two vectors. -/
def vecLerp {n : Nat} (t : K) (α β : Vec K n) : Vec K n :=
  vecAdd (vecScale (1 - t) α) (vecScale t β)

/-- **Theorem 2a (CFSD Exact Linear Convexity):**
    Interpolating canonical codes `α, β` produces the exact convex combination
    of the full weight matrices `W_base + ΔW(α)` and `W_base + ΔW(β)`. -/
theorem cfsd_convex_exact {d r k : Nat} (Wbase : Mat K d d) (U V : Mat K d r)
    (B : Fin k → Mat K r r) (t : K) (α β : Vec K k) :
    matAdd Wbase (canonicalDeltaW U V B (vecLerp t α β)) =
    matLerp t (matAdd Wbase (canonicalDeltaW U V B α))
              (matAdd Wbase (canonicalDeltaW U V B β)) := by
  funext i j
  simp only [matAdd, matLerp, matScale, canonicalDeltaW, matMul, matT, atomComb, vecLerp, vecAdd, vecScale]
  have hw : Wbase i j = (1 - t) * Wbase i j + t * Wbase i j := by
    rw [← right_distrib, OrderedField.sub_eq_add_neg, OrderedField.add_assoc,
        neg_add_cancel, add_zero, OrderedField.one_mul]
  have hlin :
      finSum (fun b => finSum (fun a => U i a * finSum (fun s => ((1 - t) * α s + t * β s) * B s a b)) * V j b) =
      (1 - t) * finSum (fun b => finSum (fun a => U i a * finSum (fun s => α s * B s a b)) * V j b) +
      t * finSum (fun b => finSum (fun a => U i a * finSum (fun s => β s * B s a b)) * V j b) := by
    rw [← finSum_mul_left, ← finSum_mul_left, ← finSum_add]
    apply finSum_congr; intro b
    rw [← OrderedField.mul_assoc, ← OrderedField.mul_assoc, ← right_distrib]
    apply congrArg (· * V j b)
    rw [← finSum_mul_left, ← finSum_mul_left, ← finSum_add]
    apply finSum_congr; intro a
    rw [← OrderedField.mul_assoc, OrderedField.mul_comm (1 - t) (U i a), OrderedField.mul_assoc (U i a),
        ← OrderedField.mul_assoc t, OrderedField.mul_comm t (U i a), OrderedField.mul_assoc (U i a),
        ← OrderedField.left_distrib]
    apply congrArg (U i a * ·)
    rw [← finSum_mul_left, ← finSum_mul_left, ← finSum_add]
    apply finSum_congr; intro s
    rw [right_distrib, OrderedField.mul_assoc, OrderedField.mul_assoc]
  rw [hlin, OrderedField.left_distrib (1 - t), OrderedField.left_distrib t]
  generalize finSum (fun b => finSum (fun a => U i a * finSum (fun s => α s * B s a b)) * V j b) = xa
  generalize finSum (fun b => finSum (fun a => U i a * finSum (fun s => β s * B s a b)) * V j b) = xb
  calc Wbase i j + ((1 - t) * xa + t * xb)
      = ((1 - t) * Wbase i j + t * Wbase i j) + ((1 - t) * xa + t * xb) := by rw [← hw]
  _   = (1 - t) * Wbase i j + (t * Wbase i j + ((1 - t) * xa + t * xb)) := OrderedField.add_assoc _ _ _
  _   = (1 - t) * Wbase i j + (((1 - t) * xa + t * Wbase i j) + t * xb) := by
          apply congrArg ((1 - t) * Wbase i j + ·)
          rw [← OrderedField.add_assoc, OrderedField.add_comm (t * Wbase i j) ((1 - t) * xa)]
  _   = (1 - t) * Wbase i j + ((1 - t) * xa + (t * Wbase i j + t * xb)) := by
          apply congrArg ((1 - t) * Wbase i j + ·); exact OrderedField.add_assoc _ _ _
  _   = ((1 - t) * Wbase i j + (1 - t) * xa) + (t * Wbase i j + t * xb) :=
          (OrderedField.add_assoc _ _ _).symm

/-- **Theorem 2b (Bilinear LoRA Midpoint Cross-Term Defect):**
    Interpolating LoRA factors `(A₁, B₁)` and `(A₂, B₂)` does NOT equal the convex
    combination of their weight matrices; the exact residual equals
    `-t (1 - t) (A₁ - A₂) (B₁ - B₂)ᵀ`. -/
theorem lora_bilinear_midpoint_defect {d r : Nat} (t : K)
    (A₁ A₂ B₁ B₂ : Mat K d r) :
    matSub (matMul (matLerp t A₁ A₂) (matT (matLerp t B₁ B₂)))
           (matLerp t (matMul A₁ (matT B₁)) (matMul A₂ (matT B₂))) =
    matScale (-(t * (1 - t))) (matMul (matSub A₁ A₂) (matT (matSub B₁ B₂))) := by
  funext i j
  simp only [matSub, matMul, matT, matLerp, matAdd, matScale]
  rw [← finSum_mul_left, ← finSum_mul_left, ← finSum_add, ← finSum_sub, ← finSum_mul_left]
  apply finSum_congr; intro k
  -- Pure scalar ring identity:
  -- ((1-t)a₁ + t a₂)((1-t)b₁ + t b₂) - ((1-t)a₁ b₁ + t a₂ b₂) = -t(1-t)(a₁ - a₂)(b₁ - b₂)
  generalize A₁ i k = a₁, A₂ i k = a₂, B₁ j k = b₁, B₂ j k = b₂
  have hscalar :
      ((1 - t) * a₁ + t * a₂) * ((1 - t) * b₁ + t * b₂) - ((1 - t) * (a₁ * b₁) + t * (a₂ * b₂)) =
      -(t * (1 - t)) * ((a₁ - a₂) * (b₁ - b₂)) := by
    have h1 : (1 - t) * (1 - t) - (1 - t) = -(t * (1 - t)) := by
      calc (1 - t) * (1 - t) - (1 - t)
          = (1 - t) * (1 - t) - (1 - t) * 1 := by rw [mul_one]
      _   = (1 - t) * ((1 - t) - 1) := by rw [← mul_sub]
      _   = (1 - t) * (-t) := by
              apply congrArg ((1 - t) * ·)
              rw [OrderedField.sub_eq_add_neg, OrderedField.sub_eq_add_neg,
                  OrderedField.add_comm (1 : K) (-t), OrderedField.add_assoc,
                  OrderedField.add_neg_cancel, add_zero]
      _   = -(t * (1 - t)) := by rw [mul_neg, OrderedField.mul_comm]
    have h2 : t * t - t = -(t * (1 - t)) := by
      calc t * t - t
          = t * t - t * 1 := by rw [mul_one]
      _   = t * (t - 1) := by rw [← mul_sub]
      _   = t * (-(1 - t)) := by
              apply congrArg (t * ·)
              rw [OrderedField.sub_eq_add_neg, OrderedField.sub_eq_add_neg,
                  neg_add, neg_neg, OrderedField.add_comm]
      _   = -(t * (1 - t)) := by rw [mul_neg]
    -- Expand LHS
    have hlhs :
        ((1 - t) * a₁ + t * a₂) * ((1 - t) * b₁ + t * b₂) - ((1 - t) * (a₁ * b₁) + t * (a₂ * b₂)) =
        ((1 - t) * (1 - t) - (1 - t)) * (a₁ * b₁) +
        (t * (1 - t)) * (a₁ * b₂) +
        (t * (1 - t)) * (a₂ * b₁) +
        (t * t - t) * (a₂ * b₂) := by
      rw [right_distrib, OrderedField.left_distrib, OrderedField.left_distrib]
      have e1 : (1 - t) * a₁ * ((1 - t) * b₁) = ((1 - t) * (1 - t)) * (a₁ * b₁) := by
        rw [OrderedField.mul_assoc, ← OrderedField.mul_assoc a₁, OrderedField.mul_comm a₁ (1 - t),
            OrderedField.mul_assoc (1 - t), ← OrderedField.mul_assoc (1 - t)]
      have e2 : (1 - t) * a₁ * (t * b₂) = (t * (1 - t)) * (a₁ * b₂) := by
        rw [OrderedField.mul_assoc, ← OrderedField.mul_assoc a₁, OrderedField.mul_comm a₁ t,
            OrderedField.mul_assoc t, ← OrderedField.mul_assoc (1 - t),
            OrderedField.mul_comm (1 - t) t]
      have e3 : t * a₂ * ((1 - t) * b₁) = (t * (1 - t)) * (a₂ * b₁) := by
        rw [OrderedField.mul_assoc, ← OrderedField.mul_assoc a₂, OrderedField.mul_comm a₂ (1 - t),
            OrderedField.mul_assoc (1 - t), ← OrderedField.mul_assoc t]
      have e4 : t * a₂ * (t * b₂) = (t * t) * (a₂ * b₂) := by
        rw [OrderedField.mul_assoc, ← OrderedField.mul_assoc a₂, OrderedField.mul_comm a₂ t,
            OrderedField.mul_assoc t, ← OrderedField.mul_assoc t]
      rw [e1, e2, e3, e4]
      generalize (1 - t) = s, (a₁ * b₁) = p11, (a₁ * b₂) = p12, (a₂ * b₁) = p21, (a₂ * b₂) = p22
      have hreorder :
          ((s * s) * p11 + (t * s) * p12 + ((t * s) * p21 + (t * t) * p22)) - (s * p11 + t * p22) =
          (s * s - s) * p11 + (t * s) * p12 + (t * s) * p21 + (t * t - t) * p22 := by
        rw [OrderedField.sub_eq_add_neg, neg_add, sub_mul, sub_mul,
            OrderedField.sub_eq_add_neg ((s * s) * p11), OrderedField.sub_eq_add_neg ((t * t) * p22)]
        repeat rw [OrderedField.add_assoc]
        apply congrArg ((s * s) * p11 + ·)
        rw [OrderedField.add_comm (-(s * p11)) (-(t * p22)),
            ← OrderedField.add_assoc ((t * t) * p22) (-(t * p22)) (-(s * p11)),
            OrderedField.add_comm ((t * t) * p22 + -(t * p22)) (-(s * p11)),
            ← OrderedField.add_assoc ((t * s) * p21) (-(s * p11)),
            OrderedField.add_comm ((t * s) * p21) (-(s * p11)),
            OrderedField.add_assoc (-(s * p11)),
            ← OrderedField.add_assoc ((t * s) * p12) (-(s * p11)),
            OrderedField.add_comm ((t * s) * p12) (-(s * p11)),
            OrderedField.add_assoc (-(s * p11))]
      exact hreorder
    rw [hlhs, h1, h2]
    -- Expand RHS
    generalize (t * (1 - t)) = c
    have hrhs :
        (-c) * ((a₁ - a₂) * (b₁ - b₂)) =
        (-c) * (a₁ * b₁) + c * (a₁ * b₂) + c * (a₂ * b₁) + (-c) * (a₂ * b₂) := by
      have hexp : (a₁ - a₂) * (b₁ - b₂) =
          (a₁ * b₁ + -(a₁ * b₂)) + (-(a₂ * b₁) + a₂ * b₂) := by
        rw [sub_mul, mul_sub, mul_sub,
            OrderedField.sub_eq_add_neg (a₁ * b₁ - a₁ * b₂),
            OrderedField.sub_eq_add_neg (a₁ * b₁), OrderedField.sub_eq_add_neg (a₂ * b₁),
            neg_add, neg_neg]
      have hnm : ∀ x : K, (-c) * (-x) = c * x := fun x => by rw [mul_neg, neg_mul, neg_neg]
      rw [hexp, OrderedField.left_distrib, OrderedField.left_distrib, OrderedField.left_distrib,
          hnm, hnm, ← OrderedField.add_assoc]
    rw [hrhs]
  exact hscalar

end LinearConvexity
end CFSD
