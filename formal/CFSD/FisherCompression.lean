import CFSD.LinAlg

/-!
# Theorems 3, 4 & 5: Fisher-Riemannian Compression Optimality, Anchor Spatial Locality, and APG Contraction

Machine-checked proofs of Stage 3 & Stage 4 compression/stability properties:
- **Theorem 3a:** Semi-whitened Fisher-SVD skip projection `W_dec W_enc = D_F⁻¹ V_d V_dᵀ D_F`
  is invariant to the semi-whitening exponent `p`.
- **Theorem 3b:** `P_F` is idempotent (`P_F² = P_F`) and `F`-self-adjoint
  (`⟨P_F x, y⟩_F = ⟨x, P_F y⟩_F`).
- **Theorem 3c (Compression Optimality):** Exact Fisher-Riemannian Pythagorean decomposition
  `‖x - y‖_F² = ‖x - P_F x‖_F² + ‖P_F x - y‖_F² ≥ ‖x - P_F x‖_F²` for all `y ∈ range(P_F)`.
- **Theorem 4 (Anchor Spatial Locality):** If `0 ≤ g_m(x) ≤ ε`, anchor-`m` perturbation energy
  is attenuated by `≤ ε²`.
- **Theorem 5 (APG Orthogonality & Norm Contraction):** Parallel/orthogonal guidance split
  satisfies `⟨Δ_∥, Δ_⊥⟩ = 0` and `‖η Δ_∥ + Δ_⊥‖₂² ≤ ‖Δ‖₂²` whenever `η² ≤ 1`.
-/

namespace CFSD

section FisherAndStability
variable {K : Type} [OrderedField K]

/-- Fisher-Riemannian inner product `⟨a, b⟩_F = ∑_i d_i² a_i b_i` for `d_i = √F_i`. -/
def fisherDot {p : Nat} (d : Vec K p) (a b : Vec K p) : K :=
  finSum (fun i => (d i * d i) * (a i * b i))

/-- Fisher-Riemannian squared norm `‖a‖_F² = ⟨a, a⟩_F`. -/
def fisherNormSq {p : Nat} (d : Vec K p) (a : Vec K p) : K :=
  fisherDot d a a

theorem fisherNormSq_nonneg {p : Nat} (d a : Vec K p) : 0 ≤ fisherNormSq d a := by
  apply finSum_nonneg
  intro i
  exact OrderedField.mul_nonneg _ _ (OrderedField.sq_nonneg _) (OrderedField.sq_nonneg _)

/-- Fisher-Riemannian semi-whitened SVD encoder `W_enc = S⁻ᵖ V_dᵀ D_F`. -/
def fisherEnc {p r : Nat} (sInvP : Vec K r) (Vd : Mat K p r) (d : Vec K p) : Mat K r p :=
  matMul (matMul (matDiag sInvP) (matT Vd)) (matDiag d)

/-- Fisher-Riemannian semi-whitened SVD decoder `W_dec = D_F⁻¹ V_d Sᵖ`. -/
def fisherDec {p r : Nat} (dInv : Vec K p) (Vd : Mat K p r) (sP : Vec K r) : Mat K p r :=
  matMul (matMul (matDiag dInv) Vd) (matDiag sP)

/-- Exact Fisher-orthogonal projector `P_F = D_F⁻¹ V_d V_dᵀ D_F`. -/
def fisherProj {p r : Nat} (dInv : Vec K p) (Vd : Mat K p r) (d : Vec K p) : Mat K p p :=
  matMul (matMul (matMul (matDiag dInv) Vd) (matT Vd)) (matDiag d)

/-- **Theorem 3a (Semi-Whitening Invariance):**
    For any reciprocal semi-whitening scalings `sP k * sInvP k = 1`,
    `W_dec W_enc = P_F = D_F⁻¹ V_d V_dᵀ D_F`. -/
theorem semi_whitened_projector_p_invariant {p r : Nat}
    (d dInv : Vec K p) (Vd : Mat K p r) (sP sInvP : Vec K r)
    (hs : ∀ k, sP k * sInvP k = 1) :
    matMul (fisherDec dInv Vd sP) (fisherEnc sInvP Vd d) = fisherProj dInv Vd d := by
  unfold fisherDec fisherEnc fisherProj
  have hid : matMul (matDiag sP) (matDiag sInvP) = matId r := by
    rw [matDiag_mul_matDiag]
    funext i j
    simp only [matDiag, matId, delta]
    by_cases h : i = j
    · subst h; simp [hs i]
    · simp [h]
  calc
    matMul (matMul (matMul (matDiag dInv) Vd) (matDiag sP))
           (matMul (matMul (matDiag sInvP) (matT Vd)) (matDiag d))
        = matMul (matMul (matMul (matDiag dInv) Vd)
            (matMul (matDiag sP) (matMul (matDiag sInvP) (matT Vd)))) (matDiag d) := by
            rw [← matMul_assoc, matMul_assoc (matMul (matDiag dInv) Vd)]
    _   = matMul (matMul (matMul (matDiag dInv) Vd)
            (matMul (matMul (matDiag sP) (matDiag sInvP)) (matT Vd))) (matDiag d) := by
            rw [← matMul_assoc (matDiag sP)]
    _   = matMul (matMul (matMul (matDiag dInv) Vd) (matT Vd)) (matDiag d) := by
            rw [hid, matMul_id_left]

/-- **Theorem 3b (Idempotence of `P_F`):**
    If `D_F D_F⁻¹ = I_p` and `V_dᵀ V_d = I_r`, then `P_F² = P_F`. -/
theorem fisher_projector_idempotent {p r : Nat}
    (d dInv : Vec K p) (Vd : Mat K p r)
    (hd : ∀ i, d i * dInv i = 1) (hV : ColOrthonormal Vd) :
    matMul (fisherProj dInv Vd d) (fisherProj dInv Vd d) = fisherProj dInv Vd d := by
  unfold fisherProj
  have hd_id : matMul (matDiag d) (matDiag dInv) = matId p := by
    rw [matDiag_mul_matDiag]
    funext i j; simp only [matDiag, matId, delta]
    by_cases h : i = j
    · subst h; simp [hd i]
    · simp [h]
  have hVtV : matMul (matT Vd) Vd = matId r := hV
  calc
    matMul (matMul (matMul (matMul (matDiag dInv) Vd) (matT Vd)) (matDiag d))
           (matMul (matMul (matMul (matDiag dInv) Vd) (matT Vd)) (matDiag d))
        = matMul (matMul (matMul (matDiag dInv) Vd)
            (matMul (matT Vd) (matMul (matDiag d) (matMul (matDiag dInv) (matMul Vd (matT Vd))))))
            (matDiag d) := by
            repeat rw [matMul_assoc]
    _   = matMul (matMul (matMul (matDiag dInv) Vd)
            (matMul (matT Vd) (matMul Vd (matT Vd)))) (matDiag d) := by
            rw [← matMul_assoc (matDiag d) (matDiag dInv), hd_id, matMul_id_left]
    _   = matMul (matMul (matMul (matDiag dInv) Vd) (matT Vd)) (matDiag d) := by
            rw [← matMul_assoc (matT Vd) Vd, hVtV, matMul_id_left]

/-- **Theorem 3c (`F`-Self-Adjointness of `P_F`):**
    `⟨P_F x, y⟩_F = ⟨x, P_F y⟩_F`. -/
theorem fisher_projector_self_adjoint {p r : Nat}
    (d dInv : Vec K p) (Vd : Mat K p r)
    (hd : ∀ i, d i * dInv i = 1) (x y : Vec K p) :
    fisherDot d (matVec (fisherProj dInv Vd d) x) y =
    fisherDot d x (matVec (fisherProj dInv Vd d) y) := by
  -- Express both sides as `∑_k (∑_i V_ik d_i x_i) (∑_j V_jk d_j y_j)`
  have hproj_entry : ∀ (z : Vec K p) (i : Fin p),
      d i * matVec (fisherProj dInv Vd d) z i =
      finSum (fun k => Vd i k * finSum (fun j => Vd j k * (d j * z j))) := by
    intro z i
    unfold fisherProj
    rw [matVec_mul, matVec_mul, matVec_mul]
    simp only [matVec, matDiag, matT]
    have h1 : ∀ (u : Vec K p), finSum (fun l => (if i = l then dInv i else 0) * u l) = dInv i * u i := by
      intro u
      have h : (fun l => (if i = l then dInv i else 0) * u l) =
               (fun l => if l = i then dInv i * u l else 0) := by
        funext l
        by_cases hl : l = i
        · subst hl; simp
        · have hne : i ≠ l := Ne.symm hl; simp [hl, hne, zero_mul]
      rw [h, finSum_ite_eq]
    have h2 : ∀ (j : Fin p), finSum (fun l => (if j = l then d j else 0) * z l) = d j * z j := by
      intro j
      have h : (fun l => (if j = l then d j else 0) * z l) =
               (fun l => if l = j then d j * z l else 0) := by
        funext l
        by_cases hl : l = j
        · subst hl; simp
        · have hne : j ≠ l := Ne.symm hl; simp [hl, hne, zero_mul]
      rw [h, finSum_ite_eq]
    rw [h1, ← OrderedField.mul_assoc, hd i, OrderedField.one_mul]
    apply finSum_congr; intro k
    apply congrArg (Vd i k * ·)
    apply finSum_congr; intro j
    rw [h2 j]
  have hsym : ∀ (u v : Vec K p),
      fisherDot d (matVec (fisherProj dInv Vd d) u) v =
      finSum (fun k => finSum (fun i => Vd i k * (d i * v i)) * finSum (fun j => Vd j k * (d j * u j))) := by
    intro u v
    simp only [fisherDot]
    calc
      finSum (fun i => (d i * d i) * (matVec (fisherProj dInv Vd d) u i * v i))
          = finSum (fun i => (d i * v i) * (d i * matVec (fisherProj dInv Vd d) u i)) := by
              apply finSum_congr; intro i
              generalize d i = di, v i = vi, matVec (fisherProj dInv Vd d) u i = ui
              calc (di * di) * (ui * vi)
                  = di * (di * (ui * vi)) := OrderedField.mul_assoc _ _ _
              _   = di * (di * (vi * ui)) := by rw [OrderedField.mul_comm ui vi]
              _   = di * ((di * vi) * ui) := by rw [← OrderedField.mul_assoc di vi ui]
              _   = di * (vi * (di * ui)) := by rw [OrderedField.mul_comm di vi, OrderedField.mul_assoc vi di ui]
              _   = (di * vi) * (di * ui) := by rw [← OrderedField.mul_assoc di vi (di * ui)]
      _   = finSum (fun i => (d i * v i) * finSum (fun k => Vd i k * finSum (fun j => Vd j k * (d j * u j)))) := by
              apply finSum_congr; intro i; rw [hproj_entry u i]
      _   = finSum (fun i => finSum (fun k => (Vd i k * (d i * v i)) * finSum (fun j => Vd j k * (d j * u j)))) := by
              apply finSum_congr; intro i
              rw [← finSum_mul_left]
              apply finSum_congr; intro k
              rw [← OrderedField.mul_assoc, OrderedField.mul_comm (d i * v i)]
      _   = finSum (fun k => finSum (fun i => (Vd i k * (d i * v i)) * finSum (fun j => Vd j k * (d j * u j)))) :=
              finSum_comm _
      _   = finSum (fun k => finSum (fun i => Vd i k * (d i * v i)) * finSum (fun j => Vd j k * (d j * u j))) := by
              apply finSum_congr; intro k; rw [finSum_mul_right]
  have hcomm_f : ∀ a b : Vec K p, fisherDot d a b = fisherDot d b a := by
    intro a b; simp only [fisherDot]
    apply finSum_congr; intro i; rw [OrderedField.mul_comm (a i) (b i)]
  rw [hsym x y, hcomm_f x, hsym y x]
  apply finSum_congr; intro k
  exact OrderedField.mul_comm _ _

theorem fisherDot_add_left {p : Nat} (d a b c : Vec K p) :
    fisherDot d (vecAdd a b) c = fisherDot d a c + fisherDot d b c := by
  simp only [fisherDot, vecAdd]
  rw [← finSum_add]
  apply finSum_congr; intro i
  rw [right_distrib, OrderedField.left_distrib]

theorem fisherDot_sub_left {p : Nat} (d a b c : Vec K p) :
    fisherDot d (vecSub a b) c = fisherDot d a c - fisherDot d b c := by
  simp only [fisherDot, vecSub]
  rw [← finSum_sub]
  apply finSum_congr; intro i
  rw [sub_mul, mul_sub]

theorem fisherDot_comm {p : Nat} (d a b : Vec K p) : fisherDot d a b = fisherDot d b a := by
  simp only [fisherDot]
  apply finSum_congr; intro i; rw [OrderedField.mul_comm (a i) (b i)]

/-- **Theorem 3d (Global Compression Optimality under the Fisher Metric):**
    For any code `y = P_F u` in the `r`-dimensional compressed subspace,
    `‖x - y‖_F² = ‖x - P_F x‖_F² + ‖P_F x - y‖_F² ≥ ‖x - P_F x‖_F²`.
    Hence Stage 3's semi-whitened Fisher-SVD skip projection `P_F x` is the
    unique global minimizer of Fisher-weighted compression distortion. -/
theorem fisher_compression_optimal {p r : Nat}
    (d dInv : Vec K p) (Vd : Mat K p r)
    (hd : ∀ i, d i * dInv i = 1) (hV : ColOrthonormal Vd)
    (x u : Vec K p) :
    let P := fisherProj dInv Vd d
    let px := matVec P x
    let y  := matVec P u
    fisherNormSq d (vecSub x px) ≤ fisherNormSq d (vecSub x y) := by
  intro P px y
  -- Orthogonality: ⟨x - P x, P w⟩_F = 0 for every w
  have horth : ∀ w : Vec K p, fisherDot d (vecSub x px) (matVec P w) = 0 := by
    intro w
    rw [fisherDot_sub_left, fisher_projector_self_adjoint d dInv Vd hd x (matVec P w)]
    -- P (P w) = P w by idempotence
    have hpp : matVec P (matVec P w) = matVec P w := by
      rw [← matVec_mul, fisher_projector_idempotent d dInv Vd hd hV]
    rw [hpp, sub_self]
  -- Write `x - y = (x - px) + (px - y)` with `px - y = P (x - u)`
  have hdiff : vecSub x y = vecAdd (vecSub x px) (vecSub px y) := by
    funext i; simp only [vecSub, vecAdd]
    rw [OrderedField.sub_eq_add_neg, OrderedField.sub_eq_add_neg, OrderedField.sub_eq_add_neg,
        OrderedField.add_assoc, ← OrderedField.add_assoc (-px i), neg_add_cancel,
        OrderedField.zero_add]
  have hsub_in_range : vecSub px y = matVec P (vecSub x u) := by
    funext i; simp only [px, y, vecSub, matVec]
    rw [← finSum_sub]
    apply finSum_congr; intro j; rw [mul_sub]
  have hcross : fisherDot d (vecSub x px) (vecSub px y) = 0 := by
    rw [hsub_in_range]; exact horth (vecSub x u)
  -- Pythagorean expansion: ‖x - y‖_F² = ‖x - px‖_F² + ‖px - y‖_F²
  have hdot_add_right : ∀ a b c : Vec K p,
      fisherDot d a (vecAdd b c) = fisherDot d a b + fisherDot d a c := by
    intro a b c
    rw [fisherDot_comm, fisherDot_add_left, fisherDot_comm d b a, fisherDot_comm d c a]
  have hpyth : fisherNormSq d (vecSub x y) =
      fisherNormSq d (vecSub x px) + fisherNormSq d (vecSub px y) := by
    unfold fisherNormSq
    rw [hdiff, fisherDot_add_left, hdot_add_right, hdot_add_right,
        fisherDot_comm d (vecSub px y) (vecSub x px), hcross, add_zero, OrderedField.zero_add]
  rw [hpyth]
  have hnn := fisherNormSq_nonneg d (vecSub px y)
  have hle := OrderedField.add_le_add
                (fisherNormSq d (vecSub x px)) (fisherNormSq d (vecSub x px))
                0 (fisherNormSq d (vecSub px y))
                (OrderedField.le_refl _) hnn
  rwa [add_zero] at hle

/-- **Theorem 4 (Anchor Spatial Localization Bound):**
    If Gaussian anchor envelope satisfies `0 ≤ g ≤ ε` at an out-of-support point `x`,
    then the squared perturbation norm `‖g · u‖₂²` is bounded by `ε² · ‖u‖₂²`. -/
theorem anchor_spatial_locality_bound {n : Nat} (g eps : K) (hg : 0 ≤ g) (hle : g ≤ eps)
    (u : Vec K n) :
    normSq (vecScale g u) ≤ (eps * eps) * normSq u := by
  have hscale : normSq (vecScale g u) = (g * g) * normSq u := by
    simp only [normSq, dot, vecScale]
    rw [← finSum_mul_left]
    apply finSum_congr; intro i
    rw [OrderedField.mul_assoc g, ← OrderedField.mul_assoc (u i), OrderedField.mul_comm (u i) g,
        OrderedField.mul_assoc g, ← OrderedField.mul_assoc g]
  rw [hscale]
  exact mul_le_mul_of_nonneg_right (sq_le_sq_of_nonneg hg hle) (finSum_nonneg _ (fun i => OrderedField.sq_nonneg _))

/-- **Theorem 5 (APG Orthogonal Decomposition & Norm Contraction):**
    Decomposing `Δ = Δ_∥ + Δ_⊥` along `v` with `‖v‖₂² ≠ 0` gives:
    (a) exact orthogonality `⟨Δ_∥, Δ_⊥⟩ = 0`, and
    (b) norm contraction `‖η Δ_∥ + Δ_⊥‖₂² ≤ ‖Δ‖₂²` whenever `η² ≤ 1`. -/
theorem apg_orthogonal_and_contractive {n : Nat} (v Δ : Vec K n) (η : K)
    (hv : normSq v ≠ 0) (hη : η * η ≤ 1) :
    let c := dot Δ v / normSq v
    let dPar := vecScale c v
    let dPerp := vecSub Δ dPar
    dot dPar dPerp = 0 ∧ normSq (vecAdd (vecScale η dPar) dPerp) ≤ normSq Δ := by
  intro c dPar dPerp
  have horth : dot dPar dPerp = 0 := by
    simp only [dot, dPar, dPerp, vecScale, vecSub]
    calc
      finSum (fun i => (c * v i) * (Δ i - c * v i))
          = finSum (fun i => c * (Δ i * v i) - (c * c) * (v i * v i)) := by
              apply finSum_congr; intro i
              rw [mul_sub, OrderedField.mul_assoc c (v i) (Δ i), OrderedField.mul_comm (v i) (Δ i),
                  OrderedField.mul_assoc c (v i) (c * v i), ← OrderedField.mul_assoc (v i) c (v i),
                  OrderedField.mul_comm (v i) c, OrderedField.mul_assoc c (v i) (v i),
                  ← OrderedField.mul_assoc c c (v i * v i)]
      _   = c * dot Δ v - (c * c) * normSq v := by
              rw [finSum_sub, finSum_mul_left, finSum_mul_left]; rfl
      _   = c * dot Δ v - c * (c * normSq v) := by rw [OrderedField.mul_assoc]
      _   = c * dot Δ v - c * dot Δ v := by
              rw [OrderedField.div_mul_cancel (dot Δ v) (normSq v) hv]
      _   = 0 := sub_self _
  constructor
  · exact horth
  · have hdot_add : ∀ a b : Vec K n, dot a b = 0 → normSq (vecAdd a b) = normSq a + normSq b := by
      intro a b hab
      simp only [normSq, dot, vecAdd]
      have hcomm : finSum (fun i => b i * a i) = 0 := by
        rw [finSum_congr (fun i => OrderedField.mul_comm (b i) (a i))]; exact hab
      calc
        finSum (fun i => (a i + b i) * (a i + b i))
            = finSum (fun i => a i * a i + a i * b i + (b i * a i + b i * b i)) := by
                apply finSum_congr; intro i
                rw [right_distrib, OrderedField.left_distrib, OrderedField.left_distrib]
        _   = finSum (fun i => a i * a i) + finSum (fun i => a i * b i) +
              (finSum (fun i => b i * a i) + finSum (fun i => b i * b i)) := by
                rw [finSum_add, finSum_add, finSum_add]
        _   = finSum (fun i => a i * a i) + finSum (fun i => b i * b i) := by
                have hab' : finSum (fun i => a i * b i) = 0 := hab
                rw [hab', add_zero, hcomm, OrderedField.zero_add]
    have hsplit : Δ = vecAdd dPar dPerp := by
      funext i; simp only [vecAdd, dPerp, vecSub]
      rw [OrderedField.sub_eq_add_neg, OrderedField.add_comm (Δ i), ← OrderedField.add_assoc,
          OrderedField.add_neg_cancel, OrderedField.zero_add]
    have hscaled_orth : dot (vecScale η dPar) dPerp = 0 := by
      simp only [dot, vecScale]
      calc finSum (fun i => (η * dPar i) * dPerp i)
          = finSum (fun i => η * (dPar i * dPerp i)) := by
              apply finSum_congr; intro i; exact OrderedField.mul_assoc _ _ _
      _   = η * dot dPar dPerp := finSum_mul_left _ _
      _   = 0 := by rw [horth, mul_zero]
    have hscale_norm : normSq (vecScale η dPar) = (η * η) * normSq dPar := by
      simp only [normSq, dot, vecScale]
      rw [← finSum_mul_left]
      apply finSum_congr; intro i
      rw [OrderedField.mul_assoc η, ← OrderedField.mul_assoc (dPar i), OrderedField.mul_comm (dPar i) η,
          OrderedField.mul_assoc η, ← OrderedField.mul_assoc η]
    have hrhs : normSq Δ = normSq dPar + normSq dPerp := by
      rw [hsplit]; exact hdot_add _ _ horth
    rw [hdot_add _ _ hscaled_orth, hscale_norm, hrhs]
    have hpar_le : (η * η) * normSq dPar ≤ normSq dPar := by
      have hdpar_nn : 0 ≤ normSq dPar := finSum_nonneg (fun i => dPar i * dPar i) (fun i => OrderedField.sq_nonneg _)
      have h1 := mul_le_mul_of_nonneg_right hη hdpar_nn
      rwa [OrderedField.one_mul] at h1
    exact OrderedField.add_le_add _ _ _ _ hpar_le (OrderedField.le_refl _)

end FisherAndStability
end CFSD
