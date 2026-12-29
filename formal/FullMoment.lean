/- Append after Centered and Moments. The hypotheses on each conditional
   expectation are only its quadratic identities and its first two moments. -/
namespace MaxRL
namespace Cost
open Lean.Grind Std OrderedRing
attribute [local instance] Semiring.natCast

variable {F : Type} [Field F]

def second (n : Nat) (p : F) (a : Nat → F) (y z : QuadraticLaw F) : F :=
  group p y.toLaw z.toLaw n (fun k s t => (centered n a k s t)^2)

def price (n : Nat) (p m : F) (a : Nat → F) : F :=
  bin p n (fun k => (a k)^2 * (1-(k : F)/(n : F))^2 *
    ScoreEnvelope.upper p (k : F)⁻¹ ((n : F)-(k : F))⁻¹ m⁻¹)

def legal [LE F] (p : F) (y z : QuadraticLaw F) : Prop :=
  p*y.mean + (1-p)*z.mean = 0 ∧
  0 ≤ y.variance ∧ 0 ≤ z.variance ∧
  y.mean^2 + y.variance ≤ 1 ∧ z.mean^2 + z.variance ≤ 1

/-- A genuine two-atom conditional law, including degenerate endpoint cases. -/
def onSigns [LE F] (y : QuadraticLaw F) : Prop :=
  ∃ u v : F, 0 ≤ u ∧ 0 ≤ v ∧ u+v=1 ∧
    ∀ f, y.avg f = u*f 1 + v*f (-1)

def FullClaim (R : Type) [Field R] [LE R] [LT R] : Prop :=
  ∀ (n : Nat) (p m : R) (a : Nat → R),
    n ≠ 0 → a 0 = 0 → 0 < p → p < 1 →
    p ≤ m → 1-p ≤ m → (m=p ∨ m=1-p) →
    (∀ y z, legal p y z → second n p a y z ≤ price n p m a) ∧
    ∃ y z, legal p y z ∧ onSigns y ∧ onSigns z ∧
      second n p a y z = price n p m a

private def signs [IsCharP F 0] (w : F) : QuadraticLaw F :=
  { avg := fun f => ((1+w)*f 1 + (1-w)*f (-1))/2
    mean := w
    variance := 1-w^2
    affine := by
      intro u v
      have hn : (2 : F) ≠ 0 := by
        rw [Semiring.ofNat_eq_natCast]
        exact Field.natCast_ne_zero (by decide)
      rw [Field.div_eq_mul_inv]
      have h := Field.mul_inv_cancel hn
      grind only
    quadratic := by
      intro u v c
      have hn : (2 : F) ≠ 0 := by
        rw [Semiring.ofNat_eq_natCast]
        exact Field.natCast_ne_zero (by decide)
      rw [Field.div_eq_mul_inv]
      have h := Field.mul_inv_cancel hn
      grind only }

variable [LE F] [LT F] [LawfulOrderLT F] [IsLinearOrder F] [OrderedRing F]

omit [LawfulOrderLT F] in
private theorem nonnegSub {x y : F} (h : y ≤ x) : 0 ≤ x-y :=
  OrderedAdd.sub_nonneg_iff.mpr h

private theorem prob [IsCharP F 0] (w : F) (h : w^2 ≤ 1) :
    onSigns (signs w) := by
  have hn : (0 : F) < 2 := by have := zero_lt_one (R := F); grind only
  have hi : 0 ≤ (2 : F)⁻¹ := Field.IsOrdered.inv_nonneg_iff.mpr (le_of_lt hn)
  have h₁ : -1 ≤ w := by
    rcases le_total (a := -1) (b := w) with hx | hx
    · exact hx
    have k := mul_nonneg (nonnegSub hx) (nonnegSub hx)
    grind only
  have h₂ : w ≤ 1 := by
    rcases le_total (a := w) (b := 1) with hx | hx
    · exact hx
    have k := mul_nonneg (nonnegSub hx) (nonnegSub hx)
    grind only
  obtain ⟨l,r,_⟩ := ScoreEnvelope.attained w h₁ h₂
  refine ⟨(1+w)*2⁻¹,(1-w)*2⁻¹,mul_nonneg l hi,mul_nonneg r hi,?_,?_⟩
  · have e := Field.mul_inv_cancel (Preorder.ne_of_gt hn)
    grind only
  · intro f
    change ((1+w)*f 1+(1-w)*f (-1))/2 = _
    rw [Field.div_eq_mul_inv]
    grind only

private theorem reciprocals (j : Nat) : 0 ≤ (j : F)⁻¹ ∧ (j : F)⁻¹ ≤ 1 := by
  refine ⟨Field.IsOrdered.inv_nonneg_iff.mpr natCast_nonneg,?_⟩
  cases j with
  | zero => simp only [Semiring.natCast_zero, Field.inv_zero, zero_le_one]
  | succ j =>
    have hp : 0 < (↑(j+1) : F) := pos_natCast_of_pos _ (by omega)
    have hlo : (1 : F) ≤ ↑(j+1) := by
      simpa only [Semiring.natCast_one] using natCast_le_natCast_of_le (R := F) 1 (j+1) (by omega)
    apply (Field.IsOrdered.mul_le_mul_iff_of_pos_left hp).mp
    rw [Field.mul_inv_cancel (Preorder.ne_of_gt hp), Semiring.mul_one]
    exact hlo

private theorem mono (p : F) (hp : 0 ≤ p) (hq : p ≤ 1) (n : Nat)
    (a b : Nat → F) (h : ∀ k, k ≤ n → a k ≤ b k) : bin p n a ≤ bin p n b := by
  induction n generalizing a b with
  | zero => exact h 0 (Nat.le_refl _)
  | succ n ih =>
    rw [bin,bin]
    exact OrderedAdd.add_le_add
      (mul_le_mul_of_nonneg_left (ih a b (fun k hk => h k (by omega))) (nonnegSub hq))
      (mul_le_mul_of_nonneg_left
        (ih (fun k => a (k+1)) (fun k => b (k+1)) (fun k hk => h (k+1) (by omega))) hp)

private theorem below (x m : F) (hx : 0 ≤ x) (h : x ≤ m) (hm : 0 < m) :
    (x*m⁻¹)^2 ≤ 1 := by
  have a : 0 ≤ m⁻¹ := Field.IsOrdered.inv_nonneg_iff.mpr (le_of_lt hm)
  have c := mul_le_mul_of_nonneg_right h a
  rw [Field.mul_inv_cancel (Preorder.ne_of_gt hm)] at c
  have u := mul_nonneg hx a
  rw [Semiring.pow_two]
  exact le_trans (mul_le_mul_of_nonneg_left c u) (by rw [Semiring.mul_one]; exact c)

theorem full_moment (R : Type) [Field R] [LE R] [LT R] [LawfulOrderLT R]
    [IsLinearOrder R] [OrderedRing R] [IsCharP R 0] : FullClaim R := by
  intro n p m a hn h0 hp hq hl hr hd
  have hm := lt_of_lt_of_le hp hl
  have inv := Field.mul_inv_cancel (Preorder.ne_of_gt hm)
  constructor
  · intro y z h
    obtain ⟨mean,y0,z0,y2,z2⟩ := h
    let x := y.mean-z.mean
    have ye : y.mean = (1-p)*x := by unfold x; grind only
    have ze : z.mean = -p*x := by unfold x; grind only
    have yr : y.mean^2 ≤ 1 := by grind only
    have zr : z.mean^2 ≤ 1 := by grind only
    have q : (m*x)^2 ≤ 1 := by
      rcases hd with e | e
      · have r : (m*x)^2 = z.mean^2 := by rw [ze,e]; grind only
        rw [r]; exact zr
      · rw [e,← ye]; exact yr
    have bound := mul_le_mul_of_nonneg_right q (sq_nonneg (a := m⁻¹))
    have eq : (m*x)^2*(m⁻¹)^2 = x^2 := by
      calc
        _ = (m*m⁻¹)^2*x^2 := by grind only
        _ = x^2 := by rw [inv]; grind only
    rw [eq,Semiring.one_mul] at bound
    unfold second price
    rw [conditional_second R n p y z a hn h0]
    apply mono p (le_of_lt hp) (le_of_lt hq)
    intro k hk
    have r : (n : R) - (k : R) = ((n-k : Nat) : R) := by
      have e : (n : R) = ((n-k : Nat) : R) + (k : R) := by
        rw [← Semiring.natCast_add, Nat.sub_add_cancel hk]
      grind only
    obtain ⟨u,u'⟩ := reciprocals (F := R) k
    obtain ⟨v,v'⟩ := reciprocals (F := R) (n-k)
    rw [← r] at v v'
    rw [ye] at y2
    rw [ze] at z2
    have e := ScoreEnvelope.envelope p _ _ x m⁻¹ y.variance z.variance
      (le_of_lt hp) (le_of_lt hq) u u' v v' bound y2 z2
    apply mul_le_mul_of_nonneg_left _ (mul_nonneg sq_nonneg sq_nonneg)
    rw [ye,ze,Field.div_eq_mul_inv,Field.div_eq_mul_inv,
        CommSemiring.mul_comm y.variance, CommSemiring.mul_comm z.variance]
    exact e
  · have y := below (1-p) m (nonnegSub (le_of_lt hq)) hr hm
    have z : (-p*m⁻¹)^2 ≤ 1 := by
      have h : (-p*m⁻¹)^2 = (p*m⁻¹)^2 := by grind only
      rw [h]
      exact below p m (le_of_lt hp) hl hm
    refine ⟨signs ((1-p)*m⁻¹),signs (-p*m⁻¹),?_,prob _ y,prob _ z,?_⟩
    · unfold legal
      dsimp only [signs]
      refine ⟨by grind only, nonnegSub y, nonnegSub z, ?_, ?_⟩ <;> apply le_of_eq <;> grind only
    · unfold second price
      rw [conditional_second R n p _ _ a hn h0]
      apply congrArg (bin p n)
      funext k
      dsimp only [signs, ScoreEnvelope.upper]
      rw [Field.div_eq_mul_inv (1-((1-p)*m⁻¹)^2),Field.div_eq_mul_inv (1-(-p*m⁻¹)^2)]
      have e : (1-p)*m⁻¹ - -p*m⁻¹ = m⁻¹ := by grind only
      rw [e,CommSemiring.mul_comm (1-((1-p)*m⁻¹)^2), CommSemiring.mul_comm (1-(-p*m⁻¹)^2)]

#print axioms full_moment
end Cost
end MaxRL
