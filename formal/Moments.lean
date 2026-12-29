import Std

/- Conditional minimax comparison. u and v stand for the reciprocals
   of the two nonzero counts. y and z stand for conditional variances.
   The common factor (a_k*(1-k/n))^2 has been omitted. -/
namespace ScoreEnvelope
open Lean.Grind Std OrderedRing
variable {F : Type} [Field F] [LE F] [LT F] [LawfulOrderLT F]
   [IsLinearOrder F] [OrderedRing F]

def upper {R : Type} [Field R] (p u v b : R) : R :=
  b^2 + u*(1-((1-p)*b)^2) + v*(1-(-p*b)^2)

def EnvelopeClaim (R : Type) [Field R] [LE R] : Prop :=
  ∀ p u v x b y z : R, 0 ≤ p → p ≤ 1 →
    0 ≤ u → u ≤ 1 → 0 ≤ v → v ≤ 1 → x^2 ≤ b^2 →
    ((1-p)*x)^2 + y ≤ 1 → (-p*x)^2 + z ≤ 1 →
    ((1-p)*x - (-p*x))^2 + u*y + v*z ≤ upper p u v b

omit [LawfulOrderLT F] in
private theorem plus {x y : F} (a : 0 ≤ x) (b : 0 ≤ y) : 0 ≤ x+y := by
  simpa only [Semiring.add_zero] using OrderedAdd.add_le_add a b

theorem envelope : EnvelopeClaim F := by
  intro p u v x b y z hp hq hu hur hv hvr hx hy hz
  have h₁ := mul_nonneg (OrderedAdd.sub_nonneg_iff.mpr hur)
      (sq_nonneg (a := 1-p))
  have h₂ := mul_nonneg (OrderedAdd.sub_nonneg_iff.mpr hvr)
      (sq_nonneg (a := p))
  have h₃ := mul_nonneg hp (OrderedAdd.sub_nonneg_iff.mpr hq)
  have coef := plus (plus h₁ h₂) (plus h₃ h₃)
  have h₄ := mul_nonneg (OrderedAdd.sub_nonneg_iff.mpr hx) coef
  have h₅ := mul_nonneg hu (OrderedAdd.sub_nonneg_iff.mpr hy)
  have h₆ := mul_nonneg hv (OrderedAdd.sub_nonneg_iff.mpr hz)
  apply OrderedAdd.sub_nonneg_iff.mp
  refine le_trans (plus h₄ (plus h₅ h₆)) (le_of_eq ?_)
  unfold upper
  grind only

omit [LawfulOrderLT F] in
/-- The two sign probabilities are (1+mu)/2 and (1-mu)/2.
    Write the moments after multiplying by 2. -/
theorem attained (mu : F) (lo : -1 ≤ mu) (hi : mu ≤ 1) :
    0 ≤ 1+mu ∧ 0 ≤ 1-mu ∧
    (1+mu)+(1-mu)=2 ∧
    (1+mu)*1+(1-mu)*(-1)=2*mu ∧
    (1+mu)*(1-mu)^2+(1-mu)*(-1-mu)^2=2*(1-mu^2) := by
  have a := OrderedAdd.sub_nonneg_iff.mpr lo
  have he : 1+mu = mu - (-1) := by grind only
  exact ⟨he.symm ▸ a, OrderedAdd.sub_nonneg_iff.mpr hi, by grind only,
    by grind only, by grind only⟩

#print axioms envelope
#print axioms attained
end ScoreEnvelope
