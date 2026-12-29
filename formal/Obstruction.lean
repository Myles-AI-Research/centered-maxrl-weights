import Std

/- A one-point moment constraint excludes nine trials. Coefficients of the
   two linear forms are deliberately separate from the certificate. Multiply
   P(1/10) by 10^8. Multiply M_a(1/6) by 6^9 * 81 * 25 = 20407334400.
   The latter uses a success score of 1 and failure scores +1, -1
   with probabilities 2/5, 3/5. Their mean is -1/5 and variance is 24/25. -/
namespace Nine
open Lean.Grind Std OrderedRing
variable {F : Type} [Field F] [LE F] [LT F] [LawfulOrderLT F]
  [IsLinearOrder F] [OrderedRing F]

def Claim (R : Type) [Field R] [LT R] [LE R] : Prop :=
  ∀ a b c d e f g h : R,
    8775000000*a^2 + 5433750000*b^2 + 1890000000*c^2 +
    401625000*d^2 + 52920000*e^2 + 4158000*f^2 + 172800*g^2 +
    2700*h^2 ≤ 40814668800 →
    38263752*a + 14880348*b + 3306744*c + 459270*d +
    40824*e + 2268*f + 72*g + h < 95000000

private theorem bound (x w b t : F) (hw : 0 < w) (ht : b^2 ≤ w*t) :
    2*b*x ≤ w*x^2+t := by
  have h₁ := sq_nonneg (a := w*x-b)
  have h₂ := OrderedAdd.sub_nonneg_iff.mpr ht
  have eq : w*(w*x^2+t) - w*(2*b*x) = (w*x-b)^2 + (w*t-b^2) := by grind only
  apply (Field.IsOrdered.mul_le_mul_iff_of_pos_left hw).mp
  apply OrderedAdd.sub_nonneg_iff.mp
  rw [eq]
  simpa only [Semiring.add_zero] using OrderedAdd.add_le_add h₁ h₂

theorem noNine : Claim F := by
  intro a b c d e f g h cap
  have h1 := bound a 877500000000000000 1561722364925337600 2779462619412480000
    (by grind) (by grind)
  have h2 := bound b 543375000000000000 607336475248742400 678829571481600000
    (by grind) (by grind)
  have h3 := bound c 189000000000000000 134963661166387200 96379758904320000
    (by grind) (by grind)
  have h4 := bound d 40162500000000000 18744952939776000 8750664990720000
    (by grind) (by grind)
  have h5 := bound e 5292000000000000 1666218039091200 530590694400000
    (by grind) (by grind)
  have h6 := bound f 415800000000000 92567668838400 24488801280000
    (by grind) (by grind)
  have h7 := bound g 17280000000000 2938656153600 8162933760000
    (by grind) (by grind)
  have h8 := bound h 270000000000 40814668800 8162933760000
    (by grind) (by grind)
  grind

#print axioms noNine
end Nine
