import Std

/- A direct calculation from the eight-response experiment. Units are
   1/100 for weights, 1/800 for the update, and 1/10^8 for probabilities.
   The two logit scores are 9/10 and -1/10. On a mixed group
   the difference of the two means is (8-k)/8. -/
namespace Reversal
def paths (k : Nat) : Nat :=
  [1,8,28,56,70,56,28,8,1][k]! * 9^(8-k)
def weight (w k : Nat) : Int := if k == 0 then 0 else if k == 1 then w else 100
def update (w k : Nat) : Int := weight w k * (8 - (k : Int))
def total (f : Nat → Int) : Int :=
  ((List.range 9).map (fun k => (paths k : Int) * f k)).sum
def sqError (w : Nat) := total (fun k => (update w k - 720)^2)
def mean (w : Nat) := total (update w)
def MseClaim : Prop :=
  total (fun _ => 1) = 100000000 ∧
  mean 100 = 37562623200 ∧ mean 189 = 61400940696 ∧
  mean 100 < mean 189 ∧ mean 189 < 720 * 100000000 ∧
  sqError 100 = 22759921152000 ∧ sqError 189 = 36657660252168 ∧
  sqError 100 < sqError 189
theorem exactReversal : MseClaim := by unfold MseClaim; decide +kernel
#print axioms exactReversal

open Lean.Grind Std
section
variable {F : Type} [CommRing F] [LE F] [LT F] [LawfulOrderLT F]
  [IsLinearOrder F] [OrderedRing F]
def bern (w p q : F) : F :=
  7*w*p*q^6 + 100*(21*p^2*q^5 + 35*p^3*q^4 + 35*p^4*q^3 +
    21*p^5*q^2 + 7*p^6*q + p^7)
def BiasClaim (R : Type) [CommRing R] [LE R] [LT R] [LawfulOrderLT R]
    [IsLinearOrder R] [OrderedRing R] : Prop :=
  ∀ q : R, 0 ≤ q → 10*q ≤ 9 →
    -147209157 ≤ 10000000*(bern 189 (1-q) q - 100) ∧
    10000000*(bern 189 (1-q) q - 100) ≤ 147209157 ∧
    (10*q = 9 →
      10000000*(bern 189 (1-q) q - 100) = -147209157 ∧
      10000000*(bern 100 (1-q) q - 100) = -478296900)
open OrderedRing
private theorem powNN {x : F} (hx : 0 ≤ x) (i : Nat) : 0 ≤ x^i := by
  induction i with
  | zero => rw [Semiring.pow_zero]; exact zero_le_one
  | succ i ih => rw [Semiring.pow_succ]; exact mul_nonneg ih hx

theorem weightedAM (x t : F) (hx : 0 ≤ x) (ht : 0 ≤ t) :
    7*t*x^6 - 6*x^7 ≤ t^7 := by
  let c := t^5+2*x*t^4+3*x^2*t^3+4*x^3*t^2+5*x^4*t+6*x^5
  have hc : 0 ≤ c := by
    have a := powNN ht 5
    have b := mul_nonneg hx (powNN ht 4)
    have d := mul_nonneg (powNN hx 2) (powNN ht 3)
    have e := mul_nonneg (powNN hx 3) (powNN ht 2)
    have f := mul_nonneg (powNN hx 4) ht
    have g := powNN hx 5
    unfold c; grind
  have hp := OrderedRing.mul_nonneg (OrderedRing.sq_nonneg (a := t-x)) hc
  have he : t^7 - (7*t*x^6 - 6*x^7) = (t-x)^2 * c := by unfold c; grind
  grind

theorem uniformReversal : BiasClaim F := by
  intro q hq hb
  have he : bern 189 (1-q) q - 100 = q^6 * (623 - 723*q) := by unfold bern; grind
  have hf : bern 100 (1-q) q - 100 = -100*q^7 := by unfold bern; grind
  have h6 : (10*q)^6 ≤ 9^6 := by
    have h := OrderedRing.mul_nonneg (a := 9-10*q) (b := 9+10*q) (by grind) (by grind)
    have h2 : (10*q)^2 ≤ 81 := by grind
    have ht : 0 ≤ 10*q := by grind
    have hsq := powNN ht 2
    have h4 := powNN ht 4
    have h3 := OrderedRing.mul_nonneg (a := 81-(10*q)^2)
       (b := 81^2+81*(10*q)^2+(10*q)^4) (by grind) (by grind)
    grind
  have hlow := OrderedRing.mul_nonneg (a := q^6) (b := 6507-7230*q) (powNN hq 6) (by grind)
  have hhigh := weightedAM (5061*q) 3738 (by grind) (by grind)
  constructor
  · grind
  constructor
  · grind
  · intro h
    have h6' : (10*q)^6 = 9^6 := congrArg (fun z : F => z^6) h
    have h7' : (10*q)^7 = 9^7 := congrArg (fun z : F => z^7) h
    rw [he,hf]
    have a : 10000000*(q^6*(623-723*q)) = 6230*(10*q)^6-723*(10*q)^7 := by grind only
    have b : 10000000*(-100*q^7) = -100*(10*q)^7 := by grind only
    rw [a,b,h6',h7']
    grind
#print axioms uniformReversal
end
end Reversal
