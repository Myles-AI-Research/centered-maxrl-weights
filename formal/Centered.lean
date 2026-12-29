import Std

/-!
Count weighting with and without centering.

The sampling model below only uses the affine test property of the conditional
score laws. No bound on their supports is needed for the first moment.
All algebra is over an arbitrary field of characteristic zero. The two-point
obstruction also uses the order. No external numerical solver is involved.
-/

set_option autoImplicit false
namespace MaxRL

open Lean.Grind Std
attribute [local instance] Semiring.natCast

variable {F : Type} [Field F]

/- Independent specification. -/

/-- Expectation of a table after n independent Bernoulli draws. -/
def bin (p : F) : Nat → (Nat → F) → F
  | 0, a => a 0
  | n + 1, a => (1 - p) * bin p n a + p * bin p n (fun k => a (k+1))

/-- A conditional score expectation, specified only on affine tests. -/
structure Law (F : Type) [Field F] where
  avg : (F → F) → F
  mean : F
  affine : ∀ u v : F, avg (fun z => u*z+v) = u*mean+v

/-- A test of the success count and the two score sums, successes first. -/
abbrev Test (F : Type) := Nat → F → F → F

def draw (p : F) (yes no : Law F) (f : Test F) : Test F :=
  fun k s t => (1-p) * no.avg (fun z => f k s (t+z)) +
    p * yes.avg (fun z => f (k+1) (s+z) t)

/-- Start with all three statistics zero. Each draw uses the same laws. -/
def group (p : F) (yes no : Law F) : Nat → Test F → F
  | 0, f => f 0 0 0
  | n + 1, f => group p yes no n (draw p yes no f)

/-- The total score sum is s+t. n is the actual group size. -/
def centered (n : Nat) (a : Nat → F) : Test F :=
  fun k s t => if k = 0 then 0 else a k * (s / (k : F) - (s+t) / (n : F))

def raw (a : Nat → F) : Test F :=
  fun k s _ => if k = 0 then 0 else a k * (s / (k : F))

def point (x : F) : Law F := ⟨fun f => f x, x, fun _ _ => rfl⟩

def CenteredClaim (F : Type) [Field F] : Prop :=
  ∀ (d : Nat) (p : F) (yes no : Law F) (a : Nat → F),
    a 0 = 0 → p*yes.mean + (1-p)*no.mean = 0 →
    group p yes no (d+1) (centered (d+1) a) = yes.mean * bin p d a

def RawClaim (F : Type) [Field F] : Prop :=
  ∀ (n : Nat) (p : F) (yes no : Law F) (a : Nat → F),
    a 0 = 0 → group p yes no n (raw a) = yes.mean * bin p n a

/-- The score S = R-p. The quantity here is the second moment of the update. -/
def LogitClaim (F : Type) [Field F] : Prop :=
  ∀ (d : Nat) (p : F) (a : Nat → F), a 0 = 0 →
    group p (point (1-p)) (point (-p)) (d+1)
      (fun k s t => (centered (d+1) a k s t)^2) =
    (1-p) * bin p d (fun k => (1 - (k : F) / ((d+1 : Nat) : F)) * (a k)^2)

/-- Degree m+1 and group size m+2. Only the lower error constraint at r
and the upper error constraint at x are required. -/
def TwoPointClaim (F : Type) [Field F] [LE F] : Prop :=
  ∀ (m : Nat) (a : Nat → F) (r x δ : F),
    a 0 = 0 → (∀ k, 0 ≤ a k) → 0 ≤ r → r ≤ x → x ≤ 1 →
    1-δ ≤ bin r (m+1) a → bin x (m+1) a ≤ 1+δ →
    x*(1-x)^m * (1-δ) ≤ r*(1-r)^m * (1+δ)

/- Binomial identities. -/

theorem bin_linear (p : F) (n : Nat) (c e : F) (a b : Nat → F) :
    bin p n (fun k => c*a k + e*b k) = c * bin p n a + e * bin p n b := by
  induction n generalizing a b with
  | zero => rfl
  | succ n ih =>
    simp only [bin]
    rw [ih a b, ih (fun k => a (k+1)) (fun k => b (k+1))]
    grind only

theorem bin_scale (p : F) (n : Nat) (c : F) (a : Nat → F) :
    bin p n (fun k => c*a k) = c * bin p n a := by
  simpa only [Semiring.zero_mul, Semiring.add_zero] using bin_linear p n c 0 a a

theorem bin_last (p : F) (n : Nat) (a : Nat → F) :
    bin p (n+1) a = bin p n (fun k => (1-p)*a k + p*a (k+1)) := by
  exact (bin_linear p n (1-p) p a (fun k => a (k+1))).symm

/-- Mark one failed slot in two ways. This is the loss of one trial. -/
theorem mark_failure (p : F) (d : Nat) (a : Nat → F) :
    bin p (d+1) (fun k => (((d+1 : Nat) : F) - (k : F)) * a k) =
    ((d+1 : Nat) : F) * (1-p) * bin p d a := by
  induction d generalizing a with
  | zero =>
    simp only [bin, Semiring.natCast_zero]
    grind only
  | succ d ih =>
    let b : Nat → F := fun k => (1-p)*a k + p*a (k+1)
    calc
      _ = bin p (d+1) (fun k =>
          1 * ((((d+1 : Nat) : F) - (k : F)) * b k) + (1-p)*a k) := by
        rw [bin_last p (d+1)]
        apply congrArg (bin p (d+1))
        funext k
        simp only [b, Semiring.natCast_succ]
        grind only
      _ = 1 * (((d+1 : Nat) : F) * (1-p) * bin p d b) + (1-p)*bin p (d+1) a := by
        rw [bin_linear, ih b]
      _ = _ := by
        have hb : bin p d b = bin p (d+1) a := (bin_last p d a).symm
        rw [hb, Semiring.natCast_succ (d+1)]
        grind only

/- Reduction from samples to counts. -/

def Affine (f : Test F) : Prop :=
  ∀ k, ∃ u v c : F, ∀ s t, f k s t = u*s + v*t + c

theorem draw_mean (p : F) (yes no : Law F) (f : Test F) (hf : Affine f)
    (k : Nat) (s t : F) :
    draw p yes no f k s t = (1-p)*f k s (t+no.mean) +
      p*f (k+1) (s+yes.mean) t := by
  obtain ⟨u,v,c,h⟩ := hf k
  obtain ⟨u',v',c',h'⟩ := hf (k+1)
  have left : (fun z => f k s (t+z)) = (fun z => v*z + (u*s+v*t+c)) := by
    funext z
    rw [h]
    grind only
  have right : (fun z => f (k+1) (s+z) t) =
      (fun z => u'*z + (u'*s+v'*t+c')) := by
    funext z
    rw [h']
    grind only
  unfold draw
  rw [left, right, no.affine, yes.affine, h, h']
  grind only

theorem draw_affine (p : F) (yes no : Law F) (f : Test F) (hf : Affine f) :
    Affine (draw p yes no f) := by
  intro k
  obtain ⟨u,v,c,h⟩ := hf k
  obtain ⟨u',v',c',h'⟩ := hf (k+1)
  refine ⟨(1-p)*u+p*u', (1-p)*v+p*v',
    (1-p)*(v*no.mean+c)+p*(u'*yes.mean+c'), ?_⟩
  intro s t
  rw [draw_mean p yes no f hf, h, h']
  grind only

/-- A class of tests may be reduced to counts if it is closed under drawing
one slot and the conditional expectations act by evaluating at the means. -/
theorem reduce_group (p : F) (yes no : Law F) (A : Test F → Prop)
    (stable : ∀ f, A f → A (draw p yes no f))
    (eval : ∀ f, A f → ∀ k s t, draw p yes no f k s t =
      (1-p)*f k s (t+no.mean) + p*f (k+1) (s+yes.mean) t)
    (n : Nat) (f : Test F) (hf : A f) :
    group p yes no n f =
      bin p n (fun k => f k ((k : F)*yes.mean) (((n : F)-(k : F))*no.mean)) := by
  induction n generalizing f with
  | zero =>
    have e : (0 : F) - 0 = 0 := by grind only
    simp only [group, bin, Semiring.natCast_zero, e, Semiring.zero_mul]
  | succ n ih =>
    rw [group, ih _ (stable f hf), bin_last p n]
    apply congrArg (bin p n)
    funext k
    rw [eval f hf]
    simp only [Semiring.natCast_succ]
    grind only

theorem group_affine (p : F) (yes no : Law F) (n : Nat)
    (f : Test F) (hf : Affine f) :
    group p yes no n f =
      bin p n (fun k => f k ((k : F)*yes.mean) (((n : F)-(k : F))*no.mean)) :=
  reduce_group p yes no Affine (draw_affine p yes no) (draw_mean p yes no) n f hf

theorem group_point (p g h : F) (n : Nat) (f : Test F) :
    group p (point g) (point h) n f =
      bin p n (fun k => f k ((k : F)*g) (((n : F)-(k : F))*h)) :=
  reduce_group p (point g) (point h) (fun _ => True) (fun _ _ => trivial)
    (fun _ _ _ _ _ => rfl) n f trivial

theorem centered_affine (n : Nat) (a : Nat → F) : Affine (centered n a) := by
  intro k
  by_cases hk : k = 0
  · refine ⟨0, 0, 0, ?_⟩
    intro s t
    simp only [centered, if_pos hk, Semiring.zero_mul, Semiring.add_zero]
  · refine ⟨a k * ((k : F)⁻¹ - (n : F)⁻¹), -(a k * (n : F)⁻¹), 0, ?_⟩
    intro s t
    simp only [centered, if_neg hk, Field.div_eq_mul_inv]
    grind only

theorem raw_affine (a : Nat → F) : Affine (raw a) := by
  intro k
  by_cases hk : k = 0
  · refine ⟨0, 0, 0, ?_⟩
    intro s t
    simp only [raw, if_pos hk, Semiring.zero_mul, Semiring.add_zero]
  · refine ⟨a k * (k : F)⁻¹, 0, 0, ?_⟩
    intro s t
    simp only [raw, if_neg hk, Field.div_eq_mul_inv]
    grind only

theorem all_success (n : Nat) (a : Nat → F) (s : F) :
    centered n a n s 0 = 0 := by
  unfold centered
  by_cases hn : n = 0
  · rw [if_pos hn]
  · rw [if_neg hn, Semiring.add_zero]
    grind only

theorem all_failure (n : Nat) (a : Nat → F) (t : F) :
    centered n a 0 0 t = 0 := rfl

/- Exact first and second moments. -/

theorem avg_cancel [IsCharP F 0] (k : Nat) (hk : k ≠ 0) (g : F) :
    ((k : F)*g) / (k : F) = g := by
  have hk' : (k : F) ≠ 0 := Field.natCast_ne_zero hk
  rw [Field.div_eq_mul_inv, CommSemiring.mul_comm (k : F) g, Semiring.mul_assoc,
      Field.mul_inv_cancel hk', Semiring.mul_one]

theorem centered_eval [IsCharP F 0] (n : Nat) (hn : n ≠ 0) (a : Nat → F)
    (ha : a 0 = 0) (g h : F) (k : Nat) :
    centered n a k ((k : F)*g) (((n : F)-(k : F))*h) =
      ((g-h)/(n : F)) * (((n : F)-(k : F))*a k) := by
  by_cases hk : k = 0
  · subst k
    rw [ha, Semiring.mul_zero, Semiring.mul_zero]
    rfl
  · have hn' : (n : F) ≠ 0 := Field.natCast_ne_zero hn
    have hc := Field.mul_inv_cancel hn'
    rw [centered, if_neg hk, avg_cancel k hk]
    simp only [Field.div_eq_mul_inv]
    grind only

theorem centered_mean (F : Type) [Field F] [IsCharP F 0] : CenteredClaim F := by
  intro d p yes no a ha hz
  have hn : ((d+1 : Nat) : F) ≠ 0 := Field.natCast_ne_zero (Nat.succ_ne_zero d)
  have rel : (yes.mean-no.mean)*(1-p) = yes.mean := by grind only
  rw [group_affine p yes no (d+1) _ (centered_affine _ a)]
  have he := funext (centered_eval (d+1) (Nat.succ_ne_zero d) a ha yes.mean no.mean)
  rw [he, bin_scale, mark_failure]
  rw [← Semiring.mul_assoc, ← Semiring.mul_assoc, Field.div_mul_cancel hn, rel]

theorem raw_mean (F : Type) [Field F] [IsCharP F 0] : RawClaim F := by
  intro n p yes no a ha
  rw [group_affine p yes no n _ (raw_affine a), ← bin_scale]
  apply congrArg (bin p n)
  funext k
  by_cases hk : k = 0
  · subst k
    rw [ha, Semiring.mul_zero]
    rfl
  · rw [raw, if_neg hk, avg_cancel k hk, CommSemiring.mul_comm]

private theorem square_factor (n k a : F) (hn : n ≠ 0) :
    ((1 / n)*((n-k)*a))^2 =
      (1 / n)*((n-k)*((1-k/n)*a^2)) := by
  have he : (1 / n)*(n-k) = 1-k/n := by
    have h := Field.mul_inv_cancel hn
    simp only [Field.div_eq_mul_inv]
    grind only
  rw [← he]
  simp only [Semiring.pow_two]
  grind only

theorem logit_second (F : Type) [Field F] [IsCharP F 0] : LogitClaim F := by
  intro d p a ha
  have hn : ((d+1 : Nat) : F) ≠ 0 := Field.natCast_ne_zero (Nat.succ_ne_zero d)
  have hdiff : (1-p) - (-p) = 1 := by grind only
  let b : Nat → F := fun k => (1-(k : F)/((d+1 : Nat) : F))*(a k)^2
  rw [group_point]
  have he : (fun k => (centered (d+1) a k ((k : F)*(1-p))
      ((((d+1 : Nat) : F)-(k : F))*(-p)))^2) =
      (fun k : Nat => (1/((d+1 : Nat) : F))*((((d+1 : Nat) : F)-(k : F))*b k)) := by
    funext k
    rw [centered_eval (d+1) (Nat.succ_ne_zero d) a ha (1-p) (-p) k, hdiff]
    exact square_factor _ _ _ hn
  rw [he, bin_scale, mark_failure]
  rw [← Semiring.mul_assoc, ← Semiring.mul_assoc, Field.div_mul_cancel hn,
      Semiring.one_mul]

#print axioms centered_mean
#print axioms raw_mean
#print axioms logit_second
#print axioms all_success
#print axioms all_failure


/- Nonnegative tables. Powers and coefficient comparisons are proved inside
the file so all the statements above and below use the same binomial model. -/

private theorem bin_first (p : F) (m : Nat) (a : Nat → F) :
    bin p (m+1) a = (1-p)*bin p m a + p*bin p m (fun k => a (k+1)) := rfl

section Order

variable [LE F] [LT F] [LawfulOrderLT F] [IsLinearOrder F] [OrderedRing F]

open OrderedRing

private theorem power_nonneg {x : F} (hx : 0 ≤ x) (m : Nat) : 0 ≤ x^m := by
  induction m with
  | zero =>
    rw [Semiring.pow_zero]
    exact zero_le_one
  | succ m ih =>
    rw [Semiring.pow_succ]
    exact mul_nonneg ih hx

theorem bin_nonneg {p : F} (hp : 0 ≤ p) (hq : p ≤ 1)
    (m : Nat) (a : Nat → F) (ha : ∀ k, 0 ≤ a k) :
    0 ≤ bin p m a := by
  induction m generalizing a with
  | zero => exact ha 0
  | succ m ih =>
    have left := mul_nonneg (OrderedAdd.sub_nonneg_iff.mpr hq) (ih a ha)
    have right := mul_nonneg hp (ih (fun k => a (k+1)) (fun k => ha (k+1)))
    simpa only [bin, Semiring.add_zero] using OrderedAdd.add_le_add left right


/-- Compare all terms by the likelihood ratio of zero successes. -/
theorem bin_tilt (r x : F) (hr : 0 ≤ r) (hrx : r ≤ x) (hx : x ≤ 1)
    (m : Nat) (a : Nat → F) (ha : ∀ k, 0 ≤ a k) :
    (1-x)^m * bin r m a ≤ (1-r)^m * bin x m a := by
  have hq := OrderedAdd.sub_nonneg_iff.mpr hx
  have hu := OrderedAdd.sub_nonneg_iff.mpr (le_trans hrx hx)
  have hp := le_trans hr hrx
  induction m generalizing a with
  | zero =>
    simp only [bin, Semiring.pow_zero, le_refl]
  | succ m ih =>
    let b : Nat → F := fun k => a (k+1)
    have hb : ∀ k, 0 ≤ b k := fun k => ha (k+1)
    have hcoef : (1-x)*r ≤ (1-r)*x := by
      have h := OrderedAdd.add_le_left hrx (-(r*x))
      have l : (1-x)*r = r + -(r*x) := by grind only
      have u : (1-r)*x = x + -(r*x) := by grind only
      rw [l,u]
      exact h
    have low := mul_le_mul_of_nonneg_left (ih a ha) (mul_nonneg hq hu)
    have high := le_trans
      (mul_le_mul_of_nonneg_left (ih b hb) (mul_nonneg hq hr))
      (mul_le_mul_of_nonneg_right hcoef
        (mul_nonneg (power_nonneg hu m) (bin_nonneg hp hx m b hb)))
    calc
      _ = ((1-x)*(1-r))*((1-x)^m*bin r m a) +
          ((1-x)*r)*((1-x)^m*bin r m b) := by
        rw [bin_first r m, Semiring.pow_succ]
        unfold b
        grind only
      _ ≤ ((1-x)*(1-r))*((1-r)^m*bin x m a) +
          ((1-r)*x)*((1-r)^m*bin x m b) := OrderedAdd.add_le_add low high
      _ = _ := by
        rw [bin_first x m, Semiring.pow_succ]
        unfold b
        grind only

/-- A zero first entry improves the comparison to the likelihood ratio of
one success. There is no upper bound on the other entries. -/
theorem one_hit_ratio (r x : F) (hr : 0 ≤ r) (hrx : r ≤ x) (hx : x ≤ 1)
    (m : Nat) (a : Nat → F) (h0 : a 0 = 0) (ha : ∀ k, 0 ≤ a k) :
    x*(1-x)^m * bin r (m+1) a ≤ r*(1-r)^m * bin x (m+1) a := by
  have hq := OrderedAdd.sub_nonneg_iff.mpr hx
  have hu := OrderedAdd.sub_nonneg_iff.mpr (le_trans hrx hx)
  have hp := le_trans hr hrx
  induction m with
  | zero =>
    simp only [bin, Semiring.pow_zero, h0, Semiring.mul_zero, Semiring.mul_one]
    grind only
  | succ m ih =>
    let b : Nat → F := fun k => a (k+1)
    have hb : ∀ k, 0 ≤ b k := fun k => ha (k+1)
    have low := mul_le_mul_of_nonneg_left ih (mul_nonneg hq hu)
    have high := mul_le_mul_of_nonneg_left (bin_tilt r x hr hrx hx (m+1) b hb)
      (mul_nonneg hp hr)
    calc
      _ = ((1-x)*(1-r))*(x*(1-x)^m*bin r (m+1) a) +
          (x*r)*((1-x)^(m+1)*bin r (m+1) b) := by
        rw [bin_first r (m+1), Semiring.pow_succ]
        unfold b
        grind only
      _ ≤ ((1-x)*(1-r))*(r*(1-r)^m*bin x (m+1) a) +
          (x*r)*((1-r)^(m+1)*bin x (m+1) b) := OrderedAdd.add_le_add low high
      _ = _ := by
        rw [bin_first x (m+1), Semiring.pow_succ]
        unfold b
        grind only

theorem two_point (F : Type) [Field F] [LE F] [LT F]
    [LawfulOrderLT F] [IsLinearOrder F] [OrderedRing F] : TwoPointClaim F := by
  intro m a r x δ h0 ha hr hrx hx at_r at_x
  have hq := OrderedAdd.sub_nonneg_iff.mpr hx
  have hu := OrderedAdd.sub_nonneg_iff.mpr (le_trans hrx hx)
  have hp := le_trans hr hrx
  exact le_trans (mul_le_mul_of_nonneg_left at_r (mul_nonneg hp (power_nonneg hq m)))
    (le_trans (one_hit_ratio r x hr hrx hx m a h0 ha)
      (mul_le_mul_of_nonneg_left at_x (mul_nonneg hr (power_nonneg hu m))))

#print axioms two_point

end Order

/-- A nondegenerate instance for the two negative tests. -/
theorem count_witness :
    group (1/2 : Rat) (point (1/2)) (point (-(1/2))) 2
      (centered 2 (fun k => if k = 0 then 0 else 1)) =
    (1/2 : Rat) * bin (1/2) 1 (fun k => if k = 0 then 0 else 1) := by
  decide +kernel

#print axioms count_witness



/- Sparse probabilities and an explicit comparator. -/

theorem bin_constant (p c : F) (n : Nat) :
    bin p n (fun _ => c) = c := by
  induction n with
  | zero => rfl
  | succ n ih =>
    rw [bin, ih]
    grind only

def unitTable (F : Type) [Field F] : Nat → F :=
  fun k => if k = 0 then 0 else 1

theorem unit_response (p : F) (d : Nat) :
    bin p d (unitTable F) = 1-(1-p)^d := by
  induction d with
  | zero =>
    change (0 : F) = _
    rw [Semiring.pow_zero]
    grind only
  | succ d ih =>
    have hs : (fun k => unitTable F (k+1)) = (fun _ : Nat => (1 : F)) := by
      funext k
      exact if_neg (Nat.succ_ne_zero k)
    rw [bin, ih, hs, bin_constant, Semiring.pow_succ]
    grind only

section Sparse

variable [LE F] [LT F] [LawfulOrderLT F] [IsLinearOrder F] [OrderedRing F]

open OrderedRing

private theorem power_at_most_one {q : F} (h : 0 ≤ q) (hq : q ≤ 1) (m : Nat) :
    q^m ≤ 1 := by
  induction m with
  | zero =>
    rw [Semiring.pow_zero]
    exact le_refl _
  | succ m ih =>
    rw [Semiring.pow_succ]
    have b := mul_le_mul_of_nonneg_right ih h
    rw [Semiring.one_mul] at b
    exact le_trans b hq

theorem bernoulli_lower (x : F) (hx : x ≤ 1) (m : Nat) :
    1-(m : F)*x ≤ (1-x)^m := by
  induction m with
  | zero =>
    rw [Semiring.natCast_zero, Semiring.pow_zero]
    grind only
  | succ m ih =>
    rw [Semiring.natCast_succ, Semiring.pow_succ]
    refine le_trans ?_ (mul_le_mul_of_nonneg_right ih (OrderedAdd.sub_nonneg_iff.mpr hx))
    apply OrderedAdd.sub_nonneg_iff.mp
    have e : (1-(m : F)*x)*(1-x) - (1-((m : F)+1)*x) = (m : F)*x^2 := by
      grind only
    rw [e]
    exact mul_nonneg natCast_nonneg sq_nonneg

private theorem sparse_scale (m : Nat) (x : F) (hx : 0 ≤ x) (hx1 : x ≤ 1)
    (hscale : 2*((m+1 : Nat) : F)*x = 1) :
    1 ≤ (4*((m+1 : Nat) : F)) * (x*(1-x)^m) := by
  have low := bernoulli_lower x hx1 m
  have b : 1 ≤ (1-(m : F)*x)+(1-(m : F)*x) := by
    have e : (1-(m : F)*x)+(1-(m : F)*x) = 1+(x+x) := by
      rw [Semiring.natCast_succ] at hscale
      grind only
    rw [e]
    have h := OrderedAdd.add_le_add hx hx
    rw [Semiring.add_zero] at h
    simpa only [Semiring.add_zero] using OrderedAdd.add_le_right (1 : F) h
  have e : (4*((m+1 : Nat) : F)) * (x*(1-x)^m) =
      (1-x)^m+(1-x)^m := by
    have h : 4*((m+1 : Nat) : F)*x = 2 := by grind only
    rw [← Semiring.mul_assoc, h]
    grind only
  rw [e]
  exact le_trans b (OrderedAdd.add_le_add low low)

/-- If the interval starts at r with 2 d r ≤ 1 and d=m+1, the improvement
over error one cannot exceed 8 d r. The interval excludes p=1. -/
theorem sparse_error (m : Nat) (a : Nat → F) (r δ : F)
    (h0 : a 0 = 0) (ha : ∀ k, 0 ≤ a k) (hr : 0 ≤ r)
    (small : 2*((m+1 : Nat) : F)*r ≤ 1)
    (lower : 1-δ ≤ bin r (m+1) a)
    (upper : ∀ x : F, r ≤ x → x < 1 → bin x (m+1) a ≤ 1+δ) :
    1-δ ≤ 8*((m+1 : Nat) : F)*r := by
  let d : F := ((m+1 : Nat) : F)
  let x : F := (2*d)⁻¹
  have hd : 1 ≤ d := by
    have h : (1 : Nat) ≤ m+1 := by omega
    simpa only [Semiring.natCast_one] using natCast_le_natCast_of_le (R := F) _ _ h
  have hp : (1 : F) < 2*d := by
    have h := zero_lt_one (R := F)
    grind only
  have hp' : (0 : F) < 2*d := lt_trans zero_lt_one hp
  have scale : 2*d*x = 1 := Field.mul_inv_cancel (Preorder.ne_of_gt hp')
  have hrx : r ≤ x := by
    apply (Field.IsOrdered.mul_le_mul_iff_of_pos_left hp').mp
    rw [scale]
    exact small
  have hx : x < 1 := by
    apply (Field.IsOrdered.mul_lt_mul_iff_of_pos_left hp').mp
    rw [scale, Semiring.mul_one]
    exact hp
  have hx1 := le_of_lt hx
  have hr1 := le_trans hrx hx1
  have obs := two_point F m a r x δ h0 ha hr hrx hx1 lower (upper x hrx hx)
  have amp : 0 ≤ 4*d := by
    have h := zero_lt_one (R := F)
    grind only
  have hmul : 0 ≤ 8*d*r := mul_nonneg (by grind only) hr
  rcases le_total (a := (1 : F)) (b := δ) with hδ | hδ
  · exact le_trans (show 1-δ ≤ 0 by grind only) hmul
  have q0 := OrderedAdd.sub_nonneg_iff.mpr hr1
  have q1 : 1-r ≤ 1 := by grind only
  have cap : r*(1-r)^m*(1+δ) ≤ r*2 := by
    have h : 1+δ ≤ 2 := by grind only
    have u := mul_le_mul_of_nonneg_left (power_at_most_one q0 q1 m) hr
    rw [Semiring.mul_one] at u
    exact le_trans (mul_le_mul_of_nonneg_left h (mul_nonneg hr (power_nonneg q0 m)))
      (mul_le_mul_of_nonneg_right u (by have := zero_lt_one (R := F); grind only))
  have b := sparse_scale m x (le_trans hr hrx) hx1 scale
  have l := mul_le_mul_of_nonneg_right b (OrderedAdd.sub_nonneg_iff.mpr hδ)
  rw [Semiring.one_mul, Semiring.mul_assoc] at l
  have h := le_trans l (mul_le_mul_of_nonneg_left (le_trans obs cap) amp)
  have e : (4*d)*(r*2) = 8*d*r := by grind only
  rw [e] at h
  exact h

end Sparse

#print axioms unit_response
#print axioms sparse_error

/- Arbitrary conditional score variances. -/

/-- The additional test property required for a second moment. -/
structure QuadraticLaw (F : Type) [Field F] extends Law F where
  variance : F
  quadratic : ∀ u v c : F,
    avg (fun z => u*z^2 + v*z + c) = u*(mean^2+variance) + v*mean + c

/-- The factors containing a zero denominator at either endpoint are
multiplied by zero. In this field interface inv(0)=0. -/
def ConditionalClaim (F : Type) [Field F] : Prop :=
  ∀ (n : Nat) (p : F) (yes no : QuadraticLaw F) (a : Nat → F),
    n ≠ 0 → a 0 = 0 →
    group p yes.toLaw no.toLaw n (fun k s t => (centered n a k s t)^2) =
      bin p n (fun k => (a k)^2 * (1-(k : F)/(n : F))^2 *
        ((yes.mean-no.mean)^2 + yes.variance/(k : F) +
         no.variance/((n : F)-(k : F))))

/-- A row is evaluated at the means of the two sums and their variances. -/
abbrev Row (F : Type) := F → F → F → F → F

private def Quadratic (f : Row F) : Prop :=
  ∃ a b c d e h : F, ∀ s t v w,
    f s t v w = a*(s^2+v) + b*(t^2+w) + c*s*t + d*s + e*t + h

private theorem translate_row (f : Row F) (hf : Quadratic f)
    (g h u z : F) :
    Quadratic (fun s t v w => f (s+g) (t+h) (v+u) (w+z)) := by
  obtain ⟨a,b,c,d,e,l,hw⟩ := hf
  refine ⟨a,b,c,d+2*a*g+c*h,e+2*b*h+c*g,
    a*(g^2+u)+b*(h^2+z)+c*g*h+d*g+e*h+l, ?_⟩
  intro s t v w
  dsimp only
  rw [hw]
  grind only

private theorem combine_rows (x y : F) (f g : Row F) (hf : Quadratic f)
    (hg : Quadratic g) :
    Quadratic (fun s t v w => x*f s t v w + y*g s t v w) := by
  obtain ⟨a,b,c,d,e,l,hw⟩ := hf
  obtain ⟨a',b',c',d',e',l',hw'⟩ := hg
  refine ⟨x*a+y*a',x*b+y*b',x*c+y*c',x*d+y*d',x*e+y*e',x*l+y*l',?_⟩
  intro s t v w
  dsimp only
  rw [hw, hw']
  grind only

private theorem row_good (f : Row F) (hf : Quadratic f) (r : QuadraticLaw F)
    (s t : F) :
    r.avg (fun z => f (s+z) t 0 0) = f (s+r.mean) t r.variance 0 := by
  obtain ⟨a,b,c,d,e,l,hw⟩ := hf
  have eq : (fun z => f (s+z) t 0 0) =
      (fun z => a*z^2+(2*a*s+c*t+d)*z+(a*s^2+b*t^2+c*s*t+d*s+e*t+l)) := by
    funext z
    rw [hw]
    grind only
  rw [eq, r.quadratic, hw]
  grind only

private theorem row_bad (f : Row F) (hf : Quadratic f) (r : QuadraticLaw F)
    (s t : F) :
    r.avg (fun z => f s (t+z) 0 0) = f s (t+r.mean) 0 r.variance := by
  obtain ⟨a,b,c,d,e,l,hw⟩ := hf
  have eq : (fun z => f s (t+z) 0 0) =
      (fun z => b*z^2+(2*b*t+c*s+e)*z+(a*s^2+b*t^2+c*s*t+d*s+e*t+l)) := by
    funext z
    rw [hw]
    grind only
  rw [eq, r.quadratic, hw]
  grind only

private def project (f : Nat → Row F) : Test F :=
  fun k s t => f k s t 0 0

private def draw₂ (p : F) (yes no : QuadraticLaw F) (f : Nat → Row F) :
    Nat → Row F :=
  fun k s t v w => (1-p)*f k s (t+no.mean) v (w+no.variance) +
    p*f (k+1) (s+yes.mean) t (v+yes.variance) w

private theorem draw₂_closed (p : F) (yes no : QuadraticLaw F) (f : Nat → Row F)
    (hf : ∀ k, Quadratic (f k)) : ∀ k, Quadratic (draw₂ p yes no f k) := by
  intro k
  have l := translate_row (f k) (hf k) 0 no.mean 0 no.variance
  have r := translate_row (f (k+1)) (hf (k+1)) yes.mean 0 yes.variance 0
  have hw := combine_rows (1-p) p _ _ l r
  simp only [Semiring.add_zero] at hw
  exact hw

private theorem draw₂_project (p : F) (yes no : QuadraticLaw F) (f : Nat → Row F)
    (hf : ∀ k, Quadratic (f k)) :
    draw p yes.toLaw no.toLaw (project f) = project (draw₂ p yes no f) := by
  funext k s t
  unfold draw project draw₂
  rw [row_bad (f k) (hf k) no s t, row_good (f (k+1)) (hf (k+1)) yes s t]
  simp only [Semiring.add_comm (0 : F), Semiring.add_zero]

private theorem group_quadratic (p : F) (yes no : QuadraticLaw F) (n : Nat)
    (f : Nat → Row F) (hf : ∀ k, Quadratic (f k)) :
    group p yes.toLaw no.toLaw n (project f) =
    bin p n (fun k => f k ((k : F)*yes.mean) (((n : F)-(k : F))*no.mean)
      ((k : F)*yes.variance) (((n : F)-(k : F))*no.variance)) := by
  induction n generalizing f with
  | zero =>
    have e : (0 : F) - 0 = 0 := by grind only
    simp only [group, project, bin, Semiring.natCast_zero, e, Semiring.zero_mul]
  | succ n ih =>
    rw [group, draw₂_project p yes no f hf, ih _ (draw₂_closed p yes no f hf),
        bin_last p n]
    apply congrArg (bin p n)
    funext k
    simp only [draw₂, Semiring.natCast_succ]
    grind only

private def squareRow (n : Nat) (a : Nat → F) : Nat → Row F :=
  fun k s t v w =>
    let u := (k : F)⁻¹ - (n : F)⁻¹
    let z := -(n : F)⁻¹
    (a k)^2 * ((u*s+z*t)^2 + u^2*v + z^2*w)

private theorem squareRow_quad (n : Nat) (a : Nat → F) (k : Nat) :
    Quadratic (squareRow n a k) := by
  let u := (k : F)⁻¹ - (n : F)⁻¹
  let z := -(n : F)⁻¹
  refine ⟨(a k)^2*u^2, (a k)^2*z^2, 2*(a k)^2*u*z, 0, 0, 0, ?_⟩
  intro s t v w
  unfold squareRow u z
  grind only

private theorem project_square (n : Nat) (a : Nat → F) (h0 : a 0 = 0) :
    (fun k s t => (centered n a k s t)^2) = project (squareRow n a) := by
  funext k s t
  by_cases h : k = 0
  · rw [centered, if_pos h]
    simp only [project, squareRow, h, h0, Semiring.pow_two, Semiring.zero_mul]
  · rw [centered, if_neg h]
    simp only [project, squareRow, Field.div_eq_mul_inv]
    grind only

private theorem transport_variance (u k v : F) :
    u^2*(k*v) = (u*k)^2*(v/k) := by
  by_cases h : k = 0
  · subst k
    simp only [Semiring.mul_zero, Semiring.zero_mul, Semiring.pow_two]
  · rw [Field.div_eq_mul_inv]
    calc
      _ = (u^2*(k*v)) * (k*k⁻¹) := by
        rw [Field.mul_inv_cancel h, Semiring.mul_one]
      _ = _ := by grind only

private theorem square_row_identity (u z n k g h v w : F)
    (hu : u*k = 1-k/n) (hz : z*(n-k) = -(1-k/n)) :
    (u*(k*g) + z*((n-k)*h))^2 + u^2*(k*v) + z^2*((n-k)*w) =
      (1-k/n)^2*((g-h)^2 + v/k + w/(n-k)) := by
  rw [transport_variance u k v, transport_variance z (n-k) w,
      ← Semiring.mul_assoc u k, ← Semiring.mul_assoc z (n-k), hu, hz]
  grind only

theorem conditional_second (F : Type) [Field F] [IsCharP F 0] :
    ConditionalClaim F := by
  intro n p yes no a hn h0
  rw [project_square n a h0, group_quadratic p yes no n _ (squareRow_quad n a)]
  apply congrArg (bin p n)
  funext k
  by_cases h : k = 0
  · subst k
    simp only [squareRow, h0, Semiring.pow_two, Semiring.zero_mul]
  · have hn' : (n : F) ≠ 0 := Field.natCast_ne_zero hn
    have hk' : (k : F) ≠ 0 := Field.natCast_ne_zero h
    have hu : ((k : F)⁻¹-(n : F)⁻¹)*(k : F) = 1-(k : F)/(n : F) := by
      rw [Field.div_eq_mul_inv]
      have eq := Field.mul_inv_cancel hk'
      grind only
    have hz : (-(n : F)⁻¹)*((n : F)-(k : F)) = -(1-(k : F)/(n : F)) := by
      rw [Field.div_eq_mul_inv]
      have eq := Field.mul_inv_cancel hn'
      grind only
    dsimp only [squareRow]
    rw [square_row_identity _ _ _ _ yes.mean no.mean yes.variance no.variance hu hz,
        Semiring.mul_assoc]

#print axioms conditional_second

end MaxRL
