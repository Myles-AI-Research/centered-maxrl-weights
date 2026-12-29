/- Append this file to Centered.lean. All estimates are finite.
The proof works on an equally spaced grid in the odds p/(1-p). -/

namespace MaxRL
namespace Positive
open Lean.Grind Std
attribute [local instance] Semiring.natCast

/-- A finite all-scale obstruction. d is the binomial degree, with group size
d+1. Choosing the least admissible integer t gives exponential scale d*r. -/
def PositiveClaim (F : Type) [Field F] [LE F] [LT F] : Prop :=
  ∀ (d t : Nat) (a : Nat → F) (r δ : F),
    0 < d → a 0 = 0 → (∀ k, 0 ≤ a k) →
    0 ≤ r → 2*r ≤ 1 → 0 ≤ δ → δ ≤ 1 →
    (∀ p : F, r ≤ p → p < 1 → 1-δ ≤ bin p d a ∧ bin p d a ≤ 1+δ) →
    36*(d : F)*r ≤ (t : F) → 1 ≤ ((2 : F)^(t+2))^4 * δ

variable {F : Type} [Field F]

/-- Forward differences on a lattice. -/
def diff : Nat → (Nat → F) → Nat → F
  | 0, f, j => f j
  | m+1, f, j => diff m f (j+1) - diff m f j

private theorem diff_succ (m : Nat) (f : Nat → F) (j : Nat) :
    diff (m+1) f j = diff m f (j+1) - diff m f j := rfl

private theorem diff_add (f g : Nat → F) (m j : Nat) :
    diff m (fun i => f i + g i) j = diff m f j + diff m g j := by
  induction m generalizing j with
  | zero => rfl
  | succ m ih =>
    simp only [diff, ih]
    grind only

private theorem diff_shift (f : Nat → F) (m j : Nat) :
    diff m (fun i => f (i+1)) j = diff m f (j+1) := by
  induction m generalizing j with
  | zero => rfl
  | succ m ih => simp only [diff, ih]

private theorem diff_sub (f g : Nat → F) (m j : Nat) :
    diff m (fun i => f i - g i) j = diff m f j - diff m g j := by
  induction m generalizing j with
  | zero => rfl
  | succ m ih =>
    simp only [diff, ih]
    grind only

private theorem diff_next (f : Nat → F) (m j : Nat) :
    diff (m+1) f j = diff m (fun i => f (i+1) - f i) j := by
  rw [diff_sub, diff_shift, diff]

private theorem diff_const (c : F) (m j : Nat) :
    diff (m+1) (fun _ => c) j = 0 := by
  induction m generalizing j with
  | zero => simp only [diff]; grind only
  | succ m ih =>
    rw [diff, ih, ih]
    grind only

private theorem power_transpose (x : F) (m n : Nat) : (x^m)^n = (x^n)^m := by
  induction n with
  | zero =>
    rw [Semiring.pow_zero, Semiring.pow_zero, Semiring.one_pow]
  | succ n ih =>
    rw [Semiring.pow_succ (x^m), ih, Semiring.pow_succ x n, CommSemiring.mul_pow]

private theorem power_mul (x : F) (m n : Nat) : x^(m*n) = (x^m)^n := by
  induction n with
  | zero => rw [Nat.mul_zero, Semiring.pow_zero, Semiring.pow_zero]
  | succ n ih =>
    rw [Nat.mul_succ, Semiring.pow_add, ih, Semiring.pow_succ (x^m) n]

private theorem eight_power (m : Nat) : (8 : F)^m = ((2 : F)^m)^3 := by
  rw [power_transpose]
  have h : (2 : F)^3 = 8 := by grind only
  rw [h]

variable [LE F] [LT F] [LawfulOrderLT F] [IsLinearOrder F] [OrderedRing F]

open OrderedRing

omit [LawfulOrderLT F] in
private theorem nonneg_add {u v : F} (hu : 0 ≤ u) (hv : 0 ≤ v) : 0 ≤ u+v := by
  simpa only [Semiring.add_zero] using OrderedAdd.add_le_add hu hv

private theorem power_mono {u v : F} (hu : 0 ≤ u) (h : u ≤ v) (n : Nat) :
    u^n ≤ v^n := by
  induction n with
  | zero => simp only [Semiring.pow_zero, le_refl]
  | succ n ih =>
    rw [Semiring.pow_succ, Semiring.pow_succ]
    exact le_trans (mul_le_mul_of_nonneg_right ih hu)
      (mul_le_mul_of_nonneg_left h (power_nonneg (le_trans hu h) n))

private theorem exponent_mono {x : F} (hx : 1 ≤ x) {i j : Nat} (h : i ≤ j) :
    x^i ≤ x^j := by
  obtain ⟨k, rfl⟩ := Nat.exists_eq_add_of_le h
  induction k with
  | zero => exact le_refl _
  | succ k ih =>
    have h1 := mul_le_mul_of_nonneg_left hx
      (power_nonneg (le_trans zero_le_one hx) (i+k))
    rw [Semiring.mul_one] at h1
    rw [Nat.add_succ, Semiring.pow_succ]
    exact le_trans (ih (by omega)) h1

/-- Absolute monotonicity only on the nonnegative lattice. -/
def AM (f : Nat → F) : Prop := ∀ m j, 0 ≤ diff m f j

omit [LT F] [LawfulOrderLT F] [IsLinearOrder F] [OrderedRing F] in
private theorem am_step {f : Nat → F} (hf : AM f) :
    AM (fun i => f (i+1) - f i) := by
  intro m j
  rw [← diff_next]
  exact hf _ _

omit [LT F] [LawfulOrderLT F] [IsLinearOrder F] [OrderedRing F] in
private theorem am_shift {f : Nat → F} (hf : AM f) :
    AM (fun i => f (i+1)) := by
  intro m j
  rw [diff_shift]
  exact hf _ _

omit [LT F] [LawfulOrderLT F] [OrderedRing F] in
private theorem am_const {c : F} (hc : 0 ≤ c) : AM (fun _ => c) := by
  intro m j
  cases m with
  | zero => exact hc
  | succ m => rw [diff_const]; exact le_refl _

private theorem am_grid {h : F} (hh : 0 ≤ h) : AM (fun i : Nat => (i : F)*h) := by
  intro m j
  cases m with
  | zero => exact mul_nonneg natCast_nonneg hh
  | succ m =>
    rw [diff_next]
    have e : (fun i : Nat => ((i+1 : Nat) : F)*h - (i : F)*h) = (fun _ : Nat => h) := by
      funext i
      rw [Semiring.natCast_succ]
      grind only
    rw [e]
    exact am_const hh _ _

omit [LawfulOrderLT F] in
private theorem am_add {f g : Nat → F} (hf : AM f) (hg : AM g) :
    AM (fun i => f i + g i) := by
  intro m j
  rw [diff_add]
  exact nonneg_add (hf m j) (hg m j)

private theorem am_mul {f g : Nat → F} (hf : AM f) (hg : AM g) :
    AM (fun i => f i * g i) := by
  intro m j
  induction m generalizing f g j with
  | zero =>
    rw [diff]
    exact mul_nonneg (hf 0 j) (hg 0 j)
  | succ m ih =>
    rw [diff_next]
    have e : (fun i => f (i+1)*g (i+1) - f i*g i) =
        (fun i => (f (i+1)-f i)*g (i+1) + f i*(g (i+1)-g i)) := by
      funext i
      grind only
    rw [e, diff_add (fun i => (f (i+1)-f i)*g (i+1))
      (fun i => f i*(g (i+1)-g i))]
    exact nonneg_add (ih (am_step hf) (am_shift hg) j) (ih hf (am_step hg) j)

omit [LawfulOrderLT F] in
private theorem am_inc {f : Nat → F} (hf : AM f) (m : Nat) {i j : Nat} (h : i ≤ j) :
    diff m f i ≤ diff m f j := by
  obtain ⟨k,rfl⟩ := Nat.exists_eq_add_of_le h
  induction k with
  | zero => exact le_refl _
  | succ k ih =>
    have h1 := hf (m+1) (i+k)
    rw [diff] at h1
    exact le_trans (ih (by omega)) (OrderedAdd.sub_nonneg_iff.mp h1)

omit [LawfulOrderLT F] in
private theorem telescope {f : Nat → F} (hf : AM f) (m j k : Nat) :
    (k : F) * diff (m+1) f j ≤ diff m f (j+k) := by
  induction k with
  | zero =>
    rw [Semiring.natCast_zero, Semiring.zero_mul]
    exact hf _ _
  | succ k ih =>
    have hi := am_inc hf (m+1) (i := j) (j := j+k) (by omega)
    have e : diff m f (j+k+1) = diff m f (j+k) + diff (m+1) f (j+k) := by
      rw [diff_succ m]
      grind only
    rw [Semiring.natCast_succ, Semiring.right_distrib, Semiring.one_mul, show j+(k+1) = j+k+1 by omega, e]
    exact OrderedAdd.add_le_add ih hi

/-- A high difference cannot be large without forcing growth eight slots at a time. -/
theorem high_difference {f : Nat → F} (hf : AM f) (m j : Nat) :
    (8 : F)^m * diff m f j ≤ f (j+8*m) := by
  induction m generalizing j with
  | zero =>
    rw [Semiring.pow_zero, Semiring.one_mul, diff, Nat.mul_zero, Nat.add_zero]
    exact le_refl _
  | succ m ih =>
    have h := telescope hf m j 8
    rw [← Semiring.ofNat_eq_natCast] at h
    rw [Semiring.pow_succ, Semiring.mul_assoc,
        show j+8*(m+1) = j+8+8*m by omega]
    exact le_trans (mul_le_mul_of_nonneg_left h (power_nonneg (ofNat_nonneg 8) m))
      (ih (j+8))


/- A two-sided extrapolation estimate for a pair of absolutely monotone sequences. -/

private def Bounded (c x : F) : Prop := x ≤ c ∧ -x ≤ c
private def Tight (c x : F) : Prop := c*x < 1 ∧ -(c*x) < 1

private theorem bounded_sub {x y c : F} (hx : Bounded c x) (hy : Bounded c y) :
    Bounded (c*2) (x-y) := by
  unfold Bounded at *
  grind only

private theorem bounded_diff {Q : Nat → F} {c : F} {L : Nat}
    (hb : ∀ i, L ≤ i → i ≤ 2*L → Bounded c (Q i))
    (m i : Nat) (hl : L ≤ i) (hr : i+m ≤ 2*L) :
    Bounded ((2 : F)^m*c) (diff m Q i) := by
  induction m generalizing i with
  | zero =>
    rw [Semiring.pow_zero, Semiring.one_mul, diff]
    exact hb i hl (by omega)
  | succ m ih =>
    have h := bounded_sub (ih (i+1) (by omega) (by omega)) (ih i hl (by omega))
    have he : (2 : F)^(m+1)*c = ((2 : F)^m*c)*2 := by
      rw [Semiring.pow_succ]
      grind only
    rw [diff, he]
    exact h

private theorem tight_of_bounded {b c x : F} (hb : Bounded b x) (hc : 0 ≤ c)
    (hu : c*b < 1) : Tight c x := by
  refine ⟨lt_of_le_of_lt (mul_le_mul_of_nonneg_left hb.1 hc) hu, ?_⟩
  rw [← Ring.mul_neg]
  exact lt_of_le_of_lt (mul_le_mul_of_nonneg_left hb.2 hc) hu

private theorem backward_step {x y c : F} (hx : Tight (c*2) x)
    (hy : Tight (c*2) (x-y)) : Tight c y := by
  unfold Tight at *
  grind only

private theorem square_induction (P : Nat → Nat → Prop) (L : Nat)
    (right : ∀ m, m ≤ L → P m L)
    (top : ∀ j, j ≤ L → P L j)
    (step : ∀ m j, m < L → j < L → P m (j+1) → P (m+1) j → P m j) :
    P 0 0 := by
  have walk : ∀ n m j, m ≤ L → j ≤ L → 2*L ≤ n+m+j → P m j := by
    intro n
    induction n with
    | zero =>
      intro m j hm hj hs
      have h : j = L := by omega
      rw [h]
      exact right m hm
    | succ n ih =>
      intro m j hm hj hs
      by_cases he : j = L
      · rw [he]; exact right m hm
      by_cases ht : m = L
      · rw [ht]; exact top j hj
      exact step m j (by omega) (by omega)
        (ih m (j+1) hm (by omega) (by omega))
        (ih (m+1) j (by omega) hj (by omega))
  exact walk (2*L) 0 0 (by omega) (by omega) (by omega)

private theorem small_scale {m j L : Nat} (hm : m ≤ L) (hj : j ≤ L) :
    (2 : F)^(m+j) ≤ ((2 : F)^L)^2 := by
  rw [Semiring.pow_two, ← Semiring.pow_add]
  exact exponent_mono (by have := zero_lt_one (R := F); grind only) (by omega)

private theorem scale_pos (n : Nat) : 0 < (2 : F)^n := by
  have h : (1 : F) ≤ 2 := by have := zero_lt_one (R := F); grind only
  have k := exponent_mono h (Nat.zero_le n)
  rw [Semiring.pow_zero] at k
  exact lt_of_lt_of_le zero_lt_one k

private theorem right_edge {Q : Nat → F} {c : F} {L : Nat}
    (hb : ∀ i, L ≤ i → i ≤ 2*L → Bounded c (Q i))
    (hc : 0 ≤ c) (hs : ((2 : F)^L)^3*c < 1) (m : Nat) (hm : m ≤ L) :
    Tight ((2 : F)^(m+L)) (diff m Q L) := by
  apply tight_of_bounded (bounded_diff hb m L (by omega) (by omega)) (le_of_lt (scale_pos _))
  have h2 : (1 : F) ≤ 2 := by have := zero_lt_one (R := F); grind only
  have left := mul_le_mul_of_nonneg_right (small_scale (F := F) hm (Nat.le_refl L))
    (mul_nonneg (le_of_lt (scale_pos m)) hc)
  have right := mul_le_mul_of_nonneg_left
    (mul_le_mul_of_nonneg_right (exponent_mono h2 hm) hc)
    (sq_nonneg (a := ((2 : F)^L)))
  have he : ((2 : F)^L)^2 * ((2 : F)^L*c) = ((2 : F)^L)^3*c := by grind only
  rw [he] at right
  exact lt_of_le_of_lt (le_trans left right) hs

private theorem top_one {f : Nat → F} {L : Nat} (hf : AM f)
    (bound : ∀ i, L ≤ i → i ≤ 9*L → f i < (2 : F)^L)
    (j : Nat) (hj : j ≤ L) :
    (2 : F)^(L+j)*diff L f j < 1 := by
  have h := lt_of_le_of_lt (high_difference hf L j)
    (bound (j+8*L) (by omega) (by omega))
  rw [eight_power] at h
  have h1 : ((2 : F)^L)^2 * diff L f j < 1 := by
    apply (Field.IsOrdered.mul_lt_mul_iff_of_pos_left (scale_pos (F := F) L)).mp
    have he : (2 : F)^L*(((2 : F)^L)^2 * diff L f j) =
        ((2 : F)^L)^3 * diff L f j := by grind only
    rw [he, Semiring.mul_one]
    exact h
  exact lt_of_le_of_lt (mul_le_mul_of_nonneg_right (small_scale (Nat.le_refl L) hj)
    (hf L j)) h1

private theorem top_edge {B A : Nat → F} {L : Nat} (hB : AM B) (hA : AM A)
    (bB : ∀ i, L ≤ i → i ≤ 9*L → B i < (2 : F)^L)
    (bA : ∀ i, L ≤ i → i ≤ 9*L → A i < (2 : F)^L)
    (j : Nat) (hj : j ≤ L) :
    Tight ((2 : F)^(L+j)) (diff L (fun i => B i - A i) j) := by
  have hx := top_one hB bB j hj
  have hy := top_one hA bA j hj
  have cx := mul_nonneg (le_of_lt (scale_pos (F := F) (L+j))) (hB L j)
  have cy := mul_nonneg (le_of_lt (scale_pos (F := F) (L+j))) (hA L j)
  rw [diff_sub]
  unfold Tight
  grind only

/-- Extrapolate from [L,2L] to 0 using an outer growth bound on [L,9L]. -/
private theorem propagate {B A : Nat → F} {L : Nat} {c : F} (hB : AM B) (hA : AM A)
    (start : B 0 - A 0 = 1) (hc : 0 ≤ c)
    (hb : ∀ i, L ≤ i → i ≤ 2*L → Bounded c (B i - A i))
    (bB : ∀ i, L ≤ i → i ≤ 9*L → B i < (2 : F)^L)
    (bA : ∀ i, L ≤ i → i ≤ 9*L → A i < (2 : F)^L) :
    1 ≤ ((2 : F)^L)^3*c := by
  let Q : Nat → F := fun i => B i - A i
  let P : Nat → Nat → Prop := fun m j => Tight ((2 : F)^(m+j)) (diff m Q j)
  have step : ∀ m j, m < L → j < L → P m (j+1) → P (m+1) j → P m j := by
    intro m j _ _ hx hy
    unfold P at *
    rw [Nat.add_succ, Semiring.pow_succ] at hx
    rw [show m+1+j = m+j+1 by omega, Semiring.pow_succ, diff_succ m] at hy
    exact backward_step hx hy
  apply Classical.byContradiction
  intro h
  have hs : ((2 : F)^L)^3*c < 1 := by grind only
  have hb' : ∀ i, L ≤ i → i ≤ 2*L → Bounded c (Q i) := hb
  have ht := square_induction P L (right_edge hb' hc hs) (top_edge hB hA bB bA) step
  have bad : (2 : F)^(0+0 : Nat) * diff 0 Q 0 < 1 := ht.1
  change (2 : F)^(0 : Nat) * (B 0 - A 0) < 1 at bad
  rw [start, Semiring.pow_zero, Semiring.one_mul] at bad
  exact (Preorder.lt_irrefl (1 : F)) bad



/- Transfer the independent-trial model to the odds grid j*h. -/

def oddsLift (h : F) (d : Nat) (a : Nat → F) (j : Nat) : F :=
  (1+(j : F)*h)^d * bin (((j : F)*h)/(1+(j : F)*h)) d a

private theorem cancel_odds (u b x y : F) (hu : 0 ≤ u) :
    b*(1+u)*((1-u/(1+u))*x + (u/(1+u))*y) = b*x + u*(b*y) := by
  have hp : 0 < 1+u := by have := zero_lt_one (R := F); grind only
  have he : u/(1+u)*(1+u) = u := Field.div_mul_cancel (Preorder.ne_of_gt hp)
  grind only

private theorem lift_succ (h : F) (hh : 0 ≤ h) (d : Nat) (a : Nat → F) :
    oddsLift h (d+1) a =
      (fun j => oddsLift h d a j + (j : F)*h*oddsLift h d (fun k => a (k+1)) j) := by
  funext j
  unfold oddsLift
  rw [Semiring.pow_succ, bin_first _ d]
  exact cancel_odds _ _ _ _ (mul_nonneg natCast_nonneg hh)

theorem am_lift (h : F) (hh : 0 ≤ h) (d : Nat) (a : Nat → F) (ha : ∀ k, 0 ≤ a k) :
    AM (oddsLift h d a) := by
  induction d generalizing a with
  | zero =>
    have e : oddsLift h 0 a = fun _ => a 0 := by
      funext j
      rw [oddsLift, Semiring.pow_zero, Semiring.one_mul, bin]
    rw [e]
    exact am_const (ha 0)
  | succ d ih =>
    rw [lift_succ h hh d]
    exact am_add (ih a ha) (am_mul (am_grid hh) (ih (fun k => a (k+1)) (fun k => ha (k+1))))

private theorem lift_zero (h : F) (hh : 0 ≤ h) (d : Nat) (a : Nat → F) :
    oddsLift h d a 0 = a 0 := by
  induction d with
  | zero => rw [oddsLift, Semiring.pow_zero, Semiring.one_mul, bin]
  | succ d ih =>
    rw [lift_succ h hh d]
    simp only [ih, Semiring.natCast_zero, Semiring.zero_mul, Semiring.add_zero]

private theorem odds_interval (u r : F) (hr : 0 ≤ r) (hs : 2*r ≤ 1) (hu : 2*r ≤ u) :
    r ≤ u/(1+u) ∧ u/(1+u) < 1 := by
  have h0 : 0 ≤ u := by grind only
  have hd : 0 < 1+u := by have := zero_lt_one (R := F); grind only
  rw [Field.div_eq_mul_inv, Field.IsOrdered.le_mul_inv_iff_mul_le r u hd,
      Field.IsOrdered.mul_inv_lt_iff_lt_mul u 1 hd]
  have hm := mul_le_mul_of_nonneg_right hs h0
  have h := zero_lt_one (R := F)
  grind only

private theorem grid_bounds (r h : F) (L i : Nat) (hh : 0 ≤ h)
    (grid : (L : F)*h = 2*r) (lo : L ≤ i) (hi : i ≤ 9*L) :
    2*r ≤ (i : F)*h ∧ (i : F)*h ≤ 18*r := by
  have left := mul_le_mul_of_nonneg_right (natCast_le_natCast_of_le _ _ lo) hh
  have right := mul_le_mul_of_nonneg_right (natCast_le_natCast_of_le _ _ hi) hh
  rw [grid] at left
  rw [Semiring.natCast_mul, ← Semiring.ofNat_eq_natCast 9, Semiring.mul_assoc, grid] at right
  exact ⟨left, by grind only⟩

private theorem estimate_one (v w p δ : F)
    (hv : 0 ≤ v) (hw : v ≤ w) (hd : 0 ≤ δ) (hd1 : δ ≤ 1)
    (hl : 1-δ ≤ p) (hu : p ≤ 1+δ) :
    Bounded (w*δ) (v-v*p) ∧ v ≤ 2*w ∧ v*p ≤ 2*w := by
  have low := mul_le_mul_of_nonneg_left hl hv
  have high := mul_le_mul_of_nonneg_left hu hv
  have err := mul_le_mul_of_nonneg_right hw hd
  have cut := mul_le_mul_of_nonneg_left hd1 hv
  unfold Bounded
  grind only

/-- A finite extrapolation inequality, before selecting the grid length. -/
theorem finite_obstruction (d L : Nat) (a : Nat → F) (r δ : F)
    (hL : 0 < L) (h0 : a 0 = 0) (ha : ∀ k, 0 ≤ a k)
    (hr : 0 ≤ r) (hs : 2*r ≤ 1) (hd : 0 ≤ δ) (hd1 : δ ≤ 1)
    (approx : ∀ p : F, r ≤ p → p < 1 → 1-δ ≤ bin p d a ∧ bin p d a ≤ 1+δ)
    (growth : 2*(1+18*r)^d < (2 : F)^L) :
    1 ≤ ((2 : F)^L)^3 * ((1+18*r)^d*δ) := by
  let h : F := (2*r)/(L : F)
  have hpos : 0 < (L : F) := pos_natCast_of_pos _ hL
  have hh : 0 ≤ h := by
    unfold h
    rw [Field.div_eq_mul_inv]
    exact mul_nonneg (mul_nonneg (ofNat_nonneg 2) hr)
      (Field.IsOrdered.inv_nonneg_iff.mpr (le_of_lt hpos))
  have grid : (L : F)*h = 2*r := by
    rw [CommSemiring.mul_comm]
    exact Field.div_mul_cancel (Preorder.ne_of_gt hpos)
  let B := oddsLift h d (fun _ => (1 : F))
  let A := oddsLift h d a
  let W : F := (1+18*r)^d
  have hw : 0 ≤ W :=
    power_nonneg (nonneg_add zero_le_one (mul_nonneg (ofNat_nonneg 18) hr)) d
  have hB : AM B := am_lift h hh d _ (fun _ => zero_le_one)
  have hA : AM A := am_lift h hh d a ha
  have start : B 0 - A 0 = 1 := by
    unfold B A
    rw [lift_zero h hh, lift_zero h hh, h0]
    grind only
  have estimates : ∀ i, L ≤ i → i ≤ 9*L →
      Bounded (W*δ) (B i - A i) ∧ B i ≤ 2*W ∧ A i ≤ 2*W := by
    intro i lo hi
    let u : F := (i : F)*h
    have bounds := grid_bounds r h L i hh grid lo hi
    have hu : 0 ≤ u := mul_nonneg natCast_nonneg hh
    have hp := odds_interval u r hr hs bounds.1
    have hp' := approx _ hp.1 hp.2
    have ht : 0 ≤ 1+u := nonneg_add zero_le_one hu
    have hv := power_mono ht (OrderedAdd.add_le_right 1 bounds.2) d
    unfold B A oddsLift
    rw [bin_constant, Semiring.mul_one]
    exact estimate_one _ _ _ _ (power_nonneg ht d) hv hd hd1 hp'.1 hp'.2
  exact propagate (L := L) hB hA start (mul_nonneg hw hd)
    (fun i lo hi => (estimates i lo (by omega)).1)
    (fun i lo hi => lt_of_le_of_lt (estimates i lo hi).2.1 growth)
    (fun i lo hi => lt_of_le_of_lt (estimates i lo hi).2.2 growth)


/- Choose L from d*r using only ordered field inequalities. -/

private theorem half_block (d : Nat) (hd : 0 < d) :
    ∃ y : F, 0 ≤ y ∧ 2*(d : F)*y = 1 ∧ (1+y)^d ≤ 2 := by
  have hp : (0 : F) < 2*(d : F) :=
    mul_pos (by have := zero_lt_one (R := F); grind only) (pos_natCast_of_pos _ hd)
  let y : F := (2*(d : F))⁻¹
  have hy : 0 ≤ y := Field.IsOrdered.inv_nonneg_iff.mpr (le_of_lt hp)
  have e : 2*(d : F)*y = 1 := Field.mul_inv_cancel (Preorder.ne_of_gt hp)
  have hd1 : (1 : F) ≤ (d : F) := by
    simpa only [Semiring.natCast_one] using
      natCast_le_natCast_of_le (R := F) 1 d (by omega)
  have hy1 : y ≤ 1 := by
    have h := mul_le_mul_of_nonneg_right hd1 hy
    grind only
  refine ⟨y, hy, e, ?_⟩
  have hy0 : 0 ≤ 1+y := nonneg_add zero_le_one hy
  have hlo : 1 ≤ 2*(1-y)^d := by
    have h := bernoulli_lower y hy1 d
    grind only
  have hhi : (1+y)^d*(1-y)^d ≤ 1 := by
    rw [← CommSemiring.mul_pow]
    apply power_at_most_one (mul_nonneg hy0 (OrderedAdd.sub_nonneg_iff.mpr hy1))
    have h := sq_nonneg (a := y)
    grind only
  have h := mul_le_mul_of_nonneg_left hlo (power_nonneg hy0 d)
  grind only

private theorem growth_bound (d t : Nat) (hd : 0 < d) (r : F)
    (hr : 0 ≤ r) (ht : 36*(d : F)*r ≤ (t : F)) :
    (1+18*r)^d ≤ (2 : F)^t := by
  obtain ⟨y, hy, he, hb⟩ := half_block (F := F) d hd
  have h1 : 18*r ≤ (t : F)*y := by
    have h := mul_le_mul_of_nonneg_right ht hy
    have e : 36*(d : F)*r*y = 18*r := by grind only
    rw [e] at h
    exact h
  have h2 : 1+18*r ≤ (1+y)^t := by
    have h := bernoulli_lower (-y) (by have := zero_lt_one (R := F); grind only) t
    have e : 1-(-y) = 1+y := by grind only
    rw [e] at h
    grind only
  have h3 := power_mono (nonneg_add zero_le_one (mul_nonneg (ofNat_nonneg 18) hr)) h2 d
  rw [power_transpose] at h3
  exact le_trans h3 (power_mono (power_nonneg (nonneg_add zero_le_one hy) d) hb t)

theorem positive_obstruction (F : Type) [Field F] [LE F] [LT F]
    [LawfulOrderLT F] [IsLinearOrder F] [OrderedRing F] : PositiveClaim F := by
  intro d t a r δ hd h0 ha hr hs hδ hδ1 approx ht
  have hb := growth_bound d t hd r hr ht
  have hL : 0 < t+2 := by omega
  have h : 2*(1+18*r)^d < (2 : F)^(t+2) := by
    have hpos := scale_pos (F := F) t
    rw [Semiring.pow_add]
    grind only
  have low := finite_obstruction d (t+2) a r δ hL h0 ha hr hs hδ hδ1 approx h
  have h2 : (1 : F) ≤ 2 := by have := zero_lt_one (R := F); grind only
  have upper : (1+18*r)^d ≤ (2 : F)^(t+2) :=
    le_trans hb (exponent_mono h2 (by omega))
  have up := mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_right upper hδ)
    (power_nonneg (le_of_lt (scale_pos (F := F) (t+2))) 3)
  have e : ((2 : F)^(t+2))^3 * ((2 : F)^(t+2)*δ) =
      ((2 : F)^(t+2))^4 * δ := by grind only
  rw [e] at up
  exact le_trans low up

#print axioms high_difference
#print axioms finite_obstruction
#print axioms positive_obstruction


/-- A constant-factor exponent comparison, with no grid size or logarithm
in the statement. The upper bound uses the unit table at the same degree. -/
def SandwichClaim (F : Type) [Field F] [LE F] [LT F] : Prop :=
  ∀ (d : Nat) (r : F), 0 < d → 0 ≤ r → 2*r ≤ 1 →
    (unitTable F 0 = 0 ∧ (∀ k, 0 ≤ unitTable F k) ∧
      ∀ p : F, r ≤ p → p < 1 →
        1-(1-r)^d ≤ bin p d (unitTable F) ∧ bin p d (unitTable F) ≤ 1) ∧
    (∀ (a : Nat → F) (δ : F), a 0 = 0 → (∀ k, 0 ≤ a k) →
      (∀ p : F, r ≤ p → p < 1 → 1-δ ≤ bin p d a ∧ bin p d a ≤ 1+δ) →
      (1-r)^(504*d) ≤ δ)

private theorem exponent_anti {x : F} (hx : 0 ≤ x) (hx1 : x ≤ 1)
    {i j : Nat} (h : i ≤ j) : x^j ≤ x^i := by
  obtain ⟨k, rfl⟩ := Nat.exists_eq_add_of_le h
  have h1 := mul_le_mul_of_nonneg_left (power_at_most_one hx hx1 k) (power_nonneg hx i)
  rw [Semiring.pow_add]
  rw [Semiring.mul_one] at h1
  exact h1

private theorem integral_upper (x : F) (hx : 0 ≤ x) (m : Nat) (hm : x ≤ (m : F)) :
    ∃ t : Nat, x ≤ (t : F) ∧ (t : F) ≤ x+1 := by
  induction m with
  | zero =>
    refine ⟨0, hm, ?_⟩
    rw [Semiring.natCast_zero]
    have := zero_lt_one (R := F)
    grind only
  | succ m ih =>
    by_cases h : x ≤ (m : F)
    · exact ih h
    · refine ⟨m+1,hm,?_⟩
      rw [Semiring.natCast_succ]
      grind only

private theorem integral_block (m L : Nat) (hL : 0 < L) :
    ∃ k : Nat, m ≤ k*L ∧ k*L ≤ m+L := by
  refine ⟨m/L + 1, ?_⟩
  have h := Nat.div_add_mod m L
  have h' := Nat.mod_lt m hL
  rw [Nat.add_mul, Nat.one_mul, Nat.mul_comm (m/L) L]
  omega

private theorem inverse_linear (x : F) (hx : 0 ≤ x) (hx1 : x ≤ 1) (m : Nat) :
    (1+(m : F)*x)*(1-x)^m ≤ 1 := by
  have h : 1+(m : F)*x ≤ (1+x)^m := by
    have l := bernoulli_lower (-x) (by have := zero_lt_one (R := F); grind only) m
    have e : 1-(-x) = 1+x := by grind only
    rw [e] at l
    grind only
  have hq := OrderedAdd.sub_nonneg_iff.mpr hx1
  refine le_trans (mul_le_mul_of_nonneg_right h (power_nonneg hq m)) ?_
  rw [← CommSemiring.mul_pow]
  apply power_at_most_one (mul_nonneg (nonneg_add zero_le_one hx) hq)
  have h2 := sq_nonneg (a := x)
  grind only

private theorem sparse_geometric (d : Nat) (a : Nat → F) (r δ : F)
    (hd : 0 < d) (hr : 0 ≤ r) (hr1 : r < 1)
    (h0 : a 0 = 0) (ha : ∀ k, 0 ≤ a k)
    (approx : ∀ p : F, r ≤ p → p < 1 → 1-δ ≤ bin p d a ∧ bin p d a ≤ 1+δ)
    (small : 16*(d : F)*r ≤ 1) :
    (1-r)^(504*d) ≤ δ := by
  have hlow : 1-δ ≤ 8*(d : F)*r := by
    cases d with
    | zero => omega
    | succ d =>
      have h := mul_nonneg (natCast_nonneg (a := d+1)) hr
      exact sparse_error d a r δ h0 ha hr (by grind only)
        (approx r (le_refl _) hr1).1 (fun p l u => (approx p l u).2)
  let z := (d : F)*r
  have hz : 0 ≤ z := mul_nonneg natCast_nonneg hr
  have he : 0 ≤ 8*z*(1-16*z) :=
    mul_nonneg (mul_nonneg (ofNat_nonneg 8) hz) (OrderedAdd.sub_nonneg_iff.mpr (by
      unfold z
      rw [← Semiring.mul_assoc]
      exact small))
  have hup : 1 ≤ (1+16*z)*δ := by
    have h1 : 1-8*z ≤ δ := by unfold z; grind only
    have h2 := mul_le_mul_of_nonneg_left h1
      (nonneg_add zero_le_one (mul_nonneg (ofNat_nonneg 16) hz))
    grind only
  have h := inverse_linear r hr (le_of_lt hr1) (16*d)
  rw [Semiring.natCast_mul, ← Semiring.ofNat_eq_natCast 16, Semiring.mul_assoc] at h
  have hp : 0 < 1+16*z := by have := zero_lt_one (R := F); grind only
  have hl : (1-r)^(16*d) ≤ δ :=
    (Field.IsOrdered.mul_le_mul_iff_of_pos_left hp).mp (le_trans h hup)
  exact le_trans (exponent_anti (OrderedAdd.sub_nonneg_iff.mpr (le_of_lt hr1))
    (by grind only) (by omega)) hl

private theorem block_size (d L : Nat) (r : F) (hd : 0 < d) (hL : 0 < L)
    (hs : 2*r ≤ 1) (hl : (L : F) ≤ 84*(d : F)*r) :
    ∃ k : Nat, (k*L)*4 ≤ 504*d ∧ 1 ≤ (k : F)*r := by
  have hp : (0 : F) < 84*(d : F) :=
    mul_pos (by have := zero_lt_one (R := F); grind only) (pos_natCast_of_pos _ hd)
  have b : L ≤ 42*d := by
    apply le_of_natCast_le_natCast (R := F)
    rw [Semiring.natCast_mul, ← Semiring.ofNat_eq_natCast 42]
    have h := mul_le_mul_of_nonneg_left hs (natCast_nonneg (a := d))
    grind only
  obtain ⟨k,hk,hk'⟩ := integral_block (84*d) L hL
  refine ⟨k, by omega, ?_⟩
  have hb := natCast_le_natCast_of_le (R := F) _ _ hk
  rw [Semiring.natCast_mul, ← Semiring.ofNat_eq_natCast 84, Semiring.natCast_mul] at hb
  have hc := mul_le_mul_of_nonneg_left hl (natCast_nonneg (a := k))
  apply (Field.IsOrdered.mul_le_mul_iff_of_pos_left hp).mp
  rw [Semiring.mul_one]
  have eq : 84*(d : F)*((k : F)*r) = (k : F)*(84*(d : F)*r) := by grind only
  rw [eq]
  exact le_trans hb hc

private theorem block_power (r : F) (hr : 0 ≤ r) (hr1 : r < 1)
    (k L : Nat) (hkr : 1 ≤ (k : F)*r) :
    ((2 : F)^L)^4 * (1-r)^((k*L)*4) ≤ 1 := by
  have hq := OrderedAdd.sub_nonneg_iff.mpr (le_of_lt hr1)
  have h0 := power_nonneg hq k
  have h1 := inverse_linear r hr (le_of_lt hr1) k
  have h2 : 2*(1-r)^k ≤ 1 := le_trans
    (mul_le_mul_of_nonneg_right (by grind only) h0) h1
  rw [power_mul (1-r) (k*L) 4, power_mul (1-r) k L, ← CommSemiring.mul_pow,
      ← CommSemiring.mul_pow]
  have h3 := mul_nonneg (ofNat_nonneg 2) h0
  exact power_at_most_one (power_nonneg h3 L) (power_at_most_one h3 h2 L) 4

/-- Every nonnegative table has error at least (1-r)^(504*d).
The unit table has error at most (1-r)^d on exactly the same interval. -/
theorem geometric_sandwich (F : Type) [Field F] [LE F] [LT F]
    [LawfulOrderLT F] [IsLinearOrder F] [OrderedRing F] : SandwichClaim F := by
  intro d r hd hr hs
  have hr1 : r < 1 := by have := zero_lt_one (R := F); grind only
  have hq := OrderedAdd.sub_nonneg_iff.mpr (le_of_lt hr1)
  have hq1 : 1-r ≤ 1 := by grind only
  constructor
  · refine ⟨rfl, ?_, ?_⟩
    · intro k
      by_cases hk : k = 0
      · rw [unitTable, if_pos hk]; exact le_refl _
      · rw [unitTable, if_neg hk]; exact zero_le_one
    · intro p lo hi
      have hp := OrderedAdd.sub_nonneg_iff.mpr (le_of_lt hi)
      have h := power_mono hp (show 1-p ≤ 1-r by grind only) d
      have h' := power_nonneg hp d
      rw [unit_response]
      grind only
  intro a δ h0 ha approx
  have hδ : 0 ≤ δ := by
    have h := approx r (le_refl _) hr1
    grind only
  rcases le_total (a := (1 : F)) (b := δ) with he | he
  · exact le_trans (power_at_most_one hq hq1 _) he
  by_cases small : 16*(d : F)*r ≤ 1
  · exact sparse_geometric d a r δ hd hr hr1 h0 ha approx small
  have test : 36*(d : F)*r ≤ ((36*d : Nat) : F) := by
    rw [Semiring.natCast_mul, ← Semiring.ofNat_eq_natCast 36]
    have h := mul_le_mul_of_nonneg_left (le_of_lt hr1) (natCast_nonneg (a := d))
    grind only
  obtain ⟨t,ht,ht'⟩ := integral_upper _ (mul_nonneg
    (mul_nonneg (ofNat_nonneg 36) natCast_nonneg) hr) _ test
  have hl : ((t+2 : Nat) : F) ≤ 84*(d : F)*r := by
    rw [Semiring.natCast_add, ← Semiring.ofNat_eq_natCast 2]
    grind only
  obtain ⟨k,hk,hkr⟩ := block_size d (t+2) r hd (by omega) hs hl
  have htop := positive_obstruction F d t a r δ hd h0 ha hr hs hδ he approx ht
  have hleft := block_power r hr hr1 k (t+2) hkr
  have hpos : 0 < ((2 : F)^(t+2))^4 := by
    rw [← power_mul]
    exact scale_pos _
  apply (Field.IsOrdered.mul_le_mul_iff_of_pos_left hpos).mp
  exact le_trans (mul_le_mul_of_nonneg_left (exponent_anti hq hq1 hk) (le_of_lt hpos))
    (le_trans hleft htop)

#print axioms geometric_sandwich

end Positive
end MaxRL
