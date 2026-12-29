/- Append to Centered.lean. Two responses with unit weights at p=1/2. -/
namespace MaxRL
def demo (k : Nat) : Rat := if k = 0 then 0 else 1
def mixedMean := group (1/2 : Rat) (point (1/2)) (point (-(1/2))) 2 (centered 2 demo)
def directMean := group (1/2 : Rat) (point (1/2)) (point (-(1/2))) 2 (raw demo)
def prediction (d : Nat) := (1/2 : Rat) * bin (1/2) d demo

theorem demoValues :
    mixedMean = 1/4 ∧ directMean = 3/8 ∧
    prediction 1 = 1/4 ∧ prediction 2 = 3/8 := by decide +kernel

theorem distinctValues : (1/4 : Rat) ≠ 3/8 := by
  intro h
  have e := congrArg Rat.num h
  have a : (1/4 : Rat).num = 1 := by decide +kernel
  have b : (3/8 : Rat).num = 3 := by decide +kernel
  rw [a,b] at e
  exact (by decide : (1 : Int) ≠ 3) e

theorem distinguish :
    mixedMean = prediction 1 ∧ directMean = prediction 2 ∧
    mixedMean ≠ prediction 2 ∧ directMean ≠ prediction 1 := by
  obtain ⟨a,b,c,d⟩ := demoValues
  rw [a,b,c,d]
  exact ⟨rfl,rfl,distinctValues,Ne.symm distinctValues⟩
#print axioms distinguish
end MaxRL
