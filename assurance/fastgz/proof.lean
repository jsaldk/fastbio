-- Independent arithmetic lemma for the BSIZE field. Run with Lean 4.
-- The u16 conversion is modeled by reducing modulo 2^16.
import Std

namespace FastGz

def bsize (n : Nat) : Nat := (n - 1) % 65536

theorem bsize_roundtrip (n : Nat) (positive : 0 < n) (fits : n ≤ 65536) :
    bsize n + 1 = n := by
  have bound : n - 1 < 65536 := by omega
  unfold bsize
  rw [Nat.mod_eq_of_lt bound]
  omega

-- Explicit witnesses for a valid boundary and two invalid variants.
example : bsize 65536 + 1 = 65536 := bsize_roundtrip 65536 (by decide) (by decide)
example : (65536 : Nat) % 65536 + 1 ≠ 65536 := by decide
example : bsize 65537 + 1 ≠ 65537 := by decide

end FastGz
