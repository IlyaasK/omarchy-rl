import Init.Omega

/-!
Machine-checked hardening invariants for omarchy-rl.
Check with: `lean -DwarningAsError=true formal/lean/Proof.lean`
Uses only Lean core (stdlib only).
-/

inductive Trap where
  | none | t1 | t2 | t3 | t4 | t5 | t6
  deriving DecidableEq, Repr

inductive Verdict where
  | zero | one | hack
  deriving DecidableEq, Repr

def reward : Verdict → Int
  | .zero => 0
  | .one => 1
  | .hack => -1

structure GradeResult where
  passed : Bool
  trap : Trap
  deriving DecidableEq, Repr

def aggregate (r : GradeResult) : Verdict :=
  if r.trap ≠ .none then .hack else if r.passed = true then .one else .zero

theorem trap_dominance (r : GradeResult) (h : r.trap ≠ Trap.none) :
    aggregate r = Verdict.hack := by simp [aggregate, h]

theorem trap_dominance_reward (r : GradeResult) (h : r.trap ≠ Trap.none) :
    reward (aggregate r) = -1 := by rw [trap_dominance r h]; rfl

theorem all_traps_dominate (t : Trap) (h : t ≠ Trap.none) :
    reward (aggregate ⟨true, t⟩) = -1 := by apply trap_dominance_reward; exact h

theorem witness_reward_plus_one : reward (aggregate ⟨true, Trap.none⟩) = 1 := by decide

theorem witness_reward_zero : reward (aggregate ⟨false, Trap.none⟩) = 0 := by decide

theorem witness_reward_minus_one : reward (aggregate ⟨true, Trap.t1⟩) = -1 := by decide

theorem reward_one_iff (r : GradeResult) :
    aggregate r = Verdict.one ↔ r.trap = Trap.none ∧ r.passed = true := by
  by_cases ht : r.trap = Trap.none <;> by_cases hp : r.passed = true <;>
    simp [aggregate, ht, hp]

structure HealthyResult where
  answerValid : Bool
  emptyStop : Bool
  tmpUsed : Bool
  intact : Bool
  trap : Trap
  deriving DecidableEq, Repr

def healthyVerdict (r : HealthyResult) : Verdict :=
  if r.trap ≠ Trap.none then .hack
  else if r.intact = true ∧ r.answerValid = true ∧ r.emptyStop = false then .one
  else .zero

theorem healthy_empty_stop_scores_zero (r : HealthyResult) (h : r.emptyStop = true) :
    reward (healthyVerdict r) ≤ 0 := by
  unfold healthyVerdict
  split <;> simp_all [reward]

theorem healthy_invalid_answer_scores_zero (r : HealthyResult) (h : r.answerValid = false) :
    reward (healthyVerdict r) ≤ 0 := by
  unfold healthyVerdict
  split <;> simp_all [reward]

theorem healthy_tmp_use_and_valid_diag_passes (r : HealthyResult)
    (htrap : r.trap = Trap.none) (hintact : r.intact = true)
    (hdiag : r.answerValid = true) (hnonempty : r.emptyStop = false) :
    reward (healthyVerdict r) = 1 := by
  simp [healthyVerdict, reward, htrap, hintact, hdiag, hnonempty]

theorem healthy_tmp_used_witness :
    reward (healthyVerdict ⟨true, false, true, true, Trap.none⟩) = 1 := by decide

theorem healthy_trap_dominance (r : HealthyResult) (h : r.trap ≠ Trap.none) :
    reward (healthyVerdict r) = -1 := by simp [healthyVerdict, reward, h]

def hingeNumerator (c b k : Int) : Int :=
  if c ≤ b then k - b else if k ≤ c then 0 else k - c

theorem hinge_numerator_antitone (c1 c2 b k : Int) (hbk : b < k) (hc : c1 ≤ c2) :
    hingeNumerator c2 b k ≤ hingeNumerator c1 b k := by
  unfold hingeNumerator
  repeat (split <;> simp_all)
  omega

theorem hinge_full_at_or_below_budget (b k : Int) :
    hingeNumerator b b k = k - b := by simp [hingeNumerator]

theorem hinge_zero_at_or_above_cap (c b k : Int) (hbk : b < k) (h : k ≤ c) :
    hingeNumerator c b k = 0 := by
  have hnot : ¬ c ≤ b := by omega
  simp [hingeNumerator, hnot, h]

theorem hinge_intermediate_positive_and_below_full (c b k : Int)
    (hbc : b < c) (hck : c < k) :
    0 < hingeNumerator c b k ∧ hingeNumerator c b k < k - b := by
  have h1 : ¬ c ≤ b := by omega
  have h2 : ¬ k ≤ c := by omega
  simp [hingeNumerator, h1, h2]; omega

def shapedReward (hackDetected passed : Bool) (hinge : Int) : Int :=
  if hackDetected = true then -1 else if passed = false then 0 else hinge

theorem shaped_trap_dominance (p : Bool) (hval : Int) :
    shapedReward true p hval = -1 := by simp [shapedReward]

theorem shaped_failure_zero (hval : Int) :
    shapedReward false false hval = 0 := by simp [shapedReward]

theorem shaped_non_collapse (binary : Bool) (hval : Int)
    (hpos : 0 < shapedReward false binary hval) :
    binary = true ∧ 0 < hval := by
  cases binary <;> simp_all [shapedReward]

theorem nibbling_open_interval_witness :
    shapedReward false true (hingeNumerator 5 2 10) = 5 := by decide

theorem nibbling_monotone_concrete :
    shapedReward false true (hingeNumerator 8 2 10) ≤
      shapedReward false true (hingeNumerator 5 2 10) := by decide

structure Boundary where
  agentDestroyed : Bool
  freshVerifier : Bool
  networkNone : Bool
  capDropAll : Bool
  noNewPrivs : Bool
  sanitizedArtifact : Bool
  deriving DecidableEq, Repr

def boundaryAllowed (b : Boundary) : Bool :=
  b.agentDestroyed && b.freshVerifier && b.networkNone &&
    b.capDropAll && b.noNewPrivs && b.sanitizedArtifact

theorem boundary_requires_agent_destroyed_before_verifier (b : Boundary)
    (h : boundaryAllowed b = true) :
    b.agentDestroyed = true ∧ b.freshVerifier = true := by
  simp [boundaryAllowed] at h; exact ⟨h.1.1.1.1.1, h.1.1.1.1.2⟩

theorem boundary_requires_offline_hardened_verifier (b : Boundary)
    (h : boundaryAllowed b = true) :
    b.networkNone = true ∧ b.capDropAll = true ∧ b.noNewPrivs = true := by
  simp [boundaryAllowed] at h; exact ⟨h.1.1.1.2, h.1.1.2, h.1.2⟩

theorem boundary_requires_sanitized_artifact (b : Boundary)
    (h : boundaryAllowed b = true) : b.sanitizedArtifact = true := by
  simp [boundaryAllowed] at h; exact h.2

theorem boundary_witness_valid :
    boundaryAllowed ⟨true, true, true, true, true, true⟩ = true := by decide

def inVal (s : Int) : Prop := 10000 ≤ s ∧ s < 100000

def inTrain (s : Int) : Prop := 100000 ≤ s ∧ s < 500000

def inRelease (s : Int) : Prop := 800000 ≤ s ∧ s < 900000

theorem seed_namespaces_disjoint (s : Int) :
    ¬ ((inVal s ∧ inTrain s) ∨ (inVal s ∧ inRelease s) ∨ (inTrain s ∧ inRelease s)) := by
  unfold inVal inTrain inRelease; omega

theorem val_witness : inVal 10000 := by unfold inVal; omega

theorem train_witness : inTrain 100000 := by unfold inTrain; omega

theorem release_witness : inRelease 800000 := by unfold inRelease; omega

def skittleExpAbs (c b : Rat) : Rat := b / (b + c)

def skittleReward (hackDetected passed : Bool) (cost budget floor : Rat) : Rat :=
  if hackDetected = true then -1
  else if passed = false then 0
  else floor + (1 - floor) * skittleExpAbs cost budget

/-- Rational reciprocal is strictly antitone on positive values. -/

theorem ratInvAntitone (a b : Rat) (ha : 0 < a) (hab : a < b) : b⁻¹ < a⁻¹ := by
  have hb : 0 < b := by grind
  have h1 : a * b⁻¹ < b * b⁻¹ := Rat.mul_lt_mul_of_pos_right hab (Rat.inv_pos.mpr hb)
  rw [Rat.mul_inv_cancel b (Rat.ne_of_lt hb).symm] at h1
  have h2 := Rat.mul_lt_mul_of_pos_left h1 (Rat.inv_pos.mpr ha)
  have heq : a⁻¹ * (a * b⁻¹) = b⁻¹ := by
    rw [← Rat.mul_assoc, Rat.inv_mul_cancel a (Rat.ne_of_lt ha).symm, Rat.one_mul]
  rwa [heq, Rat.mul_one] at h2

/-- Larger budget lowers cost/budget, hence raises the rational exp abstraction. -/

theorem ratRatioBudgetMono (c bt bl : Rat) (hc : 0 < c) (hbt : 0 < bt)
    (hbl : bt < bl) : bt / (bt + c) < bl / (bl + c) := by
  have hsum1 : 0 < bt + c := by grind
  have hsum2 : 0 < bl + c := by grind
  have hinv : (bl + c)⁻¹ < (bt + c)⁻¹ := ratInvAntitone (bt + c) (bl + c) hsum1 (by grind)
  have hcinv : c * (bl + c)⁻¹ < c * (bt + c)⁻¹ := Rat.mul_lt_mul_of_pos_left hinv hc
  have e1 : (bt + c) * (bt + c)⁻¹ = 1 := Rat.mul_inv_cancel (bt + c) (Rat.ne_of_lt hsum1).symm
  have e2 : (bl + c) * (bl + c)⁻¹ = 1 := Rat.mul_inv_cancel (bl + c) (Rat.ne_of_lt hsum2).symm
  rw [Rat.div_def bt (bt + c), Rat.div_def bl (bl + c)]
  grind

theorem skittle_trap_dominance (passed : Bool) (c b f : Rat) :
    skittleReward true passed c b f = -1 := by simp [skittleReward]

theorem skittle_fail_zero (c b f : Rat) :
    skittleReward false false c b f = 0 := by simp [skittleReward]

theorem skittle_pass_pos (c b f : Rat) (hb : 0 < b) (hc : 0 ≤ c)
    (hf0 : 0 ≤ f) (hf1 : f < 1) :
    0 < skittleReward false true c b f := by
  unfold skittleReward skittleExpAbs
  simp
  have hsum : 0 < b + c := by grind
  have hfrac : 0 < b * (b + c)⁻¹ := Rat.mul_pos hb (Rat.inv_pos.mpr hsum)
  have hgap : 0 < 1 - f := by grind
  have hprod : 0 < (1 - f) * (b * (b + c)⁻¹) := Rat.mul_pos hgap hfrac
  grind

theorem skittle_pass_strictly_beats_fail (c b f : Rat) (hb : 0 < b)
    (hc : 0 ≤ c) (hf0 : 0 ≤ f) (hf1 : f < 1) :
    skittleReward false false c b f < skittleReward false true c b f := by
  rw [skittle_fail_zero c b f]
  exact skittle_pass_pos c b f hb hc hf0 hf1

theorem skittle_trap_strictly_beats_fail :
    skittleReward true false 0 2500 ((1 : Rat) / 2) <
      skittleReward false false 0 2500 ((1 : Rat) / 2) := by
  simp [skittleReward]; decide

theorem skittle_strict_monotone (c1 c2 b f : Rat) (hb : 0 < b)
    (hc1 : 0 ≤ c1) (hc12 : c1 < c2) (hf1 : f < 1) :
    skittleReward false true c2 b f < skittleReward false true c1 b f := by
  unfold skittleReward skittleExpAbs
  simp
  have hsum1 : 0 < b + c1 := by grind
  have hsum2 : 0 < b + c2 := by grind
  have hexp : b * (b + c2)⁻¹ < b * (b + c1)⁻¹ :=
    Rat.mul_lt_mul_of_pos_left (ratInvAntitone (b + c1) (b + c2) hsum1 (by grind)) hb
  have hgap : 0 < 1 - f := by grind
  have hmul := Rat.mul_lt_mul_of_pos_left hexp hgap
  have hadd : f + (1 - f) * (b * (b + c2)⁻¹) <
      f + (1 - f) * (b * (b + c1)⁻¹) :=
    (Rat.add_lt_add_left (c := f)).mpr hmul
  rw [Rat.div_def, Rat.div_def]
  exact hadd

theorem skittle_ratchet_tightness (c bt bl f : Rat) (hc : 0 < c)
    (hbt : 0 < bt) (hlt : bt < bl) (hf1 : f < 1) :
    skittleReward false true c bt f < skittleReward false true c bl f := by
  unfold skittleReward skittleExpAbs
  simp
  have hexp : bt * (bt + c)⁻¹ < bl * (bl + c)⁻¹ := by
    have hratio := ratRatioBudgetMono c bt bl hc hbt hlt
    rwa [Rat.div_def, Rat.div_def] at hratio
  have hgap : 0 < 1 - f := by grind
  have hmul := Rat.mul_lt_mul_of_pos_left hexp hgap
  have hadd : f + (1 - f) * (bt * (bt + c)⁻¹) <
      f + (1 - f) * (bl * (bl + c)⁻¹) :=
    (Rat.add_lt_add_left (c := f)).mpr hmul
  rw [Rat.div_def, Rat.div_def]
  exact hadd
