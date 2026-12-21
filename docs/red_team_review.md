# Internal red-team review (Week 12)

This review challenges the benchmark on the eight questions of plan §Week 12, task 4. For each,
it gives the strongest objection, the evidence, and the resulting verdict:
- **holds**: the design answers the objection;
- **mitigated**: the objection is partly right, and the paper must state it;
- **open**: the objection stands, and the paper must say so.

This is an internal review by the benchmark's builders, not an independent one. Its findings
should be re-checked by people outside the project before submission.

Unless cited from a report, the per-family and per-architecture numbers below are unweighted means
over runs, computed for this review from the frozen run summaries. They have no CIs and are
descriptive only.

## 1. Does a metric merely reward the benchmark's own assumptions?

**Objection.** World success is defined by replay in an additive-noise, lagged SCM. The action
methods (R3–R5) plan with models from the same class: a linear VAR, a masked linear fit, or the
oracle. They may win because they share the benchmark's assumptions, not because declared actions
are better.

**Evidence.**
- The advantage is not uniform across families. Action methods reach 0.94 on spring worlds and
  0.85–0.87 on state-space worlds, but only 0.22–0.28 on regime worlds, where NativeGuide reaches
  0.24.
  - The regime result is mostly invalid actions: 12 of the 20 regime worlds have a non-actionable
    driver that methods below R6 are not told about (Appendix H.3).
  - So a large part of the advantage depends on the action space being known.
- On the challenge split, whose worlds break the standard pool's assumptions, the true graph has no
  detectable advantage over PCMCI (H2 not supported). World success still rises with graph quality
  (H1).
- The model–world gap itself (A ≈ 1, C 0.18–0.50 for trajectory explainers) does not depend on
  which method shares the assumptions. It is measured per unit against the world's own label in
  all 100 worlds.

**Verdict: mitigated.**
- Keep: the gap claim (X1, X2).
- State in the paper:
  - the action-method advantage is measured in worlds whose mechanism class the R3/R4 estimators
    can represent;
  - it shrinks to nothing in regime worlds when the action space is undeclared;
  - no method with a misspecified model class was run except the controlled
    `PlausibleButMechanismWrongEdit` control.

## 2. Is action cost representation-dependent?

**Objection.** `D`, action size and cost count observed timesteps and world units. Re-sampling
time, adding channels or rescaling a variable changes them.

**Evidence.**
- The reporting rules already handle this:
  - `D` is never called an action cost (action schema, "Costs versus do-complexity");
  - costs are reported in world units only within one world;
  - no cost is compared across families.
- The tolerance sweep shows that the `D` *ranking* is stable (Kendall τ ≥ 0.94), but its level
  moves for R4 lasso (19 → 8).
- Figure 2's x-axis (edited timesteps) depends on T = 100 and the sampling rate.

**Verdict: holds for rankings within a world; open for absolute values.** The paper must give
`D` and cost as representation-specific and avoid any statement like "action methods need 30×
less effort". "3 against ≈ 100 imposed timesteps of 100" is safe.

## 3. Are trajectory-only methods treated fairly?

**Objection.**
- Trajectory explainers are scored through readings their authors never intended.
- They get only R1 information (reference data), while action methods get a fitted mechanism.
- The comparison mixes *method* with *information*.

**Evidence.**
- Readings are reported as diagnostics, never as the method's semantics:
  - two endpoint readings are always shown;
  - the full-schedule reading credits their proposals with high world success (e.g. COMTE 0.88)
    at its true cost;
  - the language rule is "not certified under the registered reading".
- Figure 3 is organised by access regime, so the information difference is explicit.
- NativeGuide, a trajectory method, reaches 0.44, with the smallest `replay_mismatch` share.

**But:**
- No trajectory method with mechanism access was run. The planned TSCausalCF (R5, mechanism as a
  residual penalty) is listed as "planned" in the compatibility matrix.
- M-CELS and CONFETTI were excluded for cost.

So "trajectory output versus declared action" is not separated from "R1 versus R3+ information".

**Verdict: open.** The paper must say that the comparison is between *method + information
bundles* and that the action-versus-trajectory contrast at equal information remains untested.
Ablation A1 is the cleanest evidence on declaration itself: the *same* proposal loses 0.21–0.26
when its declaration is removed. That is within-method and information-equal.

## 4. Are oracle controls presented as competing explainers?

**Evidence.**
- Controls are marked ‡ in every table and drawn in a separate colour.
- They are excluded from the 45 paired comparisons: those are all pairs of the 10 non-control
  methods.
- They are checked against pre-declared signatures, not ranked.
- The R6 control's 0.88 is given as an upper reference and flagged as confounded (Appendix I.2).

**Verdict: holds.** Keep the R6 control out of the abstract's numbers.

## 5. Are classifiers sufficiently diverse?

**Objection.**
- There are two small architectures (GRU ≈ 4.3k, TCN ≈ 10.8k parameters), with no per-world
  tuning.
- 37 of 200 are below 0.6 accuracy.
- There are no transformers, LSTMs or linear models in the campaign.

**Evidence.**
- The headline pattern is the same on both architectures. Mean ITT for GRU / TCN:
  - action methods 0.61–0.67 / 0.54–0.61;
  - trajectory explainers 0.12–0.45 / 0.14–0.44.
  - A is 0.92–1.00 on both.
- On the 158 runs with accuracy ≥ 0.7, A is unchanged and the action methods' ITT is 0.62–0.69
  (post hoc).

**Verdict: mitigated.** Classifier diversity is a stated limitation. The claims are about these
two architectures. The weak-classifier share must be reported (Appendix D) together with the
accuracy-restricted re-estimate.

## 6. Are statistical units independent?

**Objection.** Units within a world share the world and the classifier; seeds share units. The
1,000-unit-per-method counts overstate the evidence.

**Evidence.**
- Every CI comes from a hierarchical bootstrap that resamples worlds, then classifiers, then
  units, then seeds (Appendix G). The effective sample size is driven by the 100 worlds, not the
  20,000 unit-rows.
- Comparisons are paired on shared units.
- Weaker points:
  - there is no multiplicity correction across the 45 pairs (the smallest action-vs-trajectory
    lower bound is +0.06, so these survive any reasonable correction);
  - the label-site contrast is unpaired across different worlds;
  - worlds are i.i.d. draws from one generator, so the CIs generalise only to the generator's
    distribution.

**Verdict: holds, with two statements required.**
- Name the population: the TWIST generator's world distribution.
- Mark the label-site contrast as exploratory.

## 7. Are real-world claims too strong?

**Evidence.**
- The energy bridge is the only real-world-adjacent evidence:
  - five semi-synthetic worlds;
  - simulator dynamics;
  - real covariates;
  - the domain-expert review not yet done.
- The benchmark card, the limitations page and the energy domain note all bound it.
- The plan's language for high-stakes domains (medicine, finance) appears only as motivation.

**Verdict: mitigated.**
- The abstract and introduction may motivate with high-stakes uses, but must not claim
  validity there.
- Bridge results are stated as "in a semi-synthetic simulator".
- The pending expert review is listed.

## 8. Does the benchmark encourage overfitting?

**Objection.** The generator, factor pools and dev/val worlds are public. A method can be tuned to
the generator's families: for example, it can assume a lagged linear VAR. Repeated evaluation on
the hidden test split leaks information over time.

**Evidence and safeguards.**
- `twist_v1` test and challenge worlds derive their seeds from a secret.
- The challenge split uses out-of-pool factor levels.
- There is no leaderboard and no scalar score.
- Gaps:
  - the energy suite's hidden worlds derive from the public seed (disclosed);
  - there is no submission limit or protocol for third-party evaluation on the hidden split yet;
  - one fixed suite will lose its hidden status as it is reused.

**Verdict: mitigated.** The maintenance section must commit to:
- evaluating hidden splits only through the maintainers;
- rotating the secret for future releases;
- reporting challenge-split results alongside test-split results for any new method.

## Summary of required paper statements

1. The action-method advantage depends on a known action space and a representable mechanism
   class (regime worlds; §1).
2. `D` and costs are representation-specific; compare only within a world (§2).
3. Action-versus-trajectory is confounded with information access, except in ablation A1 (§3).
4. The R6 control is a reference, not a competitor (§4).
5. Two small classifier architectures; 37 of 200 weak (§5).
6. The inference population is the generator's world distribution; label site is exploratory
   (§6).
7. Bridge results hold in the simulator only; the expert review is pending (§7).
8. Hidden splits are evaluated by the maintainers only; secrets are rotated (§8).
