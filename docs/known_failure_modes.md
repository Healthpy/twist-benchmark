# Known failure modes

This page lists where TWIST's numbers can mislead, and how to detect and handle each case. It has
two parts:
- failure modes of the **benchmark** (§1–§3), which affect how every result is read;
- failure modes of the **methods** it reveals (§4).

The numbers come from the Week 10 campaign (appendices D, H and I).

## 1. Selection and denominators

**1.1 Flip candidates can already be at the world target.** Units are selected by the
classifier ($h(x)\ne y^*$), not by the world label. In the core study, 16% [13%, 20%] of flip
candidates already have $\ell^*(x)=y^*$. For them, an action that leaves the world label alone
counts as a world success.

*Effect:* this inflates C and ITT world success most for methods whose actions do little. Among
the candidates that need a change, the trajectory explainers' world success is 0.03–0.12
(NativeGuide 0.38), against 0.13–0.22 headline. The action methods barely move (0.54–0.61
against 0.58–0.64).

*Handle:* report the already-at-target share and world success among the rest
(`scripts/report_time_ablations.py`). A future protocol version should require
$\ell^*(x)\ne y^*$ as well, or report both populations.

**1.2 Near-chance classifiers.** 37 of the 200 core classifiers have test accuracy below 0.6, in
23 of the 100 test worlds (none in spring worlds). The cause has not been analysed. The labels
pass the balance check, but it is untested whether more capacity or training would learn them
from the observations.

*Effect:* explaining such a classifier is legitimate, but A then says little about the world, and
these runs carry most of the already-at-target candidates.

*Handle:* report classifier accuracy with every result, and re-estimate on runs with accuracy
≥ 0.7. In the campaign this check changes no conclusion (Appendix I.6).

**1.3 Abstention and invalid actions shrink the scorable population.** A, B, C and
$E_{\text{replay}}$ are conditional on a scorable action.

*Handle:* compare methods only by ITT world success, where no action counts as a failure. Always
report `n_scorable`, abstentions and invalid actions.

**1.4 Invalid actions concentrate in one world type.** Twelve regime worlds have a non-actionable
observed regime driver. Methods below R6 are not told which channels are actionable, so 12–15%
of their candidates fail validation there.

*Handle:* read invalid-action rates per family (`tableH_failures.md`). Note that they measure
missing action-model knowledge, not optimization quality.

## 2. Metric semantics

**2.1 Readings are diagnostics, not the method's semantics.** A trajectory explainer's score
depends on how its proposal is read as an action:
- `first_change_atomic` is compact but usually does not regenerate the proposal;
- `full_changed_schedule` regenerates it but imposes about 100 timesteps.

*Handle:* report both readings, and never describe a trajectory method as "failing causal
recourse"; it is "not certified under the registered reading".

**2.2 First-slice CF-faith fits single-slice actions only.** Action methods that declare
3-step interval actions score 0.01–0.23 on hard Pearl CF-faith although their own action replays
the proposal. Soft CF-faith ($\sigma=1$) compresses all methods into 0.64–0.92 and ranks them
differently from hard CF-faith (Kendall τ 0.28).

*Handle:* for declared multi-step actions, use $E_{\text{replay}}$ and soft replay faith. Use
CF-faith as a diagnostic only.

**2.3 Do-complexity depends on representation and tolerance.**
- `D` counts observed timesteps that must be imposed.
- It changes with the channels observed and with τ. For R4 lasso it falls from 20 to 8 between
  τ = 1e-5 and 1e-1. The method ranking is stable (Kendall τ ≥ 0.94).
- `D` is not an action cost.

**2.4 World success is a threshold outcome.** Labels are median-threshold rules, so a unit near
the threshold flips with a tiny effect. C does not measure the size of the effect on the world.

*Handle:* report margins and costs alongside C.

**2.5 Feasibility depends on the configured constraints.** The core campaign configures only an
amplitude bound, |a| ≤ 3 world units, so "feasible" is a weak filter there. The energy bridge
shows how much domain constraints change acceptability: 99% of the constraint-blind dispatch's
generically acceptable actions violate a domain constraint.

## 3. Replay and worlds

**3.1 Exactness assumptions.** Exact unit-level replay requires:
- the recorded mechanism to be the data-generating one;
- strictly lagged parents;
- no unmeasured confounding;
- additive (or known-scale) innovations unchanged by the action.

Every world discloses these assumptions. Real systems violate them, and TWIST says nothing about
how far replay can be trusted there.

**3.2 Partially observed worlds.** Here the oracle replays from stored exogenous variables, so
world outcomes are exact. But abduction-based metrics are undefined there (NaN), and R5/R6
methods and controls are skipped. Comparisons involving them use the 80 observed-state worlds.

**3.3 Labels on the true state.** In partially observed worlds the world label is computed on the
latent state, so B − C also contains observation noise, not only classifier error.

**3.4 Synthetic mechanisms are simple.** Five families, k = 10, T = 100, lags ≤ 5, Gaussian-like
noise. Methods tuned to these worlds may not transfer. The challenge split and the energy bridge
are the only probes beyond this pool.

## 4. Failure modes of methods that TWIST exposes

| failure | signature | where it shows |
|---|---|---|
| model–world gap | A ≈ 1, C far lower; most of the loss is `replay_mismatch` | trajectory explainers (Table 2, Fig. 1, H.2) |
| dense rewrite | C rises only when ~100 timesteps are imposed (full-schedule reading) | Fig. 2 |
| adversarial validity | flips the classifier, CF-faith 0, `replay_mismatch` 68% | AdversarialTrajectoryEdit control |
| plausible but wrong mechanism | in-distribution proposals, E_replay ≫ tol, C 0.38 | mechanism-wrong control |
| classifier disagreement on the replay | the replay flips the classifier, but the world label does not follow (14–19% for action methods) | `outcome_disagreement`, H.2 |
| mechanism brittleness | world success drops under a 25% coefficient shift (R4 lasso −0.39) | Table 3, robustness |
| missing causal edges | deleting true edges costs world success; spurious edges do not | Fig. 7, A2 |
| overconfident success probabilities | reported vs interventional probability gap 0.15–0.20 | robustness calibration |
| no action without a declaration | the same proposal loses 0.21–0.26 ITT when read as one slice | A1 |

## 5. Operational issues seen in the campaign

- A crash in report generation (an empty LatentCF proposal) stopped the robustness report; the
  runs were complete. Reports can be rebuilt from finished runs with `--report-only`.
- A full rebuild of the core report needs more than 4 GB, more than an interactive node allows.
  Lean scripts (`a1_ablation_report.py`, `report_time_ablations.py`) stream one run at a time.
- NativeGuide raised on 45 perturbed units in the robustness study (`method_error`, counted as
  failures).
- The core report counts `NoActionAbstain` under two readings. This changes no number (decision
  log Week 10, item 22).
