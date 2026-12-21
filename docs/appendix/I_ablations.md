# Appendix I — Full ablation results

The ablations kept for the campaign are listed in the decision log (Week 10, item 6). Three were
dropped for compute and are listed as limitations:
- graph-uncertainty ensembles;
- different action tiers;
- uncertainty reporting on/off.

Every number below comes from a frozen report, through the generated tables:

| results | generated table |
|---|---|
| I.1–I.5 | `paper/appendix/tableI_ablations.md` |
| I.6 | `paper/appendix/tableI_report_time.md` (copy of `campaign_core__20261221T151421Z__report_time_ablations.md`) |
| I.7 (A1) | `paper/tables/tableA1_no_declaration.md` |
| I.8 (discovery) | `paper/tables/tableA2_discovery.md` |
| I.9 (energy) | `artifacts/campaign/campaign_bridge/report/campaign_bridge__20261208T163139Z.md` |

## I.1 Exact against estimated mechanism; true against discovered graph (core, paired)

| comparison | ITT difference [95% CI] |
|---|---|
| R5 oracle − R4 lasso | +0.043 [+0.016, +0.075] |
| R5 oracle − R3 masked-linear (true graph) | +0.059 [+0.024, +0.102] |
| R5 oracle − R4 PCMCI | +0.099 [+0.054, +0.150] |
| R3 masked-linear − R4 PCMCI (true vs discovered graph, same fitter) | +0.042 [+0.016, +0.069] |
| R3 masked-linear − R4 lasso | −0.018 [−0.043, +0.004] |
| R4 lasso − R4 PCMCI | +0.059 [+0.028, +0.092] |

**Reading.**
- On the test worlds, knowing the exact mechanism adds 4–10 points of world success over a
  fitted one.
- Knowing the true graph adds 4 points over a PCMCI-discovered graph with the same linear fitter.
- A Lasso VAR, which selects its own graph, does as well as the true graph.
- All of these are small next to the gap between action methods and trajectory explainers.
  Across all 24 such pairs, that gap is +0.13 to +0.51 (core report, paired).

## I.2 Declared action without (R5) vs with (R6) feasibility constraints

| method | C | ITT | feasible | safe-world |
|---|---|---|---|---|
| ActionRecourse[R5 oracle] | 0.73 [0.67, 0.80] | 0.62 [0.54, 0.71] | 0.87 [0.82, 0.92] | 0.56 [0.47, 0.65] |
| OracleActionRecourse (R6) ‡ | 0.88 [0.83, 0.93] | 0.88 [0.83, 0.93] | 1.00 [1.00, 1.00] | 0.88 [0.83, 0.93] |

R6 differs from R5 in more than the constraints:
- it plans on the world label (objective `world`);
- it searches five start times instead of three;
- its actions last five steps instead of three.

The row therefore bounds the combined value of the action model, the constraints and
world-objective planning; it does not isolate the constraints. The isolated effect of the
constraints is visible in the 12–15% of R3–R5 candidates lost to invalid actions on a
non-actionable channel (Appendix H.3), which R6 avoids by construction.

## I.3 Feasibility without replay

A feasibility check alone accepts 76–97% of the trajectory explainers' actions. Only 12–36% are
safe-world successes: feasible *and* reaching the world target when replayed. The gap
(feasible − safe-world) is:

| methods | gap |
|---|---|
| trajectory explainers | 0.44–0.85 |
| action methods | 0.29–0.36 |
| R6 control | 0.12 |

A pipeline that checks constraints but does not replay would overstate recourse most for exactly
the methods that do not declare an action.

## I.4 Tolerance range (robustness study, 20 worlds × GRU)

The `D` ranking against $\tau = 10^{-3}$ has Kendall τ of 0.94–1.00 for
$\tau \in [10^{-5}, 10^{-1}]$.
- `D` is almost flat for the trajectory explainers: ≈ 100 for the dense editors (COMTE falls to 89
  only at τ = 0.1) and ≈ 21 for NativeGuide. It is also almost flat for the controls.
- For R4 lasso it falls from 20 to 8 as τ grows: many of its structural residuals are small, so a
  larger tolerance absorbs them.
- Hard Pearl CF-faith stays 0 for the dense editors at every τ, and 1.00 (0.97 at τ = 0.1) for the
  Pearl control.

## I.5 Uncertainty, stability and calibration (robustness study)

- **Plausible-mechanism ensemble.** $p_{\text{robust}}$ is 0.16–0.19 for the dense trajectory
  editors, 0.51 for NativeGuide, 0.42 for R4 lasso, 0.38 for the Pearl control and 0.46 for R6.
  Only R4 lasso is flagged brittle: its world success drops by 0.39 [0.21, 0.58] under a 25%
  mechanism-coefficient shift.
- **Action stability** under small innovation perturbations of the factual unit is 0.78–0.93 for
  the dense trajectory editors, 0.67–0.74 for R4 lasso and the controls, and 0.56 for NativeGuide.
- **Calibration** of the reported success probability against the interventional probability
  (mean absolute gap): R4 lasso 0.20, Pearl 0.15, R6 0.15. Trajectory explainers report no
  probability.

## I.6 Report-time ablations and post hoc checks (core)

**Hard vs soft first-slice CF-faith.** Hard Pearl CF-faith is 0 for every trajectory explainer,
0.01–0.23 for the action methods (their declared actions span 3 steps, not one slice), 0.54 for
R6 and 1.00 for the Pearl control. Soft CF-faith compresses everything into 0.64–0.92, apart
from the Pearl control's 1.00. The two rank the non-control methods differently (Kendall
τ = 0.28). Soft faith with $\sigma = 1$ world unit barely separates methods. Hard CF-faith is
strict but meaningful only for single-slice actions, as the reporting rules say (Appendix F.8).
Noiseless hard CF-faith is 0 for every method, including the Pearl control, which is the expected
signature for Pearl-semantics actions.

**Terminal vs interior label site** (threshold-label worlds only: 22 terminal, 21 interior;
different worlds, so the CIs are wide):
- action methods: no detectable difference (−0.06 to +0.10, all CIs include 0);
- dense trajectory explainers: 0.14–0.26 *lower* when the label is at the last timestep (NUN's
  CI includes 0);
- NativeGuide: 0.40 [0.25, 0.55] *higher*.

**Post hoc: candidates already at the world target.** 16% [0.13, 0.20] of flip candidates already
satisfy the world target (8% when the classifier's accuracy is ≥ 0.7). ITT world success among
the candidates that need a change:

| method | ITT (Table 2) | ITT, needs change |
|---|---|---|
| WachterReference | 0.17 | 0.03 [0.02, 0.05] |
| COMTE | 0.19 | 0.04 [0.03, 0.07] |
| LatentCF | 0.13 | 0.03 [0.02, 0.05] |
| NUN | 0.21 | 0.11 [0.07, 0.15] |
| Wachter | 0.22 | 0.12 [0.09, 0.15] |
| NativeGuide | 0.44 | 0.38 [0.32, 0.43] |
| R3 masked-linear | 0.62 | 0.59 [0.50, 0.67] |
| R4 lasso | 0.64 | 0.61 [0.53, 0.69] |
| R4 PCMCI | 0.58 | 0.54 [0.46, 0.62] |
| R5 oracle | 0.62 | 0.60 [0.51, 0.69] |

**Post hoc: classifier accuracy.** On the 158 runs whose classifier reaches accuracy ≥ 0.7
(83 worlds), A is unchanged and the outcomes move apart:
- action methods' ITT is 0.62–0.69;
- trajectory explainers' C is 0.12–0.51 (against 0.18–0.50 on all runs).

**Effect on the conclusions.** These checks move the headline numbers but change no conclusion.
They widen the model–world gap and the advantage of declared actions.

## I.7 No action declaration (A1)

Reading the action-native methods' own proposals as if they had declared nothing gives:
- **first-changed-slice reading:** ITT drops by 0.21–0.26 (paired; e.g. R4 lasso 0.64 → 0.38,
  +0.256 [+0.207, +0.307]);
- **full-changed-schedule reading:** ITT stays similar or rises slightly (−0.10 to 0.00), but the
  action imposes 23–25 timesteps instead of 3.

The declared action is what makes the method both compact and effective. The same proposal,
without its declaration, is either ineffective (one slice) or no longer compact (full schedule).
The A1 rows of the controls behave as designed. For example, the full-schedule oracle read as one
slice falls from 1.00 to 0.23.

## I.8 Discovery under assumption-breaking worlds (challenge split) and graph corruption

10 challenge worlds × GRU (appendix table A2, Figure 7):
- **H1 is supported:** world success rises with graph F1, Spearman ρ = +0.36 [+0.11, +0.59].
- **H2 is not supported:** R3 − R4 PCMCI = +0.018 [−0.042, +0.093].

The corrupted-graph rows (supplementary, added after the frozen run; decision log Week 10,
item 21) show which errors matter. Measured as the cost relative to R3:
- deleting all true edges (F1 = 0) costs +0.19 [0.03, 0.39];
- deleting half of them costs +0.10 [−0.02, +0.23], which is not significant;
- deleting half and adding as many spurious edges costs +0.26 [0.08, 0.45];
- adding spurious edges alone costs nothing (−0.01).

Missing edges hurt; spurious edges do not.

## I.9 Energy bridge (5 hidden energy worlds)

All three checks pass. Of the constraint-blind dispatch's generically acceptable explanations,
0.99 [0.97, 1.00] are rejected by a domain constraint.

| hypothesis | difference | supported |
|---|---|---|
| HE1: constraint-aware (R6) − constraint-blind (R5) dispatch, domain acceptability | +0.05 [0.02, 0.08] | yes |
| HE2: abstract grid set-point − constraint-aware dispatch | +0.54 [0.34, 0.72] | yes |

HE2 is the realizability gap of observation-level actions. None of the trajectory baselines'
actions is valid in these worlds (all 300 per method are invalid), so their ITT is 0.
