# Appendix G — Statistical analysis

Code: `twist.evaluation.statistical_analysis`, `twist.evaluation.study`. Protocol: §8 of
[`../evaluation_protocol.md`](../evaluation_protocol.md), frozen at v1.0 in Week 8 (v1.3 for the
campaign) before any test world was opened.

## G.1 Units of analysis

The data are nested: world → classifier → factual unit → explainer seed. Worlds are the
independent replicates. Units are paired across methods within a world × classifier: every
method explains the same 100 units. Seeds are repeated measurements of one unit, and exist only
for stochastic methods.

## G.2 Point estimates and intervals

Each headline cell is a mean over its population, except two that use the median:
$E_{\text{replay}}$ (heavy-tailed) and the action fraction.

Every cell has a 95% percentile interval from a **hierarchical bootstrap** with 1,000 draws. Each
draw:
1. resamples worlds with replacement;
2. then classifiers within each drawn world;
3. then units within each drawn world × classifier;
4. then seeds within each drawn unit.

The statistic is recomputed on the pooled draw. Resampling at every level propagates
between-world, between-classifier and within-world variation into the interval. The
implementation (`bootstrap_draws`) builds the nested index once and evaluates all columns on the
same draws, so the intervals of one table are jointly drawn.

## G.3 Paired comparisons

Every claim that one method does better than another uses a **paired difference** of ITT world
success on the units both methods saw:
1. average each method over its seeds, per unit;
2. take $d = v_A - v_B$ per unit;
3. bootstrap the mean of $d$ over worlds → classifiers → units.

The report gives:
- the mean difference and its 95% CI;
- the standardized effect $d_z=\bar{d}/\mathrm{sd}(d)$;
- the probability of superiority $P(d>0)+\tfrac12P(d=0)$.

The core study has 45 such comparisons, one for every pair of the 10 non-control methods. A
comparison supports a claim only if its CI excludes 0. Unpaired point estimates are never used to
rank methods.

R5 methods do not run on partially observed worlds. Their comparisons therefore use the 80
observed-state worlds; the shared-unit count is reported with each comparison.

## G.4 Unpaired populations

Some comparisons involve different units, and use a different bootstrap:
- **Robustness shifts** (base against shifted units): a **world-blocked** bootstrap resamples
  worlds jointly, then units independently within each population.
- **Label-site contrast** (Appendix I.6): the two groups are different worlds, so each group is
  bootstrapped on its own.

## G.5 Pre-declared checks and hypotheses

- **Core study acceptance:**
  - positive controls pass, with the whole CI on the required side;
  - negative controls fail a relevant criterion;
  - all comparisons are paired with finite CIs;
  - the draft's model–world gap ($\Delta_{\text{total}}>0$ for trajectory baselines) has a CI above
    0 in at least 2 worlds from at least 2 families.

  All four passed. The gap is positive in 100 of 100 worlds, across all 5 families.
- **Robustness:** every headline metric has a CI, every method has a tolerance profile, and
  brittleness is identified. All passed; R4 lasso is flagged brittle.
- **Discovery:**
  - H1: world success increases with graph F1 (Spearman ρ > 0, CI above 0). Supported:
    ρ = +0.36 [+0.11, +0.59].
  - H2: not knowing the graph costs world success (R3 − R4 PCMCI > 0). Not supported:
    +0.018 [−0.042, +0.093].
- **Energy bridge:** checks 1–3 and hypotheses HE1 and HE2 (protocol §9a). Results are in the
  bridge report.

## G.6 Multiplicity

No family-wise correction is applied to the 45 paired comparisons. The paper's claims rest on a
small number of pre-declared contrasts:
- the model–world gap;
- action methods against trajectory explainers;
- R5 against R4;
- H1 and H2.

All other comparisons are descriptive. Several pre-declared contrasts have CIs far from 0 (for
example R3 − NUN +0.41 [0.34, 0.48]), so a Bonferroni correction over 45 tests would not change
them. Effects whose CIs lie close to 0 are flagged as such in the text:
- R3 − R4 PCMCI: +0.042 [0.016, 0.069];
- R5 − R4 lasso: +0.043 [0.016, 0.075].

## G.7 Post hoc analyses

Analyses added after the results were seen are labelled *post hoc* wherever they appear:
- the corrupted-graph discovery rows (decision log, Week 10, item 21);
- the already-at-target and classifier-accuracy checks (Appendix I.6).

They are reported as sensitivity analyses and are not used to support the pre-declared
hypotheses.
