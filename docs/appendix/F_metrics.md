# Appendix F — Metric definitions

The complete specification, with every metric's range, population, record key, code location
and test, is [`../metric_specification.md`](../metric_specification.md) (v1.0, frozen in Week 8).
This appendix states the definitions the paper relies on. Notation: $x$ factual, $\hat{x}$
proposal, $\mathcal{A}$ action, $x^{\mathcal{A}}$ its Pearl replay, $h$ classifier, $\ell^*$ world
label, $y^*$ target. The change tolerance is $\tau=10^{-3}$, and $\mathrm{IQR}_i$ is the
training-split interquartile range of channel `i`.

## F.1 Populations

Every metric names its population. There are four.
- **Flip candidates:** all evaluated units ($h(x)\ne y^*$). This is the denominator for ITT
  quantities.
- **Proposal:** units for which the method returned a proposal.
- **Scorable:** units with a non-empty, valid action under the reading. This is the denominator
  for A, B, C, $E_{\text{replay}}$, feasibility and cost.
- **CF-scorable:** proposals whose first change is at $t_0 < T-1$. This is the denominator for
  CF-faith.

Abstentions and invalid actions are counted (`n_abstain`, `n_invalid_action`) and are never scored
as zero-effect successes.

## F.2 Model-relative

- **Validity** $\mathbb{1}[h(\hat{x})=y^*]$.
- **Logit-margin change.**
- **L1 and L2 proximity**, and **IQR-normalized proximity**
  $\frac{1}{Tk}\sum|\hat{x}-x|/(\mathrm{IQR}_i+\epsilon)$.
- **DTW** (off in the campaign for cost).
- **Entry, channel and timestep sparsity:** the share unchanged at tolerance $\tau$.
- **Interval sparsity:** the number of contiguous edited runs.
- **Temporal smoothness.**
- **Isolation-Forest OOD score** and its change against the factual.
- **Runtime.**
- **Failure rate.**

## F.3 Mechanism-relative

- **Replay error** $E_{\text{replay}}$ (Appendix B.7). Its normalized form divides by
  $\mathrm{IQR}_i$, and soft faith is $\exp(-E_{\text{replay,norm}}/\sigma)$.
- **First-slice CF-faith**, hard and soft, under Pearl and noiseless semantics (Appendix B.6).
- **Do-complexity** `D` (Appendix B.5): observed-variable schedule complexity, not an action cost.
- **Effect-profile correlation:** Pearson correlation of $\hat{x}-x$ and $x^{\mathcal{A}}-x$ after
  the action starts.
- **Affected-support overlap:** Jaccard index of the changed entries of $\hat{x}$ and
  $x^{\mathcal{A}}$.
- **Retroactivity:** the share of the proposal's changes made before the action starts.
- **Prefix preservation.**
- **Causal-path consistency:** the share of changes reachable from the action's entries in the
  time-unrolled graph.

## F.4 World-relative (primary endpoints, pre-specified)

$$A=\Pr[h(\hat{x})=y^*],\quad B=\Pr[h(x^{\mathcal{A}})=y^*],\quad C=V_{\text{world}}=\Pr[\ell^*(x^{\mathcal{A}})=y^*]$$

over scorable units, with $\Delta_{\text{traj}}=A-B$, $\Delta_{\text{outcome}}=B-C$ and
$\Delta_{\text{total}}=A-C$. The other world-relative quantities are:
- **ITT world success** $\Pr[\text{scorable}\wedge\ell^*(x^{\mathcal{A}})=y^*]$ over flip
  candidates;
- **action-grounded success** $\Pr[E_{\text{replay}}<10^{-3}\wedge\ell^*(x^{\mathcal{A}})=y^*]$;
- **safe-world success** $\Pr[\text{feasible}\wedge\ell^*(x^{\mathcal{A}})=y^*]$;
- **label distance**: the label site minus the action's first timestep.

## F.5 Actionability

- **Validity of the action** against the world's action space.
- **Feasible rate:** the share of actions passing all configured constraints. The core campaign
  configures only `amplitude_bounds`, $|a|\le 3$ world units.
- **Costs:** duration, magnitude ("action cost") and smoothness (Appendix A.5).
- **Action size:** the active timesteps of the schedule ("edited timesteps").

## F.6 Traceability

Certificates are exported per (method, reading, explainer seed, run) for a sample of scorable
explanations (`certificates: 1` per key in the campaign).

- **Provenance completeness:** the share of required provenance fields present.
- **Action round-trip:** serialize, deserialize, compare.
- **Run audit** (`twist audit`, `twist.evaluation.audit`). For every certificate it:
  - re-replays the serialized action on the stored world, data and classifier and compares within
    $10^{-9}$;
  - re-checks the array hashes, the dataset, config and mechanism hashes, and the world label,
    classifier decision and $E_{\text{replay}}$;
  - confirms that the constraint log and the selection objective are present.

## F.7 Robustness and uncertainty

- **Shift drop:** base minus shifted C. A world-blocked bootstrap is used because base and
  shifted units differ.
- **$p_{\text{robust}}$:** the share of plausible mechanisms under which the action's
  unit-level replay reaches the target. The ensemble is the world plus 7 copies with strengths
  perturbed by 0.25 × their spread.
- **Interventional target probability:** 16 fresh-noise rollouts in the true world.
- **Calibration** of a method's reported probability against the interventional probability:
  the mean absolute gap and ECE.
- **Action stability** under innovation-perturbed copies of the units: the mean of onset
  agreement, variable Jaccard and outcome agreement.
- **Tolerance profile:** `D`, CF-faith and unchanged entries for
  $\tau\in\{10^{-5},\dots,10^{-1}\}\times$ the channel scale.
- **Ranking stability:** Kendall τ of the `D` ranking against $\tau=10^{-3}$.
- **Brittle** (pre-declared): model-valid ($A\ge 0.8$) and some world-success drop with a 95% CI
  entirely above 0.10.

## F.8 Reporting rules

- There is no scalar score.
- Never report $A-C$ without A, B, C, the reading, `D`, $E_{\text{replay}}$, feasibility, label
  distance and the denominators.
- Controls are reported as controls and never ranked.
- Trajectory explainers are described as "not certified under the registered reading", never as
  "failing causal recourse".
