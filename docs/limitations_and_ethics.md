# Limitations, ethical considerations and high-stakes use

TWIST evaluates counterfactual explanations of time-series classifiers against worlds whose
causal truth is known by construction. This page states what its results can and cannot support,
and how it should and should not be used.

## 1. What a TWIST result supports

A TWIST result supports claims about a method's behaviour **in synthetic or semi-synthetic
worlds that satisfy the disclosed assumptions**:
- whether its proposals flip the classifier (A);
- whether an action generates the proposal ($E_{\text{replay}}$);
- whether the action reaches the world's own target (C, ITT);
- what the action costs and whether it is feasible;
- whether this survives shifts;
- whether an auditor can replay it.

It supports *relative* conclusions between methods only through paired comparisons on shared
units.

## 2. What it does not support

- **Real-world validity.** The synthetic worlds are evaluation oracles, not models of any domain.
  The energy worlds use real weather and demand covariates, but their transformer, battery, policy
  and demand-response dynamics are a simulator. No result says that an explanation would work on
  a real grid, patient, machine or person. A domain-expert review of the energy bridge is still
  pending.
- **Certification.** Passing TWIST does not certify a method or an explanation for deployment.
  The certificates show that the *benchmark's* replay can be reproduced, not that the action is
  safe or appropriate.
- **Human usefulness.** TWIST measures no human understanding, trust or decision quality. That
  needs a user or expert study, which is out of scope.
- **Ranking by one number.** TWIST deliberately publishes no leaderboard score. Collapsing its
  axes into one number would hide the trade-offs (world success against action size, mechanism
  access, robustness) that it exists to show.
- **Statements about trajectory explainers' intended semantics.** Readings are benchmark
  diagnostics. A trajectory explainer that scores low under a reading is "not certified under the
  registered reading", not "wrong".

## 3. Scope limitations of the current release

- **Scale.** The campaign is reduced: 100 test worlds, two classifier architectures (GRU, TCN),
  one target class, 100 units per world × classifier, and three seeds for stochastic methods.
  Graph-uncertainty ensembles, action-tier ablations and uncertainty-reporting ablations were
  dropped for compute.
- **Worlds.** Five families: k = 10 channels, T = 100 steps, lags up to 5, additive or
  scale-additive noise. Instantaneous effects, unobserved confounding of the action, feedback
  through the decision itself, and non-stationary or multi-agent dynamics are not modelled.
- **Classifiers.** These are small fixed architectures with no per-world tuning, and 37 of 200
  are near chance (see [`known_failure_modes.md`](known_failure_modes.md)).
- **Selection.** Flip candidates are selected by the classifier, so 16% already meet the world
  target. This inflates headline C for weak actions (known failure mode 1.1).
- **Methods.** Six trajectory baselines and four action-native rows ran. Two registered baselines
  (M-CELS, CONFETTI) were excluded for cost.
- **Partially observed worlds.** Oracle-access methods and abduction-based metrics are undefined
  there.

## 4. Ethical considerations

**Recourse in high-stakes settings.** Counterfactual explanations are often offered as recourse:
"if you had done X, the decision would differ". TWIST shows that a proposal can flip a classifier
while the corresponding action would not change the outcome the classifier is meant to predict.
In the core study, this happens for most trajectory-explainer proposals. Presenting such
proposals to people as actionable advice could mislead them into costly actions that do not
achieve the outcome. This is the main harm the benchmark is designed to expose, not to enable.

**Gaming the classifier rather than changing the world.** A method that scores high on A but low
on C has learned to move the classifier, not the world. Reporting A without C, or using A as a
target, rewards exactly this behaviour. The reporting rules require A, B and C together.

**Constraints encode values.** Feasibility constraints (immutable variables, bounds, budgets)
decide which actions count as acceptable. In a real deployment they must come from domain
experts and the affected people, not from defaults. The core campaign uses only an amplitude
bound.

**Dual use.** The same machinery that finds actions which change a world's outcome could, in a
real system, be used to find minimal manipulations of a monitored process. TWIST works only on
synthetic worlds and releases no real-system models, so the added risk is small. Users who connect
it to a real system should treat the action search as a capability that needs the same review as
any control or intervention tool.

**Data.** The synthetic worlds contain no personal data. The energy bridge uses aggregate Dutch
weather and national demand profiles from Open Power System Data (CC-BY 4.0), with no household
or personal information.

**Hidden splits and fair evaluation.** The test and challenge worlds are hidden, and their seeds
derive from a secret, so that methods cannot be tuned to them. Publishing the secret or the hidden
mechanisms would turn the test split into a development split. Benchmark maintainers should rotate
the secret for any future hidden release.

## 5. Guidance for high-stakes use

If TWIST results inform a decision about a method intended for medicine, finance, energy
operation or any other setting where explanations may guide real actions:

1. **Use TWIST as a necessary check, not a sufficient one.** A method that fails to reach the world
   target in worlds where the mechanism is known is unlikely to do better where it is unknown. A
   method that succeeds here still needs validation in the target domain.
2. **Require a declared action.** Proposals without a declared, replayable action cannot be
   checked against a mechanism. In the campaign, reading a declared action's proposal without its
   declaration lost 0.21–0.26 of world success (Appendix I.7).
3. **Check the mechanism-access assumption.** Results at R5/R6 assume the true mechanism. In
   practice a method runs at R3/R4 at best: with a fitted or discovered mechanism, which can be
   brittle under shifts (R4 lasso −0.39 under a 25% coefficient shift).
4. **Configure real constraints and replay under them.** Feasibility without replay overstated
   safe recourse by 0.29–0.85 in the campaign (Appendix I.3).
5. **Report everything.** Report A, B, C, ITT, replay error, feasibility, cost, robustness, the
   regime and the denominators, with CIs. Report the already-at-target share and the classifier's
   accuracy.
6. **Keep a human decision-maker accountable** for any action recommended to a person, and give
   that person the uncertainty: the method's reported success probability was miscalibrated by
   0.15–0.20 in the robustness study.
