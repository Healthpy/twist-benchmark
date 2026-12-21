# Benchmark card — TWIST

*Temporal World-relative Intervention, Simulation, and Traceability benchmark.* Protocol v1.3,
release `twist_v1` (Week 11, 2026-12-21).

## Summary

| field | content |
|---|---|
| Task | Evaluate counterfactual explanations of time-series classifiers against known temporal structural causal models |
| Evaluated object | An explanation `e = (𝒜, x̂, y*, 𝒞, r, u)`: action plan, proposal, target, constraints, provenance, uncertainty |
| Core question | Does the action behind an explanation, replayed in the world for the same unit, achieve the world's own target, or does it only flip the classifier? |
| Axes (never collapsed) | model-relative, mechanism consistency, world-relative, actionability, robustness, traceability |
| Primary endpoints | A, B, C (= V_world), Δtotal = A − C, ITT world success, safe-world success, E_replay (pre-specified, protocol §6) |
| Comparisons | paired differences of ITT world success on shared units, hierarchical bootstrap CIs; no scalar leaderboard |
| Worlds | 5 synthetic families (linear VAR, nonlinear SCM, coupled springs, regime-switching, partially observed state-space) from a 12-factor generator, plus a semi-synthetic energy family |
| Mechanism access | R0 (black box) to R6 (oracle mechanism, action model and constraints) |
| Action tiers | point, schedule, interval, soft pulse, high-level control |
| Validity evidence | construct validity (5 controlled pairs) and discriminant validity (4 tests), all passing on dev worlds (`twist validity`); the 6 structural controls in the campaign pass their pre-declared signatures |
| Licence | MIT (code); OPSD profiles CC-BY 4.0; optional PCMCI dependency (tigramite) GPL-3.0 |

## Composition of the `twist_v1` release

| split | worlds | visibility | used for |
|---|---|---|---|
| dev | 50 (10 per family) | public | development |
| val | 50 | public | development, validity reports |
| test | 100 (20 per family) | hidden (secret-derived seeds) | core study (100), robustness (20) |
| challenge | 50 (out-of-pool factors) | hidden | discovery study (10) |
| `twist_energy_v1` test | 5 | hidden, but seeds derive from the public suite seed (a no-peeking convention, not protection) | energy bridge |

Each world has 5,000 units of length 100 with 10 channels, split 80/20 into train and test. See
the [dataset card](dataset_card.md) and Appendix C.

## Reference results (Week 10 campaign)

Core study: 100 test worlds × {GRU, TCN} × 100 flip candidates; 3 seeds for stochastic methods.
Means with 95% CIs are in `paper/tables/table2_outcomes.md`.

| finding | evidence |
|---|---|
| Trajectory explainers flip the classifier (A ≈ 1) but reach the world target in 0.18–0.50 of scorable units; Δtotal > 0 in 100/100 worlds | Table 2, Fig. 1 |
| Action-native recourse with a fitted or discovered mechanism (R3/R4) reaches ITT world success of 0.58–0.64; the exact mechanism (R5) adds +0.04 [0.02, 0.08] over R4 lasso | Table 2, Fig. 3, App. I.1 |
| Dense rewrites only look strong: imposing a trajectory explainer's full changed schedule raises world success, but at ≈ 100 edited timesteps against 3 for action methods | Fig. 2 |
| R4 lasso is brittle under a 25% mechanism-coefficient shift (−0.39 [0.21, 0.58]) | Table 3, Fig. 4 |
| World success rises with graph F1 (ρ = +0.36 [+0.11, +0.59]); missing edges hurt, spurious ones do not | Fig. 7, App. A2 |
| Without its declaration, an action method's proposal loses 0.21–0.26 ITT under the first-slice reading | App. A1 |
| All 8,636 core certificates (and those of every other study) pass a fresh replay audit; a full re-run of one task reproduced all 5,300 records exactly | Table 4 |
| Post hoc: 16% of flip candidates already meet the world target; among the rest, the trajectory explainers' world success is 0.03–0.38 and the action methods' 0.54–0.61 | App. I.6 |

## Intended use

- Research on counterfactual and recourse methods for time-series classifiers, especially
  methods that declare actions.
- Auditing explanation pipelines: does an explanation's implied action do what it claims, under
  which mechanism knowledge, at what cost, and can an auditor replay it?
- Studying how mechanism knowledge (graph, fitted or discovered mechanism, oracle) changes
  recourse.

## Out-of-scope use

- Certifying a method, explanation or action for real-world deployment.
- Claims about human understanding, trust or decision quality.
- Claims about real grids, patients or other real systems, including from the energy bridge,
  whose dynamics are a simulator.
- A single leaderboard ranking.

See [`limitations_and_ethics.md`](limitations_and_ethics.md).

## Known failure modes

These are summarized here; details and handling are in
[`known_failure_modes.md`](known_failure_modes.md).
- Flip candidates are selected by the classifier, so some already meet the world target (16% in
  the campaign).
- 37 of 200 campaign classifiers are near chance.
- Readings of trajectory proposals are diagnostics.
- First-slice CF-faith fits single-slice actions only.
- `D` depends on representation and tolerance.
- Exact replay assumes additive noise, lagged parents and no unmeasured confounding.
- Partially observed worlds leave abduction metrics undefined.

## Reproducibility

- **Determinism:** world generation, simulation and CPU training are deterministic given their
  seeds.
- **Freeze:** the campaign configs are frozen (`configs/campaign_freeze.json`).
- **Checksums:** all 43,276 campaign artifacts are checksummed.
- **Traceability of paper numbers:** each traces to a source file, hash, config and commit via
  `paper/results_manifest.csv`.
- **Compute:** about 204 CPU core-hours in total.

See [`reproducibility.md`](reproducibility.md) and Appendices J–K.

## Maintenance

- **Versioning.** Protocol versions are logged in `evaluation_protocol.md` with what changed and
  a guarantee that earlier measurements are unaffected. Suites are versioned by name
  (`twist_v1`).
- **Hidden splits.** Test and challenge mechanisms stay hidden. Evaluating a new method on them
  requires the benchmark maintainers, who hold the suite secret, to run the frozen protocol. A
  future hidden release must use a new secret.
- **Changes after a freeze** are recorded in `docs/decision_log.md` with their reason. Configs
  are never edited in place; a change is a new, logged config.
- **Contact and issue tracking:** withheld for anonymous review. They will be added with the
  public release (Week 12).
