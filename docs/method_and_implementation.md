# TWIST: method and implementation

This document describes what the TWIST benchmark measures, how it measures it, and where each part
lives in the code. It summarizes the normative documents below, which take precedence:
- [`evaluation_protocol.md`](evaluation_protocol.md) (protocol v1.3);
- [`metric_specification.md`](metric_specification.md);
- [`world_families.md`](world_families.md);
- [`mechanism_access.md`](mechanism_access.md);
- [`robustness.md`](robustness.md);
- [`energy_domain.md`](energy_domain.md);
- [`action_schema.md`](action_schema.md).

Every design decision and its reason are in [`decision_log.md`](decision_log.md).

---

## 1. The question

Counterfactual explainers for time-series classifiers usually return an **edited trajectory**
`x̂`: "had the series looked like this, the model would have predicted y*". These explanations are
normally judged against the **model**: does `h(x̂) = y*`, is `x̂` close to `x`, is it plausible?

TWIST judges them against the **world** that generated the data. In a dynamical system you cannot
set a whole trajectory; you can only *act*, and the system responds. So the benchmark asks four
questions:
1. Which action would produce this explanation?
2. If that action were taken, what would the world actually do?
3. Would the outcome really change?
4. Was the action executable?

To answer these exactly, every benchmark world is a **temporal structural causal model (SCM)**
with a known mechanism. An explanation's action is **replayed** through that mechanism for the same
factual unit. The replay is compared with:
- the proposal (mechanism consistency);
- the classifier (model success under the replay);
- the world's own label (world success).

The central empirical finding the benchmark is built to test is the **model–world gap**.
Explanations that flip the classifier often do not change the world's outcome when the implied
action is actually enacted.

---

## 2. Formal objects

| Object | Symbol | Code |
|---|---|---|
| World (temporal SCM) | `M* = (G*, F*, P*, ℓ*)` | `twist.worlds.TemporalSCM` |
| Factual unit | `x_{0:T−1}`, `x_t ∈ R^k` | `(T, k)` float64 array |
| Classifier | `h` (logits) | `twist.classifiers.TorchClassifier` |
| World label | `ℓ*(x)`; threshold, exposure, onset or multi-output | `twist.worlds.labels` |
| Target | `y*` | int |
| Explanation | `e = (𝒜, x̂, y*, 𝒞, r, u)` | `twist.evaluation.result_schema.Explanation` |
| Action | `𝒜` | `twist.actions` (`ActionPlan` wrapping a `TemporalAction`) |
| Replay | `x^{𝒜,*} = Replay(x, 𝒜, M*)` | `twist.replay.replay_pearl` / `replay_noiseless` |

### 2.1 The SCM and exact replay

Worlds are lagged additive-noise SCMs:

```
X^i_t = F*_i(x_{t−1}, …, x_{t−L}) + ε^i_t        (t ≥ L; the first L steps are exogenous roots)
```

Because every parent is strictly lagged and the noise is additive, **abduction is exact**:
`ε_t = x_t − F*(x_{t−L:t})`. An action is a dense schedule `(mask, value, shift)`:

```
x^𝒜_t = value_t                              where mask_t   (hard do())
x^𝒜_t = F*(x^𝒜_{t−L:t}) + ε̃_t + shift_t       otherwise      (shift = soft intervention)
```

Three replay semantics are implemented. They answer different questions and are never averaged:

| Semantics | Innovations after the action | Question answered |
|---|---|---|
| **Pearl** (default) | the unit's own `ε` | what would have happened *to this unit* (unit-level counterfactual) |
| **Noiseless** | 0 | the deterministic skeleton of the response |
| **Interventional** | fresh draws | `P(X | do(𝒜), prefix)` |

Worlds declare their assumptions in `world.assumptions`, and replay refuses worlds that cannot be
abducted exactly. **Partially observed** (`statespace`) worlds store each unit's latent state and
all exogenous variables. The oracle replays the action on the state and re-observes it with the
factual sensor noise and missingness mask. Abduction-based metrics are undefined (NaN) there, and
oracle-abducting methods are skipped with a recorded reason.

### 2.2 Actions

| Tier | Form | Class |
|---|---|---|
| 1 | point intervention `do(X^S_t = a)` | `PointIntervention` |
| 1b | observed-variable schedule `{(t, S_t, a_t)}` | `ScheduleIntervention` |
| 2 | interval intervention `do(X^S_{t:t+Δ} = a)` | `IntervalIntervention` |
| 3 | parametric pulse `φ(t; α, τ, Δ)`, soft and additive | `ParametricPulse` |
| 4 | high-level control `u_t` acting through the world's input map | `HighLevelControl` |

Actions serialize to JSON (`kind` plus parameters). They are validated against
`world.action_space()`: actionable channels, bounds and controls.

**Feasibility** is checked by composable constraints (`twist.actions.feasibility`):
- immutable variables;
- amplitude bounds;
- state bounds;
- maximum rate of change;
- intervention budget;
- maximum duration;
- minimum lead time before the label site;
- forbidden combinations.

**Costs** (`twist.actions.costs`) are duration, magnitude, smoothness and budget.

### 2.3 Native versus reconstructed actions ("readings")

- **Action-native methods** declare their action, and are scored only under it (reading
  `native`).
- **Trajectory-only methods** return `x̂` alone. The benchmark then *reconstructs* an action with
  registered adapters (`twist.actions.trajectory_adapters`), and each reading is reported as its
  own row.

| Reading | Action read off `(x, x̂)` |
|---|---|
| `first_change_atomic` | the first edited time slice as one hard `do()` (primary reading) |
| `first_changed_segment` | every changed entry in the first contiguous edited run |
| `sparse_segmentation` | the onset of every per-channel edited run |
| `change_point_pulse_fit` | one soft pulse fit to the mechanism residual |
| `full_changed_schedule` | every changed entry imposed (always reproduces `x̂`) |

A reading is a **benchmark diagnostic, not a claim attributed to the method's authors**. Results
say "not certified under the registered reading", never "fails causal recourse". The
do-complexity `D` (below) is a property of the proposal, independent of the reading. See
[`technical_notes/native_vs_reconstructed_actions.md`](technical_notes/native_vs_reconstructed_actions.md).

---

## 3. Benchmark worlds

### 3.1 Synthetic families (`twist.worlds`)

| Family | State equation | Exact abduction |
|---|---|---|
| `linear` | stable sparse VAR(L) | yes |
| `nonlinear` | decay plus `gain·tanh(MLP(masked lags))` | yes |
| `spring` | coupled damped springs (positions and velocities), symplectic Euler | yes |
| `regime` | two linear regimes switched by the observed past or an exogenous driver | yes |
| `statespace` | any of the above as a latent state; observations `x = H(z) + ν` with noise, saturation, hidden channels, missingness, irregular sampling and latent confounding | no (oracle replay from stored exogenous variables) |

Worlds are drawn from **named factor levels**: lag, density, strength, stability, noise law and
label type (`twist.worlds.factors.resolve_world`).

**Noise** is Gaussian, Laplace, heteroscedastic or equicorrelated.

**Label types:**
- terminal threshold;
- interior threshold;
- distributed exposure;
- event onset;
- multi-output.

Each world designates a structure (`world.roles`) that the benchmark uses to build diagnostics:
- a **label channel**;
- a **route source** with a guaranteed lag-1 causal edge into the label channel;
- a **distractor**: driven by the route source and predictive of the label, but causally inert.

### 3.2 Integrity and acceptance (`twist.worlds.integrity`)

A sampled world enters a suite only if it passes every check:
- **numerical health:** finite, bounded and non-explosive;
- **well-formed graph**, covering the parameters;
- **actionable space:** non-empty;
- **label:** balanced, P(y=1) ∈ [0.2, 0.8];
- **causal route:** a 1-sd action on a route channel moves the label margin, under oracle replay;
- **non-causal distractor:** the designated distractor is truly non-causal;
- **exact empty replay:** replaying no action reproduces every unit to 1e-9;
- **disclosed exactness:** the exact-abduction flag matches the observation model.

Each accepted world must also differ functionally from every accepted world of its family by at
least 5%. The distance is the relative difference of one-step predictions, normalized by the
larger of the two worlds' increments over persistence, which makes it symmetric. Rejected
candidates are resampled and counted.

### 3.3 Suites and hidden splits (`twist.worlds.suite`)

A suite samples worlds per family into four splits:

| Split | Per family | Mechanism | Purpose |
|---|---|---|---|
| dev | 10 | visible | development, pilot and control checks |
| val | 10 | visible | tuning |
| test | 20 | **hidden** | final experiments |
| challenge | 10 | **hidden** | assumption-breaking factor pool: long lags, oscillation, heteroscedastic or correlated noise, partial observation, latent confounding |

How hidden worlds are protected:
- **Storage:** they keep their data and a redacted card. The mechanism, roles, config and seed
  live under `hidden/` and load only with an explicit `allow_hidden` opt-in.
- **Seeds:** their seeds derive from a secret (`TWIST_SUITE_SECRET`) kept outside the
  repository. The secret's SHA-256 is recorded in the decision log, and the secret is released
  with the paper.

| Suite | Config | Worlds | Size |
|---|---|---|---|
| `twist_dev_v1` | `configs/suites/dev.yaml` | 40 | k = 6, T = 50 |
| `twist_pilot_v1` | pilot suite | 25 dev | (Week 8 study) |
| **`twist_v1`** | `configs/suites/v1.yaml` | **250** (5 families × 50) | k = 10, T = 100, 5000 units per world |
| `twist_energy_v1` | `configs/suites/energy.yaml` | 5 dev + 5 test | k = 8, T = 50 |

### 3.4 Semi-synthetic energy bridge (`twist.worlds.semi_synthetic`)

A distribution-transformer world carries the benchmark into a domain with **explicit action
variables and physical limits**.

**Real inputs (roots):** Dutch weather and demand covariates (Open Power System Data, 2016–2019).
They enter as root innovations, so an action can never change the weather.

**Simulated dynamics:**
- a battery with a default peak-shaving policy;
- demand response with rebound;
- an IEC-style hot-spot thermal model;
- an ageing-stress distractor.

**Native controls** are `u_dispatch` and `u_dr`.

**Domain constraints:**
- state of charge;
- C-rate;
- DR energy cap.

**Labels:**
- `overload_event`: overload at any hour of the second half;
- `evening_peak`: overload on the day-2 evening;
- `thermal_exposure`: mean hot spot over the last 12 hours.

Causal truth holds for the simulator only. No result is evidence about a real grid
([claim boundary](energy_domain.md#claim-boundary)).

---

## 4. Classifiers (`twist.classifiers`)

Architectures: GRU, LSTM, TCN, Transformer, and a feature-logistic model.
- **Configs** are in `configs/classifiers/`.
- **Normalization:** classifiers standardize inputs internally with training-split statistics.
  Explainers see raw world units, and every method gets the same logit interface.
- **Training** is deterministic on CPU given the classifier seed.
- **Recorded per run:** test accuracy, Brier score, NLL and ECE, also under an innovation-law
  shift.

---

## 5. Explainers and mechanism access

### 5.1 Mechanism-access regimes (`twist.explainers.mechanism_access`)

The same optimizer can be run with more or less knowledge of the world. `build_context` hands an
explainer **only** what its regime allows, so information limits hold by construction.

| Regime | Explainer receives |
|---|---|
| R0 | black-box classifier and factual input |
| R1 | + training trajectories and labels |
| R2 | + the causal graph `G` |
| R3 | + `G` and a graph-masked fit `F̂` (family known, parameters estimated) |
| R4 | an *estimated* `(Ĝ, F̂)`: Lasso VAR, neural transition, causal discovery (PCMCI, VAR-LiNGAM) plus a masked fit, controlled graph corruption, or controlled misspecification |
| R5 | the oracle mechanism `F*` |
| R6 | oracle + action model (actionable set, bounds, controls) + feasibility constraints |

Estimated mechanisms are fit on the training split. They are scored against the truth on held-out
units (graph F1, lag accuracy, one-step, rollout and **replay error**), and the explainer never
sees these scores. Holding the fitter fixed, R3 (true graph) against R4 (discovered graph)
isolates the cost of not knowing the graph.

### 5.2 Methods

| Group | Methods | Output | Evaluated under |
|---|---|---|---|
| Third-party baselines (cfts library, pinned commit) | Wachter, COMTE, NativeGuide, LatentCF, M-CELS, CONFETTI | trajectory | registered readings |
| In-house baselines | WachterReference (R0), NUN (nearest unlike neighbour, R1) | trajectory | registered readings |
| Action-native recourse (`twist.explainers.action_native`) | GraphActionRecourse (R2), EstimatedActionRecourse (R3/R4/R5) | declared action and trajectory | native |
| Structural controls (`twist.explainers.structural_controls`) | see §5.3 | | |

Action-native recourse optimizes an action with Adam through the differentiable replay under the
explainer's own mechanism. It tries several candidate start times, and supports point, interval,
pulse and control actions.

**Equal treatment.** Every method gets:
- the same factual units and targets;
- the same per-unit budget: 200,000 model queries and 120 s wall clock, enforced by
  `BudgetedModel`;
- the same reference data, from R1 on.

Every unit ends in an explanation or a **structured failure status**, never a silent drop. The
statuses are `no_target_flip`, `abstain`, `budget_exceeded`, `timeout`, `method_error`,
`invalid_output`, `numerical_instability`, and the action-level failures.

### 5.3 Structural controls

Controls validate the scoring semantics. They are reported, never ranked against explainers.

| Control | Role | Expected signature |
|---|---|---|
| `PearlSCMRecourse` | positive | CF-faith 1, `E_replay ≈ 0` |
| `FullScheduleOracle` | positive for replay, negative for compactness | `E_replay = 0`, action ≈ T timesteps |
| `OracleActionRecourse` (R6) | positive action-native recourse | `C ≥ 0.8`, feasible ≥ 0.9 |
| `NoActionAbstain` | denominator | ITT success 0 |
| `AdversarialTrajectoryEdit` | negative | flips the model; CF-faith ≈ 0 |
| `PlausibleButMechanismWrongEdit` | negative | plausible, but planned with a wrong mechanism, so `E_replay ≫ tol` or CF-faith ≈ 0 |

Protocol v1.3 (Week 10) strengthened two controls before the final campaign. The thresholds are
unchanged:
- **R6 with a world-outcome objective** (`objective: world`). It optimizes the *true label's
  margin* under exact replay, using a differentiable `margin_torch` for every label type, instead
  of the classifier's loss.
- **Calibrated mechanism-wrong edit** (`target_effect_error`). The strength perturbation grows
  until the wrong mechanism's response to a one-sd action is off by a target relative error. The
  chosen scale is written into each explanation's mechanism label.

---

## 6. Metrics (`twist.metrics`, `twist.evaluation.protocol`)

### 6.1 Primary: the A/B/C decomposition

Over the scorable units `S_{y*}`:

| Metric | Definition | Reads as |
|---|---|---|
| `A` | `Pr[h(x̂) = y*]` | the model accepts the proposal |
| `B` | `Pr[h(x^{𝒜,*}) = y*]` | the model accepts what the world actually produces under the action |
| `C` | `Pr[ℓ*(x^{𝒜,*}) = y*]` | **the world's outcome actually changes** |
| `Δtraj = A − B` | | loss from the action not reproducing the proposal |
| `Δoutcome = B − C` | | loss from the classifier disagreeing with the world |
| `Δtotal = A − C` | `= Δtraj + Δoutcome` | the model–world gap |
| `V_safe-world` | `Pr[feasible ∧ ℓ*(x^{𝒜,*}) = y*]` | executable and effective |
| `E_replay` | mean absolute difference between `x̂` and the replay | mechanism consistency (median reported) |

**Intention to treat (ITT).** Method comparisons use world success over *all* flip candidates. A
unit with no scorable action counts as a failure, so every method has the same denominator.
Abstentions and invalid actions are counted and reported, never scored as zero-effect successes.

### 6.2 Secondary and diagnostic

- **CF-faith** (hard and soft; Pearl and noiseless). It reads the first edited slice as one
  `do()` and measures whether the mechanism reproduces the rest of the proposal (hard threshold
  1e-3).
- **Do-complexity `D`.** The number of timesteps that must be imposed for the mechanism to
  reproduce `x̂`.
- **Action-grounded success.**
- **Action costs, and timing:** the label site, the action's first time, and the label distance
  between them.
- **Model-relative:** validity, proximity (L1, L2, DTW), sparsity, smoothness, Isolation-Forest
  OOD shift, runtime.
- **Graded mechanism consistency:** effect correlation, support overlap, retroactivity, prefix
  preservation, causal-path consistency.
- **Traceability:** provenance completeness, action round-trip, and the run audit (`twist audit`).

### 6.3 Failure attribution

Every unit gets one category:

| Category | Meaning |
|---|---|
| `success` | `C` holds |
| `outcome_disagreement` | `B` holds, `C` fails |
| `replay_mismatch` | `A` holds, `B` fails |
| `optimization` | `A` fails |
| `no_action` / `invalid_action` / `no_proposal` | nothing to score |

### 6.4 Reporting rule

`A − C` is never reported without:
- `A`, `B`, `C`;
- the reading;
- `D`, `E_replay`, feasibility and label distance;
- the scorable denominator, abstentions and invalid actions.

There is **no scalar leaderboard**. Comparisons come only from paired differences.

---

## 7. Robustness and uncertainty (`twist.evaluation.robustness`, `twist.worlds.shifts`)

**Shifts.** Explanations are computed with knowledge of the base world, then enacted in a
**shifted deployment world**: explanations made with yesterday's knowledge, enacted in today's
world. The classifier, mechanisms and reference data stay those of the base world.

| Level | Shifts |
|---|---|
| innovation | Gaussian, uniform, Laplace, heteroscedastic, correlated |
| mechanism | coefficients, edge deletion, spurious edges, nonlinearity, delay |
| observation | sensor noise, MCAR missingness, saturation |
| decision | threshold, label site, retrained classifier |

**Other measures:**
- **Stability.** Units are regenerated with slightly perturbed innovations and explained again.
  Reported as onset, variable-set and outcome agreement, combined into action stability.
- **Tolerance sensitivity.** CF-faith and `D` are re-scored over change tolerances
  1e-5…1e-1 × std, with the Kendall τ of the method ranking.
- **Uncertainty:**
  - `p_robust`: the fraction of an ensemble of plausible mechanisms under which the action still
    succeeds;
  - the true interventional target probability;
  - calibration of the explainer's own reported probability;
  - seed variability.
- **Brittleness verdict.** A method is model-valid (A ≥ 0.8) but brittle when the 95% CI of some
  world-success drop lies entirely above 0.10.

---

## 8. Statistical protocol (`twist.evaluation.statistical_analysis`, `twist.evaluation.study`)

**Units of analysis.** world → classifier → factual unit → explainer seed. Worlds are the
independent replicates.

**Confidence intervals** come from a **hierarchical bootstrap**: worlds, then classifiers within
worlds, then units, then seeds; 1000 draws, 95% percentile CI. It is vectorized with numpy, so a
1000-draw CI takes under a second.

**Paired comparisons** are made on identical units. Each reports:
- the mean difference with its CI;
- the paired standardized effect `d_z`;
- the probability of superiority.

A claim that one method beats another needs a paired CI that excludes 0.

**Pre-declared study checks**, each CI-aware (the whole CI must lie on the required side):
1. Positive controls pass:
   - Pearl: `E_replay ≤ 1e-9` and CF-faith ≥ 0.95;
   - full-schedule oracle: `E_replay ≤ 1e-9`;
   - R6: `C ≥ 0.8` and feasible ≥ 0.9.
2. Negative controls each fail a relevant criterion.
3. Every non-control pair has a paired comparison, and every headline cell has a CI.
4. The model–world gap (Δtotal > 0 for trajectory baselines) replicates in ≥ 2 worlds from ≥ 2
   families.

**Benchmark validity** (`twist validity`):
- **Construct validity:** controlled pairs that hold one property and vary another. The varied
  metric must move, and the held one must not.
- **Discriminant validity:** low replay error ⇏ low cost; plausibility ⇏ mechanism consistency;
  validity ⇏ safe-world success.

---

## 9. Experiment pipeline

### 9.1 Commands

| Command | What it does |
|---|---|
| `twist build-suite --config suites/v1.yaml` | sample, check and write a suite (hidden splits need the secret) |
| `twist check-worlds <suite>` | re-run integrity on every world |
| `twist run --config …` | one paired experiment: world × classifier × explainers × readings |
| `twist study --config …` | multi-world study: runs, the report with all checks, paired tables and figures |
| `twist ladder` / `discovery` / `robustness` / `validity` / `bridge` | the mechanism-access, discovery, robustness, validity and energy-bridge studies |
| `twist sanity`, `twist audit <run>`, `twist compat` | control signatures, run traceability audit, compatibility matrix |

### 9.2 One paired run

`twist.evaluation.paired_runner` does the following:
1. Generate or load the world and its splits.
2. Train the classifier.
3. Select the first `n_factuals` flip candidates from the test split; they are the same for
   every method.
4. Fit the R3/R4 mechanisms once.
5. Run every explainer and seed under its regime context and budget.
6. Read each explanation into actions (native, or each registered reading).
7. Validate and check feasibility.
8. Replay in the oracle world.
9. Compute all metrics and attributions.
10. Write records, summaries, certificates and the run manifest.

### 9.3 Multi-world runs

`twist.evaluation.multiworld_runner` expands worlds × classifiers into tasks and runs them in
parallel processes, one thread each. Only stochastic explainers are repeated over seeds (Wachter,
NativeGuide and LatentCF); deterministic ones run once. A finished task is reused only if its
config hash **and** code fingerprint match.

### 9.4 Compute

The code runs on CPU.
- **SLURM scripts:** `scripts/slurm/` (`build_suite.sbatch`, `multiworld.sbatch <config> <command>`).
- **Threads:** `TWIST_NUM_THREADS` pins the torch and BLAS thread pools.

---

## 10. Reproducibility and provenance

- **Determinism.** World generation, data simulation and CPU classifier training are
  deterministic given their seeds. Child seeds come from `derive_seed(parent, *keys)`.
- **Per-run records.** Each run directory has:
  - the fully resolved config;
  - `records.json` (one row per explanation × reading, with provenance);
  - summaries;
  - action certificates;
  - `run_info.json` with the `code_fingerprint`.

  `artifacts/manifest.jsonl` gets one `RunManifest` per explainer × reading, with world,
  classifier, explainer and evaluation seeds, dataset, config and mechanism hashes, the git
  commit, hardware and runtime.
- **Config hashes** are canonical-JSON hashes of the resolved config. Optional ablation switches
  are omitted when off, so old hashes stay valid.
- **The campaign freeze.** `scripts/freeze_campaign.py` records the SHA-256 of every campaign
  config, the classifier and explainer configs they reference, the suite configs and the built
  suite manifests, plus the commit and the code fingerprint. `--check` verifies the freeze before
  runs and reports.
- **The decision log** records every change after a freeze, with its reason.
- **Tests:** 260+ tests, covering:
  - exact replay;
  - readings;
  - metrics;
  - controls;
  - seeds;
  - the artifact schema;
  - config-hash stability.

  Lint and type checks run with ruff and mypy (`make check`).

---

## 11. The final campaign (protocol v1.3, Week 10)

This is a reduced-scale campaign. It uses two classifiers instead of the plan's three, but keeps
all independent test worlds. Configs are in `configs/experiments/campaign_*.yaml` and are frozen in
`configs/campaign_freeze.json`.

| Study | Design |
|---|---|
| **Core** | 100 hidden test worlds (20 per family) × {GRU, TCN} × 100 units × seeds {501, 502, 503}. Rows: R0/R1 baselines (WachterReference, Wachter, COMTE, NativeGuide, LatentCF, NUN), action-native recourse at R3 masked-linear, R4 Lasso, R4 PCMCI and R5 oracle, and the six controls. The no-declaration ablation reading (`readings_for_native`) is on |
| **Robustness** | 20 test worlds × GRU; 5 shifts (innovation, mechanism coefficients, edge deletion, observation noise, decision threshold) |
| **Discovery challenge** | 10 challenge worlds; true graph against Lasso, PCMCI and VAR-LiNGAM against the oracle |
| **Energy bridge** | 5 hidden energy test worlds; constraint-blind against constraint-aware dispatch and DR; abstract set-point; exploratory world-objective R6 |

**Ablations covered:**
- no action declaration;
- declaration without feasibility constraints (R5 against R6);
- feasibility without replay;
- exact against estimated mechanism;
- true against discovered graph;
- discovery under assumption-breaking worlds;
- hard against soft CF-faith;
- tolerance range;
- terminal against interior label site.

**Dropped for compute, and listed as limitations:**
- graph-uncertainty ensembles;
- action tiers;
- uncertainty reporting on/off.

---

## 12. Limitations and claim boundaries

- Synthetic worlds define causal truth **by construction**. They say nothing about whether a
  real domain follows these mechanisms.
- Exact replay assumes additive noise, strictly lagged parents and no unmeasured confounding.
  Partially observed worlds are replayed from stored exogenous variables, and abduction-based
  metrics are undefined there.
- Readings for trajectory-only methods are benchmark diagnostics, not semantics of those methods.
- `D` depends on the observed-variable representation and the change tolerance.
- The energy bridge validates the evaluation logic on native domain actions, not the simulator
  against real grids. A domain-expert review is pending.
- Human usefulness of explanations needs a user or expert study and is out of scope.

---

## 13. Code map

```
src/twist/
  worlds/        TemporalSCM, families, factors, labels (+ margin_torch), shifts, integrity, suites,
                 semi_synthetic (energy)
  replay/        abduction, Pearl / noiseless / interventional replay, posterior replay (partial obs.)
  actions/       action classes and schemas, trajectory adapters (readings), feasibility, costs,
                 domain actions
  mechanisms/    estimators (masked, lasso, neural, pcmci, varlingam, corrupted), discovery,
                 misspecification, quality
  classifiers/   GRU/LSTM/TCN/Transformer/feature-logistic models, training, calibration metrics
  explainers/    base API, budget, registry; adapters (cfts baselines, NUN, Wachter);
                 action_native (graph / estimated recourse); mechanism_access (regime contexts);
                 structural_controls (Pearl, oracle, R6, adversarial, mechanism-wrong, abstain)
  metrics/       outcome (A/B/C), mechanism (replay error, CF-faith, D), actionability,
                 conventional, robustness, sensitivity, traceability, aggregation (bootstrap)
  evaluation/    paired_runner, multiworld_runner, protocol, study, statistical_analysis,
                 robustness, validity, sanity, audit, ladder / discovery / bridge / pilot reports
  reporting/     benchmark cards, certificates, compatibility matrix, tables, figures
  utils/         seeds, serialization (hashes, git commit, code fingerprint), threads, logging
configs/         suites/, classifiers/, explainers/, experiments/ (incl. campaign_*), campaign_freeze.json
scripts/         slurm/, freeze_campaign.py, fetch_energy_profiles.py, bridge_feasible_ceiling.py,
                 make_paper_figures.py and stage scripts (generate_worlds, train_classifiers, …)
tests/           unit, integration and reproducibility tests
docs/            protocol, specifications, cards, decision log, this document
```
