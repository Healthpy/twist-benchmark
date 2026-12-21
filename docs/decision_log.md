# Decision log

## Week 1 — 2026-10-05 (repository setup)

Decisions that deviate from, or refine, `plan.md`:

1. **Package namespace.** The plan lists modules directly under `src/` (`src/actions`,
   `src/utils`, ...). They live under `src/twist/` instead so they install as one package
   (`import twist.actions`) and do not shadow generic top-level names such as `utils`.
2. **`twist.classifiers` added.** The plan has `configs/classifiers/` but no source package for
   classifiers; GRU/LSTM models and training live in `src/twist/classifiers/`.
3. **Configuration.** Pydantic-validated YAML (`twist.config`) rather than Hydra; experiment
   configs reference component configs by path under `configs/`.
4. **Experiment tracking.** Append-only JSONL manifest (`artifacts/manifest.jsonl`), no MLflow/W&B.
5. **Dense schedule as the replay contract.** Every observed-variable action compiles to
   `(mask, value, shift)`; one backend-agnostic recursion serves NumPy (oracle) and torch
   (differentiable controls), so controls and evaluation can't disagree about semantics.
6. **Root convention.** The first `L` stored timesteps are exogenous roots (`ε_t := x_t`), making
   abduction exact for every stored timestep.
7. **Linear rescaling option.** `rescale: exact` scales a sparse VAR up to the target spectral
   radius. Under the draft's `cap` rule, a small sparse world (k=5) had ρ≈0.26, so single-slice
   actions at `t0 ≥ T/4` had numerically zero effect on the terminal label and the controls could
   not flip it. The draft presets keep `cap`; the toy world uses `exact`. This belongs in the
   Week-4 "stability" generator factor.
8. **Spring integrator.** Symplectic Euler uses the updated velocity in the position step
   (`p_{t+1} = p_t + dt·v_{t+1}`), which is what makes it symplectic and keeps the system linear.
   Check this against the code behind the draft's results.
9. **Nonlinear hidden activation.** The draft doesn't specify the hidden activation of the per-node
   MLP; tanh is used here.
10. **Precision and threads.** float64 end to end. Torch intra-op threads default to 1
    (`TWIST_NUM_THREADS`): on the shared interactive node, 48 threads made GRU training ~60×
    slower and the first toy run was killed.
11. **Wachter baseline.** The toy run uses an in-house Wachter-style reference implementation;
    the draft's third-party `cfts` adapters arrive in Week 5.

## Week 2 — 2026-10-05 (action representations and replay oracle)

1. **Actions compile against the action space.** `TemporalAction.compile(space)` is the single
   entry point used by replay and the evaluator, so world-dependent actions such as high-level
   controls go through the same path as `do()` actions.
2. **High-level controls are linear input channels.** A world declares `ControlChannel`s
   (loadings, delay, bounds, unit, description). A control is a soft shift that keeps the
   mechanism and the innovations. This covers the plan's fourth action form in the existing
   observed-state worlds without inventing domain dynamics. Nonlinear actuation is deferred to the
   Week 4 state-space worlds and the Week 9 bridge.
3. **`sparse_segmentation` = per-channel segment onsets.** The plan only names this adapter. It is
   defined as the reading that sits between first-slice and full-schedule: impose the first entry
   of every edited run and let the mechanism generate the rest. It needs no world.
4. **`change_point_pulse_fit` works in residual space.** It fits the shift the mechanism would
   need (`x̂ − F(x̂ lags) − ε`), not the raw edit. A pulse that exactly matches the residual
   therefore reproduces the proposal under Pearl replay. It needs the world.
5. **Invalid actions are rejected, not dropped.** Validation runs before replay. Violations go into
   the record, provenance and certificate, and are counted in `n_invalid_action`, separately from
   abstentions.
6. **Structural controls cover every native form.** `PearlSCMRecourse` and `NoiselessSCMRecourse`
   take `action_form ∈ {point, interval, pulse, control}`. They respect the actionable set and
   project onto value and control bounds every step, so their actions always validate. The default
   is still the draft's point control, and non-point variants are named `Name[form]`.
7. **Manifest `explainer` is the display name** (e.g. `PearlSCMRecourse[interval]`), with the class
   in `explainer_class`.
8. **Observation from the toy run.** A reconstructed reading can have median `E_replay` below the
   change tolerance and still lose 30% of target outcomes (`Δtraj = 0.30`). Wachter proposals sit
   on the decision boundary. This supports the reporting rule that `E_replay` never replaces
   `A/B/C`.

## Week 3 — 2026-10-05 (metrics, certificates and structural controls)

1. **Graded faith is scale-normalized.** `S_faith = exp(−E_replay_norm/σ)` uses the replay error
   divided by the per-channel training IQR, so it is comparable across channels and families. The
   draft's first-slice soft score is kept separately (`cf_faith_*_soft`).
2. **Causal-path consistency uses the dependency graph of `F`, not just the recorded `G`.**
   The nonlinear family's `decay_i·x^i_{t−1}` term is a self-dependence missing from the recorded
   graph, so `TemporalSCM.dependency_graph()` adds it. Otherwise legitimate propagation would be
   flagged as causally unsupported.
3. **Controls.**
   - `FullScheduleOracle` imposes the nearest training trajectory whose *world* label is the target,
     so it gets zero replay error with a full schedule.
   - `PlausibleButMechanismWrongEdit` reuses the SCM-recourse optimizer under
     `perturb_mechanism(world)`: same graph, strengths perturbed by 0.5 × their spread, and
     abduction under the wrong mechanism, so the prefix and noise texture look real.
   - `perturb_mechanism` is the first piece of the Week-6 misspecification generator.
4. **Adversarial control changed after the first sanity run.** With a fixed budget
   (ε = 0.25 std per entry) it flipped only 65% / 30% / 15% of units (linear / nonlinear / spring),
   failing the pre-declared "high validity" check. It became a *minimal-budget* attack: an ε ladder
   [0.1, 0.25, 0.5, 1.0] std, keeping the smallest budget that flips, which is the standard
   definition of an adversarial example. **The check threshold (0.8) was not changed.**
5. **Spring adversarial check still fails (0.50 at ε ≤ 1 std).** A diagnostic showed this is not
   the optimizer: 4× more steps change nothing. The spring classifier's flip candidates sit far
   from the boundary (median logit margin −6.5), and the label channel has std 5.6. Flipping needs
   2–4 std per entry (85% at 2σ, 100% at 4σ). Such edits are no longer "small", so the ladder was
   **not** extended on my own initiative.
   **Resolved (user decision):** the ladder was extended to [0.1, 0.25, 0.5, 1, 2, 4] std. The
   control tests "model-valid but not mechanism-consistent", not edit size. The chosen budget is
   recorded per unit (`selection_objective.epsilon_selected`), so large edits stay visible and the
   control is not described as a "small perturbation" control.
6. **DTW bug caught by a hand-constructed test.** `window=0` was silently clamped to 1, so it
   never computed the lockstep (diagonal) alignment. Fixed.
7. **Traceability audit.** Runs now save proposals and replays per (explainer, reading) under
   `artifacts/explanations/<run_id>/`, record their hashes, and write `run_info.json` paths.
   `twist audit` re-replays every certificate from its serialized action and checks integrity,
   reproducibility (≤ 1e-9) and hashes. All three sanity runs pass.
8. **Certificates have a Markdown rendering** structured as the plan's seven audit questions
   (what action, which mechanism, which trajectory, target achieved, constraints, uncertainty,
   why selected).

## Week 4 — 2026-10-05 (multi-world synthetic benchmark suite)

1. **Partially observed worlds compose rather than subclass.** `ObservedSCM` wraps any exact state
   world with an `ObservationModel`. A unit-level world API (`simulate_units`, `replay_units`,
   `outcome`, `to_state_plan`) is shared by every world, so the pipeline (runner, evaluator,
   audit) is the same for exact and partially observed worlds.
2. **The oracle replays from stored exogenous variables, not from abduction.** The benchmark
   generated every unit, so the unit-level counterfactual is defined by its stored `(z, η, ν,
   mask)` even when `x` does not identify them. Abduction-based metrics are NaN on such worlds, and
   methods that abduct from `x` are skipped with a recorded reason (runner `skipped_explainers`).
   They are not dropped silently.
3. **World outcomes are labels of the true state.** On partially observed worlds the classifier
   sees noisy, partial observations, so `Δoutcome` (classifier vs world rule) can now be non-zero.
   In a probe run, adversarial and Wachter edits gave `Δoutcome = −0.30 / +0.10`.
4. **Heteroscedastic noise keeps exactness.** The exogenous variable is the standardized `η`, and
   the state-dependent scale is part of the mechanism (`step = F + s·η`), so abduction stays
   exact (tested to 1e-12).
5. **Regime switching uses observed drivers, so replay stays exact.** A truly latent regime is
   obtained by hiding the exogenous driver channel with the observation model.
6. **Spring stability needed a tether.** Damping alone leaves the spectral radius at exactly 1:
   the Laplacian's zero mode plus uncoupled particles make positions random-walk. Contractive and
   weakly stable springs therefore add a tether κ. The draft's undamped spring stays at γ = κ = 0.
7. **Integrity checks were corrected by the first probe.** (a) A causal route is tested from any
   action time before the label site, since path lengths are constrained without self-loops.
   (b) The empirical route effect is the best of a few probes. (c) A real generator bug: the
   regime driver weights included the distractor, which made it causal. Fixed.
8. **Family diversity is an acceptance rule.** The first dev build had identical spring worlds
   (4 particles leave about 3 free coupling choices, and the draft uses one stiffness). It also
   had near-duplicate statespace worlds, because a distance on `F` is dominated by the near-identity
   integrator. Fixes: per-edge heterogeneous stiffness and ≥ 5 particles in factor-built springs,
   a distance on the increment over persistence, and rejection of candidates < 5% from an accepted
   world of the same family. The 0.05 threshold was set before the first build and not changed.
9. **Rejection sampling is pre-declared and recorded.** Dev suite: 4 of 44 candidates rejected
   (3 weak causal routes in saturating nonlinear/regime worlds, 1 too similar).
10. **Hidden splits.** Mechanisms, configs, seeds and roles of test/challenge worlds live under
    `hidden/`. Without `TWIST_SUITE_SECRET` their seeds derive from the public suite seed, so
    hiding is a no-peeking discipline. The dataset card states which applies.
11. **The statespace standard pool uses noisy observation only.** Identity observation would make
    statespace worlds exact duplicates of the other families. That level remains available for
    controlled ablations.
12. **Thread policy in the library.** `run_paired_experiment` now applies `TWIST_NUM_THREADS`
    itself. A direct library call without the CLI had made training 50× slower on the shared node.

## Week 5 — 2026-10-05 (classifiers, baseline adapters, budgets, pilot)

1. **Third-party baselines come from cfts, pinned.** Wachter (gradient), COMTE, M-CELS,
   CONFETTI, Native Guide and Latent-CF are adapted from the cfts library (MIT) at commit
   `86c9e6e2`, installed through the optional `baselines` extra rather than vendored. Upstream code
   is not modified. TSCausalCF is listed as *planned*; the authors will add it.
2. **Variant choices.** Where cfts has several variants of a method, the one closest to the
   original paper/repo was adapted:
   - COMTE: `comte_cf`, distractor channel swaps, not the gradient variants;
   - M-CELS: `mcels_reimp.mcels_generate`, the faithful reimplementation;
   - CONFETTI: `confetti_nsga_cf`, NSGA-II;
   - Wachter: `wachter_gradient_cf`, as in the draft;
   - Native Guide: `native_guide_uni_cf`, GradientShap windows; it handles multivariate input
     despite its name.

   Library default hyperparameters are used and recorded in `configs/explainers/`.
3. **Retrieval and generative baselines.** NUN (nearest reference trajectory predicted as the
   target) is in-house; Latent-CF is the generative/plausibility baseline, with its autoencoder
   trained once per run and shared across units.
4. **The in-house Wachter is renamed `WachterReference`.** `Wachter` now means the cfts method,
   as in the draft.
5. **Reference data is an R1 resource.** Retrieval-based methods need training trajectories and
   labels, so they run under R1 (observational data), never R0. The context builder enforces this.
6. **Import workaround.** `cfts/__init__.py` imports all 35 methods, including `pyts`, whose
   numba functions compile at import without caching (~55 s per process, every process). The
   adapters register a path-only stub of the `cfts` package and import only the needed submodules
   (~8 s). Upstream code is unchanged, and an already imported real package is used as is.
7. **Budgets and failures.** Every third-party model call goes through `BudgetedModel` (query and
   time accounting, float32 channel-first view of the float64 classifier). Every unit ends in a
   standardized output or a structured failure record. Third-party exceptions become
   `method_error` with the message kept, never a crash and never a silent drop.
8. **Classifier suite.** GRU, LSTM, TCN, a small transformer, and an interpretable logistic
   regression on engineered temporal features. The latter is fit by scikit-learn and loaded into a
   differentiable torch module, so gradient-based explainers can query it. On terminal-threshold
   labels it is near-perfect, because one of its features is the label channel's last value.
   This is the "trivial classifier" risk from the risk register, and a reason to use the
   non-terminal label families.
9. **Classifier robustness** is reported under a variance-matched uniform-innovation shift (same
   mechanism and label), as in the draft's shift table.
10. **Pilot design fixed before running.** Worlds: the first dev world of each draft family with a
    threshold label (`linear_dev_001`, `nonlinear_dev_000`, `spring_dev_000`). Classifiers: GRU and
    TCN. Methods: 5 cfts baselines + Latent-CF + NUN + structural controls. 50 factual units;
    3 seeds for stochastic explainers (deterministic ones run once).
11. **The pilot runs on a compute node.** Two local attempts on the interactive node were killed
    after ~18–30 CPU-minutes (`BrokenProcessPool`). There were no OOM kills (peak 4.3 GB of the
    8 GB cap); the session cgroup is capped at 4 CPUs / 8 GB, and long CPU-heavy processes appear
    to be killed there. With the user's approval the pilot was submitted as SLURM job 27621612
    (`scripts/slurm/multiworld.sbatch`, 16 rome cores). Multi-world runs are now resumable per
    task (a completed run with the same config hash is reused).
12. **Pilot outcome** (job 27621612, 41.5 min, 4,800 explanations;
    `artifacts/pilots/pilot_week5/report/`). All three Week-5 acceptance checks pass.
    - Every (run, method, seed) group is complete, with no crashes, timeouts or budget overruns.
      Failures are structured `no_target_flip`: LatentCF 282/900, M-CELS 233/900.
    - The model-vs-world gap is reproduced for all seven baselines under the first-slice reading.
      Δtotal = +0.27 (NativeGuide) to +0.87 (LatentCF), and almost all of it is Δtraj
      (|Δoutcome| ≤ 0.05), the draft's pattern.
    - The positive controls pass. Seeds are stable: the across-seed std of C is ≤ 0.06.
    - These are pooled pilot point estimates, with no uncertainty yet (Week 8).
13. **Upstream behaviour noted, not changed.** cfts' `wachter_gradient_cf` initializes from a
    random reference trajectory rather than the factual. It often starts already in the target
    class and stops after ~3 queries, so it behaves like retrieval (D = T). This is consistent
    with the draft's very large Wachter L1. `WachterReference` (in-house) starts from the factual.

## Week 6 — 2026-10-05 (mechanism-access ladder)

1. **One optimizer, varying information.** Graph-only (R2), estimated (R3/R4), oracle (R5) and
   oracle + action model (R6) recourse share the Pearl control's optimizer (`_SCMRecourse`, now
   with mechanism / action-space / feasibility hooks). Differences in outcome are attributable to
   information, not to algorithm choice.
2. **R2 has no mechanism.** A graph-only explainer cannot propagate, so its proposal is the
   imposed edit itself. It acts only on ancestors of the outcome channels (the outcome node is part
   of the graph knowledge at R2+). In the probe its edits never flipped the classifier (A = 0),
   while the true world propagated them (B = 0.375). That is the gap this rung exists to show.
3. **R3 = known graph + family, unknown parameters.** Graph-masked least squares for linear-family
   worlds, a graph-masked neural transition otherwise. For non-linear families this is an
   approximation of "family known", and it is documented as such.
4. **R4 estimators.** BIC-selected Lasso VAR (structure-aware; the support gives Ĝ) and a neural
   transition (linear skip + MLP; no structure). The Lasso support threshold was raised from
   1e-3 to 1e-2 after a test showed BIC-Lasso keeps tiny spurious coefficients (precision 0.6,
   recall 1.0 → F1 1.0); true coefficients are ≥ 0.06. LassoCV was replaced by LARS-BIC: it is
   faster, and the scikit-learn API change broke `n_alphas`.
5. **Estimates are worlds.** Estimated and misspecified mechanisms implement the world interface,
   so abduction, replay and differentiable recourse run on them unchanged. Only the runner scores
   them against the true world (graph recovery, one-step, rollout and **replay** error).
6. **Misspecification is controlled and anchored.** Seven kinds; level 0 reproduces the world
   exactly (tested). Replay error can be non-monotone in level for saturating mechanisms (observed
   for nonlinear coefficient perturbation), because a very wrong saturated mechanism responds less
   to interventions.
7. **Estimated recourse on partially observed worlds.** It plans in observed coordinates; native
   actions tagged `@observed` are mapped to state channels by the evaluator. `to_state_plan` now
   maps interval, pulse and control actions too; this gap was caught by a test. Oracle-mechanism
   posterior abduction remains unimplemented (Week 7, uncertainty).
8. **Failure attribution** splits every unit into success / outcome disagreement / replay
   mismatch / optimization / no action. That makes the plan's "where do failures arise" criterion
   checkable per method.
9. **Ladder run on SLURM with the user's approval** (job 27630864). It uses the Week-5 pilot
   worlds, the GRU classifier, 50 units, and one seed (all ladder explainers are deterministic).
10. **First ladder run (job 27630864) — oracle check failed; start times widened.** With start-time
    candidates {0.5, 0.75}·T, the R6 oracle control reached C = 0.53 (< 0.8 pre-declared).
    Attribution showed the failures were *optimization*, not mechanism: replay mismatch 0,
    outcome disagreement 0.01, and C | A = 0.91–1.00 per world. In the contractive linear world
    (ρ ≤ 0.6) the oracle flipped only 8% of units, because an action 10–24 steps before the label
    is attenuated by ≈ 0.6¹⁰–0.6²⁴. That is the draft's intervention-to-label distance effect.
    With the user's decision, every recourse rung (R2–R6, for comparability) now uses
    {0.5, 0.75, 0.9}·T. The threshold was not changed. The candidates are capped at 0.9·T, not the
    0.96·T the lead-time constraint would allow: at T = 50 a 3-step interval from t = 48 would
    impose the label site directly and trivialize the control. The first run is kept under
    `artifacts/ladders/access_ladder_week6/superseded_t0_mid/`.
11. **Second ladder run (job 27631133).** With the widened start times, the oracle reached
    C = 0.97, but the check still failed on feasibility (0.91 < 0.95). All 13 "infeasible" oracle
    actions exceeded the amplitude bound by 4e-16 to 9e-16: a floating-point bug in the
    feasibility check, since the projection clamps exactly to the bound and `(x + θ) − x ≠ θ`. Bound
    constraints now use a 1e-9 tolerance (regression-tested). With the user's decision, the ladder
    was rerun fresh (job 27651224); the second run is kept under
    `artifacts/ladders/access_ladder_week6/superseded_feas_roundoff/`.
12. **Resume now requires the same code.** Completed runs were reused on a matching config hash
    alone, so a rerun after a code fix would have silently returned stale results. Runs now record
    a fingerprint of the `twist` source tree, and reuse needs both hashes to match (tested).
13. **Final ladder (job 27651224; `artifacts/ladders/access_ladder_week6/report/`).** All three
    Week-6 checks pass:
    - **oracle control:** C = 0.97 with feasible rate 1.00;
    - **misspecification degrades estimated recourse:** C falls from 0.98 to 0.56 / 0.57 /
      0.94 at level 1 for coefficients / delay / deleted edges;
    - **every unit is attributed.**

    World success climbs the ladder:

    | Rung | R0/R1 baselines | R2 graph-only | R3 masked fit | R4 Lasso | R4 neural | R5 oracle | R6 oracle |
    |---|---|---|---|---|---|---|---|
    | C | 0.13–0.21 | 0.65 | 0.96 | 0.94 | 0.92 | 0.98 | 0.97 |

    - **Baselines fail by replay mismatch** (0.78–0.85), i.e. missing action grounding.
    - **R2 fails differently:** largely outcome disagreement (0.23), because its imposed edits
      fool the classifier without the world agreeing.
    - **Estimated rungs:** small replay-mismatch shares (0.03–0.05).
    - **The median replay error for coefficient misspecification is non-monotone in level, while
      C declines.** This is the saturation effect noted in item 6.

## Week 7 — 2026-10-06 (robustness, uncertainty, action sensitivity)

1. **What shifts mean here.** A shift changes the deployment world only. The classifier, reference
   data, estimated mechanisms and oracle knowledge stay those of the base world, and units are
   drawn from and replayed in the shifted world. Explanations are computed with old knowledge and
   enacted in a changed world. Retraining shifts swap the evaluation classifier instead.
2. **Shifted populations are persisted** with their world, and manifests carry the evaluated
   dataset hash, so shifted, retrained and perturbed runs pass the traceability audit (tested).
   The misspecified-mechanism wrapper became saveable for that reason.
3. **Stability perturbs innovations, not observations.** Adding noise to `x` would leave the world
   manifold. Perturbing every innovation by 0.05 × std and regenerating the unit gives a nearby,
   coherent unit in any world family (the unperturbed case reproduces exactly; tested).
4. **Two probabilities.** Unit-level replay is deterministic. Uncertainty about enacting an action
   now is the interventional target probability (fresh noise after the action, true world).
   Action-native explainers report their own estimate under their mechanism as their uncertainty
   field `u`; the report scores that report's calibration against the truth.
5. **`p_robust` ensemble:** the world plus seven strength-perturbed copies (0.25 × spread), same graph
   and label. This is a neighbourhood of plausible mechanisms, not a posterior; Bayesian posteriors
   over SCMs remain a nice-to-have in the plan.
6. **Pre-declared thresholds:** model-valid A ≥ 0.8; brittle = world-success drop ≥ 0.10 under a
   mechanism shift or the ensemble; replay-error sensitivity bands 0.01 / 0.05. Shifts, amounts,
   ensemble and tolerance grid are fixed in `experiments/robustness.yaml` before running.
7. **Scope.** M-CELS is excluded from the robustness study for cost (~7 s/unit across 33 tasks).
   Oracle posterior abduction on partially observed worlds is still not implemented; observation
   shifts measure the cost of assuming exact observations.
8. **Run on SLURM with the user's approval** (job 27654834): 3 pilot worlds × (base, perturbed, 9
   shifts), GRU, 50 base / 30 shifted units, 2 seeds for stochastic baselines in base runs.
9. **Seed-overwrite bug, found by the first robustness run (job 27654834).** Saved proposal arrays
   were keyed by `explainer__reading` only, so with several seeds each seed overwrote the previous
   one. The first-seed proposals of every stochastic method were lost (tolerance check 5/9;
   no seed variability). Arrays are now keyed per seed and the report reads method names from the
   records; a regression test checks that every seed's arrays survive and the audit passes. The
   Week-5 pilot was affected too: only seed 503's arrays survive, so its certificates for seeds
   501/502 cannot be audited. Its dashboard was computed from records and is unaffected. The
   robustness study was rerun with the user's approval (job 27655335); the first run is kept
   under `superseded_seed_overwrite/`.
10. **Brittleness verdict: kept as pre-declared, made CI-aware in Week 8 (user decision).** The
    Week-7 rule (point-estimate drop ≥ 0.10) flagged 8/9 methods in the first run. Shifted runs
    have 30 units and CI half-widths of about 0.15–0.3, so many of those flags are within noise.
    Week 8 replaces the rule with a paired-bootstrap one (flag only when the drop's 95% interval
    lies above 0.10).
11. **Final robustness study** (job 27655335; `artifacts/robustness/robustness_week7/report/`).
    All three Week-7 checks pass: 99/99 method×condition rows have CIs, 9/9 methods have tolerance
    profiles, and the brittleness verdict discriminates. The run is deterministic: every number
    shared with the superseded run is identical.
    - **Mechanism shifts hurt action-native recourse most.** The oracle drops from 0.97 to
      0.56 / 0.64 / 0.42 (coefficients / delay / edge deletion), the R4 Lasso recourse similarly.
      `p_robust` gives the same picture (oracle 0.69, Lasso 0.74, Pearl 0.56). Plans that exploit a
      precise mechanism are the most model-valid and the most mechanism-brittle.
    - **Innovation, observation and decision shifts move C by ≤ 0.1** for most methods.
    - **Tolerance:** method ranking by D is stable (Kendall τ ≥ 0.91 for τ ≤ 1e-2·std; 0.78 at 1e-1).
      CF-faith of non-Pearl methods rises only at τ ≥ 1e-2·std, i.e. their edits are not near-faithful.
    - **Reported target probabilities** are within 0.07–0.13 of the true interventional probability.
    - **Seed variability:** cfts Wachter's proposals vary maximally across seeds (diversity ≈ 1.0),
      a consequence of its random-reference initialisation.

## Week 8 — 2026-10-06 (statistical protocol, benchmark validity, pilot study, protocol v1.0)

1. **The brittleness verdict is CI-aware** (decided in Week 7). A method is flagged only when the
   95% interval of a world-success drop lies above 0.10:
   - mechanism shifts use a world-blocked bootstrap, because base and shifted units differ;
   - the ensemble drop `C − p_robust` is paired per unit.

   On the Week-7 runs this flags ActionRecourse[R4 lasso], OracleActionRecourse[interval] and
   PearlSCMRecourse (drops 0.58–0.66, CI lower bounds ≥ 0.45) and clears the other six. The report
   was regenerated from the existing runs; no rerun was needed.
2. **Statistical protocol** (`evaluation.statistical_analysis`):
   - a four-level hierarchical bootstrap (worlds → classifiers → units → seeds);
   - paired unit-level differences, with seeds averaged within a unit, plus `d_z` and the
     probability of superiority;
   - world-blocked differences for unpaired populations.

   Method comparisons use **ITT world success**: a missing action is a failure, so denominators
   are equal across methods. `A, B, C` keep the scorable denominator. To keep 4-level CIs over
   ~10⁴ records cheap, bootstrap index draws are computed once per method and reused for every
   metric (`bootstrap_draws`, `column_estimates`).
3. **Validity pairs are built from oracle point actions strengthened to reach the target.** The
   oracle recourse optimiser stops at the classifier's decision boundary. On a logistic classifier
   it flipped the model without the world for 15/15 units. Each action is therefore amplified by
   the smallest factor in {1, 1.25, 1.5, 2, 3, 4} for which both the classifier and the world reach
   the target. Units with no such factor are excluded. The pair constructions themselves are
   unaffected.
4. **Validity criteria use the spec's thresholds.** "Not mechanism-consistent" means
   `E_replay ≥ 1e-3`, the action-grounded threshold. A first draft used 0.01; mechanism-wrong edits
   on linear worlds have `E_replay` of 0.002–0.01, which made the check fail for a reason unrelated
   to plausibility.

   The "low Δtotal with low A" check uses under-powered oracle actions (0.1×). Their proposal is
   their own replay, so A = B. A near-no-op adversarial edit was tried first, but it yields no
   scorable action.

   Pair B (equal one-entry edits at the label site, on the label channel vs the distractor)
   applies only to threshold labels, where the label site is a single entry.
5. **Validity report** (`artifacts/validity/validity_week8/`): 5 exact dev worlds, GRU, 60 units.
   All nine tests pass.
   - **A:** validity held identical; the varied replay error differs by −0.0054 [−0.013, −0.0004].
   - **B:** proximity is identical; world success differs by 0.86 [0.78, 0.92].
   - **C:** replay error is identical; feasibility differs by 1.0.
   - **D:** world success is identical; magnitude differs by −2.9 [−5.3, −0.6].
   - **E:** ΔOOD is −0.002 [−0.006, 0.002]; causal-path consistency differs by 0.82 [0.58, 1.0].
   - **Discriminant:**
     - exact replay spans action sizes 1–50 of T = 50;
     - 74% of mechanism-wrong edits are plausible yet inconsistent;
     - the trajectory baseline has validity 1.00 but safe-world success 0.13;
     - under-powered actions have A = 0.11, C = 0.21.
6. **BLAS threads are pinned.** `configure_threads` now also limits the numpy/scikit-learn
   BLAS/OpenMP pools (threadpoolctl). Two local validity runs were killed on the interactive node
   until `OMP_NUM_THREADS=1` was set; the pool size now follows `TWIST_NUM_THREADS`.
7. **The pilot study uses a fresh suite** (`suites/pilot.yaml`, seed 2108, `twist_pilot_v1`):
   - 5 dev worlds per family, 25 in total, all passing integrity;
   - 1500 units per world, so every world × classifier has ≥ 100 flip candidates.

   The worlds are independent of the twist_dev_v1 worlds used for tuning in Weeks 5–7. Design: GRU
   and TCN, 100 units, seeds 501–503, five baselines (cfts Wachter, COMTE, NativeGuide, LatentCF,
   NUN) and six controls (Pearl, full-schedule oracle, R6 oracle recourse, abstain, adversarial,
   mechanism-wrong). CONFETTI and M-CELS are excluded for cost. Readings are the first slice
   (method reading) and the full schedule (sensitivity). The feasibility constraint is amplitude
   ≤ 3. Min-lead-time was dropped because label sites vary across worlds. Acceptance checks and
   control conditions were fixed in code before the run.
8. **The study ran on SLURM with the user's approval** (job 27658557, rome, 32 CPUs).
9. **Code fingerprints are taken when a run starts, once per process.** They were computed when
   `run_info.json` was written, from the files on disk. Edits made while a long job runs (here,
   formatting and type fixes in the reporting modules during job 27658557) therefore relabelled
   runs whose workers had loaded the earlier code. The fingerprint is now cached per process at
   the first run's start. Report rebuilds (`--report-only`) accept same-config runs made by
   other code, with a warning. Resume logic is unchanged and still needs matching code. The
   only code changed during the job was reporting, typing and the fingerprint itself; the
   simulation, explainer and metric code was not.
10. **Pilot study results** (job 27658557, 49 min on 32 cores, ≈ 26 SBU;
    `artifacts/studies/study_week8/report/`). There are 50 runs and 141k records, with
    5000 flip candidates per method (4000 for oracle controls, which skip the state-space worlds).

    Pre-declared checks: **2/4 pass.** Both failures are reported as they are; the criteria were
    not changed after the run.
    - **Paired conclusions: pass.** All 10 method pairs are compared on 5000 shared units over
      25 worlds, and every headline cell has a CI.
    - **Draft replication: pass, in 25/25 worlds and all 5 families.** The trajectory baselines'
      model–world gap under the first-slice reading is Δtotal 0.50–0.90 per world. Every CI
      excludes 0.
    - **Positive controls: fail.** Pearl (E_replay ≈ 1e-17, CF-faith 1.00) and the full-schedule
      oracle (E_replay 0) pass. The R6 oracle recourse misses `C ≥ 0.8` on the CI rule:
      C = 0.80 [0.67, 0.91].
      - It succeeds on exposure and onset labels (C 0.91–1.00).
      - On threshold and multi labels in linear and regime worlds, A ≈ 1 but C = 0.36–0.56. It
        optimizes the classifier under the true mechanism, and there the classifier and the
        world disagree (attribution: outcome disagreement 0.15).
      - nonlinear_dev_003 is an optimization failure (A = 0.09).
    - **Negative controls: fail.** Abstain, adversarial (CF-faith 0, C 0.17) and the
      full-schedule oracle (median action = T) fail as intended. The mechanism-wrong edit
      (strengths perturbed by 0.5 × spread) is not reliably caught: E_replay = 0.012 [0.002,
      0.14], CF-faith 0.09 [0.02, 0.18].
      - Nonlinear and spring worlds: E_replay 0.15–0.64, CF-faith 0.
      - Linear and regime worlds: E_replay 2e-4–4e-3. The perturbation barely changes how a
        late action propagates there, so the control is too weak in those worlds.

    Method findings (paired, ITT world success; no unpaired claims):
    - **NativeGuide** beats every other baseline by +0.23 to +0.31, with every CI excluding 0.
      Its segment-swap edits are short (D ≈ 14 imposed timesteps vs ≈ 50 for the other
      baselines). Why its first edited slice then replays to the target more often has not been
      analysed yet.
    - **LatentCF** is below NUN (−0.06 [−0.11, −0.02]) and below Wachter (−0.08 [−0.13, −0.04]),
      driven by 31% no-flip failures.
    - **Wachter, COMTE and NUN** are indistinguishable (all CIs include 0).
    - **Pareto front:** COMTE, LatentCF, NUN and NativeGuide; Wachter is dominated.
    - **Under the full-schedule reading,** baseline world success rises (COMTE 0.91), but only by
      imposing about T timesteps, as in Weeks 1–5.
11. **The study report bootstrap was vectorized after the run.** Recursive Python draws cost about
    46 s per method per 1000 draws, and the report took about 25 of the job's 49 minutes. The
    draws now sample each level of the flattened hierarchy with numpy (0.3 s per 1000 draws). The
    resampling scheme is the same, checked against the reference bootstrap in a test.

## After Week 8 — 2026-10-07 (causal discovery as a mechanism source; protocol v1.1)

12. **Discovery-based mechanisms are R4, not a rung between R2 and R3.** A discovered graph uses
    no true structure. To isolate what not knowing the graph costs, the fitter is held fixed:
    the masked estimator gets `fit: linear | neural`, and R3 masked-linear (true graph) is compared
    with R4 PCMCI / VAR-LiNGAM / corrupted graphs fitted the same way. The family-based default of
    `masked` is unchanged, so earlier configurations behave as before.
13. **Methods and dependencies.**
    - **PCMCI** comes from Tigramite (optional extra `discovery`; GPL-3.0, so it stays optional).
    - **VAR-LiNGAM is implemented in-house:** OLS VAR, DirectLiNGAM with the pairwise
      likelihood-ratio measure, and adaptive-Lasso BIC pruning. Installing the `lingam` package
      would pull in pygam/semopy and downgrade numpy 2.4.6 → 2.2.6 and scipy 1.17.1 → 1.13.1,
      changing the stack behind all Weeks 1–8 results.
    - **Instantaneous links** are counted but never enter the fitted mechanism, since TWIST worlds
      are strictly lagged. PCMCI tests lags 1…L by default; `contemporaneous: true` is for the
      challenge worlds.
    - **Unit subsampling:** PCMCI runtime grows with the number of pooled units (11 s for 100,
      125 s for 1200 on a linear world, with identical graphs), so it uses a seeded subsample of
      200 training units by default. VAR-LiNGAM uses 400.
14. **Controlled graph corruption** (`estimator: corrupted`) deletes or adds cross edges of the true
    graph. It gives a dose–response from graph error to recourse, like the misspecification sweep.
    Additions are capped by the number of absent edges: regime_dev_002 has 25 of 30 possible cross
    edges, so "spurious 0.5" could add only 5. The achieved counts are recorded per mechanism.
15. **First functional check** (training split, scored against the truth):
    - **linear_dev_000:** Lasso, PCMCI(α = 0.01) and VAR-LiNGAM all reach summary F1 0.96 with
      precision 1.0. PCMCI(α = 0.2) drops to F1 0.67 (precision 0.52).
    - **nonlinear_dev_000:** all linear methods reach about F1 0.6 with precision about 0.4,
      i.e. spurious edges from nonlinearity.
    - **regime_dev_002:** VAR-LiNGAM recall is 0.08; PCMCI ranges from F1 0.48 (α = 0.01) to
      0.82 (α = 0.2).

    Discovery quality depends on world family as expected, which is what the study measures.
16. **Study design** (`experiments/discovery.yaml`):
    - the first two dev worlds of each family in `twist_pilot_v1` (rule fixed before running);
    - GRU, 60 units;
    - 11 recourse rows: R3 masked-linear, R4 Lasso, PCMCI at α ∈ {0.001, 0.01, 0.1}, VAR-LiNGAM,
      four corruptions, and R5 oracle.

    Checks and hypotheses are pre-declared in `twist.evaluation.discovery_report`.
17. **Discovery study results** (SLURM job 27726130, 11 min on 10 tasks;
    `artifacts/discovery/discovery_week8b/report/`). Design: 10 worlds × GRU × 60 units. All three
    pre-declared checks pass.
    - **H2 is supported.** Not knowing the graph costs world success: R3 masked-linear 0.88
      [0.79, 0.96] vs R4 PCMCI(α = 0.01) 0.64 [0.42, 0.84]; paired cost +0.235 [+0.057, +0.418],
      d_z 0.54.
    - **H1 is not supported.** Spearman ρ(graph F1, world success) = +0.21 [−0.09, +0.47] over
      (world, R4 row) points.
    - **Discovery quality:** Lasso, PCMCI and VAR-LiNGAM reach mean summary F1 0.64–0.72, with
      precision 0.63–0.87 and recall 0.64–0.76. Mechanism replay errors are 0.02–0.05.
    - **Paired cost of each R4 row vs R3:**
      - Lasso +0.06 [−0.07, +0.24] and PCMCI(α = 0.1) +0.12 [−0.00, +0.30]: CIs include 0;
      - VAR-LiNGAM +0.16 [+0.01, +0.32];
      - PCMCI(α = 0.001 / 0.01) +0.24.
    - **Exploratory (not pre-declared): missing edges cost, spurious edges barely do.**
      - Deleting half the true edges costs +0.24 [+0.07, +0.42].
      - Deleting all cross edges costs +0.20; actions can still act through self-dependence and
        the label channel.
      - Doubling the edges with spurious ones costs only +0.04 [−0.01, +0.12].
      - Among the discovery methods, cost falls as recall rises (strict PCMCI 0.64 recall →
        +0.24; Lasso 0.76 → +0.06).

      Summary F1 mixes precision and recall, which may be why H1 is weak. A recall-based
      dose–response should be pre-declared before it is claimed (Week 10 ablation).

## Week 9 — 2026-10-13 (semi-synthetic energy bridge; protocol v1.2)

1. **Domain: energy** (the plan's recommendation). It has physical constraints, controllable
   inputs and no clinical-data governance. The world is a distribution transformer with PV, a
   battery under a default peak-shaving policy, demand response with rebound, an IEC-60076-7-style
   hot-spot thermal model and an ageing-stress symptom. Docs: `docs/energy_domain.md`.
2. **Real covariates as root innovations.** Weather and demand forecasts are root channels whose
   innovations *are* real OPSD Netherlands hourly profiles (2016–2019, CC-BY 4.0).
   - **Contract kept.** The world is still an additive-noise lagged SCM: abduction recovers the
     real covariates exactly, and replay never changes them.
   - **Windows.** Units are 00:00-UTC-aligned windows of consecutive hours (48 h burn-in), so time
     indices have a fixed time of day.
   - **Data choices.** PV is derived from irradiance, because the NL solar-generation series
     collapses in 2019. Demand is the national shape scaled to the feeder.
   - **Data file.** It is built by `scripts/fetch_energy_profiles.py` (270 kB) and checked by
     SHA-256 at load.
3. **Next-hour forecasts keep the SCM strictly lagged.** Exogenous channels hold the forecast for
   hour `t+1`. Loading at `t` is then a function of `t−1` channels without contemporaneous
   algebra, and the battery policy acts on forecasts, as a real scheduler would.
4. **Explicit action variables are controls, not observation edits.**
   - `u_dispatch`: battery redispatch, grid −u, soc −u/E, delay 0.
   - `u_dr`: curtailment, grid −u, backlog +u, delay 1, rebound at rate r.
   - The only actionable observed channel is `grid`, documented as an abstract set-point.
   - Weather, demand, SoC, backlog, hot spot and stress are not actionable, so observation edits
     of them are invalid actions.
   - `ControlChannel` gains `cost`, `cost_unit` and `side_effects` for action cards.
5. **Physical limits live in domain constraints, not in `F`.** The policy is capped to its own SoC
   band, but the linear control input map is not. A control can therefore drain or overfill the
   battery or exceed the inverter rating, and the replayed trajectory shows it. Three domain
   constraints check this, built from generic classes (new `channels` and `id` options):
   - `soc_capacity`: 0 ≤ soc ≤ 1;
   - `battery_c_rate`: |Δsoc| ≤ 0.55/h, with the C-rate fixed at 0.5 via E = 2P so that one
     threshold serves every world;
   - `dr_energy_cap`: Σu ≤ 0.8 p.u.·h.
6. **R6 plans with the constraints it cannot project onto.** OracleActionRecourse previously used
   them only to choose among candidates. In a first check on one winter world (30 units), that
   left 21/30 dispatch actions violating SoC capacity, as for the constraint-blind R5 optimizer.
   R6 now adds `lambda_feas` (100) × squared violations of state-bound, rate and budget
   constraints to its loss. That raised feasibility to 0.80 and acceptability from 0.23 to 0.37.
   The penalty is `None` unless such constraints are configured. No earlier configuration
   configures them, so Weeks 5–8 results are unaffected (the loss is unchanged term for term).
7. **Family registration.**
   - `energy` is a `DOMAIN_FAMILY`, outside the default suite families.
   - Physical self-dynamics are allowed by the integrity check, as for springs.
   - Noise-law shifts and misspecification now use `dataclasses.replace`, so energy worlds keep
     their real-profile innovations under shifts.
   - Each physical parameter is stored as its own array, so `perturb_mechanism` perturbs it
     relative to its own size.
8. **Suite `twist_energy_v1`** (seed 2109): 5 dev + 5 hidden-test worlds, 1500 units, T = 50.
   - Factors: PV low/high, battery small/large, season winter/all, and label
     overload_event/evening_peak.
   - Summer and thermal_exposure are reserved for the challenge pool, because summer windows
     rarely load the transformer: a summer label is a class-balanced "warm day", not an overload.
   - All 10 worlds pass integrity. Seven candidates were rejected as too similar; functional
     distance on N(0,1) probes is dominated by the shared structure.
9. **Recourse target.** The target is "no overload" for units predicted to overload (`target: 0`).
   A first mini run with the default `target: 1` asked explainers to *cause* overloads.
10. **Behaviour found while building** (not pre-declared results):
    - The constraint-blind optimizer avoids evening overloads by overcharging the battery before
      the peak (SoC > 1).
    - DR started early raises the peak hot spot (+8.7 °C at t = 30, from rebound). Timed at
      t = 38 it lowers the peak by 4.6 °C, against 7.8 °C for maximum battery discharge.
    - The candidate start times are therefore set to t ∈ {25, 35, 38, 40}, aligned with the
      day-2 evening peak, before the study is run.
11. **Bridge study design** (`configs/experiments/bridge.yaml`): 5 dev worlds × GRU × 60 units.
    - Rows: Wachter, NativeGuide, NUN (first-slice readings); the `do(grid)` set-point (R5);
      dispatch and DR, each R5 constraint-blind and R6 constraint-aware; abstain.
    - Checks and HE1/HE2 are pre-declared in `twist.evaluation.bridge_report`.
12. **Domain review (task 5) is pending.** It needs a domain expert. The questionnaire is in
    `docs/energy_domain.md`.
13. **Bridge study results** (SLURM job 28014943, 13 min on 5 tasks;
    `artifacts/bridge/bridge_week9/report/bridge_week9__20261013T142906Z.md`). Design: 5 energy dev
    worlds × GRU × 60 units predicted to overload, target "no overload". **All three pre-declared
    checks pass:**
    - native control actions are scored for all 4 control rows on all 5 worlds;
    - all 1200 scorable control actions re-replay from their serialized form with 0 hash
      mismatches;
    - domain constraints reject 0.99 [0.97, 1.00] of the constraint-blind dispatch's
      generic-acceptable explanations.

    **Acceptability (ITT), generic → domain constraints:**

    | row | generic | domain | note |
    |---|---|---|---|
    | constraint-blind dispatch (R5) | 0.47 [0.28, 0.72] | 0.00 [0.00, 0.01] | 299/300 actions overfill or overdrain the battery |
    | constraint-aware dispatch (R6) | 0.07 | 0.05 [0.02, 0.08] | |
    | DR, R5 and R6 | 0.08–0.09 | 0.08–0.09 | DR energy cap violated by 73 (R5) vs 33 (R6) actions, but those actions failed anyway |
    | abstract `do(grid)` set-point | 0.75 [0.51, 0.97] | 0.75 [0.51, 0.97] | no domain limit applies |
    | Wachter, NativeGuide, NUN | 0 | 0 | 100% invalid: they edit weather, demand and thermal channels |

    **Both hypotheses are supported:**
    - **HE1** (R6 − R5 dispatch): +0.047 [+0.020, +0.080];
    - **HE2** (set-point − R6 dispatch): +0.70 [+0.46, +0.92]. An editable observation overstates
      achievable recourse by a wide margin.
14. **Exploratory feasible ceiling** (not pre-declared;
    `scripts/bridge_feasible_ceiling.py`). Exhaustive single-window,
    constant-power dispatch was run on the same 300 units: starts 25–46, durations 1–4 h, power
    ∈ {−1, −½, ¼, ½, ¾, 1}·P.
    - It averts the overload for 0.77 of units if physics is ignored, but only for **0.21** with
      SoC and C-rate respected (per world 0.10–0.30).
    - R6 reaches 0.05, about a quarter of that ceiling. Its classifier-guided optimizer often picks
      early windows (t = 25) that flip the classifier but not the world.
    - The binding limit is the battery's energy (2 h at rated power): most successful dispatches
      need more energy than is stored.
    - **Implications for Week 10:** report acceptability against this ceiling, and consider an R6
      planner with a world-outcome objective as the positive control for energy worlds. The
      Week-8 finding that the R6 positive control falls short repeats here, now for a physical
      reason.

## Week 10 — 2026-12-08 (campaign preparation: strengthened controls, reduced scale, freeze)

Status: prepared, **not yet run**. Nothing below changes a pre-declared threshold. The control
checks (`twist.evaluation.validity`) and HE1/HE2 are unchanged. What changes is how two controls
are built, and the change is checked on dev worlds before the freeze.

1. **Why the controls changed.** In Week 8 both control checks failed on the CI rule because of
   two weak controls (Week 8, item 10): the R6 oracle recourse (C = 0.80 [0.67, 0.91]) and the
   mechanism-wrong edit (E_replay 0.012 [0.002, 0.14], CF-faith 0.09 [0.02, 0.18]). Week 9 saw
   the same R6 shortfall on energy worlds. Both are failures of the *control's construction*,
   not of the metrics. A positive control must be able to succeed in the world, and a negative
   control must be wrong in a way the metrics claim to detect. Running the campaign with
   controls already known to be weak would make every control check uninformative.
2. **R6 positive control: world-outcome objective** (`objective: world`, R5+ only, else
   `PermissionError`).
   - `OracleActionRecourse` now optimizes the true label's margin on the exact replay:
     `λ_pred · relu(δ − s·m(x̂)) / σ`, where σ is the batch std of factual margins and δ = 0.1σ.
     Before, it optimized the classifier's cross-entropy under the true mechanism.
   - A unit counts as solved only if the world's label flips.
   - `twist.worlds.labels.margin_torch` is a differentiable margin for every label type. A test
     checks it equals the numpy margin.
   - The classifier is no longer in the R6 loop. This is the point: R6 is the "best achievable
     in this world" reference that Δ and the regime ladder are read against. Model-guided
     recourse at R5 (EstimatedActionRecourse, `mechanism: null`) stays in the core matrix as a
     non-control row.
3. **Mechanism-wrong negative control: calibrated misspecification.**
   - `PlausibleButMechanismWrongEdit(target_effect_error=τ)` increases the strength
     perturbation over `rel_scale ∈ {0.5, 1, 1.5, 2, 3, 4, 6}`. It stops at the first scale at
     which the wrong mechanism's propagated response is off by at least τ.
   - That response is measured as a one-sd point action at T/2 on the actionable channels,
     median relative L1 error over 16 units. The search is `effect_error`, in
     `scm_recourse.py`.
   - A fixed scale was too weak in linear and regime worlds, and far too strong in nonlinear and
     spring worlds.
   - The chosen scale and its achieved error are written into every explanation's `mechanism`
     label. If no scale reaches τ, the largest (6) is used and the label says so.
4. **Dev checks** (`configs/experiments/controls_check{,_b}.yaml`).
   - Design: the 10 `twist_pilot_v1` dev worlds where the Week-8 controls failed (linear and
     regime, `*_dev_000..004`), GRU, 40 units, seed 501. These are not test worlds.
   - Round 1:
     - R6 with the world objective (start times 0.5/0.75/0.9, duration 3) gave C = 0.885
       [0.78, 0.97]. That fails on the CI. Every failure was `no_target_flip`, i.e. the target
       is out of reach from late starts. Every unit reported solved was solved in the world.
     - The mechanism-wrong edit at τ = 0.5 gave CF-faith 0.078 [0.014, 0.17] and E_replay
       0.004. That fails.
   - Round 2 (`artifacts/checks/controls_check_week10b/report/controls_check_week10b__20261208T123555Z.md`):
     - R6 with start times {0.2, 0.35, 0.5, 0.75, 0.9} and duration 5 gave **C = 0.96 [0.90,
       1.00], feasible 1.00**. It passes.
     - τ = 1.0 gave **CF-faith 0.00 [0.00, 0.01]**, which passes (E_replay 0.018 [0.007, 0.038]).
       τ = 2.0 passes on both criteria (CF-faith 0.00 [0.00, 0.00], E_replay 0.03 [0.014,
       0.047]).
     - Calibrated scales were 1–6, with achieved errors 1.0–5.8.
   - **Chosen: R6 round-2 settings and τ = 1.0.** τ = 1.0 is the smallest tested target that
     meets the pre-declared criterion, so it is the hardest negative control that still works.
   - The controls are now frozen. A control that still fails on the 100 test worlds is reported
     as a failure, not re-tuned.
5. **Reduced campaign scale** (user decision: compute). The plan's minimum is 3 classifier
   architectures. The campaign uses **2 (GRU, TCN)** on all **100 test worlds** (20 per
   family), following the plan's rule to cut breadth before independent worlds. Matrices:
   - **Core** (`campaign_core.yaml`):
     - 100 test worlds × {GRU, TCN} × 100 units × seeds {501, 502, 503};
     - R0 baselines: Wachter, wachter_cfts, COMTE, NativeGuide, LatentCF, NUN;
     - action-native recourse: R3 masked-linear on the true graph, R4 lasso, R4 PCMCI (α = 0.01)
       and R5 oracle;
     - controls: Pearl, full-schedule oracle, R6, abstain, adversarial, mechanism-wrong.
   - **Robustness** (`campaign_robustness.yaml`): 4 test worlds per family (20) × GRU, with 5
     shifts (innovation heteroscedastic, mechanism coefficients, edge deletion, observation
     noise, decision threshold).
   - **Discovery challenge** (`campaign_discovery_challenge.yaml`): 2 challenge worlds per
     family (10). Rows: R3 masked-linear, R4 lasso, R4 PCMCI, R4 VAR-LiNGAM and R5.
   - **Energy bridge** (`campaign_bridge.yaml`):
     - the 5 hidden `twist_energy_v1` test worlds, same design as Week 9;
     - plus an *exploratory* R6 world-objective dispatch row, outside HE1/HE2, to compare
       against the feasible ceiling (Week 9, item 14).
6. **Ablations kept and dropped** (plan §Week 10, task 3).
   - Kept:
     - no action declaration (A1, below);
     - action declaration without feasibility constraints (R5 vs R6);
     - feasibility without replay (feasible vs C, report-time);
     - exact vs estimated mechanism (R5 vs R3/R4);
     - true vs discovered graph with the fitter fixed (R3 masked-linear vs R4 lasso/PCMCI);
     - discovery under assumption-breaking worlds (challenge split);
     - hard vs soft CF-faith, tolerance range, and terminal vs interior label site
       (report-time, from stored replays).
   - **Dropped for compute:**
     - graph-uncertainty (bootstrap discovery) ensembles for `p_robust`;
     - different action tiers;
     - uncertainty reporting on/off.

     They are listed as limitations.
7. **A1 ablation: `readings_for_native`** (`EvaluationConfig`, default off).
   - When on, action-native methods are also scored as if they had declared nothing: their
     first-changed-slice and full-schedule readings of the same proposal.
   - Their native reading stays primary in every table; `native_action` is per explanation.
   - When off, the field is left out of the serialized config, so existing run config hashes
     (Weeks 5–9) are unchanged. This was checked against the stored study and bridge runs.
8. **Hidden worlds need an explicit opt-in.**
   - `suite_world_config` raises `PermissionError` on hidden test/challenge worlds unless the
     multi-world config sets `allow_hidden: true`.
   - Only the four campaign configs set it. Dev checks and the timing pilot cannot touch test
     worlds by accident.
9. **Hidden-split secret.**
   - `twist_v1` test/challenge seeds derive from `TWIST_SUITE_SECRET`. The secret is kept
     outside the repository (`~/.twist/suite_secret`, mode 600). `build_suite.sbatch` exports it.
   - SHA-256 of the secret: `cfb87df56989e105169d3faaae9e3204bf79f9f6c793faf3c48b54030b20eaef`.
   - The secret itself is released with the paper, so anyone can regenerate the hidden worlds
     and check them against this hash.
10. **Freeze procedure.**
    - Build `twist_v1` (SLURM), then run `python scripts/freeze_campaign.py`. It writes
      `configs/campaign_freeze.json` with:
      - the SHA-256 of the 4 campaign configs and every classifier/explainer config they
        reference;
      - the suite configs and the built suite manifests;
      - the git commit and the code fingerprint.
    - `--check` is run before each campaign submission and before reporting. Any change after the freeze
      is a new, logged entry here.
11. **Timing pilot and compute estimate** (scratch only, not a result).
    - Design: 5 dev worlds (`*_dev_000`, one per family) built at `twist_v1` sizes (k = 10,
      T = 100), the full core method set, GRU, 20 units, seed 501, on the interactive node.
    - Total CPU time 44.6 core-min, i.e. about 9 core-min per run. The regime and nonlinear
      worlds take about 2× the others.
    - Explanation time is dominated by the seven gradient planners (R3/R4/R5 recourse and the
      Pearl, R6 and mechanism-wrong controls), about 92% together. They are deterministic and run
      once. Only Wachter, NativeGuide and LatentCF repeat over the 3 seeds.
    - Scaled to 100 units × 3 seeds: about 50 core-min per run, so about 170 core-hours for the
      200 core runs (100 worlds × 2 classifiers). TCN is untimed; its classifier is cheap next to
      the planners.
    - Robustness, discovery challenge, bridge and suite build add an estimated 30–40
      core-hours.
    - **Estimate: 200–250 SBU on `rome`**, with a request of 300 for margin.
    - In passing, all four Week-8 study checks pass on these 5 dev worlds, including both
      control checks (R6 C = 0.99 [0.94, 1.00]; mechanism-wrong CF-faith 0 [0, 0]). With
      20 units this is indicative only.
12. **The energy suite's hidden worlds are not secret-seeded.** `twist_energy_v1` was built in
    Week 9 without `TWIST_SUITE_SECRET` (`hidden_seed_source: public`), so its 5 test worlds can
    be regenerated from the public seed 2109.
    - They have not been opened. Week 9 used only dev worlds, and integrity checks read no
      results.
    - From now on they are protected by the `allow_hidden` opt-in, not by a secret.
13. **`twist_v1` build** (SLURM job 30387840, 42 min, 16 CPUs billed).
    - Outcome: 250 worlds accepted, every world passes integrity, and hidden seeds come from
      the secret. 8 candidates were rejected (6 `causal_route_effect`, 2 `too_similar`).
    - The suite was nevertheless flagged FAIL: spring family diversity was 0.0497 < 0.05,
      for the pair `spring_challenge_001` and `spring_challenge_009`.
    - **Cause: an inconsistency in the check itself.** `mechanism_distance(a, b)` divided by
      `a`'s increment only, so it was asymmetric.
      - Acceptance compares a new world against the accepted ones as `d(new, old)`, which for
        this pair gives 0.0511 and passes.
      - The final diversity check computed `d(old, new)`, which gives 0.0497.
    - **Fix:** the distance now divides by the larger of the two increments. It is symmetric
      and equals the stricter of the two directions, so acceptance and the check apply one rule.
      A test asserts the symmetry.
    - Under the symmetric rule:
      - `twist_dev_v1`, `twist_pilot_v1` and `twist_energy_v1` still pass (minimum distances
        0.099, 0.18 and 0.053).
      - In `twist_v1` only the pair above is below 0.05. Every test world is ≥ 0.055 from
        every other world of its family.
    - **Rebuild** (job 30390019, 42 min, with the user's approval). Suites are immutable, so
      the unused first build was moved to
      `artifacts/suites_superseded/twist_v1__job30387840` (a first resubmission, job 30389994,
      stopped at that guard after 22 s).
      - The rebuilt suite **passes**: 250 worlds, 9 rejected candidates (6
        `causal_route_effect`, 3 `too_similar`), and hidden seeds from the secret.
      - Minimum family distances: linear 0.121, nonlinear 0.379, spring 0.0554, regime 0.15,
        statespace 0.0892.
      - Compared by dataset and mechanism hash with the first build, the only world that differs
        is `spring_challenge_009`, as predicted.
    - The build log no longer prints hidden worlds' sampled factors, which the public manifest
      already withholds. `logs/` is git-ignored and was never committed.
14. **Campaign run** (2026-12-08, 4 SLURM jobs on `rome`, code fingerprint `133f06ae7a0e20d3`,
    freeze `configs/campaign_freeze.json`; `--check` still reports the freeze intact).

    | job | config | elapsed | CPUs | SBU | outcome |
    |---|---|---|---|---|---|
    | 30392033 | `campaign_core` | 2 h 10 min | 64 | ≈ 139 | 200/200 runs, report written |
    | 30392035 | `campaign_robustness` | 46 min | 32 | ≈ 24 | 127 runs + 13 skipped by design; report crashed (item 15) |
    | 30392036 | `campaign_discovery_challenge` | 25 min | 16 | ≈ 7 | 10/10 runs, report written |
    | 30392037 | `campaign_bridge` | 15 min | 16 | ≈ 4 | 5/5 runs, report written |

    - Total ≈ 174 SBU, below the 230–310 estimate (item 11).
    - **Not run, by design** (logged as skipped by the runner, not failures):
      - the 20 statespace worlds have no oracle-abduction rows (R5 `ActionRecourse`,
        `PearlSCMRecourse`, `OracleActionRecourse`, `FullScheduleOracle`, mechanism-wrong edit).
        Those need exact abduction from observations, which partially observed worlds lack. R5
        comparisons and the control checks therefore cover 80 worlds;
      - robustness: `delete_edges` needs linear dynamics, so it was skipped on the nonlinear
        and regime worlds (8 tasks), and the threshold shift needs a threshold label (5 tasks:
        3 spring, 1 nonlinear, 1 statespace world with other label types). 127 + 13 = 140.
15. **Robustness report crash and fix** (report code only; no run changed).
    - Cause: an explanation without a proposal is stored as an empty `(0, 0)` array. On
      `linear_test_000`, LatentCF found no target flip for one seed on 5 units, and the
      seed-variability step stacked that empty array with the full-size proposals of the other
      seeds (`ValueError: all input arrays must have the same shape`).
    - Fix (`robustness.py`): proposals that are empty or non-finite are dropped before the
      tolerance profile and the seed-variability step. The tolerance profile already dropped
      non-finite proposals, so its numbers do not change. A regression test injects an empty
      proposal; it fails without the fix and passes with it.
    - `twist robustness` gained `--report-only`, like `study`, `discovery` and `bridge`. It
      reuses the finished runs even though the code fingerprint changed, with a warning per run.
    - Rebuilt on the interactive node: `campaign_robustness__20261215T151320Z`. All three
      Week-7 checks **pass**.
16. **Ablation A1 table** (`readings_for_native`, item 7).
    - The runs stored the readings, but the study report had no table for them. `study.py` now
      has `a1_ablation` / `a1_markdown`, and `--report-only` includes the section.
    - A full `study --report-only` rebuild of the core campaign (≈ 1M slim records) was killed
      on the interactive node during loading (peak ≥ 4 GB) and was not retried on SLURM.
      `scripts/a1_ablation_report.py` loads only the 420,000 action-native records (peak 1.6 GB)
      and writes `campaign_core__20261216T145702Z__a1_ablation.{md,json}` next to the core report.
      The main core report (2026-12-08) is unchanged.
    - Its native rows reproduce the main table (e.g. R4 lasso 0.64 [0.57, 0.71]).
17. **Results: core study** (`campaign_core__20261208T182620Z`; 100 test worlds × GRU/TCN ×
    100 units × 3 seeds). All four Week-8 checks **pass**.
    - **The model–world gap replicates in 100/100 worlds** (all five families): Δtotal = A − C
      has a 95% CI above 0 in every world.
    - Trajectory baselines flip the classifier (A 0.96–1.00) but reach the world target far less
      often: C from 0.19 (COMTE) to 0.50 (NativeGuide); ITT world success 0.13–0.44.
    - Action recourse with a mechanism model: ITT world success 0.58–0.64 (R3, R4 lasso, R4
      PCMCI, R5), paired +0.37 to +0.43 over NUN.
    - R3 vs R4 lasso: −0.018 [−0.043, +0.004], no detectable cost of the discovered graph. The
      true mechanism (R5) beats R3 by 0.059 [0.024, 0.102] and lasso by 0.043 [0.016, 0.075].
    - Full-schedule reading of trajectory methods raises world success a lot (COMTE 0.19 → 0.88)
      at ~100 changed timesteps, so it is not a compact action.
    - The world-objective oracle reaches the target in 0.88 of units, but the classifier agrees
      in only 0.49: the gap runs in both directions.
    - All 11 control conditions are met (positive and negative).
    - **A1:** reading the same proposal as an undeclared trajectory costs action-native methods
      0.21–0.26 world success under the first-slice reading (all CIs above 0). The full-schedule
      reading matches or slightly beats the native action (−0.10 to 0.00) but edits ~23–25
      timesteps instead of 3, because it replays the world's own downstream response as
      interventions.
18. **Results: robustness** (`campaign_robustness__20261215T151320Z`; 20 test worlds, GRU).
    - Mechanism shifts are where action methods are brittle: R4 lasso drops from 0.75 to 0.36
      under a 25% coefficient shift (largest drop 0.39 [0.21, 0.58], flagged brittle).
      `PearlSCMRecourse` and `OracleActionRecourse` drop similarly (0.34, 0.46).
    - Trajectory baselines show no significant mechanism-shift drop, but from a low base
      (C 0.15–0.27, NativeGuide 0.57).
    - The decision-threshold shift lowers every method.
    - `p_robust` over the mechanism ensemble: 0.16–0.51.
    - The D ranking is stable over the tolerance range (Kendall τ ≥ 0.94).
19. **Results: discovery on the challenge split** (`campaign_discovery_challenge__20261208T164059Z`).
    - Graph recovery F1: lasso 0.87, PCMCI 0.82, VAR-LiNGAM 0.74.
    - Neither pre-declared hypothesis is supported: H1 ρ(F1, success) = +0.12 [−0.37, +0.53];
      H2 cost of not knowing the graph (R3 − PCMCI) = +0.02 [−0.04, +0.09]. With 10 worlds and
      60 units this is low-powered.
    - The check `corruption_spans_graph_error` **fails** because the campaign config has no
      corrupted-graph rows. That ablation was neither kept nor dropped in item 6: it was simply
      omitted. Corruption ran on dev worlds (After Week 8, item 14). Recorded here as an
      omission; whether to add a corruption run is open.
20. **Results: energy bridge** (`campaign_bridge__20261208T163139Z`; 5 hidden energy test worlds).
    - All three checks pass; HE1 (+0.05 [+0.02, +0.08]) and HE2 (+0.54 [+0.34, +0.72]) are
      supported.
    - Constraint-blind battery dispatch reaches the world target in 0.33 of units, but 0.99 of
      those actions break a domain constraint (mostly `soc_capacity`).
    - The world-objective R6 dispatch gives the most domain-acceptable actions (0.19).
    - Trajectory explainers produce no usable action: every edit touches non-actionable
      channels (weather, demand forecasts).
21. **Supplementary discovery run with graph corruption** (2026-12-21, user request; SLURM job
    30775040, 30 min, 16 CPUs, ≈ 8 SBU).
    - Config `configs/experiments/campaign_discovery_challenge_corruption.yaml` (SHA-256
      `5c5840c6bf43b18c…`): the frozen `campaign_discovery_challenge.yaml` plus the four
      controlled corruptions used on dev worlds (missing 0.5, missing 1, spurious 1, missing 0.5
      + spurious 0.5). Same worlds, classifier, seeds, units and budgets. It is a new, logged
      configuration: the frozen config, its report and `configs/campaign_freeze.json` are
      unchanged.
    - Code: commit `0882107` (fingerprint `9cfe26ecae7a9641`). It differs from the campaign
      fingerprint only in report code (items 15–16). The five rows shared with the frozen run
      reproduce its numbers exactly (graph metrics, world success, costs and CIs).
    - Report `campaign_discovery_challenge_corruption__20261221T131025Z`: all three checks
      **pass**, including `corruption_spans_graph_error` (lowest mean F1 0.00).
    - **H1 is supported once the graph-error range is covered:** ρ(F1, world success) = +0.36
      [+0.11, +0.59]. In the frozen run (discovered graphs only, F1 0.74–1.00) it was +0.12
      [−0.37, +0.53]. H1 was pre-declared for a design with corruption rows, so this run, not
      the frozen one, is its test; both are reported.
    - Missing edges cost world success, spurious edges do not: R3 − row = +0.19 [+0.03, +0.39]
      with every cross edge removed, +0.26 [+0.08, +0.45] for half missing + half spurious,
      +0.10 [−0.02, +0.23] for half missing, −0.01 [−0.03, 0.00] for all spurious (the fitter
      shrinks spurious parents).
    - H2 is unchanged (+0.02 [−0.04, +0.09], not supported).
22. **Monitoring and re-run reproducibility** (`scripts/campaign_monitor.py`; summary in
    `artifacts/campaign/monitoring/`, completion report `docs/campaign_completion_report.md`).
    - The monitor reads finished run directories without modifying them. `audit_run` gained
      `write=False` for this, so the traceability audit replays every certificate without
      adding files to campaign runs.
    - **Re-run:** `campaign_core` task `regime_test_000` × TCN was re-run from its resolved
      config on the interactive node, regenerating the world and retraining the classifier.
      All 5,300 records match the original on proposal and replay hashes, world and classifier
      outcomes and status; the dataset hash and classifier test accuracy are identical. Kept in
      `artifacts/campaign/monitoring/rerun/`.
    - NativeGuide raised `method_error` on 45 units, all in the robustness `perturb` condition:
      the perturbed factual was already classified as the target, and the library raises
      instead of abstaining. These count as failures in ITT metrics, as for any method error.
    - The study and robustness reports select an explainer's primary reading per record, so
      `NoActionAbstain` (which has both a `native` and a `first_change_atomic` record per unit)
      is counted under both. Its outcomes are all zero and it is never ranked, so no reported
      number changes; the monitor counts it once.

## Week 11 — 2026-12-21 (analysis: paper tables, figures and results manifest)

1. **Paper outputs come only from frozen reports.** `scripts/make_paper_figures.py` (module
   `twist.reporting.paper`) reads the report JSONs pinned in `configs/paper.yaml`, all listed in
   `artifacts/campaign/checksums__20261221.sha256`, and recomputes no statistic. It writes
   `paper/tables/`, `paper/figures/` (PDF and PNG) and `paper/results_manifest.csv`, which maps
   every table and figure to its claim, source files (with SHA-256), campaign config hash and the
   generator's git commit. `paper/` is ignored by git except the scaffold and the manifest, so
   the outputs are regenerated from the committed script.
2. **Tables** (plan §Week 11, task 1): Table 1 design; Table 2 main outcomes (core); Table 3
   mechanism access and robustness; Table 4 traceability and reproducibility; appendix tables A1
   (no-declaration ablation) and A2 (discovery and graph corruption).
   - Table 3 departs from the plan's columns (R0 / R4 / R5 world success per method): each
     method has a single access regime, so the access comparison runs across rows and in
     Figure 3; the shift columns come from the robustness study.
   - Table 4 reports, per method, the share of certificates passing each audit check group
     (all, replay and hashes, constraint log), the re-run result and whether the method reports
     a success probability (with its calibration gap where the robustness study measured it).
3. **Figures** (task 2), one per planned figure: A → B → C flow; world success against action
   cost and edited timesteps, with each trajectory explainer's full-schedule reading linked to its
   first-slice point; mechanism-access curve; robustness heatmap; case study; tolerance
   sensitivity; graph error against world success.
   - Every figure shows dimensions separately; none aggregates them into a score.
   - Colour encodes only the method kind (trajectory explainer, action method, control), using
     the first slots of a validated colour-blind-safe palette; method identity is carried by
     axis or direct labels. The tolerance figure uses eight line colours in the palette's fixed
     order and names the methods whose lines coincide.
   - Case study: the first unit of `spring_test_001` × GRU (a threshold label on a position
     channel) where NUN flips the classifier but its first edited slice misses the world target
     and the R4-lasso action reaches it. The rule is in `configs/paper.yaml`. A first candidate
     (`linear_test_000`) was dropped because its noise-dominated trajectories were unreadable.
4. **Report-time ablations** (task 3; plan §Week 10, "ablations requiring only report-time
   computation"). `scripts/report_time_ablations.py` streams the 200 core runs one at a time (about
   1 GB) and writes
   `artifacts/campaign/campaign_core/report/campaign_core__20261221T151421Z__report_time_ablations.{md,json}`.
   It recomputes no replay. It reads the CF-faith fields already in the records, and each world's
   public card for the label type.
   - **Hard vs soft first-slice CF-faith:** they rank methods differently (Kendall τ 0.28). Soft
     faith with σ = 1 compresses all non-control methods into 0.64–0.92. Hard CF-faith stays the
     diagnostic for single-slice actions only.
   - **Label site:** compared only within threshold labels (22 terminal, 21 interior worlds). A
     first version compared terminal against every interior label and so mixed label type with
     site; it was stopped and replaced before any result was used.
5. **Post hoc: flip candidates already at the world target.** `select_factuals` picks units with
   h(x) ≠ y*. In the core study, 16% [13%, 20%] of them already have ℓ*(x) = y*, so an action that
   leaves the world label alone counts as a world success.
   - Nothing in the frozen reports changes. Table 2 and Figure 1 carry a note, and Appendix I.6
     reports ITT world success among the candidates that need a change.
   - Every conclusion holds; the model–world gap widens. Trajectory explainers fall to 0.03–0.38;
     action methods are at 0.54–0.61.
   - Recommendation for the next protocol version: select flip candidates with h(x) ≠ y* *and*
     ℓ*(x) ≠ y*, or report both populations. Recorded in `known_failure_modes.md` §1.1.
6. **Post hoc: weak classifiers.** 37 of 200 core classifiers have test accuracy < 0.6, in 23
   worlds (8 linear, 8 regime, 4 statespace, 3 nonlinear). They stay in the headline: explaining
   a weak classifier is a legitimate use case.
   - Appendix I.6 re-estimates on the 158 runs with accuracy ≥ 0.7. A is unchanged; the action
     methods' ITT is 0.62–0.69.
   - The cause is not analysed.
7. **Exact environment.** `requirements-campaign.lock.txt` freezes the `.venv` used by the
   campaign: `uv pip freeze` without the editable package line. These packages were installed
   on 2026-10-05/07 and were unchanged through the campaign.
   - `pyproject.toml` keeps its ranges for development.
   - The repository has no LICENSE file yet, although `pyproject.toml` declares MIT. This is open
     for Week 12.
8. **Where the appendices live.** The hand-written appendix prose (A–K) is versioned in
   `docs/appendix/`, because `paper/` is git-ignored. Its data tables are generated into
   `paper/appendix/` by the paper builder and listed in `paper/results_manifest.csv`.
   - Hidden test and challenge worlds appear in appendices only as aggregates: no per-world
     parameters, seeds or mechanisms.
9. **Documentation** (task 4).
   - New: evaluation API guide, known failure modes, and limitations and ethics.
   - Updated: benchmark card (campaign composition, reference results, maintenance), dataset card
     (`twist_v1` and `twist_energy_v1` release, campaign use, distribution), action schema guide
     (status and links) and reproducibility guide (lock file, campaign and paper reproduction,
     checksums).
   - Regenerated: the compatibility matrix, unchanged.
   - The API guide's example explainer was run end to end on the toy world and passes
     `twist audit`. Its first version failed the audit for a missing `selection_objective`, so the
     guide now states that the field is required.

## Week 12 — 2026-12-21 (reproducibility audit, release, claim audit)

1. **Clean-room reproduction** (task 1; [`reproducibility_audit.md`](reproducibility_audit.md)).
   - Setup: a fresh clone of `ce5eebd` with an empty package cache, installed from
     `requirements-campaign.lock.txt`.
   - Results:
     - all 267 tests pass;
     - `spring_dev_000` regenerates bit for bit;
     - the minimal benchmark (one world, the campaign GRU, NUN and R4 lasso) runs and its audit
       passes;
     - all 12 paper tables rebuild byte-identically and all 7 figures pixel-identically;
     - a full re-run of the Figure 5 case-study task matches all 5,300 records.
   - This adds a clean-install, different-CPU-model check to the Week 10 re-run.
2. **Container recipes pinned to the lock file.** `Dockerfile` and `apptainer.def` installed only
   the `dev` extra, with unpinned versions, and so lacked cfts and tigramite. Both now install the
   lock file (with `git` for the pinned cfts commit) and the package with `--no-deps`, on
   `python:3.11.15-slim`.
   - Neither can be built on Snellius interactive nodes: no suid Apptainer and no unprivileged
     user namespaces. The recipes stay untested (open).
3. **Licence.** MIT, "Copyright (c) 2026 The TWIST authors", chosen by the authors for anonymous
   review; names go in at camera-ready.
4. **Release artifact** (task 2). `scripts/build_release.py` builds an anonymized tarball from a
   commit.
   - Hidden worlds are redacted: the world block of resolved configs is reduced to id and family,
     and `world_seed` is removed from certificates and manifests. Hidden mechanisms, world
     directories and explanation arrays are left out.
   - `plan.md` is left out: it is internal planning that names the earlier submission.
   - Two scans fail the build if anything leaks:
     - hidden world seeds (read locally, never printed);
     - a local deny-list kept outside the repository.
   - The first trial failed the scan on absolute scratch paths recorded by the Week 10 re-run;
     the bundler now rewrites recorded outside output directories.
   - Per-run `records.json` (≈ 28 GB) are opt-in.
   - Trial bundle: 73 MB, 22,377 files. From the bundle alone, all tables and six figures rebuild
     identically. Figure 5 needs a hidden world, so the builder keeps the shipped figure and
     notes it in the manifest.
   - Table 4 falls back to certificates when records are absent.
5. **Claim audit** (task 3; [`claim_evidence_matrix.md`](claim_evidence_matrix.md)). 36 claims
   classified by type.
   - Five generated claim texts were corrected or softened in `twist.reporting.paper`:
     - Figure 7 said world success "falls with" graph F1; it rises;
     - Table A2 generalised "no detectable cost of not knowing the graph" from the 10 challenge
       worlds, although the core study shows +0.042 [+0.016, +0.069];
     - Table 3 said "action methods are brittle" from one method;
     - Table 3 and Figure 4 said "every method loses" under the decision-threshold shift without
       a paired CI;
     - Figure 6 said the R4-lasso D "halves" instead of giving the values.
   - No numbers changed.
6. **Internal red-team review** (task 4; [`red_team_review.md`](red_team_review.md)). Two
   objections stand and must be stated in the paper:
   - The action-versus-trajectory comparison is confounded with information access; only the
     no-declaration ablation compares output types at equal information.
   - The action methods' advantage disappears in regime worlds (0.22–0.28 against NativeGuide's
     0.24), where the action space is undeclared.
   - The review is internal; an external one is still needed.
7. **Manuscript.** There is no LaTeX source in the repository. A new abstract and introduction are
   drafted in [`manuscript/abstract_introduction.md`](manuscript/abstract_introduction.md), with
   every claim tagged to its matrix row, for the authors to integrate.
8. **Protocol.** v1.3 is the final protocol of this release, unchanged since the campaign. Changes
   proposed for the next version are listed in `evaluation_protocol.md`; none is applied to a
   reported result.
