# Week 10 experiment completion report

Status as of 2026-12-21. This report covers the plan's Week 10 deliverables: what ran, whether
it is complete and reproducible, and where every artifact is. The decision log (Week 10, items
1–22) records each decision; this report summarizes it. Results are summarized in §6 and
analysed in Week 11.

## 1. What ran

| campaign | config | SLURM job | elapsed | CPUs | ≈ SBU | expected tasks | finished | skipped by design | report |
|---|---|---|---|---|---|---|---|---|---|
| core study | `campaign_core.yaml` | 30392033 | 2 h 10 min | 64 | 139 | 200 | 200 | 0 | `campaign_core__20261208T182620Z` (+ A1: `__20261216T145702Z__a1_ablation`) |
| robustness | `campaign_robustness.yaml` | 30392035 | 46 min | 32 | 24 | 140 | 127 | 13 | `campaign_robustness__20261215T151320Z` (rebuilt) |
| discovery, challenge split | `campaign_discovery_challenge.yaml` | 30392036 | 25 min | 16 | 7 | 10 | 10 | 0 | `campaign_discovery_challenge__20261208T164059Z` |
| discovery + graph corruption (supplementary) | `campaign_discovery_challenge_corruption.yaml` | 30775040 | 30 min | 16 | 8 | 10 | 10 | 0 | `campaign_discovery_challenge_corruption__20261221T131025Z` |
| energy bridge | `campaign_bridge.yaml` | 30392037 | 15 min | 16 | 4 | 5 | 5 | 0 | `campaign_bridge__20261208T163139Z` |

- Configs are under `configs/experiments/`; outputs under `artifacts/campaign/<name>/` (runs in
  `evaluations/`, reports in `report/`, one `manifest.jsonl` per campaign).
- Campaign compute: ≈ 182 SBU, plus ≈ 22 SBU for the two `twist_v1` suite builds.
- Scale is the reduced scale the user chose (decision log item 5): all 100 test worlds (20 per
  family), 2 classifiers (GRU, TCN) instead of 3, 100 units per world, 3 explainer seeds for the
  stochastic methods.

## 2. Completeness

**No run is missing.** Every expected task either finished or was skipped for a logged,
by-design reason:

- **Robustness, 13 tasks:** the edge-deletion shift needs linear dynamics (8 tasks: nonlinear and
  regime worlds), and the threshold shift needs a threshold label (5 tasks).
- **Explainers skipped inside finished runs:** on the 20 statespace worlds the five methods that
  abduct from observations with the oracle mechanism (R5 `ActionRecourse`, `PearlSCMRecourse`,
  `OracleActionRecourse`, `FullScheduleOracle`, the mechanism-wrong edit) do not run: partially
  observed worlds have no exact abduction. R5 comparisons and the control checks therefore cover
  the 80 fully observed test worlds. The same applies to the statespace robustness runs.

The monitoring summary (§4) lists each skip with the reason the runner logged.

## 3. Freeze, provenance and integrity

- **Freeze:** `configs/campaign_freeze.json` (commit `f39f5d8`, code fingerprint
  `133f06ae7a0e20d3`) hashes the 4 campaign configs, the classifier configs they reference, the
  suite configs and the built suite manifests. `python scripts/freeze_campaign.py --check`
  reports **freeze intact**.
- **Every campaign run** carries the frozen code fingerprint `133f06ae7a0e20d3`. The
  supplementary corruption run used `9cfe26ecae7a9641` (commit `0882107`), which differs only in
  report code; its five rows shared with the frozen discovery run reproduce that run's numbers
  exactly.
- **Changes after the freeze** (all logged, none to a frozen file):
  1. robustness report fix for empty proposals, and `--report-only` for `twist robustness`
     (item 15);
  2. the A1 ablation table in the study report and `scripts/a1_ablation_report.py` (item 16);
  3. the supplementary corruption config (item 21);
  4. `audit_run(write=False)` and `scripts/campaign_monitor.py` (item 22).
- **Provenance:** every finished run has manifest entries, and every entry carries world,
  classifier, explainer and evaluation seeds, config and dataset hashes, git commit and run id
  (explainer seed is null only for deterministic explainers).
- **Traceability audit:** every certificate of every run was re-audited (fresh replay of the
  certified action from the stored world, data and classifier; array, dataset and mechanism
  hashes; world and classifier outcomes). See §4.
- **Checksums:** `artifacts/campaign/checksums__20261221.sha256` lists SHA-256 for all 43,276
  files of the five campaign output folders and the two suites the campaign used
  (`artifacts/suites/twist_v1`, `artifacts/suites/twist_energy_v1`). Its own SHA-256 is
  `a0ee6e007d78f220e67567636e56f4c6e56a98b1049e4357ff12250f8843927c`. Verify with
  `sha256sum -c artifacts/campaign/checksums__20261221.sha256`.

## 4. Monitoring

`scripts/campaign_monitor.py` produced the monitoring summary `artifacts/campaign/monitoring/campaign_monitoring__20261221T134232Z.md` (JSON alongside). It reads the run
directories without changing them and covers the plan's views: incomplete runs, failures by
method, runtime distribution, seed reproducibility, missing certificates, invalid-action and
empty-action rates, and denominator shifts.

| campaign | expected tasks | finished | skipped by design | missing | certificates written / expected | audit: certificates passed | unpaired runs | provenance gaps |
|---|---|---|---|---|---|---|---|---|
| `campaign_core` | 200 | 200 | 0 | 0 | 8636 / 8636 | 8636 / 8636 | 0 | 0 |
| `campaign_robustness` | 140 | 127 | 13 | 0 | 909 / 909 | 909 / 909 | 0 | 0 |
| `campaign_discovery_challenge` | 10 | 10 | 0 | 0 | 48 / 48 | 48 / 48 | 0 | 0 |
| `campaign_discovery_challenge_corruption` | 10 | 10 | 0 | 0 | 88 / 88 | 88 / 88 | 0 | 0 |
| `campaign_bridge` | 5 | 5 | 0 | 0 | 30 / 30 | 30 / 30 | 0 | 0 |

Findings:

- **No missing runs, no missing certificates, no audit failures, no provenance gaps, and no
  denominator shifts:** in every run, every method was scored on the same flip candidates, so all
  paired comparisons are on identical units.
- **Recorded method errors:** NativeGuide raised `method_error` on 45 units, all in the robustness
  `perturb` condition (the perturbed factual was already classified as the target and the
  library raises instead of abstaining). These are failures in ITT metrics. No other method
  recorded an error.
- **Invalid actions:** in the core study, up to 15% of a non-control method's units have an
  invalid action (COMTE 0.5%, WachterReference 6%, most methods 11–12%, R5 15%). In a sample of
  20 core runs, every invalid action was in a regime world, where the edit intervenes on the
  regime state `s_regime`, which cannot be acted on. This includes the R3–R5 action planners. By
  protocol only R6 methods receive the actionable set and bounds (`docs/mechanism_access.md`),
  so R3–R5 actions are declared without feasibility constraints, which is the ablation R5 vs R6.
  In the energy bridge, trajectory explainers' edits are 100% invalid (they touch weather and
  demand channels). Invalid actions count as failures in ITT metrics and are reported with every
  table.
- **No proposal:** LatentCF finds no counterfactual for 28–29% of units (`no_target_flip`);
  NoActionAbstain abstains by design.
- **Seed spread** of world success between explainer seeds is small: in the core study the median
  per-run SD is 0.005 (Wachter, LatentCF) and 0.021 (NativeGuide).
- **Runtime:** see the summary for per-run and per-explanation distributions. The slowest core
  run took 97 min (`nonlinear_test_003` × GRU), the median 19 min.

## 5. Reproducibility

- **Re-run of a core task.** `campaign_core` task `regime_test_000` × TCN was re-run from its
  resolved config, regenerating the world and retraining the classifier from the same seeds.
  All 5,300 records are identical to the original on proposal and replay hashes, world outcome,
  classifier decisions and status; the dataset hash and classifier test accuracy match. The
  re-run and its log are in `artifacts/campaign/monitoring/rerun/`.
- **Independent repeat of the discovery rows.** The supplementary corruption run repeated the
  five frozen discovery rows on the same units in a separate SLURM job, with identical results.
- **Seed metadata** is complete for every result (§3).

## 6. Results at a glance

Details and all CIs are in the decision log (items 17–21) and the reports.

- **Core study (100 worlds):** all four pre-declared checks pass. The model–world gap replicates
  in 100/100 worlds: trajectory explainers flip the classifier (A 0.96–1.00) but reach the world
  target in 18–50% of scorable units. Action recourse with a mechanism model reaches it in 0.58–0.64
  of all candidates (ITT), +0.37 to +0.43 over NUN on the same units. The discovered graph (R4
  lasso) costs nothing detectable against the true graph with the same fitter; the true mechanism
  adds 0.04–0.06. All 11 control conditions are met.
- **A1 ablation:** reading an action-native proposal as an undeclared trajectory costs 0.21–0.26
  world success (first-slice reading).
- **Robustness (20 worlds):** all three checks pass. Action methods are brittle under mechanism
  shifts (R4 lasso 0.75 → 0.36 under a 25% coefficient shift); trajectory baselines do not drop
  significantly, but start low.
- **Discovery (challenge split):** with graph corruption included, all checks pass and H1 is
  supported (ρ(F1, success) = +0.36 [+0.11, +0.59]); missing edges cost world success, spurious
  edges do not. H2 is not supported.
- **Energy bridge (5 hidden worlds):** all checks pass; HE1 and HE2 are supported.

## 7. Acceptance criteria (plan §Week 10)

| criterion | status |
|---|---|
| No main-paper result is based on an incomplete configuration | **met**: every expected task finished or was skipped by design (§2) |
| Every main result has world/classifier/explainer seed metadata | **met** (§3) |
| Every result has a valid denominator and abstention/failure count | **met**: every report table gives units, scorable counts and ITT rates; the monitoring summary lists status, invalid and no-proposal counts per method |
| All controls and all ablations have completed runs | **met for the controls and the kept ablations**, including graph corruption after the supplementary run. Three ablations were dropped for compute and are limitations (decision log item 6): graph-uncertainty ensembles for `p_robust`, different action tiers, uncertainty reporting on/off |

## 8. Deviations and known issues

- **Reduced scale:** 2 classifiers instead of the plan's minimum of 3 (user decision).
- **Graph corruption** was omitted from the frozen discovery config and run afterwards as a
  logged supplementary configuration (§1, item 21).
- **Robustness report** crashed in the campaign job on an empty proposal and was rebuilt from the
  stored runs after a report-code fix (item 15).
- **Core report with the A1 section** cannot be rebuilt on the interactive node (≈ 1M records);
  the A1 table was produced by a script from the same runs (item 16). A full rebuild needs a
  compute node.
- **NoActionAbstain** is counted under two readings in the study and robustness reports. Its
  outcomes are all zero and it is never ranked, so no reported number changes (item 22).
- **Statespace worlds** have no oracle-abduction rows (§2).

## 9. Open items

- **Storage backup:** the artifacts are on the project's GPFS home only. A copy to a second
  location (e.g. the Snellius archive or project space) needs a destination; the checksum file
  makes a copy verifiable.
- Week 11: analysis, paper figures and tables, documentation.
