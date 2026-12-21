# Claim–evidence matrix (Week 12)

This matrix lists every claim the paper, the benchmark card and the appendices may make, and checks
each against the evidence its type requires (plan §Week 12, task 3). Each claim is classified by
type, which sets the evidence it needs:

| claim type | required evidence |
|---|---|
| exact synthetic-world | oracle replay result |
| cross-world performance | hierarchical CI across worlds |
| robustness | predefined shift experiment |
| actionability | explicit constraints and feasibility metrics |
| real-world relevance | semi-synthetic bridge and cautious limitations |
| human utility | user or expert study |

**Status:**
- **supported**: the evidence meets the requirement as stated;
- **softened**: the wording was narrowed to what the evidence supports (the change is given);
- **post hoc**: supported, but the analysis was chosen after seeing results and must be labelled
  so;
- **not claimed**: the evidence would be needed and does not exist.

All numbers are means with 95% CIs from the hierarchical bootstrap unless noted. The "Paper" item
names the table or figure in `paper/` whose machine-readable source is listed in
`paper/results_manifest.csv`.

## 1. Exact synthetic-world claims

| # | claim | evidence | paper | status |
|---|---|---|---|---|
| E1 | In additive-noise, fully observed worlds, abduction recovers the innovations exactly, and replaying the empty action reproduces the factual | `tests/test_replay/test_replay.py` (`test_abduction_recovers_true_innovations`, `test_empty_action_replays_factual_exactly`, tolerance 1e-10); proof in Appendix B | App. B | supported |
| E2 | Replay of every declared or registered action is exact and reproducible from its serialized form | every certificate of the five studies re-replayed from its JSON by `twist audit` with 0 hash mismatches (8,636 core certificates) | Table 4 | supported |
| E3 | A trajectory explainer's first edited slice, imposed as an action, rarely regenerates its proposal | B = 0.05–0.54 against A ≈ 1 (oracle replay per unit); `replay_mismatch` is 32–79% of candidates | Table 2, Fig. 1, App. H | supported |
| E4 | Structural controls behave as pre-declared (positive controls pass, negative controls fail a relevant criterion) | core report checks `positive_controls_pass` and `negative_controls_fail_a_relevant_criterion` | Table 2 (‡ rows), App. E | supported |
| E5 | Case study: NUN flips the classifier, but its first slice misses the world target, while the R4-lasso action reaches it | one unit, `spring_test_001/test/2`, chosen by the rule in `configs/paper.yaml` (decision log Week 11, item 3) | Fig. 5 | supported as an illustration only, never as evidence of frequency |

## 2. Cross-world performance claims

| # | claim | evidence | paper | status |
|---|---|---|---|---|
| X1 | Trajectory explainers flip the classifier (A 0.96–1.00) but reach the world target in 0.18–0.50 of scorable units | 100 test worlds × 2 classifiers, hierarchical CIs | Table 2, Fig. 1 | supported. C includes the 16% of candidates already at target (P1) |
| X2 | The model–world gap replicates: Δtotal > 0 in 100/100 worlds, across all five families | core check `draft_finding_replicated_across_worlds` | Fig. 1 | supported |
| X3 | Action recourse with a fitted or discovered mechanism (R3/R4) reaches ITT world success 0.58–0.64; paired advantage over trajectory explainers +0.13 to +0.51 (all 24 pairs, CIs above 0) | 45 paired comparisons on shared units | Table 2, Fig. 3 | supported |
| X4 | The exact mechanism adds little over a fitted one: R5 − R4 lasso +0.04 [0.02, 0.08] | paired, 80 observed-state worlds | Fig. 3, App. I.1 | supported |
| X5 | Knowing the true graph helps against PCMCI (+0.04 [0.02, 0.07]) but not against a Lasso-selected graph (−0.02 [−0.04, +0.00]) | paired, core | App. I.1 | supported |
| X6 | On assumption-breaking challenge worlds, the true graph shows no detectable advantage over PCMCI (H2 not supported, +0.018 [−0.042, +0.093]) | discovery study, 10 worlds × GRU | Table A2 | **softened**: the claim "not knowing the graph has no detectable cost" was restricted to the challenge worlds, and the opposite core result is now stated beside it |
| X7 | World success rises with graph F1 (H1, ρ = +0.36 [+0.11, +0.59]); missing edges cost world success, spurious edges do not | discovery + supplementary corruption run (added after the frozen run; decision log Week 10, item 21) | Fig. 7, Table A2 | supported. **Corrected**: the Figure 7 claim said "falls with graph F1" |
| X8 | Dense rewrites look strong only by imposing ≈ 100 timesteps: the full-schedule reading raises C (e.g. COMTE 0.19 → 0.88) against 3 timesteps for action methods | core full-schedule table | Fig. 2 | supported |
| X9 | Without its declaration, an action method's proposal loses 0.21–0.26 ITT under the first-slice reading | ablation A1, paired, all CIs above 0 | Table A1, App. I.7 | supported |
| X10 | Failure modes differ by method kind: trajectory explainers fail by replay mismatch; action methods by invalid actions (12–15%) and outcome disagreement (14–19%) | outcome attribution over all candidates | App. H | supported |
| X11 | Hard and soft first-slice CF-faith rank methods differently (Kendall τ 0.28); soft faith compresses methods into 0.64–0.92 | report-time ablation, core | App. I.6 | supported (planned report-time ablation) |
| X12 | Terminal vs interior label site: no difference for action methods; dense trajectory explainers lower with terminal labels; NativeGuide higher | threshold-label worlds only, 22 vs 21 different worlds, world-blocked bootstrap (unpaired) | App. I.6 | **softened**: exploratory. The population was narrowed to threshold labels after a first version mixed label type with site (decision log Week 11, item 4). Not a headline claim |
| X13 | Classifiers vary: spring ≈ 0.95 accuracy; 37 of 200 below 0.6 | classifier reports | App. D | supported |

## 3. Robustness claims

| # | claim | evidence | paper | status |
|---|---|---|---|---|
| R1 | The fitted-mechanism action method is brittle under a 25% mechanism-coefficient shift (R4 lasso C 0.75 → 0.36; drop 0.39 [0.21, 0.58]); the oracle controls lose similarly | robustness study, shifts predefined in `campaign_robustness.yaml` | Table 3, Fig. 4 | **softened**: "action methods are brittle" was narrowed to the one action method in the study, with the controls named separately |
| R2 | Trajectory baselines show no significant mechanism-shift drop, from a low base | same | Table 3 | supported |
| R3 | Every method's point estimate is lower under the decision-threshold shift | same; no paired CI is computed for this shift | Table 3, Fig. 4 | **softened**: "every method loses" was replaced by the point-estimate statement |
| R4 | Tolerance choices do not drive conclusions: the `D` ranking is stable for τ ∈ [1e-5, 1e-1] (Kendall τ ≥ 0.94) | robustness tolerance sweep | Fig. 6, App. I.4 | supported. **Corrected**: the R4-lasso `D` values (19 → 12 → 8) are now stated exactly |
| R5 | Reported success probabilities are miscalibrated by 0.15–0.20 | robustness calibration | App. I.5 | supported (3 methods report a probability) |

## 4. Actionability claims

| # | claim | evidence | paper | status |
|---|---|---|---|---|
| A1 | A feasibility check without replay overstates recourse: it accepts 76–97% of trajectory-explainer actions, of which 12–36% are safe-world successes | configured constraint: amplitude bound \|a\| ≤ 3 (explicit in the frozen config); feasibility and safe-world success per method | App. I.3, Table 2 | supported, with the caveat that the only constraint is weak (stated in known failure modes 2.5) |
| A2 | Methods below R6 lose 12–15% of candidates to invalid actions on non-actionable channels | validation records; 12 regime worlds with a non-actionable driver | App. H.3 | supported |
| A3 | Declared action + constraints + world-objective planning (R6) reaches 0.88 world success | core | App. I.2 | **softened**: confounded. It bounds the combined effect and is not a constraints ablation (stated in I.2) |

## 5. Real-world relevance claims

| # | claim | evidence | paper | status |
|---|---|---|---|---|
| W1 | In semi-synthetic energy worlds, domain constraints change acceptability: 99% of the constraint-blind dispatch's generically acceptable explanations violate a domain constraint; constraint-aware planning raises domain acceptability (HE1 +0.05 [0.02, 0.08]); an editable set-point overstates achievable recourse (HE2 +0.54 [0.34, 0.72]) | bridge study, 5 hidden energy worlds; limitations in `energy_domain.md` and `limitations_and_ethics.md` | App. I.9 | supported, **but only as a statement about the simulator**. The domain-expert review is pending. No claim about real grids |
| W2 | TWIST results transfer to real systems | none | – | **not claimed** |

## 6. Human utility

| # | claim | evidence | status |
|---|---|---|---|
| H1 | Explanations that pass TWIST are more useful or understandable to people | no user or expert study | **not claimed**; stated as out of scope in the benchmark card |

## 7. Traceability and reproducibility claims

| # | claim | evidence | paper | status |
|---|---|---|---|---|
| T1 | Every certificate re-audits (replay, hashes, outcomes, constraint log) | campaign monitor: all studies, 0 failures | Table 4 | supported |
| T2 | A re-run of a core task from its resolved config is identical (5,300 records) | `artifacts/campaign/monitoring/rerun/` | Table 4 | supported |
| T3 | A clean environment (fresh clone and lock-file install) reruns the minimal benchmark and reproduces a campaign task and the paper tables and figures | `docs/reproducibility_audit.md` | – | see the audit report |
| T4 | Every paper table and figure traces to a frozen source file (SHA-256), config hash and commit | `paper/results_manifest.csv`; `artifacts/campaign/checksums__20261221.sha256` | all | supported |

## 8. Post hoc analyses (must be labelled in the paper)

| # | claim | evidence | status |
|---|---|---|---|
| P1 | 16% [13%, 20%] of flip candidates already meet the world target. Among those that need a change, world success is 0.03–0.38 for trajectory explainers and 0.54–0.61 for action methods | report-time script; App. I.6 | post hoc; noted in the Table 2 and Figure 1 captions |
| P2 | Restricting to classifiers with accuracy ≥ 0.7 (158 runs) leaves A unchanged and puts action methods' ITT at 0.62–0.69 | App. I.6 | post hoc |
| P3 | Graph-corruption rows that cover the graph-error range | supplementary run after the frozen discovery run | post hoc extension, reported as supplementary |

**No main claim depends on an undocumented post hoc choice:**
- the case-study rule is in `configs/paper.yaml`;
- the dropped first candidate is in the decision log;
- the label-site restriction and the post hoc checks are in decision log Week 11, items 4–6;
- the corruption run is in decision log Week 10, item 21.

## 9. Claims corrected in this audit

The claim texts are generated by `src/twist/reporting/paper.py` into `results_manifest.csv`:

| item | before | after |
|---|---|---|
| Figure 7 | world success "falls with" graph F1 | rises with graph F1 |
| Table A2 | "not knowing the graph has no detectable cost" | restricted to the 10 challenge worlds; the core result (+0.042) stated alongside |
| Table 3 | "action methods are brittle" | the fitted-mechanism action method is brittle; the oracle controls lose similarly |
| Table 3, Figure 4 | "every method loses under the decision-threshold shift" | every method's point estimate is lower (no paired CI) |
| Figure 6 | "the action method's D halves" | D falls from 19 to 12 (τ = 1e-2) and 8 (τ = 0.1) |
