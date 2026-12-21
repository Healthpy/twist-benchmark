# Paper appendices (Week 11)

The hand-written appendix sources live here, versioned with the code. Their data tables are
generated from the frozen campaign reports by `python scripts/make_paper_figures.py` into
`paper/appendix/`, and every generated table is listed with its claim and source hashes in
`paper/results_manifest.csv`.

| | appendix | generated tables |
|---|---|---|
| A | [Action formalism](A_action_formalism.md) | – |
| B | [Replay derivations](B_replay_derivations.md) | – |
| C | [Generator cards](C_generator_cards.md) | `artifacts/suites/twist_v1/DATASET_CARD.md` |
| D | [Classifier details](D_classifiers.md) | `tableD_classifiers.md` |
| E | [Explainer configurations](E_explainer_configs.md) | `tableE_explainers.md` |
| F | [Metric definitions](F_metrics.md) | – (full spec: [`../metric_specification.md`](../metric_specification.md)) |
| G | [Statistical analysis](G_statistics.md) | – |
| H | [Failure taxonomy](H_failure_taxonomy.md) | `tableH_failures.md` |
| I | [Full ablation results](I_ablations.md) | `tableI_ablations.md`, `tableI_report_time.md`, `../tables/tableA1_no_declaration.md`, `../tables/tableA2_discovery.md` |
| J | [Reproducibility checklist](J_reproducibility_checklist.md) | – |
| K | [Computational resources](K_compute.md) | `tableK_compute.md` |

Analyses added after the results were seen are marked *post hoc* wherever they appear (G.7).
