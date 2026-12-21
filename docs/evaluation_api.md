# Evaluation API guide

This guide shows how to evaluate a new counterfactual method with TWIST:
1. write an explainer;
2. register it;
3. run it against the frozen worlds;
4. read and audit the results.

The objects are defined in [`action_schema.md`](action_schema.md) and
[`evaluation_protocol.md`](evaluation_protocol.md). The example below was run end to end on the
toy world and passes `twist audit`.

## 1. The contract

An explainer subclasses `twist.explainers.base.Explainer` and implements one method:

```python
def explain(self, factuals, factual_ids, targets, ctx) -> list[Explanation]: ...
```

**Inputs.**
- `factuals`: an array of shape `(n, T, k)` in raw world units.
- `factual_ids` and `targets`: one id and one target class per unit.
- `ctx`, an `ExplainerContext`, which holds exactly what the method's regime allows:

| field | available from | content |
|---|---|---|
| `classifier` | R0 | `predict`, logits; standardizes internally |
| `budget`, `variable_names` | R0 | per-unit limits; channel names |
| `train_x`, `train_y` | R1 | reference trajectories and labels (≤ 500, subsampled with the explainer seed) |
| `graph`, `outcome_channels` | R2 | true causal graph `graph[i, j, ℓ−1]` (`X^j_{t−ℓ} → X^i_t`) |
| `mechanism`, `mechanism_label` | R3 / R4 | estimated mechanism (fitted by the runner from `mechanism:` in the config) |
| `world` | R5 | the oracle world (mechanism, abduction, replay) |
| `actionable`, `constraints` | R6 | mutability, bounds, feasibility constraints |

`build_context` (`twist.explainers.mechanism_access.regimes`) fills the context, so a method
never receives what its regime excludes. Declare the lowest regime the method needs in
`min_regime`. Queries to `ctx.classifier` count against the per-unit budget (campaign: 200,000
queries and 120 s per unit).

**Output.** Return one `Explanation` per unit, in order, with these fields:
- `proposed_trajectory`: the proposal $\hat{x}$, shape `(T, k)`, or `None`.
- `action`: an `ActionPlan(native=True, …)` if the method declares an action, otherwise `None`.
  Trajectory-only methods are then read by the registered adapters.
- `status`: `ok`, `no_target_flip`, `abstain`, `budget_exceeded`, `timeout`, `method_error`, … .
  Never drop a unit.
- `selection_objective`: why this explanation was chosen. The audit requires it, and fails the
  certificate without it.
- `mechanism`, `mechanism_access_regime`, `explainer_seed`, `uncertainty` (optional; for example
  `{"p_target_model": 0.8}` to report a success probability, which the robustness study
  calibrates).

Class attributes describe the method in the compatibility matrix:
- `native_actions`, `stochastic`, `uses_reference_data`, `uses_gradients`;
- `exact_world_only`: the method abducts from observations, so it is skipped on partially observed
  worlds;
- `is_control`: controls are reported, never ranked.

## 2. A minimal action-native method

```python
from twist.actions.observed_variable import PointIntervention
from twist.actions.schemas import ActionPlan
from twist.evaluation.result_schema import Explanation, ExplanationStatus
from twist.explainers.base import Explainer
from twist.replay.pearl_replay import replay_pearl


class NudgeLabelChannel(Explainer):
    """Toy action-native method: one do() on channel 0 at 3T/4, pushed towards the target."""

    name = "NudgeLabelChannel"
    native_actions = True
    min_regime = "R5"  # plans with the oracle world (ctx.world)

    def explain(self, factuals, factual_ids, targets, ctx):
        out = []
        T = factuals.shape[1]
        t = 3 * T // 4
        for x, fid, y in zip(factuals, factual_ids, targets, strict=True):
            step = float(self.params.get("size", 1.0)) * (1 if y == 1 else -1)
            action = PointIntervention(t=t, targets=[0], values=[float(x[t, 0]) + step])
            plan = ActionPlan(action=action, native=True, semantics="native_point_pearl")
            proposal = replay_pearl(x, plan, ctx.world)  # what the method claims will happen
            ok = int(ctx.classifier.predict(proposal[None])[0]) == int(y)
            out.append(
                Explanation(
                    self.name, fid, int(y), proposed_trajectory=proposal, action=plan,
                    declares_actions=True, mechanism="oracle",
                    mechanism_access_regime=ctx.regime, explainer_seed=self.seed,
                    selection_objective={"rule": "do(x0 += size) at 3T/4", "size": step},
                    status=ExplanationStatus.OK if ok else ExplanationStatus.NO_TARGET_FLIP,
                )
            )
        return out
```

Other action forms are documented in [`action_schema.md`](action_schema.md):
- `IntervalIntervention` and `ParametricPulse` (`twist.actions.interval`);
- `ScheduleIntervention` (`twist.actions.observed_variable`);
- `HighLevelControl` (`twist.actions.domain_actions`).

A method below R5 has no `ctx.world`. It must produce its proposal with its own model (the R3/R4
methods use `ctx.mechanism`), and the benchmark's replay then shows whether that model was right.

## 3. Register and run

**Register** the class in `EXPLAINERS` (`twist/explainers/registry.py`). Do this in the module
for CLI runs, since multi-world runs start worker processes. For a single run from Python, the
example sets the entry directly:

```python
from twist.explainers.registry import EXPLAINERS
EXPLAINERS[NudgeLabelChannel.name] = NudgeLabelChannel
```

**One world, from Python:**

```python
from twist.config import load_experiment
from twist.evaluation.paired_runner import run_paired_experiment

cfg = load_experiment("experiments/toy.yaml").model_copy(update={
    "name": "my_method_toy", "n_factuals": 10,
    "explainers": [{"name": "NudgeLabelChannel", "regime": "R5", "params": {"size": 1.0}},
                   {"name": "WachterReference", "regime": "R0", "params": {"steps": 100}}],
})
run_dir = run_paired_experiment(type(cfg).model_validate(cfg.model_dump()))
```

**One world, from the CLI:** add an entry to an experiment config and run `twist run`:

```yaml
explainers:
  - {name: NudgeLabelChannel, regime: R5, seed: 501, params: {size: 1.0}}
```

```bash
twist run --config experiments/my_method.yaml
```

**The benchmark.** Copy `configs/experiments/campaign_core.yaml`, replace the `explainers` list
with your method plus the reference rows you want to compare against, give it a new `name`, and
run `twist study --config <copy> --jobs <n>`. Do not edit the frozen campaign configs.

- The test worlds are hidden and need `allow_hidden: true` and the suite secret. Without them,
  develop on the visible dev and val worlds (for example `linear_dev_000` or `spring_val_003` in
  `artifacts/suites/twist_v1`).
- Paired comparisons need the same `n_factuals`, target, classifiers and suite as the rows you
  compare with.
- A study reuses a finished task only if its config hash and code fingerprint match.

## 4. Outputs

Each run writes `artifacts/evaluations/<name>__<UTC>__<config_hash8>/` (or the configured
`output_dir`) containing:

| file | content |
|---|---|
| `config.resolved.json` | the fully resolved config (its hash names the run) |
| `records.json` | one row per explanation × reading: A/B/C inputs, `E_replay`, CF-faith, `D`, feasibility, costs, timing, status, attribution, provenance |
| `summary.json`, `summary.md` | per method × reading: V, faith, D, E_replay, A, B, C, Δ, feasibility, label distance, denominators |
| `certificates/*.json`, `*.md` | auditable explanation certificates (action, hashes, outcomes, constraint log, objective) |
| `run_info.json` | classifier metrics, mechanism quality (R3/R4), skipped methods with reasons, code fingerprint |

Proposals and replays are stored as arrays in `<output_dir>/explanations/<run>/` and hashed in
the records. `<output_dir>/manifest.jsonl` gets one `RunManifest` line per explainer × reading.
`twist audit` adds `audit.json` and `audit.md` to the run directory.

**Audit** a run:

```bash
twist audit <run_dir>
```

For each certificate the audit replays the serialized action, checks the hashes, outcomes,
constraint log and objective, and writes `audit.json`.

**Compare** methods only through paired differences on shared units, using the `twist study`
report or `twist.evaluation.statistical_analysis.paired_difference`. Never compare unpaired point
estimates.

## 5. Reporting checklist for a new method

- Report A, B, C, ITT world success, `E_replay`, feasibility, safe-world success, `D`, action
  size and the denominators (scorable, abstentions, invalid actions), each with its CI. Do not
  report a single score.
- For a trajectory-only method, report both readings (`first_change_atomic`,
  `full_changed_schedule`). Describe the result as "not certified under the registered reading",
  not as a failure of the method's own semantics.
- State the regime the method ran under and what it was given.
- Give the share of flip candidates already at the world target (post hoc check,
  `scripts/report_time_ablations.py`) and world success among the rest
  ([`known_failure_modes.md`](known_failure_modes.md)).
- Include the `twist audit` result.
