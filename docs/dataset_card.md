# Dataset card — TWIST synthetic worlds

Every built suite also gets a generated, suite-specific card (`<suite>/DATASET_CARD.md`) with exact
counts, factor distributions per split, replay exactness and the hidden-seed disclosure. This page
describes what is common to all suites.

## Composition

Five world families (details in [`world_families.md`](world_families.md)):

| Family | Mechanism | Exact abduction from observations |
|---|---|---|
| `linear` | stable sparse VAR(L) | yes |
| `nonlinear` | per-node masked MLP with decay | yes |
| `spring` | coupled springs (positions + velocities), optional damping and tether | yes |
| `regime` | two linear regimes switched by the observed state or an observed exogenous driver | yes |
| `statespace` | any of the above as a latent state, observed through noise, saturation, hidden channels, missingness or irregular sampling | no — oracle replay from stored exogenous |

The draft's three reported families (LinearSCM-T, NlinearSCM-T, SpringSCM-T) are reproduced
exactly by `configs/worlds/{linear,nonlinear,spring}_draft.yaml`.

## Per-world contents

- `data.npz`: observations `x` `(N, T, k)`, world labels `y` (labels of the *true state*),
  `n_train`, innovations `eps`. Partially observed worlds also store the state and sensor exogenous
  variables (`exo_state`, `exo_obs_noise`, `exo_obs_mask`).
- `world_card.json` / `WORLD_CARD.md`: mechanism summary, label, designated structure (route
  source, distractor, latent confounder, regime driver), action space, observation model, replay
  disclosure, integrity results. Redacted for hidden worlds.
- `mechanism.npz`, `world_config.json` (generator family, factors, seed) and `integrity.json`
  live in the public directory for dev/val worlds and under `hidden/` for test/challenge worlds.

## Splits and visibility

dev and val worlds are visible. test and challenge mechanisms are hidden until final evaluation.
Challenge worlds come from an out-of-pool factor set (longer lags, oscillatory dynamics,
heteroscedastic/correlated noise, partial and nonlinear observation, missingness, irregular
sampling, latent confounding). Within each world, units are split into train (default 80%) and
test.

## Generation and quality control

Worlds are generated from named factor levels with seeds derived from the suite seed (or from a
secret for hidden splits). Every accepted world passes `check_world` (stability, graph, action
space, label balance, causal route by graph and by intervention, distractor, replay, disclosure).
It also differs by ≥ 5% in mechanism from every other world of its family. Rejected candidates
are recorded.

## Assumptions disclosure

Exact unit-level replay from observations requires the recorded mechanism to be the
data-generating SCM, positive lags, no unmeasured confounding, and innovations that are additive
(or scale-additive with a known scale) and unchanged by the action. Partially observed worlds break
identifiability from `x` on purpose. The benchmark's oracle still replays them exactly from the
stored exogenous variables, but methods that abduct from `x` alone cannot.

## Claim boundary

These worlds define causal truth by construction. They are evaluation oracles, not models of any
real domain. A result on them supports claims about synthetic-world certification only.

## Release `twist_v1` (Week 10 campaign)

| | `twist_v1` | `twist_energy_v1` |
|---|---|---|
| created | 2026-12-08, suite seed 2026 | 2026-10-13, suite seed 2109 |
| worlds | 250: 50 per family; dev 10, val 10, test 20, challenge 10 | 10 energy worlds: dev 5, test 5 |
| units per world | 5,000 (4,000 train / 1,000 held out), T = 100, k = 10 | 1,500, T = 50, k = 8 |
| hidden splits | test, challenge; seeds derive from a **secret** (SHA-256 `cfb87df5…`, decision log Week 10) | test; seeds derive from the **public** seed, so hiding them is a no-peeking convention, not protection |
| exact abduction | 200 worlds; 50 partially observed (`statespace`) | all 10 |
| integrity | all 250 accepted worlds pass; 9 candidates rejected (6 `causal_route_effect`, 3 `too_similar`) | all pass |
| generated card | `artifacts/suites/twist_v1/DATASET_CARD.md`, `integrity_report.md` | `artifacts/suites/twist_energy_v1/DATASET_CARD.md` |

**Use in the campaign:**
- core study: all 100 test worlds;
- robustness study: 20 test worlds (4 per family);
- discovery study: 10 challenge worlds (2 per family);
- energy bridge: the 5 energy test worlds.

Dev and val worlds were used for development, the Week 8 pilot (on a separate pilot suite) and
validity checks. Hidden worlds open only with `allow_hidden: true`, which only the campaign
configs set. Factor composition per split: Appendix C.5.

**Label balance.** Every world's label threshold is the population median, so P(y = 1) is close
to 0.5. The integrity check requires it to lie in [0.2, 0.8].

**Classifier difficulty varies.** The campaign's GRU and TCN reach 0.95 test accuracy on spring
worlds, but 37 of the 200 classifiers are below 0.6 (23 worlds, mostly linear and regime). This
is a property of the classifiers trained in the campaign, not of the data files, but it affects
how the worlds behave as an evaluation set ([`known_failure_modes.md`](known_failure_modes.md)).

## Distribution, licence and maintenance

- **What is distributed.**
  - Public release: the generator code, the suite configs, the dev and val worlds (data, mechanism
    and full cards), and the data plus redacted cards of the hidden worlds.
  - The suite secret and the hidden mechanisms stay with the benchmark maintainers.
- **Regeneration.** `twist build-suite --config suites/v1.yaml` rebuilds the dev and val worlds
  exactly. With the secret (`TWIST_SUITE_SECRET`) it also rebuilds the hidden splits.
- **Licences.** Code MIT. The OPSD weather and demand profiles of the energy bridge are CC-BY 4.0,
  shipped in `src/twist/data/energy/` and checked by SHA-256 on every load.
- **Personal data:** none. The synthetic worlds are simulated. The energy profiles are national
  and regional aggregates.
- **Versioning.** A new suite gets a new name. A hidden release that follows a disclosed one must
  use a new secret.
