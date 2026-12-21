# Appendix C — Generator cards

Code: `twist.worlds` (families), `twist.worlds.factors` (named factor levels), `twist.worlds.suite`
(suites and hidden splits), `twist.worlds.integrity` (acceptance). Family equations and the
integrity checks are also in [`../world_families.md`](../world_families.md). The suite-specific
card is generated with the suite (`artifacts/suites/twist_v1/DATASET_CARD.md`).

## C.1 The `twist_v1` suite

- **Size:** 250 worlds, 50 per family: dev 10, val 10, test 20, challenge 10.
- **Units:** each world has 5,000 units of length T = 100 with k = 10 observed channels. 80% of
  the units are for training and the rest form the held-out split.
- **Seeds:** the suite seed is 2026. Test and challenge seeds derive from a secret held outside the
  repository (SHA-256 of the secret: `cfb87df5…`, decision log Week 10, item 9).
- **Hidden material:** for hidden worlds, the mechanism, roles, config, seed and full card load only
  with `allow_hidden=True`. Their public directory holds the data and a redacted card (family,
  label rule, variable names, assumptions).

To keep the test and challenge worlds usable as a held-out benchmark, this appendix gives only the
generator and aggregate counts, not per-world parameters.

## C.2 Families

| family | state equation | exact abduction from `x` | factors |
|---|---|---|---|
| `linear` | sparse VAR(L): $x_t=\sum_{\ell}A_\ell x_{t-\ell}+s\,\eta_t$, spectral radius capped | yes | lag, density, strength, stability, noise, label |
| `nonlinear` | $x^i_t=d_i x^i_{t-1}+g\tanh(\mathrm{MLP}_i(\text{masked lags}))+s\,\eta^i_t$ | yes | lag, density, strength, stability, noise, label |
| `spring` | coupled springs (positions and velocities), symplectic Euler, heterogeneous stiffness, damping and tether | yes | density, strength, stability, noise, label |
| `regime` | two linear regimes, $x_t=F_{r_t}(x_{t-L:t})+s\,\eta_t$; $r_t$ set by the observed state or an observed exogenous driver | yes | as `linear`, plus regime driver |
| `statespace` | a latent state from one of the four families above, observed as $x=H(z)+\nu$ with last observation carried forward | no (oracle replay from stored exogenous variables, Appendix B.4) | state family, density, strength, stability, noise, label, observation, missingness, sampling, confounding |

All families designate three roles:
- a **label channel** (channel 0);
- a **route source** with a guaranteed lag-1 edge into the label channel;
- a **distractor**, driven by the route source but causing nothing (predictive, not causal).

`statespace` worlds may also contain a hidden latent confounder of the label and the distractor.
In `regime` worlds the regime driver is an extra observed channel.

## C.3 Factor levels and their parameters

| factor | level → parameter |
|---|---|
| lag | `L1`, `L3`, `L5` → maximal lag L = 1, 3, 5 |
| density | sparse 0.15, moderate 0.25, dense 0.5 (edge probability; spring uses max(density, 0.3)) |
| strength | linear/regime entry scale weak 0.2, medium 0.5, strong 1.0; nonlinear gain 0.75 / 1.5 / 3.0; spring constant 0.1 / 0.3 / 0.6 |
| stability | linear/regime spectral-radius cap: contractive 0.6, weakly stable 0.95, oscillatory 0.95 with a rotation on the route pair. Nonlinear decay range: [0.1, 0.4], [0.6, 0.9], [−0.9, −0.6]. Spring damping γ and tether κ: (0.5, 0.2), (0.1, 0.05), (0, 0) |
| noise | Gaussian or Laplace, scale 0.1. Heteroscedastic: Laplace with $s_i=1+\tanh\lvert x^i_{t-1}\rvert$. Correlated: Gaussian with equicorrelation 0.5 |
| label | see C.4 |
| regime driver | state ($r_t=\mathbb{1}[w^\top x_{t-1}>0]$) or exogenous (observed AR(1) channel, not actionable) |
| observation | identity, noisy, saturating nonlinear, partial (hidden channels) |
| missingness | none, MCAR, block |
| sampling | regular, irregular |
| confounding | none, latent (hidden AR(1) confounder) |

**Standard pool** (dev, val, test): L1 or L3, contractive or weakly stable, Gaussian or Laplace
noise, noisy observation, no missingness, regular sampling, no confounding.

**Challenge pool:** L5, oscillatory dynamics, heteroscedastic or correlated noise, nonlinear or
partial observation, missingness, irregular sampling and latent confounding.

## C.4 Labels

The world label $\ell^*$ is a threshold rule on the *true* trajectory (the latent state in
`statespace` worlds). Each threshold is fitted to the population median, which gives balanced
classes.

| level | rule | label site |
|---|---|---|
| terminal | $x^0_{T-1} > \theta$ | T − 1 |
| interior | $x^0_{\lfloor 0.6T\rfloor} > \theta$ | 60 |
| exposure | mean of $x^0$ over the last T/4 steps $> \theta$ | T − 1 |
| onset | $x^0_t > \theta$ for some $t \ge T/2$ | T − 1 |
| multi | terminal($x^0$) AND exposure of the route source over the late window | T − 1 |

## C.5 Composition of the evaluated splits (`twist_v1`)

| factor | level | test (100 worlds) | challenge (50 worlds) |
|---|---|---|---|
| label | terminal / interior / exposure / onset / multi | 22 / 21 / 24 / 15 / 18 | 9 / 10 / 13 / 11 / 7 |
| lag | L1 / L3 / L5 | 33 / 27 / 0 | 0 / 0 / 30 |
| density | sparse / moderate / dense | 33 / 32 / 35 | 13 / 20 / 17 |
| noise | Gaussian / Laplace / heteroscedastic / correlated | 54 / 46 / 0 / 0 | 0 / 0 / 24 / 26 |
| stability | contractive / weakly stable / oscillatory | 53 / 47 / 0 | 0 / 0 / 50 |
| regime driver (regime worlds) | state / exogenous | 8 / 12 | 3 / 7 |
| state family (statespace worlds) | linear / nonlinear / regime / spring | 4 / 2 / 5 / 9 | 4 / 3 / 2 / 1 |

Lag counts cover the families that have a lag factor (linear, nonlinear, regime). Source:
`artifacts/suites/twist_v1/DATASET_CARD.md`.

The core study uses all 100 test worlds. The discovery study uses 10 challenge worlds (2 per family) with the GRU.
The robustness study uses 20 test worlds (4 per family). The energy bridge uses the 5 hidden test
worlds of `twist_energy_v1` (Appendix C.7).

## C.6 Acceptance

A candidate world is accepted only if it passes `check_world`. The checks are:
- the trajectories are finite and bounded, with no growth;
- the graph is well-formed;
- the action space is non-empty;
- the label is balanced ($P(y=1)\in[0.2, 0.8]$) and supported after the roots;
- a causal route exists, both in the graph and by intervention (a +1 sd `do()` moves the label
  margin by more than 1% of its sd);
- the designated distractor is non-causal;
- empty-action replay reproduces every unit to within $10^{-9}$;
- the exactness flag matches the observation model.

An accepted world must also differ by at least 5% in mechanism from every accepted world of its
family. Rejected candidates are resampled and counted in `integrity_report.md`.

## C.7 Energy bridge (`twist_energy_v1`)

The energy worlds are semi-synthetic distribution-transformer worlds:
- real Dutch weather and demand covariates (OPSD, 2016–2019, CC-BY 4.0) enter as root
  innovations;
- they have battery and demand-response dynamics with native controls `u_dispatch` and `u_dr`;
- an IEC-style hot-spot thermal model sets the label, and ageing stress acts as a distractor.

Factors: PV penetration, battery size, season and label (overload event, evening peak, thermal
exposure). The suite (`twist_energy_v1`, suite seed 2109) has 5 dev and 5 test worlds of 1,500
units, T = 50 and k = 8. Its test worlds are hidden, but their seeds derive from the public suite
seed, so hiding them is a no-peeking convention rather than protection. Details, constraints and
the claim boundary are in
[`../energy_domain.md`](../energy_domain.md).
