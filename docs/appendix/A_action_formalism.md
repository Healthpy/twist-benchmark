# Appendix A — Action formalism

This appendix defines the objects every explanation is reduced to before it is scored. The
serialized form and examples are in [`../action_schema.md`](../action_schema.md). The code is
`twist.actions`.

## A.1 Worlds, units and targets

A world is a lagged structural causal model over `k` observed channels and `T` timesteps,

$$X_t = F^*(X_{t-1},\dots,X_{t-L}) + s(X_{t-1},\dots,X_{t-L})\odot\eta_t,\qquad t\ge L,$$

with maximal lag `L ≥ 1`, innovations $\eta_t$ independent of the past, and scale $s\equiv 1$
except in heteroscedastic worlds. The first `L` timesteps are exogenous roots. The graph
$G^*$ has an edge $X^j_{t-\ell}\to X^i_t$ when $F^*_i$ depends on its `ℓ`-th lag of channel `j`.
The world label $\ell^*:\mathbb{R}^{T\times k}\to\{0,1\}$ is a known function of the trajectory
(Appendix C). A *factual unit* is one trajectory $x = x_{0:T-1}$ from the world's held-out test
split, and the *target* $y^*$ is the class the explanation should reach.

## A.2 Explanations

An explanation is the tuple

$$e = (\mathcal{A}, \hat{x}, y^*, \mathcal{C}, r, u),$$

where $\mathcal{A}$ is an action plan, $\hat{x}$ the *proposal* (the trajectory the explainer
outputs), $\mathcal{C}$ the declared constraints, `r` the provenance record and `u` an optional
uncertainty report (for example the method's own probability that the action reaches the target).
Trajectory-only explainers return $\hat{x}$ and no $\mathcal{A}$; action-native methods return
both.

## A.3 Action tiers

All observed-variable actions compile to a **dense schedule** $(M, V, S)$ of three `T × k` arrays:
a Boolean mask, imposed values and additive shifts. Replay consumes only this form (Appendix B).

| Tier | Action | Dense schedule | Hard / soft |
|---|---|---|---|
| 1 | point $do(X^{\mathcal{S}}_t = a_t)$ | $M_{t,i}=1,\ V_{t,i}=a_{t,i}$ for $i\in\mathcal{S}$ | hard |
| 1b | schedule $\{(t, \mathcal{S}_t, a_t)\}$ | one point per listed `t` | hard |
| 2 | interval $do(X^{\mathcal{S}}_{t:t+\Delta}=a_{t:t+\Delta})$ | `M = 1` on $[t, t+\Delta)\times\mathcal{S}$ | hard |
| 3 | parametric pulse $a_t=\varphi(t;\alpha,\tau,\Delta)$ (`rect`, `raised_cosine`) | $S_{t,i}=\varphi(t)$ on the targets | soft |
| 4 | high-level control $u_t\in U$ with loadings `b` and delay `d` | $S_{t+d}=b\,u_t$ | soft |

A hard entry replaces the structural equation of $X^i_t$. A soft entry keeps the equation and the
factual innovation and adds the shift. Tier-4 controls must be declared by the world (its
`action_space().controls`). In the campaign they occur only in the energy bridge, where the worlds
declare battery dispatch and demand response.

## A.4 Native and reconstructed actions

An action is **native** if the explainer declared it. For trajectory-only explainers the
benchmark reconstructs an action from $\hat{x}$ with a registered **reading**. A reading is a
benchmark diagnostic, never a claim attributed to the method. With the change predicate
$|\hat{x}_{t,i}-x_{t,i}| > \tau$ ($\tau = 10^{-3}$) and $t_0$ the first changed timestep:

| Reading | Action |
|---|---|
| `first_change_atomic` | one $do()$ at $t_0$ on the changed coordinates, with their proposed values |
| `first_changed_segment` | the first contiguous run of changed timesteps, imposed |
| `sparse_segmentation` | the onset of every per-channel changed run, imposed |
| `change_point_pulse_fit` | one soft pulse fit to the mechanism residual of the dominant change |
| `full_changed_schedule` | every changed entry imposed |

The campaign scores trajectory explainers under `first_change_atomic` (primary) and
`full_changed_schedule`. The two ends expose complementary failures. A first-slice action that
cannot regenerate the later edits has a large replay error. A full-schedule action replays the
proposal exactly but imposes almost every timestep. In the A1 ablation, action-native methods are
also read with both adapters, as if they had declared nothing (Appendix I).

## A.5 Validation, feasibility and cost

**Validation** (`TemporalAction.validate`) checks the action against the world's action space:
channel and time range, actionable channels, value bounds, finite values, and the existence,
bounds and horizon of controls. An invalid action is not replayed. It is counted in
`n_invalid_action` and excluded from the scorable population, and under intention-to-treat it
counts as a failure.

In the campaign, regime-switching worlds with an observed exogenous driver mark the driver channel
as not actionable. Only the R6 control receives the actionable set, so other methods that edit the
driver produce invalid actions (up to 15% of candidates; Appendix H).

**Feasibility** constraints are evaluated on (factual, schedule, replay). Each returns
`ConstraintResult(passed, violation, message)`. Available constraints: `immutable_variables`,
`amplitude_bounds`, `state_bounds`, `max_rate_of_change`, `intervention_budget`, `max_duration`,
`min_lead_time` and `forbidden_combination`. The core campaign configures one constraint,
`amplitude_bounds` with `max_abs = 3.0` world units. The energy bridge adds the domain constraints
of [`../energy_domain.md`](../energy_domain.md).

**Cost** describes a declared action, with $a_t$ = imposed value − factual (hard) or the shift
(soft):

$$\text{duration}=\sum_t \mathbb{1}[a_t\ne 0],\quad \text{magnitude}=\sum_t\lVert a_t\rVert_1,\quad
\text{smoothness}=\sum_t\lVert a_t-a_{t-1}\rVert_2^2.$$

Tables 2 and Figure 2 report magnitude as "action cost" and duration as "edited timesteps".
Do-complexity `D` (Appendix B.5) describes a *proposal*, not an action, and is never called a cost.

## A.6 The action plan

Every action is wrapped in an auditable `ActionPlan`: semantics string, native flag, adapter name,
fit error (the replay error of a reconstructed action against its proposal), target variables,
constraints and the serialized action. The plan round-trips exactly through JSON
(`action_roundtrip_ok`, Appendix F.6), and it is the action that the certificate stores and the
audit replays.
