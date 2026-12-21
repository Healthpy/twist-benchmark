# Appendix B — Replay derivations

Code: `twist.replay` (abduction, Pearl replay, noiseless rollout, interventional distribution) and
`twist.metrics.mechanism` (structural residual, `D`, CF-faith). Notation follows Appendix A.

## B.1 Abduction

For $t\ge L$ the structural equation $x_t = F^*(x_{t-L:t}) + s(x_{t-L:t})\odot\eta_t$ can be
solved for the innovation:

$$\eta_t = \big(x_t - F^*(x_{t-L:t})\big)\oslash s(x_{t-L:t}),\qquad \eta_t := x_t\ \ (t<L).$$

This is exact when the following hold, and every world discloses them in its card
(`world.assumptions`):
1. the recorded $(G^*, F^*, s)$ generated the data;
2. all parents are strictly lagged ($\ell\ge 1$), so $x_{t-L:t}$ is observed when $x_t$ is solved;
3. there is no unmeasured confounding;
4. the innovation enters additively, or scaled by a known function of the observed past;
5. the action does not change the innovations.

The integrity check `empty_action_replay` confirms exactness on every suite world: replaying the
empty action reproduces every unit to within $10^{-9}$.

## B.2 Pearl replay (unit-level counterfactual)

Given the dense schedule $(M, V, S)$ of an action $\mathcal{A}$ and the abducted $\eta$, the
replay is the recursion

$$x^{\mathcal{A}}_t =
\begin{cases}
V_t & \text{where } M_t = 1,\\
F^*(x^{\mathcal{A}}_{t-L:t}) + s(x^{\mathcal{A}}_{t-L:t})\odot\eta_t + S_t & \text{otherwise},
\end{cases}$$

entrywise, with $x^{\mathcal{A}}_t = \eta_t$ (+ any imposed value or shift) for $t<L$. The prefix
before the first active timestep $t_{\text{first}}$ equals the factual exactly. This is Pearl's
abduction–action–prediction applied to one unit: it answers "what would this trajectory have been
under $\mathcal{A}$, with everything else as it was?".

**Correctness for the empty action.** With $M=0, S=0$, induction on `t` gives
$x^{\emptyset}_t = F^*(x_{t-L:t}) + s\odot\eta_t = x_t$ by B.1.

## B.3 Two other semantics, never averaged with Pearl

- **Noiseless rollout:** $\tilde\eta_t = \eta_t$ for $t\le t_{\text{first}}$ and $0$ afterwards. This
  is the deterministic skeleton followed by the draft's noiseless recourse.
- **Interventional distribution:** fresh innovations after $t_{\text{first}}$, giving samples of
  $P(X\mid do(\mathcal{A}), x_{0:t_{\text{first}}})$. The robustness study uses 16 rollouts to
  estimate the interventional target probability $P(\ell^*(X^{\mathcal{A}}) = y^*)$
  (Appendix F.7).

These semantics answer different questions. Every metric names its semantics, and no metric mixes
them.

## B.4 Partially observed worlds

In `statespace` worlds the observation is $x_t = H(z_t) + \nu_t$, with a missingness mask and last
observation carried forward. The latent state follows a model of B.1, but $x$ does not identify
$(\eta, \nu)$. The benchmark therefore stores each unit's $(z, \eta, \nu, \text{mask})$. The oracle
applies the action to the **state** (state channels are the actionable ones), replays it with the
factual $\eta$, and re-observes it with the factual $\nu$ and mask. World outcomes are
$\ell^*$ of the true state. Readings of observed edits map to state channels through $H^{-1}$.

Abduction-based quantities (CF-faith, `D`, residual readings, causal-path consistency) are
undefined there and reported as NaN. Methods that abduct from `x` with the oracle mechanism (the
R5 controls, R5 recourse and the R6 control) are skipped with a recorded reason. Estimated-mechanism
recourse (R3/R4) runs in observed coordinates.

## B.5 Structural residual and do-complexity

For a proposal $\hat{x}$ with innovations $\eta$ abducted from the *factual*, the structural
residual is

$$r_t = \hat{x}_t - \big(F^*(\hat{x}_{t-L:t}) + s(\hat{x}_{t-L:t})\odot\eta_t\big).$$

Teacher forcing on $\hat{x}$ makes $r$ non-recursive.

**Lemma.** The soft action $S = r$ replays $\hat{x}$ exactly, and the hard schedule that imposes
$\hat{x}_{t,i}$ wherever $|r_{t,i}|>\tau$ reproduces $\hat{x}$ to within $\tau$ at every other
entry.

*Proof.* By induction on `t`. If $x^{\mathcal{A}}_{t'}=\hat{x}_{t'}$ for $t'<t$, the mechanism's
prediction at `t` is $F^*(\hat{x}_{t-L:t}) + s\odot\eta_t$. Adding $r_t$ gives $\hat{x}_t$.
Entries with $|r_{t,i}|\le\tau$ are left to the mechanism and differ from $\hat{x}_{t,i}$ by at most
$\tau$. ∎

Do-complexity counts the timesteps that need an imposed entry:
$D(\hat{x};x,F^*) = |\{t : \exists i,\ |r_{t,i}|>\tau\}|$. The noiseless variant replaces $\eta$
after the first imposed timestep by 0. `D` depends on the observed representation and on $\tau$.
Appendix I and Figure 6 report its sensitivity to $\tau$.

## B.6 First-slice CF-faith

Let $t_0$ be the first changed timestep of $\hat{x}$ and $\mathcal{A}_0$ the point action that
imposes the changed coordinates of $\hat{x}_{t_0}$. With $x^{\mathcal{A}_0}$ its Pearl (or
noiseless) replay, the suffix residual is

$$\rho = \frac{1}{|\{t>t_0\}|}\sum_{t>t_0}\frac{1}{k}\lVert\hat{x}_t - x^{\mathcal{A}_0}_t\rVert_1 .$$

Hard CF-faith is $\mathbb{1}[\rho<10^{-3}]$, soft CF-faith is $\exp(-\rho/\sigma)$ with $\sigma=1$,
and both are NaN when there is no change or $t_0\ge T-1$. If a declared action starts after
$t_0$, the proposal edits the past before acting and hard CF-faith is 0 (retroactivity).

## B.7 Replay error and the A/B/C decomposition

For a scorable action (non-empty and valid),

$$E_{\text{replay}} = \frac{1}{T}\sum_t \frac{1}{k}\lVert \hat{x}_t - x^{\mathcal{A}}_t\rVert_1,$$

$$A = \Pr[h(\hat{x})=y^*],\qquad B=\Pr[h(x^{\mathcal{A}})=y^*],\qquad C=\Pr[\ell^*(x^{\mathcal{A}})=y^*],$$

over scorable units. The identity $A - C = (A-B) + (B-C) = \Delta_{\text{traj}} + \Delta_{\text{outcome}}$
holds by construction. $\Delta_{\text{traj}}$ is the part of the gap caused by the replay
differing from the proposal (as the classifier sees it). $\Delta_{\text{outcome}}$ is the part
caused by the classifier disagreeing with the world label on the replay.

**ITT world success** counts every flip candidate and scores a unit without a scorable action as a
failure: $\Pr[\text{scorable}\wedge \ell^*(x^{\mathcal{A}})=y^*]$. This is the quantity used to
compare methods (Appendix G).

**Caveat (Appendix H.4).** Flip candidates are selected by the classifier
($h(x)\ne y^*$), not by the world label. A candidate whose factual already has
$\ell^*(x)=y^*$ counts as a world success whenever the action leaves the label unchanged. Appendix
I.6 reports the share of such candidates and the world success among the candidates that need a
change.

## B.8 Numerical checks

- Replay tests use tolerance $10^{-10}$. Exact replay, abduction and the empty-action
  identity are tested for every family (`tests/test_replay`, `tests/test_worlds`).
- In the core campaign, the Pearl control's median $E_{\text{replay}}$ is
  $5.9\times10^{-17}$ (CI $[6.8\times10^{-18}, 1.4\times10^{-16}]$, Table 2). That is floating-point
  rounding of an exact identity.
- The run audit re-replays every certificate's serialized action and requires agreement within
  $10^{-9}$. All 8,636 core certificates pass (Table 4).
