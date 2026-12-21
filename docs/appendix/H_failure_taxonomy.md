# Appendix H — Failure taxonomy

Counts and shares per method are in `paper/appendix/tableH_failures.md` (generated from the core
report's `taxonomy` and the monitoring summary). Definitions are in
`twist.evaluation.protocol.attribute_outcome` and §5.2 of
[`../evaluation_protocol.md`](../evaluation_protocol.md).

## H.1 Two layers

Every unit ends in an explanation or a structured failure record, never a silent drop.

**Explainer status** says what the method returned:
- `ok`;
- `no_target_flip`: no proposal, or one the classifier does not assign to the target;
- `abstain`;
- `budget_exceeded` or `timeout`;
- `method_error`, with the exception recorded;
- `invalid_output`;
- `numerical_instability`.

**Outcome attribution** says where the world-level outcome was decided. Each flip candidate is
assigned the first stage that applies, in this order:

| stage | condition |
|---|---|
| `no_proposal` | nothing returned |
| `invalid_action` | the action fails validation against the world's action space |
| `no_action` | no action can be read from the proposal |
| `success` | the replay reaches the world target |
| `optimization` | the proposal does not flip the classifier |
| `replay_mismatch` | the proposal flips the classifier, its replay does not |
| `outcome_disagreement` | the replay flips the classifier, but the world label misses the target |

`replay_mismatch` + `outcome_disagreement` decomposes the model–world gap in the same way as
$\Delta_{\text{traj}}$ + $\Delta_{\text{outcome}}$ (Appendix B.7).

## H.2 Core study

- **Trajectory explainers fail mainly by `replay_mismatch`** (32–79% of candidates). Their first
  edited slice, imposed as an action, does not regenerate the rest of the proposal, so the
  classifier's decision on the replay reverts. NativeGuide has the smallest share (32%). Its
  proposals need about 21 imposed timesteps, against about 100 for the other baselines
  (Appendix I.4).
- **Action-native methods fail mainly in two ways:**
  - invalid actions (12% for R3/R4, 15% for R5; Appendix H.3);
  - `outcome_disagreement` (14–19%): the replay flips the classifier but the world label does not
    follow. This is the classifier's own error on the replayed trajectory, the gap that matters
    for recourse.

  Their `replay_mismatch` share grows as the mechanism gets worse: R5 0%, R4 lasso 8%, R3 10%,
  R4 PCMCI 14%.
- **LatentCF** returns no flipping proposal for 31% of explanations (`no_target_flip`), the
  largest share of any baseline.
- **Status counts:** no method hit the query or time budget. No `method_error` occurred in the core
  study. NativeGuide raised on 45 units of the robustness study's perturbation condition, which
  are recorded as `method_error` and count as failures under ITT.
- **Controls:**
  - the Pearl control (a single point action) does not flip the classifier on 25% of candidates;
  - the R6 control reaches the world target on 88%;
  - the full-schedule oracle reaches it on 100% by construction;
  - the mechanism-wrong edit reaches it on 38%.

## H.3 Invalid actions

Invalid actions (Appendix A.5) occur almost only in the 12 regime-switching test worlds whose
regime driver is an observed exogenous channel. That channel is not actionable, and only the R6
control is told which channels are.
- Methods that edit the driver produce an invalid action for those units: 12% of all candidates
  for R3/R4 and most trajectory baselines, 15% for R5. R5 does not run on the 20 partially
  observed worlds, so 12 of 80 worlds is 15%.
- COMTE (0.5%) and WachterReference (6%) edit the driver less often.

Invalid actions are counted and fail under ITT. They are not removed from the denominator.

## H.4 Two caveats found after the campaign (post hoc)

**Candidates already at the world target.** Flip candidates are chosen by the classifier
($h(x)\ne y^*$), not by the world label. Overall, 16% of them already satisfy $\ell^*(x)=y^*$
[0.13, 0.20]. For such a unit, any action that leaves the world label unchanged counts as a world
success. The share is 8% for classifiers with accuracy ≥ 0.7, so the remaining weaker classifiers
carry most of it.

The effect on the headline numbers is uneven. Among the candidates that do need a change, ITT
world success is:
- 0.03–0.12 for the trajectory explainers other than NativeGuide (0.38), against 0.13–0.22 in
  Table 2;
- 0.54–0.61 for the action methods, against 0.58–0.64.

The model–world gap is therefore *larger* than Table 2 shows, and the advantage of action methods
holds (Appendix I.6). A future protocol version should select flip candidates by both conditions,
$h(x)\ne y^*$ and $\ell^*(x)\ne y^*$, or report both populations
([`../known_failure_modes.md`](../known_failure_modes.md)).

**Near-chance classifiers.** 37 of 200 classifiers have test accuracy below 0.6 (Appendix D.3).
Explaining them is legitimate, since the benchmark explains the classifier it is given. But their
flip candidates carry the largest already-at-target share. Restricting to the 158 runs with
accuracy ≥ 0.7 changes no conclusion: action methods' ITT rises to 0.62–0.69 and trajectory
explainers' C falls (Appendix I.6).
