# Abstract and introduction (Week 12 draft)

Draft text for the benchmark paper (NeurIPS Evaluations & Datasets track), written to be pasted
into the LaTeX source.

- **Claim tags.** Every empirical statement carries a `% [ID]` comment naming its row in
  [`../claim_evidence_matrix.md`](../claim_evidence_matrix.md). Remove the comments before
  submission.
- **Citations.** The keys are placeholders for the references already used in the earlier draft;
  adjust them to the `.bib` file. No new references were added.
- **Wording rules** from the red-team review ([`../red_team_review.md`](../red_team_review.md)):
  - the action-versus-trajectory contrast is a *method + information* comparison, except in the
    no-declaration ablation;
  - bridge results hold in a simulator;
  - no human-utility or real-world claim.

---

## Title (suggestion)

**TWIST: Does the Action Behind a Time-Series Counterfactual Change the World?
A Multi-World Benchmark for Model-Valid versus World-Valid Explanations**

## Abstract

```latex
Counterfactual explanations of time-series classifiers are evaluated by whether an edited
trajectory flips the classifier while staying close, sparse or plausible. Such an explanation is
\emph{model-valid}; whether the action it implies would change the outcome the classifier is meant
to predict, making it \emph{world-valid}, is never tested, because real data have no mechanism to
replay the action in.
We introduce TWIST, a benchmark that tests it. TWIST generates multivariate time series from 250
temporal structural causal models across five dynamics families, with hidden test and challenge
splits. It represents every explanation as an explicit action (declared by the method, or read
from its trajectory by a registered diagnostic reading), replays that action exactly for the same
unit, and scores, on separate axes and without a single score: classifier validity, replay
fidelity, world validity, feasibility, mechanism access, robustness and auditability.
% [X1, X2]
Across 100 hidden worlds and two classifier architectures, six trajectory explainers flip the
classifier in 96--100\% of cases but reach the world's own target in 18--50\% of scorable units,
a gap present in all 100 worlds.
% [X3, X4, X9]
Recourse that declares an action and plans with a fitted or discovered mechanism reaches the
target for 58--64\% of candidates; the exact mechanism adds only 0.04, while removing the declaration
from the same proposals costs 0.21--0.26.
% [R1, T1, T2]
Mechanism shifts expose brittle fitted mechanisms, and every result is traceable: 8{,}636
certificates replay from their serialized actions and a full task re-run is identical.
TWIST evaluates explanations in synthetic and semi-synthetic worlds; it does not certify
real-world recourse or human usefulness.
```

*≈ 230 words. Numbers: Table 2, Figure 1 (X1, X2); Figure 3 and Appendix I.1 (X3, X4); Table A1
(X9); Table 3 (R1); Table 4 (T1, T2). If space allows, add after the X1 sentence: "16% of
candidates already meet the target; among the rest the gap is wider (Appendix I.6)" [P1].*

## 1 Introduction

```latex
A counterfactual explanation answers the question a user of a sequential model asks: what would
have had to be different for the prediction to differ \citep{wachter2018counterfactual}? For time
series the question is posed about clinical trajectories, industrial telemetry and energy systems,
and a family of methods answers it by editing the input trajectory until the classifier's
decision flips
\citep{delaney2021instance,ates2021comte,hollig2022tsevo,li2024mcels,paredes2025confetti,yan2023self}.
These methods are evaluated on validity (does the edit flip the classifier), proximity, sparsity
and plausibility \citep{delaney2021instance,hollig2022tsevo,pawelczyk2021carla}.

Those criteria certify a \emph{model-valid} counterfactual state. They do not certify what a
person reading the explanation would need: an action which, carried out on this unit and
propagated through the process that generated the data, changes the outcome the classifier is
meant to predict. We call such an explanation \emph{world-valid}. The two can come apart in three
places: the edited trajectory may not be reachable by any action; an action that produces it may
not change the world's own outcome; and the classifier may disagree with the world on the
result. Recourse work on tabular data separates counterfactual states from interventions
\citep{karimi2021algorithmic} and warns about unjustified counterfactuals
\citep{laugel2019dangers}. For time series, where an action at one step propagates through
dynamics to later steps, this has not been tested at scale, because real data supply no
mechanism in which to replay an action.

\paragraph{What TWIST measures.}
TWIST supplies that mechanism. Each of its worlds is a temporal structural causal model with
additive or known-scale noise, so the exogenous noise of a unit is recovered exactly and any
action can be replayed for that same unit \citep{pearl2009causality,hoyer2008nonlinear}. The
benchmark makes four design choices.
\emph{Explicit action semantics.} Every explanation is scored through an action: the one the method
declares, or, for methods that return only a trajectory, registered diagnostic readings that are
reported as such and never attributed to the method.
\emph{Model versus world.} For each unit, TWIST separates whether the proposal flips the classifier
($A$), whether the replay of its action does ($B$), and whether the replay reaches the world's own
target ($C$), so a gap can be located between proposal and replay or between classifier and
world.
\emph{Multi-world evaluation.} Methods are compared on 100 hidden test worlds from five dynamics
families, with paired comparisons on shared units and hierarchical bootstrap intervals, and on
challenge worlds that break the generator's standard assumptions.
\emph{Uncertainty and traceability.} Success probabilities are calibrated against interventional
replay, robustness is measured under predefined shifts, and every explanation ships as a
certificate that an auditor can replay.
TWIST reports these axes separately and publishes no single score.

\paragraph{What we find.}
% [X1, X2, X10]
Trajectory explainers flip the classifier almost always but reach the world's target in 18--50\%
of scorable units, in every one of 100 worlds; most of the loss occurs between the proposal and its
replay.
% [X8]
Their proposals reach the target only when nearly every edited timestep (about 100 of 100) is
imposed as an action.
% [X3, X4, X5]
Methods that declare a three-step action and plan with a fitted or discovered mechanism reach the
target for 58--64\% of candidates. The exact mechanism adds 0.04, and the true graph helps only
against a constraint-based discovered graph.
% [X9]
Removing the declaration from the same proposals costs 0.21--0.26: the declared action, not the
proposal, carries the result.
% [A1, R1]
Feasibility checks without replay accept most failing actions, and fitted mechanisms are brittle
under a 25\% coefficient shift.
% [W1]
In a semi-synthetic energy bridge, domain constraints reject 99\% of actions that generic
constraints accept.

\paragraph{Scope.}
These comparisons pair a method with the information it uses: trajectory explainers saw reference
data, action methods a fitted mechanism. Only the no-declaration ablation compares the two output
types at equal information. All worlds are synthetic or semi-synthetic, and results hold for the
generator's distribution of worlds; TWIST says nothing about real systems or human usefulness
(Section~\ref{sec:limitations}).

\paragraph{Contributions.}
\begin{enumerate}
\item A protocol separating model-valid from world-valid explanations, built on explicit action
  semantics, exact unit-level replay and the $A/B/C$ decomposition, with registered readings for
  methods that do not declare actions.
\item A suite of 250 temporal SCM worlds across five dynamics families and twelve generator factors,
  with hidden test and challenge splits, world cards and integrity checks, plus a semi-synthetic
  energy domain.
\item A campaign of ten methods and six structural controls over 100 test worlds, two classifier architectures,
  a mechanism-access ladder, predefined shifts, causal discovery and graph corruption, with paired
  statistics and pre-declared control checks.
\item An auditable artifact: action certificates, a results manifest that maps every table and
  figure to hashed source files, a frozen configuration and a clean-environment reproduction.
\end{enumerate}
```

*Counts: 10 methods = 6 trajectory explainers (WachterReference, Wachter, COMTE, NativeGuide,
LatentCF, NUN) + 4 action-native rows (R3 masked-linear, R4 lasso, R4 PCMCI, R5 oracle). 6
controls = PearlSCMRecourse, FullScheduleOracle, OracleActionRecourse (R6), NoActionAbstain,
AdversarialTrajectoryEdit, PlausibleButMechanismWrongEdit (core report).*
