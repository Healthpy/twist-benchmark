# Appendix D — Classifier details

Code: `twist.classifiers` (models, training, calibration metrics). Configs:
`configs/classifiers/gru_small.yaml`, `configs/classifiers/tcn_small.yaml`. Per-run results:
`classifier` in each core run's `run_info.json`. Summary: `paper/appendix/tableD_classifiers.md`
(generated).

## D.1 Architectures

Both classifiers standardize their input per channel with the training split's mean and standard
deviation, inside the model. Explainers therefore query raw world units and get two logits back.
Everything runs in float64.

| | GRU | TCN |
|---|---|---|
| body | 1-layer GRU, 32 hidden units | 4 causal dilated residual blocks (dilations 1, 2, 4, 8), kernel 3, 32 channels, ReLU |
| readout | linear 2-class head on the last hidden state | linear 2-class head on the last timestep |
| parameters | ≈ 4.3 k | ≈ 10.8 k |

A TCN with these blocks sees the last 31 timesteps; the GRU sees the whole sequence.

## D.2 Training

- **Data:** the world's training split (4,000 units), with labels from the world label $\ell^*$
  of the true state.
- **Optimizer:** cross-entropy loss, Adam, learning rate $3\times10^{-3}$, batch 128, 8 epochs,
  no weight decay, no early stopping.
- **Seeds:** classifier seed 101 for both architectures; the shuffling generator is seeded.
  Training is deterministic on CPU (`torch.use_deterministic_algorithms(True)`).
- **Evaluation:** the held-out split (1,000 units) gives accuracy, Brier score, NLL and ECE. The
  same metrics are computed on 500 units simulated with uniform innovations in place of the
  world's own (innovation-law shift).

The architectures and training budget are deliberately small and identical across worlds. The
benchmark evaluates explanations of a fixed classifier; it does not tune classifiers per world.

## D.3 Results

Across the 200 classifiers of the core study, mean test accuracy is 0.836:
- spring worlds are easiest (≈ 0.95);
- regime worlds are hardest (GRU 0.79, TCN 0.76);
- calibration is good for the GRU (ECE ≈ 0.02–0.04) and weaker for the TCN on linear and regime
  worlds (ECE ≈ 0.11).

**Weak classifiers.** 37 of the 200 classifiers have test accuracy below 0.6, and 29 are below
0.55, i.e. near chance. They occur in 23 of the 100 worlds (8 linear, 8 regime, 4 statespace,
3 nonlinear, no spring); in 14 of them both architectures are below 0.6. A near-chance classifier still has flip
candidates, and every method explains it, but flipping it says little about the world label.
Appendix I.6 re-estimates the headline outcomes without these runs, and Appendix H.4 discusses
the consequence for world success.

## D.4 Selection of factual units

For target class $y^*=1$, the flip candidates of a world × classifier are the held-out units with
$h(x)\ne y^*$, and the first 100 in index order are evaluated (`select_factuals`). Every method
sees the same 100 units. Selection depends on the classifier, not on the world label (Appendix
B.7).
