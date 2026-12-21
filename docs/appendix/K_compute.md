# Appendix K — Computational resources

The per-job SLURM accounting, the per-run wall clock of every study and the explainer seconds per
explanation are in `paper/appendix/tableK_compute.md`. That table is generated from the monitoring
summary and the `compute` section of `configs/paper.yaml`.

## K.1 Hardware and software

- **Hardware:** CPU only, on the Snellius supercomputer's `rome` partition. Each node has
  2 × 64-core AMD Rome CPUs and 224 GB of memory. No GPU was used anywhere.
- **Parallelism:** one thread per world × classifier task (`TWIST_NUM_THREADS=1`); tasks run in
  parallel processes, one per allocated CPU.
- **Software:** Python 3.11.15, PyTorch 2.14 (CPU), NumPy 2.4, scikit-learn 1.9, tigramite 5.2,
  `cfts` at `86c9e6e`. The exact versions are in `requirements-campaign.lock.txt`.

## K.2 Campaign cost

| study | CPUs | wall clock | ≈ SBU |
|---|---|---|---|
| core (200 tasks) | 64 | 2 h 10 min | 139 |
| robustness (140 tasks, 13 skipped by design) | 32 | 46 min | 24 |
| discovery, challenge split (10) | 16 | 25 min | 7 |
| discovery + graph corruption (10) | 16 | 30 min | 8 |
| energy bridge (5) | 16 | 15 min | 4 |
| `twist_v1` suite builds (2 jobs) | – | – | 22 |
| **total** | | | **≈ 204** |

1 SBU is one CPU core-hour on `rome`. The core study's 200 tasks used 70 CPU-hours of task time.
The median task took 19 min and the longest 97 min. The eight slowest tasks are all nonlinear
worlds; the fastest are partially observed worlds, where the oracle-access methods are skipped.

**Per method** (core, seconds per explanation, median):
- NUN takes about 0.001 s;
- most other methods take 0.1–0.3 s;
- action-native recourse takes 0.8–1.0 s.

Two methods have long tails. LatentCF reaches 2.4 s at p90 (autoencoder training per unit
batch). Wachter's maximum is 33 s on one unit, within the 120 s limit.

## K.3 Development compute (not in the paper's numbers)

Weeks 1–9 used interactive nodes and short SLURM jobs:
- dev suites;
- the Week 8 pilot (≈ 26 SBU);
- the Week 9 bridge pilot;
- validity reports.

The final campaign was sized from a timing pilot and requested 300 SBU with margin (decision log,
Week 10, item 11).

## K.4 Cost of using the benchmark

- **One world × classifier × all 16 core methods:** about 20 min on one CPU thread (median).
- **A new method on the 100 test worlds and two classifiers:** 200 tasks. At the median cost of an
  action-native method (≈ 1 s per explanation, 100 units, 1 seed) this is about 6 CPU-hours.
- **Evaluation itself** (replay, metrics, certificates) is a small share of the cost. Replay is a
  single recursion per action.
