# Reproducibility audit (Week 12, 2026-12-21)

This audit asks whether an independent user can reproduce TWIST's essential results from the
released repository (plan §Week 12, task 1). It reports what was run, what reproduced, what
failed, and what was fixed.

**Verdict: pass.** A fresh clone, installed from the lock file into an empty environment:
- passes the full test suite;
- regenerates a development world bit for bit;
- runs the minimal benchmark end to end, with a passing audit;
- rebuilds every paper table byte-identically and every figure pixel-identically;
- re-runs a full campaign task (the Figure 5 case study) with all 5,300 records identical.

The container recipes could not be built on the available nodes (§4).

## 1. Setup

| item | value |
|---|---|
| source | `git clone` of commit `ce5eebd` (Week 11) into an empty scratch directory: no `artifacts/`, no `.venv`, no build outputs |
| environment | `uv venv --python 3.11`, `uv pip install -r requirements-campaign.lock.txt`, `uv pip install -e . --no-deps` |
| package cache | empty (fresh `UV_CACHE_DIR`): every package downloaded from PyPI, and cfts from its pinned git commit |
| install time | 5 min 51 s; environment 5.9 GB (torch 2.14.1+cu130, numpy 2.4.6) |
| machine | Snellius interactive node: AMD EPYC 7F72, CPU only, one thread (`OMP_NUM_THREADS=1`, `TWIST_NUM_THREADS=1`). The campaign ran on `rome` compute nodes (AMD EPYC 7H12): same OS image, different CPU model |
| hidden data | the clean room read the frozen campaign reports, and the resolved config of one hidden-world task, from the original artifact tree through read-only paths. Everything else was generated anew |

The script and its logs are in the session scratch space. The steps are reproduced here so the
audit can be repeated.

## 2. The seven plan steps

| # | plan step | command | result | time |
|---|---|---|---|---|
| 1 | install package | lock-file install (above), then `pytest -q` | 267 passed | 7 min 29 s (tests) |
| 2 | generate a development world | `twist generate-world <spring_dev_000/world_config.json>` | `x`, `y`, `eps`, `n_train` bit-identical to the suite's `spring_dev_000`. The suite file also holds `exo_state`, which only the suite builder writes | 69 s |
| 3 | train one classifier | inside step 4 (campaign GRU config, seed 101) | trained | – |
| 4 | run two explainers | `twist run` with the campaign's NUN and ActionRecourse[R4 lasso] settings, 20 flip candidates | completed. R4 lasso (native): A = B = C = 1.00. NUN (first slice): A = 1.00, B = 0.10, C = 0.05 | 206 s (with step 3) |
| 5 | calculate all metrics | same run: `summary.json`, `records.json` | all metric columns present | – |
| 6 | reproduce figures | `scripts/make_paper_figures.py --out …` from the frozen reports | 12/12 tables byte-identical; 7/7 figures pixel-identical (PNG) | 78 s |
| 7 | generate an action certificate | same run, then `twist audit` | 5 certificates; audit **PASS** | 39 s |

## 3. Exact re-run of a campaign task

The Figure 5 case-study task (`campaign_core`, `spring_test_001` × GRU: all 16 methods and controls, 22 explainer configurations including seeds)
was re-run in the clean environment from its resolved config. The world was regenerated and the
classifier retrained from the same seeds.

| check | result |
|---|---|
| records | 5,300 / 5,300 matched; none missing or extra |
| fields compared | proposal hash, replay hash, world outcome on replay, classifier on proposal, classifier on replay, status |
| differences | **0** |
| dataset hash, classifier test accuracy | identical |
| runtime | 22.5 min (original on `rome`: 23.7 min) |

Together with the Week 10 re-run (`regime_test_000` × TCN, 5,300 records identical, original
environment), this shows that campaign results reproduce exactly:
- from a clean install;
- on a different CPU model of the same architecture;
- under the same OS and package versions.

The stated tolerance for other platforms (different CPU vendor, other BLAS, GPU) is unchanged:
compare reports within their CIs ([`reproducibility.md`](reproducibility.md)).

## 4. Failures found and fixes

| # | found | effect | fix |
|---|---|---|---|
| 1 | The container recipes (`Dockerfile`, `apptainer.def`) installed only the `dev` extra, with unpinned versions | an image would lack cfts (baselines) and tigramite (PCMCI), and could resolve different versions | both now install `requirements-campaign.lock.txt` (with `git` for the pinned cfts commit), then the package with `--no-deps`; base image pinned to `python:3.11.15-slim` |
| 2 | Neither container could be built or run on Snellius interactive nodes. A build from a definition file needs a suid installation or unprivileged user namespaces, and `exec` fails with "maximum number of user namespaces exceeded" | the container route is **untested** | the base image tag was verified by `apptainer pull`. A container build must be tested on a machine that allows it (open item) |
| 3 | The first trial of the release bundle failed its anonymity scan. The Week 10 re-run directory records absolute output paths in scratch space | 28 files would have carried a local user path | the bundler rewrites each run's recorded absolute `output_dir` and the repository root to placeholders or relative paths; the scan re-runs on every build |
| 4 | The evaluation API guide's example explainer first failed `twist audit` (no `selection_objective`) | users following the guide would get failing certificates | fixed in Week 11; the guide states the field is required |

## 5. Release artifact

A trial bundle was built from `ce5eebd` with `scripts/build_release.py`: 73 MB compressed,
22,377 files.

**Independent checks on the extracted tree:**
- no `hidden/` path;
- no test or challenge mechanism (the 105 mechanisms are the 100 public dev/val worlds and the 5
  energy dev worlds);
- no data arrays and no per-run records;
- no unredacted `world_seed`;
- no `plan.md`.

**Self-sufficiency.** Run from the extracted bundle alone (its own `src/`, the clean environment),
`make_paper_figures.py` rebuilds:
- all 12 tables byte-identically;
- 6 of the 7 figures pixel-identically.

Figure 5 cannot be rebuilt from the bundle: it replays a hidden test world. The builder keeps the
shipped figure, says why, and records that in the manifest.

**Fixes found while building the bundle:**
- 13 robustness task directories hold only a resolved config, because those tasks are skipped by
  design. The bundler leaves them out instead of failing.
- Table 4 now falls back to the certificates when per-run records are absent. On the core runs
  this gives the same answer: the only method without certificates is the abstaining control,
  which reads "no" either way.

The final bundle is built from the Week 12 commit.

## 6. Acceptance criteria (plan §Week 12)

| criterion | status |
|---|---|
| A clean environment reruns the minimal benchmark | **met** (§2, steps 1–7) |
| Main figures reproduce within stated numerical tolerance | **met**: identical. All figures and tables rebuild exactly from the frozen reports, and a campaign task re-run reproduces its records exactly (§3) |
| No main claim relies on undocumented post hoc selection | **met**: [`claim_evidence_matrix.md`](claim_evidence_matrix.md) §8 |
| Every paper table has a machine-readable result file | **met**: `paper/results_manifest.csv` maps every table and figure to its source JSON (SHA-256), config hash and commit |

## 7. Not covered

- A rebuild of the full suite and the complete campaign (≈ 204 SBU; Appendix K). The determinism
  of each component is shown above and in the test suite, but the whole campaign was run once.
- Other operating systems, CPU vendors, and GPU execution.
- A third party running the audit. This audit was run by the benchmark's builders in a clean
  environment.
