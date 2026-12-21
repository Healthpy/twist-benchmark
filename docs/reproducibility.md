# Reproducibility guide

## Environment

```bash
make install            # uv venv (Python 3.11) + editable install with dev extras
make check              # ruff, mypy, pytest (incl. deterministic-seed and artifact-schema tests)
make toy                # end-to-end toy run
```

Containers: `docker build -t twist .` or `make container` (Apptainer). Both install the campaign
lock file (`requirements-campaign.lock.txt`). Building either needs root, a suid Apptainer or
unprivileged user namespaces; Snellius interactive nodes have none of these, so the recipes are
untested there ([`reproducibility_audit.md`](reproducibility_audit.md) §4).
On shared nodes set `TWIST_NUM_THREADS` (default 1); under SLURM `SLURM_CPUS_PER_TASK` is used.

## External data (energy bridge)

The semi-synthetic energy worlds read `src/twist/data/energy/opsd_nl_2016_2019.npz`. It is
shipped in the repository (270 kB, CC-BY 4.0) and verified by SHA-256 on every load. To rebuild it
from the original Open Power System Data packages (≈ 360 MB download), run
`python scripts/fetch_energy_profiles.py`. The rebuild must reproduce the recorded SHA-256 in
`opsd_nl_2016_2019.json`. Energy world cards record the profile hash
(`profiles_sha256_16`).

## What every run records

`artifacts/manifest.jsonl` (append-only) gets one `RunManifest` per explainer × reading with:
`world_id, world_family, world_seed, classifier_architecture, classifier_seed, explainer,
explainer_seed, action_semantics, mechanism_access_regime, evaluation_seed, dataset_hash,
config_hash, git_commit, timestamp_utc, hardware, runtime_seconds, package_version`.

Each run directory `artifacts/evaluations/<name>__<UTC>__<config_hash8>/` contains the fully
resolved config, per-explanation records with provenance, the summary table, explanation
certificates and case-study figures.

`git_commit` is suffixed `-dirty` when the working tree has uncommitted changes; results that
enter the paper must come from clean commits.

`run_info.json` also records a `code_fingerprint`: a hash of every `.py` file of the package, taken
once per process when its first run starts. Multi-world commands reuse a finished task only when
both the config hash and the fingerprint match. `twist study --report-only` rebuilds a report from
runs with the same config even when the code has changed since, and logs a warning for each one.

## Exact package versions

`pyproject.toml` gives version ranges. The exact environment of the Week 10 campaign is frozen in
`requirements-campaign.lock.txt`:
- Python 3.11.15, numpy 2.4.6, scipy 1.17.1, torch 2.14.1 (CPU), scikit-learn 1.9.1;
- cfts pinned to commit `86c9e6e2`; tigramite 5.2.10.1 (GPL-3.0, only for PCMCI).

To reproduce the campaign, install it with `uv pip install -r requirements-campaign.lock.txt`
followed by `uv pip install -e . --no-deps`.

## Determinism

- World generation and data simulation are deterministic given the world seed
  (`tests/test_worlds`, `tests/test_reproducibility`).
- Classifier training is deterministic given the classifier seed on CPU
  (`torch.use_deterministic_algorithms(True)`), checked by a test.
- GPU runs may differ at floating-point level; record `hardware` and compare within tolerance.

## Reproducing the Week 10 campaign and the paper

The campaign configs are frozen. `python scripts/freeze_campaign.py --check` verifies them against
`configs/campaign_freeze.json`.

**1. Rebuild the suite.** With the secret in `~/.twist/suite_secret`, run
`sbatch scripts/slurm/build_suite.sbatch`. The batch script exports it as `TWIST_SUITE_SECRET`.

**2. Run the five studies.** Each runs as `sbatch --cpus-per-task=<n>
scripts/slurm/multiworld.sbatch <config> <command>`; the CPU counts are in Appendix K:

| config | command |
|---|---|
| `experiments/campaign_core.yaml` | `study` |
| `experiments/campaign_robustness.yaml` | `robustness` |
| `experiments/campaign_discovery_challenge.yaml` | `discovery` |
| `experiments/campaign_discovery_challenge_corruption.yaml` | `discovery` |
| `experiments/campaign_bridge.yaml` | `bridge` |

Each multi-world command:
- skips tasks whose run directory already has the same config hash and code fingerprint, so an
  interrupted job can simply be resubmitted;
- writes a report under `artifacts/campaign/<name>/report/`.

**3. Run the lean post-processing scripts.** These read one run at a time and fit on an
interactive node:
- `scripts/a1_ablation_report.py` (ablation A1);
- `scripts/report_time_ablations.py` (CF-faith hard/soft, label site, already-at-target and
  classifier-accuracy checks);
- `scripts/campaign_monitor.py` (status, failure and runtime summary).

**4. Check the artifacts.** `sha256sum -c artifacts/campaign/checksums__20261221.sha256` checks all
43,276 campaign files. `twist audit <run_dir>` replays a run's certificates.

**5. Build the paper.** `python scripts/make_paper_figures.py` reads the frozen report JSONs
pinned in `configs/paper.yaml`, recomputes no statistic, and writes `paper/tables`,
`paper/figures`, `paper/appendix` and `paper/results_manifest.csv`. The manifest maps every table
and figure to its claim, source files (with SHA-256), campaign config hash and the generator's
commit. The appendix prose that cites them is in `docs/appendix/`.

**Reproducing the numbers exactly.** Re-running a core task with the frozen config on the same
code reproduced all 5,300 of its records exactly (Table 4). Re-running on other hardware or with
other library builds may change floating-point results. In that case, compare reports within
their CIs, not digit for digit.

## Clean-room checklist (Week 12)

1. install the package;
2. generate a development world;
3. train one classifier;
4. run two explainers;
5. compute all metrics;
6. reproduce one figure;
7. export one action certificate.

All seven steps were run from a fresh clone with an empty package cache, and all passed. A full
campaign task re-run in that environment was identical. Results, commands and the failures found
on the way are in [`reproducibility_audit.md`](reproducibility_audit.md).

## Release artifact

`python scripts/build_release.py --out DIR [--ref COMMIT] [--with-records]` builds the anonymized
release tarball. It contains:
- the source at a commit, without git history;
- the paper outputs;
- the suite cards and the public dev/val mechanisms;
- the campaign reports, run summaries, certificates, classifier checkpoints, manifests and the
  checksum list.

Hidden mechanisms and seeds are excluded or redacted. The build fails if any hidden world seed or
any string from the local deny-list (`~/.twist/anon_denylist.txt`, not in the repository) appears
in a staged text file. The per-run `records.json` files (≈ 28 GB for the core study) are included
only with `--with-records`.
