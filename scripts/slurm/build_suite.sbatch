#!/bin/bash
# Build the full TWIST suite on a Snellius CPU node:  sbatch scripts/slurm/build_suite.sbatch
#SBATCH --job-name=twist-suite
#SBATCH --partition=rome
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x_%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
mkdir -p logs
export TWIST_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
# Hidden test/challenge seeds derive from a secret kept outside the repository (Week 10):
# ~/.twist/suite_secret (mode 600). Its SHA-256 is recorded in the decision log; it is released
# with the paper so hidden worlds can be regenerated.
if [[ -f "${HOME}/.twist/suite_secret" ]]; then
  TWIST_SUITE_SECRET="$(< "${HOME}/.twist/suite_secret")"
  export TWIST_SUITE_SECRET
fi
.venv/bin/twist build-suite --config suites/v1.yaml
.venv/bin/twist check-worlds artifacts/suites/twist_v1
