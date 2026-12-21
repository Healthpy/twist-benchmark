# Reproducibility image: the exact package versions of the Week 10 campaign
# (requirements-campaign.lock.txt; torch from PyPI, CUDA-capable, runs CPU-only).
# For Snellius/HPC use apptainer.def, which installs the same lock file.
FROM python:3.11.15-slim

ENV PYTHONDONTWRITEBYTECODE=1 PIP_NO_CACHE_DIR=1 TWIST_NUM_THREADS=1
RUN apt-get update && apt-get install -y --no-install-recommends git make \
 && rm -rf /var/lib/apt/lists/*
WORKDIR /opt/twist

COPY requirements-campaign.lock.txt ./
RUN pip install -r requirements-campaign.lock.txt

COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip install --no-deps -e .

COPY configs ./configs
COPY tests ./tests
COPY scripts ./scripts
COPY Makefile ./

CMD ["make", "PY=python", "toy"]
