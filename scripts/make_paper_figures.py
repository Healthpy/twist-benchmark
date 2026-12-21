#!/usr/bin/env python
"""Build the Week 11 paper tables, figures and results manifest from the frozen reports.

    python scripts/make_paper_figures.py                  # configs/paper.yaml -> paper/
    python scripts/make_paper_figures.py --out /tmp/p     # another output folder

Every number comes from a report listed in ``configs/paper.yaml``; nothing is recomputed.
``paper/results_manifest.csv`` maps each table and figure to its claim, source files (with
SHA-256), campaign config hash and git commit.
"""

from __future__ import annotations

import argparse

from twist.config import load_yaml
from twist.reporting.paper import Paper


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default="paper.yaml")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    for p in Paper(load_yaml(args.config), args.out).build():
        print(f"wrote {p}")


if __name__ == "__main__":
    main()
