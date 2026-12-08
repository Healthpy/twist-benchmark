#!/usr/bin/env python
"""Freeze (or verify) the Week-10 campaign configuration (plan §Week 10, task 1).

    python scripts/freeze_campaign.py            # write configs/campaign_freeze.json
    python scripts/freeze_campaign.py --check    # exit 1 if anything frozen has changed

The manifest records the SHA-256 of every campaign config, every classifier/explainer config they
reference, the suite configs and the built suite manifests, plus the git commit and the code
fingerprint at freeze time. After freezing, a change to any of these is a new, logged
configuration (decision log), never a silent edit.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

from twist.config import CONFIG_ROOT, load_yaml
from twist.utils.serialization import code_fingerprint, git_commit, utc_timestamp

CAMPAIGN = (
    "experiments/campaign_core.yaml",
    "experiments/campaign_robustness.yaml",
    "experiments/campaign_discovery_challenge.yaml",
    "experiments/campaign_bridge.yaml",
)
SUITES = {
    "suites/v1.yaml": "artifacts/suites/twist_v1",
    "suites/energy.yaml": "artifacts/suites/twist_energy_v1",
}
MANIFEST = CONFIG_ROOT / "campaign_freeze.json"


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def frozen_files() -> dict[str, str]:
    files: dict[str, str] = {}
    for rel in CAMPAIGN:
        files[f"configs/{rel}"] = _sha(CONFIG_ROOT / rel)
        cfg = load_yaml(rel)
        for key in ("classifiers", "explainers"):
            for ref in cfg.get(key, []):
                if isinstance(ref, str):
                    files[f"configs/{ref}"] = _sha(CONFIG_ROOT / ref)
    for rel, built in SUITES.items():
        files[f"configs/{rel}"] = _sha(CONFIG_ROOT / rel)
        manifest = Path(built) / "manifest.json"
        if not manifest.exists():
            raise FileNotFoundError(f"{manifest} missing: build the suite before freezing")
        files[str(manifest)] = _sha(manifest)
    return dict(sorted(files.items()))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true", help="verify against the written manifest")
    args = ap.parse_args()
    current = frozen_files()
    if args.check:
        frozen = json.loads(MANIFEST.read_text())["files"]
        changed = sorted(
            k for k in frozen.keys() | current.keys() if frozen.get(k) != current.get(k)
        )
        for k in changed:
            print(f"CHANGED since freeze: {k}")
        print("freeze intact" if not changed else f"{len(changed)} frozen file(s) changed")
        sys.exit(1 if changed else 0)
    MANIFEST.write_text(
        json.dumps(
            {
                "frozen_utc": utc_timestamp(),
                "git_commit": git_commit(),
                "code_fingerprint": code_fingerprint(),
                "files": current,
            },
            indent=2,
        )
        + "\n"
    )
    print(f"wrote {MANIFEST} ({len(current)} files)")


if __name__ == "__main__":
    main()
