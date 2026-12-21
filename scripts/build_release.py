"""Build the anonymized TWIST release artifact (plan §Week 12, task 2).

    python scripts/build_release.py --out DIR [--ref HEAD] [--with-records]

The bundle holds:
- the source at ``--ref`` (``git archive``: no history; ``plan.md`` left out as internal
  planning);
- the generated paper outputs (``paper/``);
- the suite metadata: cards, splits, integrity reports; full mechanisms for the public dev/val
  worlds; redacted cards only for hidden worlds; no data arrays, which the dev/val world configs
  regenerate exactly;
- the campaign reports, run summaries, certificates, classifier checkpoints, manifests and the
  checksum list.

It leaves out the hidden mechanisms, the per-run world directories, the explanation arrays, the
suite secret and, unless ``--with-records``, the per-run ``records.json`` (≈ 28 GB for the core
study).

Hidden worlds are redacted wherever a run artifact names them:
- the ``world`` block of ``config.resolved.json`` is reduced to id and family;
- ``world_seed`` is removed from certificates and manifests.

Two checks run on the staged tree before it is packed, and the build fails if either finds
anything:
1. no hidden world seed (read locally from the suites' ``hidden/`` directories, never printed)
   occurs in any text file;
2. no string from the local deny-list (``~/.twist/anon_denylist.txt``, one string per line, plus
   the local user name and home directory) occurs in any text file.
"""

from __future__ import annotations

import argparse
import getpass
import hashlib
import io
import json
import re
import shutil
import subprocess
import tarfile
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SUITES = ("twist_v1", "twist_energy_v1")
STUDIES = (
    "campaign_core",
    "campaign_robustness",
    "campaign_discovery_challenge",
    "campaign_discovery_challenge_corruption",
    "campaign_bridge",
)
LEAVE_OUT = ("plan.md",)
TEXT = {".json", ".jsonl", ".md", ".txt", ".csv", ".yaml", ".yml", ".py", ".toml", ".sha256"}
REDACTED = "redacted (hidden world)"
# absolute output directories recorded by runs written outside the repository (e.g. a re-run in
# scratch space); replaced by a placeholder in every staged text file
OUTSIDE_PREFIXES: list[str] = []


def _git_archive(ref: str, dest: Path) -> str:
    commit = subprocess.check_output(["git", "rev-parse", ref], cwd=ROOT, text=True).strip()
    data = subprocess.check_output(["git", "archive", "--format=tar", commit], cwd=ROOT)
    with tarfile.open(fileobj=io.BytesIO(data)) as tf:
        tf.extractall(dest, filter="data")
    for name in LEAVE_OUT:
        (dest / name).unlink(missing_ok=True)
    gi = dest / ".gitignore"
    if gi.exists():  # drop ignore lines that name local, non-released files
        keep = [ln for ln in gi.read_text().splitlines() if not ln.endswith(".pdf")]
        gi.write_text("\n".join(keep) + "\n")
    return commit


def _hidden_seeds() -> set[str]:
    seeds: set[str] = set()
    for suite in SUITES:
        for cfg in (ROOT / "artifacts/suites" / suite / "hidden").glob("*/world_config.json"):
            seeds.add(str(json.loads(cfg.read_text())["seed"]))
    return seeds


def _copy_fn(src: str, dst: str) -> None:
    _copy(Path(src), Path(dst))


def _relative(text: str) -> str:
    """Rewrite absolute paths under the repository root as repository-relative paths."""
    for prefix in OUTSIDE_PREFIXES:
        text = text.replace(prefix, "<local output_dir>")
    return text.replace(str(ROOT) + "/", "").replace(str(ROOT), ".")


def _copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if src.suffix in TEXT:
        dst.write_text(_relative(src.read_text(encoding="utf-8")), encoding="utf-8")
        shutil.copystat(src, dst)
    else:
        shutil.copy2(src, dst)


def _suite(suite: str, dest: Path) -> None:
    src = ROOT / "artifacts/suites" / suite
    out = dest / "artifacts/suites" / suite
    for name in ("DATASET_CARD.md", "integrity_report.md", "manifest.json"):
        _copy(src / name, out / name)
    shutil.copytree(src / "splits", out / "splits", copy_function=_copy_fn)
    for world in sorted((src / "worlds").iterdir()):
        hidden = (src / "hidden" / world.name).exists()
        names = ("world_card.json",) if hidden else (
            "world_card.json", "WORLD_CARD.md", "world_config.json", "mechanism.npz",
            "integrity.json",
        )  # fmt: skip
        for name in names:
            if (world / name).exists():
                _copy(world / name, out / "worlds" / world.name / name)


def _redact_world_seed(d: Any) -> Any:
    if isinstance(d, dict):
        return {k: (REDACTED if k == "world_seed" else _redact_world_seed(v)) for k, v in d.items()}
    if isinstance(d, list):
        return [_redact_world_seed(v) for v in d]
    return d


def _write_json(obj: Any, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(_relative(json.dumps(obj, indent=1, sort_keys=True)) + "\n", encoding="utf-8")


def _run_dir(src: Path, out: Path, with_records: bool) -> None:
    if not (src / "run_info.json").exists():
        return  # a task skipped by design (only its resolved config was written): no results
    recorded = json.loads((src / "run_info.json").read_text()).get("output_dir", "")
    if recorded.startswith("/") and not recorded.startswith(str(ROOT)):
        if recorded not in OUTSIDE_PREFIXES:
            OUTSIDE_PREFIXES.append(recorded)
            OUTSIDE_PREFIXES.sort(key=len, reverse=True)
    cfg = json.loads((src / "config.resolved.json").read_text())
    w = cfg["world"]
    cfg["world"] = {"world_id": w["world_id"], "family": w["family"], "redacted": REDACTED}
    _write_json(cfg, out / "config.resolved.json")
    for name in ("summary.json", "summary.md", "run_info.json", "audit.json", "audit.md"):
        if (src / name).exists():
            _copy(src / name, out / name)
    for cert in sorted((src / "certificates").glob("*")):
        if cert.suffix == ".json":
            _write_json(
                _redact_world_seed(json.loads(cert.read_text())), out / "certificates" / cert.name
            )
        else:
            _copy(cert, out / "certificates" / cert.name)
    if with_records:
        _write_json(
            _redact_world_seed(json.loads((src / "records.json").read_text())), out / "records.json"
        )


def _manifest(src: Path, dst: Path) -> None:
    lines = [
        json.dumps(_redact_world_seed(json.loads(ln)), sort_keys=True)
        for ln in src.read_text().splitlines()
        if ln.strip()
    ]
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(_relative("\n".join(lines)) + "\n", encoding="utf-8")


def _campaign(dest: Path, with_records: bool) -> None:
    src = ROOT / "artifacts/campaign"
    out = dest / "artifacts/campaign"
    for study in STUDIES:
        shutil.copytree(src / study / "report", out / study / "report", copy_function=_copy_fn)
        shutil.copytree(src / study / "models", out / study / "models", copy_function=_copy_fn)
        _manifest(src / study / "manifest.jsonl", out / study / "manifest.jsonl")
        for run in sorted((src / study / "evaluations").iterdir()):
            _run_dir(run, out / study / "evaluations" / run.name, with_records)
    mon = src / "monitoring"
    for f in mon.glob("campaign_monitoring__*"):
        _copy(f, out / "monitoring" / f.name)
    for run in (mon / "rerun").iterdir():
        if run.is_dir():
            _run_dir(run, out / "monitoring/rerun" / run.name, with_records)
    _copy(mon / "rerun/rerun.py", out / "monitoring/rerun/rerun.py")
    _manifest(mon / "rerun/manifest.jsonl", out / "monitoring/rerun/manifest.jsonl")
    for f in src.glob("checksums__*.sha256"):
        _copy(f, out / f.name)


def _deny_list() -> list[str]:
    items = {getpass.getuser(), str(Path.home())}
    f = Path.home() / ".twist/anon_denylist.txt"
    if f.exists():
        items |= {ln.strip() for ln in f.read_text().splitlines() if ln.strip()}
    return sorted(i for i in items if len(i) >= 4)


def _scan(dest: Path, seeds: set[str]) -> dict[str, list[str]]:
    seed_re = (
        re.compile(r"(?<![\d.])(" + "|".join(map(re.escape, sorted(seeds))) + r")(?![\d.])")
        if seeds
        else None
    )
    deny = _deny_list()
    deny_re = re.compile("|".join(map(re.escape, deny)), re.IGNORECASE) if deny else None
    hits: dict[str, list[str]] = {"hidden_seed": [], "deny_list": []}
    for f in dest.rglob("*"):
        if not f.is_file() or (
            f.suffix not in TEXT and f.name not in {".gitignore", "Makefile", "Dockerfile"}
        ):
            continue
        text = f.read_text(encoding="utf-8", errors="replace")
        rel = str(f.relative_to(dest))
        if seed_re and seed_re.search(text):
            hits["hidden_seed"].append(rel)  # the seed itself is never printed
        if deny_re and deny_re.search(text):
            hits["deny_list"].append(rel)
    return hits


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--ref", default="HEAD")
    ap.add_argument("--with-records", action="store_true")
    args = ap.parse_args()

    out = Path(args.out)
    stage = out / "twist-release"
    if stage.exists():
        shutil.rmtree(stage)
    stage.mkdir(parents=True)
    commit = _git_archive(args.ref, stage)
    if (ROOT / "paper").exists():
        for sub in ("tables", "figures", "appendix"):
            if (ROOT / "paper" / sub).exists():
                shutil.copytree(
                    ROOT / "paper" / sub,
                    stage / "paper" / sub,
                    dirs_exist_ok=True,
                    copy_function=_copy_fn,
                )
        for name in ("results_manifest.csv", "BUILD.txt"):
            if (ROOT / "paper" / name).exists():
                _copy(ROOT / "paper" / name, stage / "paper" / name)
    for suite in SUITES:
        _suite(suite, stage)
    _campaign(stage, args.with_records)

    hits = _scan(stage, _hidden_seeds())
    if any(hits.values()):
        for kind, files in hits.items():
            for name in files[:20]:
                print(f"LEAK {kind}: {name}")
        raise SystemExit(
            f"release check failed: {sum(map(len, hits.values()))} file(s); nothing packed"
        )

    lines = []
    for f in sorted(p for p in stage.rglob("*") if p.is_file()):
        lines.append(f"{hashlib.sha256(f.read_bytes()).hexdigest()}  {f.relative_to(stage)}")
    (stage / "RELEASE_SHA256SUMS").write_text("\n".join(lines) + "\n")
    (stage / "RELEASE_INFO.txt").write_text(
        f"TWIST release artifact\nsource commit: {commit}\nfiles: {len(lines)}\n"
        f"records included: {args.with_records}\nchecks: no hidden world seed, no deny-listed string\n"
    )
    tar = out / f"twist-release-{commit[:8]}.tar.gz"
    with tarfile.open(tar, "w:gz") as tf:
        tf.add(stage, arcname="twist-release")
    digest = hashlib.sha256(tar.read_bytes()).hexdigest()
    (out / (tar.name + ".sha256")).write_text(f"{digest}  {tar.name}\n")
    print(f"wrote {tar} ({tar.stat().st_size / 1e6:.1f} MB, {len(lines)} files), sha256 {digest}")


if __name__ == "__main__":
    main()
