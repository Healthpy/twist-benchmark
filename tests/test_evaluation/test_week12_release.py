"""Week 12: release-artifact redaction and paper-builder fallbacks for the release artifact."""

import importlib.util
import json
from pathlib import Path

from twist.reporting.paper import Paper

ROOT = Path(__file__).resolve().parents[2]


def _release():
    spec = importlib.util.spec_from_file_location(
        "build_release", ROOT / "scripts/build_release.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_world_seed_redacted_at_any_depth() -> None:
    rel = _release()
    d = {"run_manifest": {"world_seed": 123, "world_id": "w"}, "rows": [{"world_seed": 4}]}
    out = rel._redact_world_seed(d)
    assert out["run_manifest"]["world_seed"] == rel.REDACTED
    assert out["rows"][0]["world_seed"] == rel.REDACTED
    assert out["run_manifest"]["world_id"] == "w"


def test_run_dir_redacts_world_and_relativizes_outside_paths(tmp_path: Path) -> None:
    rel = _release()
    outside = str(tmp_path / "scratch" / "out")
    src = tmp_path / "run"
    (src / "certificates").mkdir(parents=True)
    world = {"world_id": "linear_test_000", "family": "linear", "seed": 987654321, "params": {}}
    (src / "config.resolved.json").write_text(json.dumps({"world": world, "name": "x"}))
    (src / "run_info.json").write_text(
        json.dumps({"output_dir": outside, "world_dir": outside + "/worlds/w"})
    )
    cert = {"explainer": "E", "run_manifest": {"world_seed": 987654321}}
    (src / "certificates/E.json").write_text(json.dumps(cert))
    dst = tmp_path / "staged"
    rel._run_dir(src, dst, with_records=False)
    cfg = json.loads((dst / "config.resolved.json").read_text())
    assert cfg["world"] == {
        "world_id": "linear_test_000",
        "family": "linear",
        "redacted": rel.REDACTED,
    }
    staged = "".join(p.read_text() for p in dst.rglob("*.json"))
    assert "987654321" not in staged
    assert outside not in staged and "<local output_dir>/worlds/w" in staged
    # a task skipped by design (no run_info) is left out entirely
    skipped = tmp_path / "skipped"
    skipped.mkdir()
    (skipped / "config.resolved.json").write_text(json.dumps({"world": world}))
    rel._run_dir(skipped, tmp_path / "staged_skipped", with_records=False)
    assert not (tmp_path / "staged_skipped").exists()


def test_reports_probability_falls_back_to_certificates(tmp_path: Path) -> None:
    (tmp_path / "certificates").mkdir()
    for name, unc in (("A", {"p_target_model": 0.7}), ("B", {})):
        cert = {"explainer": name, "uncertainty": unc}
        (tmp_path / "certificates" / f"{name}.json").write_text(json.dumps(cert))
    assert Paper._reports_probability(tmp_path) == {"A": True, "B": False}
    records = [
        {"explainer": "A", "p_target_reported": None},
        {"explainer": "B", "p_target_reported": 0.5},
    ]
    (tmp_path / "records.json").write_text(json.dumps(records))
    assert Paper._reports_probability(tmp_path) == {"A": False, "B": True}  # records win
