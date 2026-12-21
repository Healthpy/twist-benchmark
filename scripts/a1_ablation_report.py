"""Ablation A1 table for a finished study, without rebuilding the whole study report.

The A1 ablation scores action-native methods as if they had declared no action (their proposals
read by the trajectory adapters). ``twist study --report-only`` includes it, but a full core report
needs all ~1M slim records in memory. This script loads only the action-native records, so it runs
on an interactive node. It writes ``<name>__<timestamp>__a1_ablation.{md,json}`` next to the
study report.

    python scripts/a1_ablation_report.py --config experiments/campaign_core.yaml
"""

from __future__ import annotations

import argparse
from pathlib import Path

from twist.evaluation.multiworld_runner import completed_run, make_tasks
from twist.evaluation.study import KEEP, a1_ablation, a1_markdown, load_study_config
from twist.explainers.registry import EXPLAINERS
from twist.utils.serialization import read_json, utc_timestamp, write_json

LEAN = tuple(k for k in KEEP if k not in ("attribution", "mechanism"))


def native_records(run_dirs: list[Path]) -> list[dict]:
    out = []
    for d in run_dirs:
        info, cfg = read_json(d / "run_info.json"), read_json(d / "config.resolved.json")
        T = int(cfg["world"]["params"].get("T", 50))
        for r in read_json(d / "records.json"):
            if not r["native_action"]:
                continue
            s = {k: r.get(k) for k in LEAN}
            cls = EXPLAINERS.get(r["explainer"].split("[")[0])
            s.update(
                cost=(r.get("costs") or {}).get("magnitude"),
                T=T,
                world_id=cfg["world"]["world_id"],
                architecture=cfg["classifier"]["architecture"],
                unit=r["factual_id"].rsplit("/", 1)[1],
                explainer_seed=r.get("explainer_seed") or 0,
                run_id=info["run_id"],
                method_reading=r["reading"] == "native",
                is_control=bool(getattr(cls, "is_control", False)),
            )
            out.append(s)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    cfg = load_study_config(args.config)
    runs = [d for exp, _ in make_tasks(cfg) if (d := completed_run(exp, same_code=False))]
    records = native_records(runs)
    a1 = a1_ablation(records, cfg.n_boot)
    out = Path(cfg.output_dir) / cfg.name / "report"
    stem = f"{cfg.name}__{utc_timestamp().replace(':', '').replace('-', '')}__a1_ablation"
    head = [
        f"# Ablation A1 — `{cfg.name}`",
        "",
        f"{len(runs)} runs, {len(records)} action-native records. 95% CIs: hierarchical "
        f"bootstrap over worlds → classifiers → units → seeds ({cfg.n_boot} draws); ‡ = control.",
        "",
    ]
    (out / f"{stem}.md").write_text("\n".join(head + a1_markdown(a1)) + "\n", encoding="utf-8")
    write_json(out / f"{stem}.json", {**a1, "runs": [str(d) for d in runs]})
    print(f"wrote {out / stem}.md")


if __name__ == "__main__":
    main()
