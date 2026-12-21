"""Report-time ablations of the core study, from stored records (decision log Week 10, item 6).

Two ablations need no new runs, only the stored records of the core study:

* **hard vs soft CF-faith**: per method, the hard (``residual < 1e-3``) and soft
  (``exp(-residual/σ)``) first-slice CF-faith under Pearl and noiseless semantics, and whether the
  method ranking changes between them (Kendall τ);
* **terminal vs interior label site**: per method, ITT world success in threshold-label worlds
  whose label site is the last timestep against threshold-label worlds whose site lies earlier
  (``t = 0.6·T``). Only threshold labels are compared, so the label type is held fixed. The two
  groups are different worlds, so the difference is bootstrapped over worlds within each group
  independently (then classifiers, units and seeds).

Two *post hoc* checks (not pre-declared) follow from the first look at these records:

* **already at target**: flip candidates are chosen by the classifier (``h(x) ≠ y*``), not by the
  world label, so some candidates already have ``ℓ*(x) = y*``; for them world success needs no
  effective action. The script reports that share and the world success among the candidates
  that do need a change (``ℓ*(x) ≠ y*``);
* **classifier accuracy**: the headline outcomes re-estimated on the runs whose classifier reaches
  a test accuracy of at least ``--min-accuracy`` (default 0.7). Some hidden test worlds gave
  near-chance classifiers; flipping such a classifier says little about the world.

Each method is scored under its primary reading: the declared action for action-native methods,
the first-changed-slice reading for trajectory explainers. The script streams one run at a time
(peak ≈ 2 GB), so it runs on an interactive node. It writes
``<name>__<timestamp>__report_time_ablations.{md,json}`` next to the study report.

    python scripts/report_time_ablations.py --config experiments/campaign_core.yaml
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import kendalltau

from twist.evaluation.multiworld_runner import completed_run, make_tasks
from twist.evaluation.statistical_analysis import bootstrap_draws, column_estimates
from twist.evaluation.study import load_study_config
from twist.utils.serialization import read_json, utc_timestamp, write_json

LEVELS = ("world_id", "architecture", "unit", "explainer_seed")
FAITH = (
    "cf_faith_pearl_hard",
    "cf_faith_pearl_soft",
    "cf_faith_noiseless_hard",
    "cf_faith_noiseless_soft",
)


def _nan(v: Any) -> float:
    return float("nan") if v is None else float(v)


def slim(run_dir: str) -> list[dict[str, Any]]:
    d = Path(run_dir)
    cfg = read_json(d / "config.resolved.json")
    T = int(cfg["world"]["params"].get("T", 50))
    world = cfg["world"]["world_id"]
    info = read_json(d / "run_info.json")
    label = read_json(Path(info["world_dir"]) / "world_card.json")["label"]
    accuracy = float(info["classifier"]["test"]["accuracy"])
    with np.load(Path(info["world_dir"]) / "data.npz") as z:
        y_test = np.asarray(z["y"])[int(z["n_train"]) :]
    site = None
    if label.get("type") == "threshold":
        site = "terminal" if int(label["t_label"]) % T == T - 1 else "interior"
    out, seen = [], set()
    for r in read_json(d / "records.json"):
        primary = "native" if r["native_action"] else "first_change_atomic"
        if r["reading"] != primary or r["explainer"] == "NoActionAbstain":
            continue
        key = (r["explainer"], r["factual_id"], r.get("explainer_seed"))
        if key in seen:  # keep the first record per unit and seed (as the study loader does)
            continue
        seen.add(key)
        scorable = bool(r["scorable"])
        already = bool(y_test[int(r["factual_id"].rsplit("/", 1)[1])] == r["target"])
        out.append(
            {
                "method": r["explainer"],
                "is_control": bool(r.get("is_control")),
                "world_id": world,
                "family": world.split("_")[0],
                "architecture": cfg["classifier"]["architecture"],
                "unit": r["factual_id"].rsplit("/", 1)[1],
                "explainer_seed": r.get("explainer_seed") or 0,
                "label_type": label.get("type"),
                "site": site,
                "accuracy": accuracy,
                "already": already,
                "itt": float(scorable and r["world_replay"] == r["target"]),
                "itt_needs_change": float(scorable and r["world_replay"] == r["target"])
                if not already
                else float("nan"),
                "A": float(r["h_proposal"] == r["target"]) if scorable else float("nan"),
                "C": float(r["world_replay"] == r["target"]) if scorable else float("nan"),
                **{k: _nan(r.get(k)) for k in FAITH},
            }
        )
    return out


def _est(rows: list[dict], cols: list[str], n_boot: int, seed: int = 0) -> dict[str, Any]:
    draws = bootstrap_draws(rows, LEVELS, n_boot=n_boot, seed=seed)
    return column_estimates(
        {c: (np.array([r[c] for r in rows], float), "mean") for c in cols}, draws
    )


def _between_worlds(a: list[dict], b: list[dict], col: str, n_boot: int) -> tuple[float, ...]:
    """mean(a) − mean(b) for two disjoint sets of worlds; each set bootstrapped on its own."""
    va, vb = np.array([r[col] for r in a]), np.array([r[col] for r in b])
    da = bootstrap_draws(a, LEVELS, n_boot=n_boot, seed=1)
    db = bootstrap_draws(b, LEVELS, n_boot=n_boot, seed=2)
    boots = np.array([np.nanmean(va[i]) - np.nanmean(vb[j]) for i, j in zip(da, db, strict=True)])
    lo, hi = np.quantile(boots, [0.025, 0.975])
    return float(np.nanmean(va) - np.nanmean(vb)), float(lo), float(hi)


def analyse(rows: list[dict], n_boot: int, min_accuracy: float = 0.7) -> dict[str, Any]:
    by: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by[r["method"]].append(r)
    faith = {m: _est(rs, list(FAITH), n_boot) for m, rs in sorted(by.items())}
    explainers = [m for m in faith if not by[m][0]["is_control"]]
    taus = {}
    for sem in ("pearl", "noiseless"):
        h = [faith[m][f"cf_faith_{sem}_hard"][0] for m in explainers]
        s = [faith[m][f"cf_faith_{sem}_soft"][0] for m in explainers]
        taus[sem] = float(kendalltau(h, s).statistic)
    worlds = {r["world_id"]: (r["family"], r["site"]) for r in rows}
    types: dict[str, int] = defaultdict(int)
    for w in {r["world_id"]: r["label_type"] for r in rows}.values():
        types[str(w)] += 1
    site = {}
    for m, rs in sorted(by.items()):
        term = [r for r in rs if r["site"] == "terminal"]
        inter = [r for r in rs if r["site"] == "interior"]
        if not term or not inter:
            continue
        site[m] = {
            "terminal": _est(term, ["itt"], n_boot)["itt"],
            "interior": _est(inter, ["itt"], n_boot)["itt"],
            "terminal_minus_interior": _between_worlds(term, inter, "itt", n_boot),
            "is_control": rs[0]["is_control"],
        }
    fam: dict[str, dict[str, int]] = defaultdict(lambda: {"terminal": 0, "interior": 0})
    for f, t in worlds.values():
        if t:
            fam[f][t] += 1
    runs = {(r["world_id"], r["architecture"]): r["accuracy"] for r in rows}
    cols = ["A", "C", "itt", "itt_needs_change"]
    outcome: dict[str, Any] = {}
    for m, rs in sorted(by.items()):
        for r in rs:
            r["already_f"] = float(r["already"])
        keep = [r for r in rs if r["accuracy"] >= min_accuracy]
        outcome[m] = {
            "all": _est(rs, [*cols, "already_f"], n_boot),
            "accurate": _est(keep, [*cols, "already_f"], n_boot) if keep else {},
            "is_control": rs[0]["is_control"],
        }
    return {
        "outcomes": {
            "min_accuracy": min_accuracy,
            "n_runs": len(runs),
            "n_accurate": sum(a >= min_accuracy for a in runs.values()),
            "n_below_0.6": sum(a < 0.6 for a in runs.values()),
            "n_worlds_accurate": len({w for (w, _), a in runs.items() if a >= min_accuracy}),
            "accuracy_by_run": {f"{w}/{c}": a for (w, c), a in sorted(runs.items())},
            "methods": outcome,
        },
        "faith": {m: {**v, "is_control": by[m][0]["is_control"]} for m, v in faith.items()},
        "faith_rank_kendall_tau": taus,
        "label_site": site,
        "label_site_worlds": dict(fam),
        "label_types": dict(types),
        "n_records": len(rows),
    }


def _ci(t: Any, fmt: str = ".2f") -> str:
    p, lo, hi = t
    return "–" if not np.isfinite(p) else f"{p:{fmt}} [{lo:{fmt}}, {hi:{fmt}}]"


def markdown(res: dict[str, Any], head: list[str]) -> str:
    lines = [*head, "", "## Hard vs soft first-slice CF-faith (CF-scorable units)", ""]
    lines += [
        "| Method | Pearl hard | Pearl soft | noiseless hard | noiseless soft |",
        "|---|---|---|---|---|",
    ]
    for m, v in sorted(res["faith"].items(), key=lambda kv: (kv[1]["is_control"], kv[0])):
        mark = " ‡" if v["is_control"] else ""
        lines.append(f"| {m}{mark} | " + " | ".join(_ci(v[k]) for k in FAITH) + " |")
    t = {
        k: f"{v:.2f}" if np.isfinite(v) else "undefined (all ties)"
        for k, v in res["faith_rank_kendall_tau"].items()
    }
    lines += [
        "",
        f"Kendall τ between the hard and soft rankings of the non-control methods: Pearl "
        f"{t['pearl']}, noiseless {t['noiseless']}. ‡ control.",
        "",
        "## Terminal vs interior label site (ITT world success, threshold labels)",
        "",
        "Label types over all worlds: "
        + ", ".join(f"{k} {v}" for k, v in sorted(res["label_types"].items()))
        + ". Threshold-label worlds per family (terminal / interior): "
        + ", ".join(
            f"{f} {c['terminal']}/{c['interior']}"
            for f, c in sorted(res["label_site_worlds"].items())
        )
        + ". The groups are different worlds; the difference is bootstrapped over worlds within each group.",
        "",
        "| Method | terminal | interior | terminal − interior |",
        "|---|---|---|---|",
    ]
    for m, v in sorted(res["label_site"].items(), key=lambda kv: (kv[1]["is_control"], kv[0])):
        mark = " ‡" if v["is_control"] else ""
        lines.append(
            f"| {m}{mark} | {_ci(v['terminal'])} | {_ci(v['interior'])} | "
            f"{_ci(v['terminal_minus_interior'], '+.2f')} |"
        )
    o = res["outcomes"]
    lines += [
        "",
        "## Post hoc: candidates already at the world target, and classifier accuracy",
        "",
        "Not pre-declared. *already* = share of flip candidates whose factual world label already "
        "equals the target; *ITT | needs change* = ITT world success among the other candidates. "
        f"*accurate* = the {o['n_accurate']} of {o['n_runs']} runs (world × classifier, "
        f"{o['n_worlds_accurate']} worlds) whose classifier test accuracy is ≥ {o['min_accuracy']}; "
        f"{o['n_below_0.6']} runs are below 0.6.",
        "",
        "| Method | runs | already | A | C | ITT | ITT \\| needs change |",
        "|---|---|---|---|---|---|---|",
    ]
    for m, v in sorted(o["methods"].items(), key=lambda kv: (kv[1]["is_control"], kv[0])):
        mark = " ‡" if v["is_control"] else ""
        for part in ("all", "accurate"):
            x = v[part]
            if not x:
                continue
            cells = [_ci(x[k]) for k in ("already_f", "A", "C", "itt", "itt_needs_change")]
            lines.append(f"| {m}{mark} | {part} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--min-accuracy", type=float, default=0.7)
    args = ap.parse_args()
    cfg = load_study_config(args.config)
    runs = [str(d) for exp, _ in make_tasks(cfg) if (d := completed_run(exp, same_code=False))]
    rows: list[dict] = []
    with ProcessPoolExecutor(args.workers) as ex:
        for i, part in enumerate(ex.map(slim, runs), 1):
            rows.extend(part)
            if i % 20 == 0:
                print(f"{i}/{len(runs)} runs loaded", flush=True)
    res = analyse(rows, cfg.n_boot, args.min_accuracy)
    res["runs"] = runs
    out = Path(cfg.output_dir) / cfg.name / "report"
    stem = f"{cfg.name}__{utc_timestamp().replace(':', '').replace('-', '')}__report_time_ablations"
    head = [
        f"# {cfg.name}: report-time ablations",
        "",
        f"{len(runs)} runs; primary reading per method (declared action for action-native methods, "
        "first changed slice for trajectory explainers). Means with 95% CIs from the hierarchical "
        f"bootstrap (worlds → classifiers → units → seeds, {cfg.n_boot} draws).",
    ]
    write_json(out / f"{stem}.json", res)
    (out / f"{stem}.md").write_text(markdown(res, head))
    print(f"wrote {out / stem}.{{md,json}}")


if __name__ == "__main__":
    main()
