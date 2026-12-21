"""Campaign monitoring summaries (plan §Week 10, task 4).

For every campaign config, read the finished run directories (never modifying them) and write
one markdown + JSON summary with the plan's monitoring views:

* incomplete runs — expected tasks vs finished runs vs tasks skipped by design (with the reason
  the runner logged), and explainers a run skipped;
* failures by method — explainer status counts and recorded errors;
* runtime distribution — per-run wall time and per-explanation runtime by method;
* seed reproducibility — between-seed spread of world success for stochastic methods, plus an
  optional re-run comparison (``--rerun ORIGINAL_RUN=RERUN_RUN``);
* missing certificates — expected vs written certificates, and a traceability audit of every
  certificate (fresh replay, hashes, outcomes) that writes nothing into the run directories;
* invalid-action and empty/no-action rates;
* denominator shifts — scorable fractions by method, and whether every method of a run was
  scored on the same flip candidates (the paired design);
* provenance — every manifest entry carries world/classifier/explainer/evaluation seeds and
  hashes.

    python scripts/campaign_monitor.py \\
        --campaign experiments/campaign_core.yaml:study ... --logs logs/twist-campaign-*.out
"""

from __future__ import annotations

import argparse
import glob
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from twist.config import load_yaml
from twist.evaluation.audit import audit_run
from twist.evaluation.multiworld_runner import MultiWorldConfig, completed_run, make_tasks
from twist.utils.serialization import read_json, utc_timestamp, write_json

NATIVE, FIRST = "native", "first_change_atomic"
PROVENANCE = (
    "world_seed",
    "classifier_seed",
    "explainer_seed",
    "evaluation_seed",
    "config_hash",
    "dataset_hash",
    "git_commit",
    "run_id",
)
STOCHASTIC_SEED_MIN = 2


def _tasks(config: str, kind: str):
    if kind == "robustness":
        from twist.evaluation.robustness import load_robustness_config, make_robustness_tasks

        cfg = load_robustness_config(config)
        return cfg, [e for e, _ in make_robustness_tasks(cfg)]
    if kind == "study":
        from twist.evaluation.study import load_study_config as load
    elif kind == "discovery":
        from twist.evaluation.discovery_report import load_discovery_config as load
    elif kind == "bridge":
        from twist.evaluation.bridge_report import load_bridge_config as load
    else:
        load = lambda p: MultiWorldConfig.model_validate(load_yaml(p))  # noqa: E731
    cfg = load(config)
    return cfg, [e for e, _ in make_tasks(cfg)]


def _skip_reasons(log_globs: list[str]) -> dict[str, str]:
    pat = re.compile(r"skipping task (\S+): (.*)$")
    out = {}
    for g in log_globs:
        for f in glob.glob(g):
            for line in Path(f).read_text(errors="replace").splitlines():
                if m := pat.search(line):
                    out[m.group(1)] = m.group(2).strip()
    return out


def _q(v: list[float]) -> dict[str, float]:
    if not v:
        return {}
    a = np.asarray(v, float)
    return {
        "median": float(np.median(a)),
        "p90": float(np.quantile(a, 0.9)),
        "max": float(a.max()),
    }


def monitor_campaign(config: str, kind: str, skips: dict[str, str], audit: bool) -> dict[str, Any]:
    cfg, tasks = _tasks(config, kind)
    runs, skipped, missing = [], [], []
    for exp in tasks:
        d = completed_run(exp, same_code=False)
        if d is not None:
            runs.append(d)
        elif exp.name in skips:
            skipped.append({"task": exp.name, "reason": skips[exp.name]})
        else:
            missing.append(exp.name)

    status: dict[str, Counter] = defaultdict(Counter)
    errors: Counter = Counter()
    rate: dict[str, Counter] = defaultdict(Counter)
    runtime: dict[str, list[float]] = defaultdict(list)
    seed_spread: dict[str, list[float]] = defaultdict(list)
    run_seconds, fingerprints = [], Counter()
    skipped_expl: Counter = Counter()
    unpaired_runs, cert_missing, cert_expected, cert_written = [], [], 0, 0
    audit_tot = Counter()
    audit_fail: list[dict[str, Any]] = []
    run_ids = set()
    for d in runs:
        info = read_json(d / "run_info.json")
        run_ids.add(info["run_id"])
        run_seconds.append(float(info["total_seconds"]))
        fingerprints[info.get("code_fingerprint")] += 1
        for s in info.get("skipped_explainers") or []:
            skipped_expl[s if isinstance(s, str) else json.dumps(s)] += 1
        n_cert = int(read_json(d / "config.resolved.json").get("certificates", 0))
        recs = read_json(d / "records.json")
        # one primary reading per explainer: the declared action when it has one
        has_native = {r["explainer"] for r in recs if r["reading"] == NATIVE}
        units: dict[str, set] = defaultdict(set)
        scorable_by_key: Counter = Counter()
        per_seed: dict[str, dict[Any, list[int]]] = defaultdict(lambda: defaultdict(list))
        for r in recs:
            seed_key = (r["explainer"], r["reading"], r.get("explainer_seed"))
            scorable_by_key[seed_key] += bool(r["scorable"])
            if r["reading"] != (NATIVE if r["explainer"] in has_native else FIRST):
                continue
            m = r["explainer"]
            units[m].add(r["factual_id"])
            status[m][r.get("status") or "?"] += 1
            if r.get("error"):
                errors[m] += 1
            c = rate[m]
            c["n"] += 1
            c["scorable"] += bool(r["scorable"])
            c["no_proposal"] += not r["has_proposal"]
            c["invalid_action"] += bool(r.get("invalid_action"))
            c["empty_action"] += (
                bool(r["has_proposal"])
                and not r.get("invalid_action")
                and not (r.get("action_timesteps") or 0)
            )
            if r.get("runtime_seconds") is not None:
                runtime[m].append(float(r["runtime_seconds"]))
            success = int(bool(r["scorable"]) and r["world_replay"] == r["target"])
            per_seed[m][r.get("explainer_seed")].append(success)
        for m, by in per_seed.items():
            if len(by) >= STOCHASTIC_SEED_MIN:
                seed_spread[m].append(float(np.std([np.mean(v) for v in by.values()])))
        if len({frozenset(u) for u in units.values()}) > 1:
            unpaired_runs.append(info["run_id"])
        written = Counter(
            tuple(p.name.split("__")[:2]) for p in (d / "certificates").glob("*.json")
        )
        expected: Counter = Counter()  # certificates are exported per explainer seed
        for (m, rd, _seed), n_sc in scorable_by_key.items():
            expected[(m, rd)] += min(n_cert, n_sc)
        for key, exp_n in expected.items():
            cert_expected += exp_n
            cert_written += min(written.get(key, 0), exp_n)
            if written.get(key, 0) < exp_n:
                cert_missing.append(f"{info['run_id']}: {key[0]} / {key[1]}")
        if audit:
            rep = audit_run(d, write=False)
            audit_tot["runs"] += 1
            audit_tot["runs_passed"] += rep["passed"]
            audit_tot["certificates"] += rep["n_certificates"]
            audit_tot["certificates_passed"] += sum(c["passed"] for c in rep["certificates"])
            for c in rep["certificates"]:
                if not c["passed"]:
                    audit_fail.append(
                        {
                            "run_id": info["run_id"],
                            "certificate": c["certificate"],
                            "failed": [k["check"] for k in c["checks"] if not k["passed"]],
                        }
                    )
            for k in rep["run_checks"]:
                if not k["passed"]:
                    audit_fail.append({"run_id": info["run_id"], "failed": [k["check"]]})

    manifest = Path(cfg.output_dir) / cfg.name / "manifest.jsonl"
    prov_missing: Counter = Counter()
    n_manifest, manifest_runs = 0, set()
    if manifest.exists():
        for line in manifest.read_text().splitlines():
            e = json.loads(line)
            if e.get("run_id") not in run_ids:
                continue  # entries of superseded or other runs
            n_manifest += 1
            manifest_runs.add(e["run_id"])
            for k in PROVENANCE:
                if e.get(k) is None and not (k == "explainer_seed" and _deterministic(e)):
                    prov_missing[k] += 1
    return {
        "config": config,
        "name": cfg.name,
        "expected_tasks": len(tasks),
        "finished_runs": len(runs),
        "skipped_by_design": skipped,
        "missing_runs": missing,
        "skipped_explainers": dict(skipped_expl),
        "code_fingerprints": dict(fingerprints),
        "run_seconds": _q(run_seconds) | {"total_cpu_h": sum(run_seconds) / 3600},
        "status": {m: dict(c) for m, c in sorted(status.items())},
        "errors": dict(errors),
        "rates": {m: dict(c) for m, c in sorted(rate.items())},
        "runtime_per_explanation": {m: _q(v) for m, v in sorted(runtime.items())},
        "seed_spread": {m: _q(v) | {"runs": len(v)} for m, v in sorted(seed_spread.items())},
        "unpaired_runs": unpaired_runs,
        "certificates": {
            "expected": cert_expected,
            "written": cert_written,
            "missing": cert_missing,
        },
        "audit": dict(audit_tot) | {"failures": audit_fail} if audit else None,
        "provenance": {
            "manifest_entries": n_manifest,
            "runs_without_entries": sorted(run_ids - manifest_runs),
            "missing_fields": dict(prov_missing),
        },
    }


def _deterministic(entry: dict[str, Any]) -> bool:
    from twist.explainers.registry import EXPLAINERS

    cls = EXPLAINERS.get(str(entry.get("explainer_class") or "").split("[")[0])
    return cls is not None and not getattr(cls, "stochastic", False)


def compare_rerun(original: Path, rerun: Path) -> dict[str, Any]:
    """Field-by-field comparison of a re-run of one task (same seeds, fresh world + classifier)."""
    a, b = read_json(original / "records.json"), read_json(rerun / "records.json")
    key = lambda r: (r["explainer"], r["reading"], r["factual_id"], r.get("explainer_seed"))  # noqa: E731
    ia, ib = {key(r): r for r in a}, {key(r): r for r in b}
    fields = ("proposal_hash", "replay_hash", "world_replay", "h_proposal", "h_replay", "status")
    diff: Counter = Counter()
    by_method: dict[str, Counter] = defaultdict(Counter)
    for k in ia.keys() & ib.keys():
        for f in fields:
            if ia[k].get(f) != ib[k].get(f):
                diff[f] += 1
                by_method[k[0]][f] += 1
    ma = {e["explainer"]: e for e in _manifest_for(original)}
    mb = {e["explainer"]: e for e in _manifest_for(rerun)}
    hashes = {
        h: sorted({e.get(h) for e in ma.values()}) == sorted({e.get(h) for e in mb.values()})
        for h in ("dataset_hash", "classifier_test_accuracy")
    }
    return {
        "original": str(original),
        "rerun": str(rerun),
        "records": [len(a), len(b)],
        "matched": len(ia.keys() & ib.keys()),
        "only_original": len(ia.keys() - ib.keys()),
        "only_rerun": len(ib.keys() - ia.keys()),
        "field_differences": dict(diff),
        "differences_by_method": {m: dict(c) for m, c in by_method.items()},
        "same": hashes,
    }


def _manifest_for(run_dir: Path) -> list[dict[str, Any]]:
    run_id = read_json(run_dir / "run_info.json")["run_id"]
    for m in (run_dir.parent.parent / "manifest.jsonl", run_dir.parent / "manifest.jsonl"):
        if m.exists():
            return [
                e
                for line in m.read_text().splitlines()
                if (e := json.loads(line))["run_id"] == run_id
            ]
    return []


# ------------------------------------------------------------------------------------ markdown
def _pct(c: dict[str, int], k: str) -> str:
    return f"{c.get(k, 0) / c['n']:.3f}" if c.get("n") else "–"


def markdown(results: list[dict[str, Any]], rerun: list[dict[str, Any]]) -> str:
    L = [
        "# Campaign monitoring summary",
        "",
        f"{utc_timestamp()} · produced by `scripts/campaign_monitor.py` from the finished run "
        "directories, which it does not modify. Method rows use each method's primary reading "
        "(declared action for action-native methods, first changed slice otherwise).",
        "",
        "## Overview",
        "",
        "| campaign | expected tasks | finished | skipped by design | missing | certificates "
        "written / expected | audit: certificates passed | unpaired runs | provenance gaps |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in results:
        a = r["audit"] or {}
        L.append(
            f"| `{r['name']}` | {r['expected_tasks']} | {r['finished_runs']} | "
            f"{len(r['skipped_by_design'])} | {len(r['missing_runs'])} | "
            f"{r['certificates']['written']} / {r['certificates']['expected']} | "
            f"{a.get('certificates_passed', '–')} / {a.get('certificates', '–')} | "
            f"{len(r['unpaired_runs'])} | "
            f"{sum(r['provenance']['missing_fields'].values()) + len(r['provenance']['runs_without_entries'])} |"
        )
    for r in results:
        L += ["", f"## `{r['name']}`", ""]
        L += [f"Config `configs/{r['config']}`. Code fingerprints: {r['code_fingerprints']}.", ""]
        L += ["### Incomplete runs", ""]
        if r["missing_runs"]:
            L += ["Missing (no finished run and no logged skip):", ""]
            L += [f"- `{t}`" for t in r["missing_runs"]] + [""]
        else:
            L += ["No missing runs.", ""]
        if r["skipped_by_design"]:
            reasons = Counter(s["reason"] for s in r["skipped_by_design"])
            L += ["Skipped by design (the runner's logged reason):", ""]
            L += [f"- {n} × {why}" for why, n in reasons.most_common()] + [""]
        if r["skipped_explainers"]:
            L += ["Explainers skipped inside finished runs (runs affected):", ""]
            L += [f"- {n} × {s[:160]}" for s, n in sorted(r["skipped_explainers"].items())] + [""]
        rs = r["run_seconds"]
        L += [
            "### Runtime distribution",
            "",
            f"Per run (wall s): median {rs.get('median', 0):.0f}, p90 {rs.get('p90', 0):.0f}, "
            f"max {rs.get('max', 0):.0f}; total {rs['total_cpu_h']:.1f} process-hours.",
            "",
            "### Failures, invalid and empty actions, denominators",
            "",
            "| method | candidates | scorable | no proposal | invalid action | empty action | "
            "errors | status counts | runtime/explanation s (median / p90 / max) |",
            "|---|---|---|---|---|---|---|---|---|",
        ]
        for m, c in r["rates"].items():
            q = r["runtime_per_explanation"].get(m, {})
            st = ", ".join(f"{k} {v}" for k, v in sorted(r["status"][m].items()))
            rt = f"{q['median']:.2f} / {q['p90']:.2f} / {q['max']:.1f}" if q else "–"
            L.append(
                f"| {m} | {c['n']} | {_pct(c, 'scorable')} | {_pct(c, 'no_proposal')} | "
                f"{_pct(c, 'invalid_action')} | {_pct(c, 'empty_action')} | "
                f"{r['errors'].get(m, 0)} | {st} | {rt} |"
            )
        L += [
            "",
            "Denominator shifts: every method of a run is scored on the same flip candidates "
            + (
                "in all runs (paired design holds)."
                if not r["unpaired_runs"]
                else f"except in {len(r['unpaired_runs'])} runs: {r['unpaired_runs'][:5]}."
            )
            + " Scorable fractions differ by method by construction (abstentions and invalid "
            "actions are failures in ITT metrics and are excluded from A/B/C); they are "
            "listed above so every table's denominator is visible.",
            "",
        ]
        if r["seed_spread"]:
            L += [
                "### Seed reproducibility (stochastic methods)",
                "",
                "Between-seed SD of per-run world success (scorable and target reached).",
                "",
                "| method | runs | median SD | p90 SD | max SD |",
                "|---|---|---|---|---|",
            ]
            for m, q in r["seed_spread"].items():
                L.append(
                    f"| {m} | {q['runs']} | {q['median']:.3f} | {q['p90']:.3f} | {q['max']:.3f} |"
                )
            L.append("")
        cm = r["certificates"]["missing"]
        L += [
            "### Certificates and audit",
            "",
            f"Certificates written {r['certificates']['written']} of "
            f"{r['certificates']['expected']} expected"
            + (f"; missing: {cm[:10]}" if cm else "; none missing")
            + ".",
            "",
        ]
        if r["audit"]:
            a = r["audit"]
            L += [
                f"Traceability audit (fresh replay, array and dataset hashes, outcomes): "
                f"{a['runs_passed']}/{a['runs']} runs and {a['certificates_passed']}/"
                f"{a['certificates']} certificates pass.",
                "",
            ]
            if a["failures"]:
                fails = Counter(f for x in a["failures"] for f in x["failed"])
                L += [f"Failed checks: {dict(fails)}; first: {a['failures'][:3]}", ""]
        p = r["provenance"]
        L += [
            "### Provenance",
            "",
            f"{p['manifest_entries']} manifest entries for the finished runs; runs without "
            f"entries: {p['runs_without_entries'] or 'none'}; entries missing a seed or hash "
            f"field: {p['missing_fields'] or 'none'}.",
        ]
    if rerun:
        L += ["", "## Re-run reproducibility", ""]
        for x in rerun:
            L += [
                f"Original `{x['original']}` vs re-run `{x['rerun']}` (fresh world generation and "
                f"classifier training from the same seeds): {x['matched']} records matched, "
                f"{x['only_original']} only in the original, {x['only_rerun']} only in the "
                f"re-run. Field differences: {x['field_differences'] or 'none'}. Same dataset "
                f"hash and classifier test accuracy: {x['same']}.",
            ]
            if x["differences_by_method"]:
                L += ["", f"Differences by method: {x['differences_by_method']}"]
    return "\n".join(L) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "--campaign",
        action="append",
        required=True,
        help="CONFIG:KIND, KIND one of study, robustness, discovery, bridge",
    )
    ap.add_argument("--logs", nargs="*", default=["logs/twist-campaign-*.out"])
    ap.add_argument("--rerun", action="append", default=[], help="ORIGINAL_RUN_DIR=RERUN_RUN_DIR")
    ap.add_argument("--no-audit", action="store_true")
    ap.add_argument("--output-dir", default="artifacts/campaign/monitoring")
    args = ap.parse_args()
    skips = _skip_reasons(args.logs)
    results = []
    for spec in args.campaign:
        config, kind = spec.rsplit(":", 1)
        results.append(monitor_campaign(config, kind, skips, audit=not args.no_audit))
        print(f"monitored {results[-1]['name']}", flush=True)
    reruns = [compare_rerun(*map(Path, s.split("=", 1))) for s in args.rerun]
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    stem = f"campaign_monitoring__{utc_timestamp().replace(':', '').replace('-', '')}"
    (out / f"{stem}.md").write_text(markdown(results, reruns), encoding="utf-8")
    write_json(out / f"{stem}.json", {"campaigns": results, "reruns": reruns})
    print(f"wrote {out / stem}.md")


if __name__ == "__main__":
    main()
