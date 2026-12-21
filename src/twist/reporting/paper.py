"""Week 11 paper tables and figures, built only from the frozen campaign reports.

Nothing here recomputes a statistic: every number comes from a report JSON listed in
``configs/paper.yaml`` (and pinned in the campaign checksum file). Each table and figure is
recorded in ``paper/results_manifest.csv`` with the claim it supports, its source files and their
SHA-256, the campaign config hash and the generator's git commit.

Figures follow the plan (§Week 11): they show dimensions separately (A, B, C, cost, shifts,
tolerances) and never fold them into one score. Method identity is carried by axis or direct
labels; colour encodes only the method kind (trajectory explainer, action method, control).
"""

from __future__ import annotations

import csv
import hashlib
import json
import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from twist.utils.serialization import git_commit, read_json, utc_timestamp

# reference palette (dataviz skill, light mode): fixed slot order, never cycled
SLOT = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
KIND_COLOR = {"trajectory": SLOT[0], "action": SLOT[1], "control": INK2}
SEQ = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
REGIMES = ["R0", "R1", "R2", "R3", "R4", "R5", "R6"]


def short(m: str) -> str:
    """Compact method label for figures."""
    return (
        m.replace("ActionRecourse", "AR")
        .replace("[R3 masked-linear]", " R3")
        .replace("[R4 pcmci a=0.01]", " R4 PCMCI")
        .replace("[R4 lasso]", " R4 lasso")
        .replace("[R4 varlingam]", " R4 VAR-LiNGAM")
        .replace("[R5 oracle]", " R5")
        .replace("[R4 corrupted ", " corrupt ")
        .replace("WachterReference", "Wachter-ref")
        .replace("PlausibleButMechanismWrongEdit", "MechWrongEdit")
        .replace("AdversarialTrajectoryEdit", "AdversarialEdit")
        .replace("]", "")
    )


def _ci(t: Any, fmt: str = ".2f") -> str:
    if not isinstance(t, list | tuple) or t[0] is None or not np.isfinite(t[0]):
        return "–"
    p, lo, hi = t
    if lo is None or not np.isfinite(lo):
        return f"{p:{fmt}}"
    return f"{p:{fmt}} [{lo:{fmt}}, {hi:{fmt}}]"


def _label_column(
    ax: Any,
    items: list[tuple[float, float, str]],
    x_text: float | Callable[[float], float],
    gap: float,
    fontsize: float = 6,
    color: str = INK,
) -> None:
    """Direct labels stacked in one column, at least ``gap`` apart (data units), with leaders.

    Labels keep the points' vertical order and are shifted as a block so they stay centred on
    the points; a thin leader joins each label to its point.
    """
    items = sorted(items, key=lambda it: it[1])
    ys: list[float] = []
    for _, y, _ in items:
        ys.append(max(y, ys[-1] + gap) if ys else y)
    shift = float(np.mean([yl - it[1] for yl, it in zip(ys, items, strict=True)]))
    for (x, y, text), yl in zip(items, ys, strict=True):
        xt = x_text(x) if callable(x_text) else x_text
        ax.annotate(
            text,
            (x, y),
            xytext=(xt, yl - shift),
            textcoords="data",
            fontsize=fontsize,
            color=color,
            ha="left",
            va="center",
            arrowprops={"arrowstyle": "-", "color": INK2, "lw": 0.4, "shrinkA": 1, "shrinkB": 2},
        )


def _overlaps(cards: list[dict[str, Any]], key: str, tol: float) -> str:
    """Name groups of methods whose tolerance profiles coincide (their lines overlap)."""
    prof = {
        short(c["method"]): [
            c["tolerance_profile"][t][key] for t in sorted(c["tolerance_profile"], key=float)
        ]
        for c in cards
    }
    groups: list[list[str]] = []
    for m, v in prof.items():
        for g in groups:
            if np.nanmax(np.abs(np.subtract(prof[g[0]], v))) <= tol:
                g.append(m)
                break
        else:
            groups.append([m])
    lines = [f"overlapping: {', '.join(g)}" for g in groups if len(g) > 1]
    return "\n".join(lines)


def _paired(d: dict[str, Any] | None) -> str:
    """``mean [lo, hi]`` of a paired-difference record, or – (the reference row)."""
    if not d or d.get("mean_diff") is None or not np.isfinite(d["ci"][0]):
        return "–"
    return f"{d['mean_diff']:+.3f} [{d['ci'][0]:+.3f}, {d['ci'][1]:+.3f}]"


def _sha(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class Paper:
    """Holds the pinned sources and writes tables, figures and the results manifest."""

    def __init__(self, cfg: dict[str, Any], out: str | Path | None = None):
        self.cfg = cfg
        self.out = Path(out or cfg["output_dir"])
        self.src = {k: Path(v) for k, v in cfg["sources"].items()}
        self._cache: dict[str, Any] = {}
        self.rows: list[dict[str, str]] = []
        self.commit = git_commit()

    # ---------------------------------------------------------------------------- sources
    def load(self, key: str) -> Any:
        if key not in self._cache:
            p = self.src[key]
            if p.suffix == ".jsonl":
                self._cache[key] = [json.loads(x) for x in p.read_text().splitlines()]
            else:
                self._cache[key] = read_json(p)
        return self._cache[key]

    def regimes(self) -> dict[str, str]:
        return {e["explainer"]: e["mechanism_access_regime"] for e in self.load("core_manifest")}

    def kind(self, m: str, t: dict[str, Any] | None = None) -> str:
        t = t if t is not None else self.load("core")["table"].get(m, {})
        if t.get("is_control"):
            return "control"
        return "action" if t.get("native") else "trajectory"

    def record(self, item: str, path: Path, claim: str, keys: list[str], notes: str = "") -> None:
        cfgs = self.cfg.get("configs", {})
        self.rows.append(
            {
                "table_id": item,
                "claim": claim,
                "figure_or_table": str(path),
                "result_file": "; ".join(
                    f"{self.src[k]} (sha256 {_sha(self.src[k])[:16]})" for k in keys
                ),
                "config_hash": "; ".join(
                    sorted({f"{cfgs[k]} {_sha(cfgs[k])[:16]}" for k in keys if k in cfgs})
                ),
                "git_commit": self.commit,
                "notes": notes,
            }
        )

    def write_manifest(self) -> Path:
        path = self.out / "results_manifest.csv"
        path.parent.mkdir(parents=True, exist_ok=True)
        cols = [
            "table_id",
            "claim",
            "figure_or_table",
            "result_file",
            "config_hash",
            "git_commit",
            "notes",
        ]
        with path.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            w.writerows(self.rows)
        return path

    def _write_table(self, name: str, lines: list[str]) -> Path:
        path = self.out / "tables" / f"{name}.md"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return path

    # ----------------------------------------------------------------------------- tables
    def table1_design(self) -> Path:
        core = self.load("core")
        n_methods = len(core["table"])
        n_ctrl = sum(t["is_control"] for t in core["table"].values())
        L = [
            "# Table 1: Benchmark design",
            "",
            "| Component | Levels | Purpose |",
            "|---|---|---|",
            "| World family | 5 (linear, nonlinear, spring, regime-switching, state-space) | dynamic "
            "diversity; 20 test worlds each in the campaign |",
            "| Label structure | 5 (threshold at terminal or interior site, exposure, onset, "
            "multi-output) | outcome-timing diversity |",
            "| Action tier | 4 (+1b): point, observed schedule, interval, parametric pulse, "
            "high-level control | intervention realism |",
            "| Mechanism access | R0–R6 (black box → oracle + action model + constraints) | "
            "information dependence |",
            "| Shift level | 4 (innovation, mechanism, observation, decision); 5 shifts + "
            "perturbation + mechanism ensemble | robustness |",
            "| Evaluation axes | 6 (model-, mechanism-, world-relative; actionability; "
            "traceability; robustness and uncertainty) | separate quality dimensions, no "
            "aggregate score |",
            f"| Methods (core) | {n_methods} ({n_methods - n_ctrl} explainers, {n_ctrl} "
            "controls) | trajectory explainers, action methods R3–R5, positive and negative "
            "controls |",
            "| Classifiers (core) | 2 (GRU, TCN) | model diversity (reduced scale) |",
        ]
        path = self._write_table("table1_design", L)
        self.record(
            "Table 1",
            path,
            "The benchmark varies world dynamics, label timing, action form, mechanism access and "
            "shift level independently, and scores six separate axes.",
            ["core"],
            "design summary; counts from the core report and configs/suites/v1.yaml",
        )
        return path

    def table2_outcomes(self) -> Path:
        core = self.load("core")
        reg = self.regimes()
        cols = [
            ("A", "A (model)"),
            ("B", "B (replay–model)"),
            ("C", "C (world)"),
            ("world_success_itt", "world success (ITT)"),
            ("E_replay_median", "E_replay (median)"),
            ("feasible", "feasible"),
            ("safe_world_success", "safe-world success"),
            ("cost", "action cost"),
        ]
        L = [
            "# Table 2: Main outcome results (core study)",
            "",
            "100 test worlds × GRU/TCN × 100 flip candidates × 3 seeds (stochastic methods). "
            "Means with 95% CIs (hierarchical bootstrap: worlds → classifiers → units → seeds). "
            "A, B, C, E_replay, feasible and cost are over scorable units; world success (ITT) "
            "and safe-world success count every flip candidate (no action = failure). "
            "‡ control, never ranked. R5/oracle rows and controls exclude the 20 state-space "
            "worlds (no exact abduction). Flip candidates are chosen by the classifier, so 16% of "
            "them already meet the world target before any action; C and ITT count them as "
            "successes when the action leaves the world label unchanged (post hoc, Appendix I.6).",
            "",
            "| Method | Access | units | " + " | ".join(h for _, h in cols) + " |",
            "|---|---|---|" + "---|" * len(cols),
        ]
        order = sorted(
            core["table"],
            key=lambda m: (core["table"][m]["is_control"], self.kind(m) != "trajectory", m),
        )
        for m in order:
            t = core["table"][m]
            vals = [_ci(t[k], ".2g" if k == "E_replay_median" else ".2f") for k, _ in cols]
            L.append(
                f"| {m}{' ‡' if t['is_control'] else ''} | {reg.get(m, '–')} | {t['n_units']} | "
                + " | ".join(vals)
                + " |"
            )
        path = self._write_table("table2_outcomes", L)
        self.record(
            "Table 2",
            path,
            "Trajectory explainers flip the classifier (A ≈ 1) but reach the world target far less "
            "often (C 0.18–0.50); action methods with a mechanism model reach it in 0.58–0.64 of "
            "candidates. Paired differences and CIs: core report, 'Paired method comparisons'.",
            ["core", "core_manifest"],
            "C and ITT include flip candidates already at the world target (16%; post hoc, Appendix I.6)",
        )
        return path

    def table3_robustness(self) -> Path:
        rob = self.load("robustness")
        core = self.load("core")["table"]
        reg = self.regimes()
        conds = [
            ("base", "base"),
            ("innovation-heteroscedastic-1", "innovation"),
            ("mechanism-coefficients-0.25", "mechanism coeff."),
            ("mechanism-delete_edges-0.25", "graph (edge deletion)†"),
            ("observation-noise-0.2", "observation"),
            ("decision-threshold-0.25", "decision threshold"),
        ]
        L = [
            "# Table 3: Mechanism access and robustness",
            "",
            "World success C (scorable units) with 95% CIs. *Core* = the 100-world core study "
            "(world success, ITT); the shift columns are the 20-world robustness study (GRU). "
            "Each method has one mechanism-access regime, so the access comparison is across rows "
            "(see Figure 3). † edge deletion applies to linear-dynamics worlds only (12 of 20).",
            "",
            "| Method | Access | core: world success (ITT) | "
            + " | ".join(h for _, h in conds)
            + " | p_robust | largest drop |",
            "|---|---|---|" + "---|" * len(conds) + "---|---|",
        ]
        for c in sorted(rob["cards"], key=lambda c: (reg.get(c["method"], "R9"), c["method"])):
            m = c["method"]
            bc = c["by_condition"]
            vals = [_ci(bc.get(k, {}).get("C")) for k, _ in conds]
            L.append(
                f"| {m} | {reg.get(m, '–')} | {_ci(core.get(m, {}).get('world_success_itt'))} | "
                + " | ".join(vals)
                + f" | {_ci(c['p_robust'])} | {_ci(c['max_drop_ci'])} ({c['max_drop_condition']}) |"
            )
        path = self._write_table("table3_robustness", L)
        self.record(
            "Table 3",
            path,
            "The fitted-mechanism action method is brittle under mechanism shifts (R4 lasso C "
            "0.75 → 0.36 under a 25% coefficient shift, flagged brittle; the oracle controls lose "
            "similarly); trajectory baselines show no significant mechanism-shift drop from a low "
            "base; every method's point estimate is lower under the decision-threshold shift (no "
            "paired CI for that shift).",
            ["robustness", "core", "core_manifest"],
        )
        return path

    def table4_traceability(self) -> Path:
        core = self.load("core")["table"]
        mon = {c["name"]: c for c in self.load("monitoring")["campaigns"]}["campaign_core"]
        rob = {c["method"]: c for c in self.load("robustness")["cards"]}
        runs = [Path(r) for r in self.load("core")["runs"]]
        certs: dict[str, int] = {}
        for d in runs:
            for p in (d / "certificates").glob("*.json"):
                m = p.name.split("__")[0]
                certs[m] = certs.get(m, 0) + 1
        failed: dict[str, set[str]] = {}
        for f in (mon["audit"] or {}).get("failures", []):
            failed.setdefault(f.get("certificate", "").split("__")[0], set()).update(f["failed"])
        replay_checks = {
            "replay_reproducible",
            "world_label_reproducible",
            "classifier_reproducible",
            "replay_error_reproducible",
            "replay_integrity",
            "proposal_integrity",
        }
        reruns = self.load("monitoring").get("reruns", [])
        rerun_ok = bool(reruns) and all(not x["field_differences"] for x in reruns)
        p_rep = self._reports_probability(runs[0])
        L = [
            "# Table 4: Traceability and reproducibility (core study)",
            "",
            "Certificates: one per method × reading × explainer seed × run with a scorable "
            "explanation; every certificate was re-audited (fresh replay of the serialized action "
            "on the stored world, data and classifier; array, dataset and mechanism hashes; world "
            "and classifier outcomes; constraint log; selection objective). Re-run: one core task "
            "re-run from scratch (world generation, classifier training, all methods) was "
            "identical in all records. Uncertainty: the method reports a predicted probability "
            "that its action reaches the target (calibration gap from the robustness study).",
            "",
            "| Method | Native action | certificates | audit pass | replay reproducible | "
            "constraints logged | re-run identical | reported success probability |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for m in sorted(core, key=lambda m: (core[m]["is_control"], not core[m]["native"], m)):
            n = certs.get(m, 0)
            bad = failed.get(m, set())

            def col(checks: set[str] | None, n: int = n, bad: set[str] = bad) -> str:
                if n == 0:
                    return "–"
                hit = bad if checks is None else bad & checks
                return "100%" if not hit else f"fails: {', '.join(sorted(hit))}"

            cal = rob.get(m, {}).get("calibration") or {}
            unc = (
                f"yes (gap {cal['abs_gap']:.2f})"
                if cal.get("n")
                else ("yes" if p_rep.get(m) else "no")
            )
            L.append(
                f"| {m}{' ‡' if core[m]['is_control'] else ''} | "
                f"{'yes' if core[m]['native'] else 'no (read by adapter)'} | {n} | {col(None)} | "
                f"{col(replay_checks)} | {col({'constraints_logged'})} | "
                f"{'yes' if rerun_ok else '–'} | {unc} |"
            )
        path = self._write_table("table4_traceability", L)
        self.record(
            "Table 4",
            path,
            f"Every one of {mon['audit']['certificates']} core certificates re-audits (replay, "
            "hashes, outcomes, constraint log), and a from-scratch re-run of a core task is "
            "identical; only methods with a declared action report a success probability.",
            ["monitoring", "core", "robustness"],
        )
        return path

    @staticmethod
    def _reports_probability(run_dir: Path) -> dict[str, bool]:
        out: dict[str, bool] = {}
        if (run_dir / "records.json").exists():
            for r in read_json(run_dir / "records.json"):
                out[r["explainer"]] = out.get(r["explainer"], False) or (
                    r.get("p_target_reported") is not None
                )
            return out
        # release artifact without per-run records: the certificates carry the same field
        # (methods without certificates, e.g. the abstaining control, count as "no")
        for c in sorted((run_dir / "certificates").glob("*.json")):
            d = read_json(c)
            out[d["explainer"]] = out.get(d["explainer"], False) or (
                d.get("uncertainty", {}).get("p_target_model") is not None
            )
        return out

    def _shipped_figure(self, item: str, name: str, keys: list[str], why: str) -> Path:
        """Keep a figure that cannot be rebuilt from the available inputs (e.g. the release
        artifact, which withholds hidden worlds): copy the shipped file and its manifest claim."""
        shipped = Path("paper/figures") / f"{name}.pdf"
        if not shipped.exists():
            raise FileNotFoundError(f"{item}: {why}, and no shipped {shipped} to keep")
        path = self.out / "figures" / f"{name}.pdf"
        path.parent.mkdir(parents=True, exist_ok=True)
        for suffix in (".pdf", ".png"):
            src = shipped.with_suffix(suffix)
            if src.exists() and src.resolve() != path.with_suffix(suffix).resolve():
                shutil.copy2(src, path.with_suffix(suffix))
        claim = ""
        manifest = Path("paper/results_manifest.csv")
        if manifest.exists():
            with manifest.open(encoding="utf-8") as f:
                claim = next((r["claim"] for r in csv.DictReader(f) if r["table_id"] == item), "")
        print(f"{item}: {why}; kept the shipped figure")
        self.record(item, path, claim, keys, f"not rebuilt: {why}; shipped figure kept")
        return path

    def table_a1(self) -> Path:
        from twist.evaluation.study import a1_markdown

        path = self._write_table(
            "tableA1_no_declaration",
            ["# Appendix table: ablation A1", "", *a1_markdown(self.load("a1"))],
        )
        self.record(
            "Table A1",
            path,
            "Reading an action-native proposal as an undeclared trajectory costs 0.21–0.26 world "
            "success under the first-slice reading (paired, all CIs above 0).",
            ["a1"],
        )
        return path

    def table_discovery(self) -> Path:
        d = self.load("discovery")
        L = [
            "# Appendix table: discovery and graph corruption (challenge split)",
            "",
            "| method | F1 | SHD | world success (ITT) | cost vs R3 |",
            "|---|---|---|---|---|",
        ]
        for r in d["rows"]:
            L.append(
                f"| {r['method']} | {_ci(r.get('graph_f1'))} | {_ci(r.get('graph_shd'), '.1f')} | "
                f"{_ci(r.get('world_success_itt'))} | {_paired(r.get('cost_vs_reference'))} |"
            )
        L += ["", "| hypothesis | estimate [95% CI] | supported |", "|---|---|---|"]
        for h in d["hypotheses"]:
            L.append(
                f"| {h['hypothesis']} | {_ci(h['estimate'], '+.3f')} | {'yes' if h['supported'] else 'no'} |"
            )
        path = self._write_table("tableA2_discovery", L)
        self.record(
            "Table A2",
            path,
            "With graph corruption covering the error range, world success rises with graph F1 "
            "(H1 supported); on these 10 challenge worlds the true graph shows no detectable "
            "advantage over PCMCI with the same fitter (H2 not supported, +0.018 [−0.042, +0.093]), "
            "whereas on the 100 core test worlds it does (+0.042 [+0.016, +0.069]).",
            ["discovery", "discovery_frozen"],
        )
        return path

    # ---------------------------------------------------------------------------- figures
    def _fig(self):
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        plt.rcParams.update(
            {
                "font.size": 8,
                "axes.edgecolor": INK2,
                "axes.labelcolor": INK,
                "xtick.color": INK2,
                "ytick.color": INK2,
                "axes.spines.top": False,
                "axes.spines.right": False,
                "axes.grid": True,
                "grid.color": GRID,
                "grid.linewidth": 0.6,
                "axes.axisbelow": True,
                "legend.frameon": False,
                "pdf.fonttype": 42,
            }
        )
        return plt

    def _save(self, fig, name: str) -> Path:
        path = self.out / "figures" / f"{name}.pdf"
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, bbox_inches="tight")
        fig.savefig(path.with_suffix(".png"), dpi=200, bbox_inches="tight")
        return path

    def fig1_flow(self) -> Path:
        plt = self._fig()
        t = self.load("core")["table"]
        ms = [m for m in t if not t[m]["is_control"]]
        ms.sort(key=lambda m: (self.kind(m) == "action", t[m]["C"][0]))
        fig, ax = plt.subplots(figsize=(6.2, 3.6))
        stages = [
            ("A", "A: proposal flips the model"),
            ("B", "B: replay flips the model"),
            ("C", "C: replay reaches the world target"),
        ]
        for i, m in enumerate(ms):
            ys = [t[m][k][0] for k, _ in stages]
            ax.plot(ys, [i] * 3, color=GRID, lw=2, zorder=1)
            for j, (k, _) in enumerate(stages):
                p, lo, hi = t[m][k]
                ax.plot([lo, hi], [i + (j - 1) * 0.18] * 2, color=SLOT[j], lw=1, zorder=2)
                ax.plot(
                    p,
                    i + (j - 1) * 0.18,
                    "o",
                    ms=4.5,
                    color=SLOT[j],
                    mec="white",
                    mew=0.8,
                    zorder=3,
                )
        ax.set_yticks(range(len(ms)), [short(m) for m in ms])
        ax.set_xlim(0, 1.02)
        ax.set_xlabel("rate over scorable units (95% CI)")
        n_traj = sum(self.kind(m) == "trajectory" for m in ms)
        ax.axhline(n_traj - 0.5, color=INK2, lw=0.6)
        for y, lab in ((len(ms) - 0.6, "action methods"), (n_traj - 0.6, "trajectory explainers")):
            ax.text(0.01, y, lab, ha="left", va="center", color=INK2, fontsize=7)
        handles = [
            plt.Line2D([], [], marker="o", ls="", color=SLOT[j], label=lab)
            for j, (_, lab) in enumerate(stages)
        ]
        ax.legend(
            handles=handles, loc="upper center", bbox_to_anchor=(0.45, 1.13), ncol=3, fontsize=7
        )
        path = self._save(fig, "fig1_flow")
        plt.close(fig)
        self.record(
            "Figure 1",
            path,
            "The model–world gap: for trajectory explainers A ≈ 1 but C is 0.18–0.50; most of the "
            "loss is between the proposal and its replay (B). Δtotal = A − C > 0 in 100/100 worlds "
            "(core report, draft replication).",
            ["core"],
            "C and ITT include flip candidates already at the world target (16%; post hoc, Appendix I.6)",
        )
        return path

    def fig2_pareto(self) -> Path:
        plt = self._fig()
        core = self.load("core")
        t, full, front = core["table"], core["full_schedule_table"], set(core["pareto_front"])
        ms = [m for m in t if not t[m]["is_control"]]
        fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0), sharey=True)
        labels: list[tuple[float, float, str]] = []
        for ax, key, xlabel in (
            (axes[0], "cost", "action cost Σ|a| (scorable mean, log)"),
            (axes[1], "action_timesteps", "edited timesteps (scorable mean, log)"),
        ):
            for m in ms:
                c = KIND_COLOR[self.kind(m)]
                x, y = t[m][key][0], t[m]["world_success_itt"][0]
                if m in full and not t[m]["native"]:
                    xf, yf = full[m][key][0], full[m]["world_success_itt"][0]
                    ax.plot([x, xf], [y, yf], color=GRID, lw=1, zorder=1)
                    ax.plot(xf, yf, "o", ms=5, mfc="white", mec=c, mew=1.2, zorder=2)
                lo, hi = t[m]["world_success_itt"][1:]
                ax.plot([x, x], [lo, hi], color=c, lw=1, zorder=2)
                ax.plot(
                    x,
                    y,
                    "o" if m in front else "s",
                    ms=5.5,
                    color=c,
                    mec="white",
                    mew=0.8,
                    zorder=3,
                )
                if key == "cost":
                    labels.append((x, y, short(m)))
            ax.set_xscale("log")
            ax.set_xlabel(xlabel)
        _label_column(axes[0], labels, 32.0, 0.045)
        axes[0].set_ylabel("world success (ITT, 95% CI)")
        axes[0].set_ylim(0, 1)
        handles = [
            plt.Line2D(
                [],
                [],
                marker="o",
                ls="",
                color=KIND_COLOR["trajectory"],
                label="trajectory explainer (first-slice reading)",
            ),
            plt.Line2D(
                [],
                [],
                marker="o",
                ls="",
                mfc="white",
                mec=KIND_COLOR["trajectory"],
                label="same proposal, full changed schedule",
            ),
            plt.Line2D(
                [],
                [],
                marker="o",
                ls="",
                color=KIND_COLOR["action"],
                label="action method (declared action)",
            ),
            plt.Line2D(
                [], [], marker="s", ls="", color=INK2, label="not on the Pareto front (squares)"
            ),
        ]
        fig.legend(
            handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1.1), ncol=2, fontsize=7
        )
        path = self._save(fig, "fig2_pareto")
        plt.close(fig)
        self.record(
            "Figure 2",
            path,
            "Dense rewrites only look strong: applying a trajectory explainer's full changed "
            "schedule raises world success (e.g. COMTE 0.19 → 0.88) at ~100 edited timesteps; "
            "action methods reach 0.58–0.64 with 3.",
            ["core"],
        )
        return path

    def fig3_access(self) -> Path:
        plt = self._fig()
        t = self.load("core")["table"]
        reg = self.regimes()
        xs = [r for r in REGIMES if any(reg.get(m) == r for m in t)]
        pos = {r: i for i, r in enumerate(xs)}
        fig, ax = plt.subplots(figsize=(7.2, 3.4))
        best: dict[str, float] = {}
        for r in xs:
            ms = sorted(
                (m for m in t if reg.get(m) == r), key=lambda m: t[m]["world_success_itt"][0]
            )
            col: list[tuple[float, float, str]] = []
            for j, m in enumerate(ms):
                x = pos[r] + (j - (len(ms) - 1) / 2) * 0.07
                p, lo, hi = t[m]["world_success_itt"]
                kind = self.kind(m)
                c = KIND_COLOR[kind]
                ax.plot([x, x], [lo, hi], color=c, lw=1, zorder=2)
                ax.plot(
                    x,
                    p,
                    "o",
                    ms=5,
                    color=c if kind != "control" else "white",
                    mec=c,
                    mew=1.2 if kind == "control" else 0.8,
                    zorder=3,
                )
                if kind != "control":
                    best[r] = max(best.get(r, 0.0), p)
                col.append((x, p, short(m)))
            _label_column(ax, col, pos[r] + 0.22, 0.042, fontsize=5.5, color=INK2)
        bx = [r for r in xs if r in best]
        ax.plot(
            [pos[r] for r in bx],
            [best[r] for r in bx],
            color=INK,
            lw=0.8,
            zorder=1,
            label="best explainer per regime",
        )
        ax.set_xticks(range(len(xs)), xs)
        ax.set_xlim(-0.4, len(xs) - 0.25)
        ax.set_ylim(-0.04, 1.04)
        ax.set_ylabel("world success (ITT, 95% CI)")
        ax.set_xlabel("mechanism access (R0 black box → R6 oracle + action model + constraints)")
        handles = [
            plt.Line2D(
                [],
                [],
                marker="o",
                ls="",
                color=KIND_COLOR["trajectory"],
                label="trajectory explainer",
            ),
            plt.Line2D(
                [], [], marker="o", ls="", color=KIND_COLOR["action"], label="action method"
            ),
            plt.Line2D(
                [],
                [],
                marker="o",
                ls="",
                mfc="white",
                mec=KIND_COLOR["control"],
                label="control (never ranked)",
            ),
            plt.Line2D([], [], color=INK, lw=0.8, label="best explainer per regime"),
        ]
        ax.legend(handles=handles, loc="upper left", fontsize=7)
        path = self._save(fig, "fig3_access")
        plt.close(fig)
        self.record(
            "Figure 3",
            path,
            "World success rises with mechanism access: black-box and model-only explainers "
            "(R0–R1) reach 0.13–0.44, a fitted or discovered mechanism (R3–R4) 0.58–0.64; the true "
            "mechanism adds little (R5 vs R4 lasso +0.04 [0.02, 0.08], paired).",
            ["core", "core_manifest"],
        )
        return path

    def fig4_robustness(self) -> Path:
        plt = self._fig()
        from matplotlib.colors import LinearSegmentedColormap

        rob = self.load("robustness")
        reg = self.regimes()
        conds = [
            ("base", "base"),
            ("innovation-heteroscedastic-1", "innovation"),
            ("mechanism-coefficients-0.25", "mechanism\ncoefficients"),
            ("mechanism-delete_edges-0.25", "graph\n(edge deletion)"),
            ("observation-noise-0.2", "observation\nnoise"),
            ("decision-threshold-0.25", "decision\nthreshold"),
        ]
        cards = sorted(rob["cards"], key=lambda c: (reg.get(c["method"], "R9"), c["method"]))
        M = np.array(
            [[c["by_condition"].get(k, {}).get("C", [np.nan])[0] for k, _ in conds] for c in cards],
            float,
        )
        cmap = LinearSegmentedColormap.from_list("seq", SEQ)
        fig, ax = plt.subplots(figsize=(6.0, 3.2))
        im = ax.imshow(M, cmap=cmap, vmin=0, vmax=1, aspect="auto")
        ax.grid(False)
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                if np.isfinite(M[i, j]):
                    ax.text(
                        j,
                        i,
                        f"{M[i, j]:.2f}",
                        ha="center",
                        va="center",
                        fontsize=7,
                        color="white" if M[i, j] > 0.55 else INK,
                    )
        ax.set_xticks(range(len(conds)), [h for _, h in conds], fontsize=7)
        ax.set_yticks(
            range(len(cards)),
            [f"{short(c['method'])} ({reg.get(c['method'], '–')})" for c in cards],
        )
        for s in ax.spines.values():
            s.set_visible(False)
        cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
        cb.set_label("world success C (scorable)")
        cb.outline.set_visible(False)
        path = self._save(fig, "fig4_robustness")
        plt.close(fig)
        self.record(
            "Figure 4",
            path,
            "Degradation is shift- and method-specific: the action method and the oracle controls "
            "lose most under mechanism shifts; every method's point estimate is lower under the "
            "decision-threshold shift (Table 3).",
            ["robustness", "core_manifest"],
        )
        return path

    def fig5_case_study(self) -> Path:
        plt = self._fig()
        from twist.actions.schemas import ActionPlan
        from twist.replay.pearl_replay import to_dense
        from twist.worlds.base_scm import TemporalSCM
        from twist.worlds.io import load_world_data

        cs = self.cfg["case_study"]
        run = Path(cs["run"])
        info = read_json(run / "run_info.json")
        if not (run / "records.json").exists() or not Path(info["world_dir"]).exists():
            return self._shipped_figure(
                "Figure 5",
                "fig5_case_study",
                ["core"],
                "needs the hidden world and the run's per-explanation records",
            )
        recs = read_json(run / "records.json")
        base = {
            r["factual_id"]: r
            for r in recs
            if r["explainer"] == cs["baseline"] and r["reading"] == "first_change_atomic"
        }
        act = {
            r["factual_id"]: r
            for r in recs
            if r["explainer"] == cs["action_method"] and r["reading"] == "native"
        }
        unit = next(
            u
            for u in sorted(base, key=lambda u: int(u.rsplit("/", 1)[1]))
            if u in act
            and base[u]["scorable"]
            and base[u]["h_proposal"] == base[u]["target"]
            and base[u]["world_replay"] != base[u]["target"]
            and act[u]["scorable"]
            and act[u]["world_replay"] == act[u]["target"]
        )
        world = TemporalSCM.load(info["world_dir"])
        data = load_world_data(info["world_dir"])
        idx = int(unit.rsplit("/", 1)[1])
        x = data["x"][data["n_train"] + idx]
        obs = list(getattr(world, "obs_index", range(world.k)))
        chans = [obs.index(c) for c in world.label.channels if c in obs] or [0]
        names = list(world.card().get("variable_names") or [f"x{c}" for c in range(x.shape[1])])
        t_label = world.label.site(world.T)
        rows = [
            (cs["baseline"], base[unit], "trajectory"),
            (cs["action_method"], act[unit], "action"),
        ]
        fig, axes = plt.subplots(
            len(rows),
            len(chans),
            figsize=(3.4 * len(chans), 2.2 * len(rows)),
            sharex=True,
            squeeze=False,
        )
        for i, (m, r, _kind) in enumerate(rows):
            arr = np.load(r["arrays_file"])
            k = int(np.flatnonzero(arr["explanation_ids"] == r["explanation_id"])[0])
            prop, rep = arr["proposals"][k], arr["replays"][k]
            plan = ActionPlan.from_dict(r["action"])
            times = to_dense(
                plan, world.T, world.k_state, world.action_space()
            ).active_timesteps.tolist()
            for j, c in enumerate(chans):
                ax = axes[i, j]
                for tt in times:
                    ax.axvspan(tt - 0.5, tt + 0.5, color=SLOT[2], alpha=0.18, lw=0)
                ax.plot(rep[:, c], color=SLOT[1], lw=2.0, label="world replay of the action")
                if prop.size:
                    ax.plot(prop[:, c], color=SLOT[0], lw=1.2, ls="--", label="proposal")
                ax.plot(x[:, c], color=INK, lw=0.8, label="factual")
                ax.axvline(t_label, color=INK2, lw=0.6)
                thr = getattr(world.label, "threshold", None)
                if thr is not None and getattr(world.label, "channel", None) == obs[c]:
                    ax.axhline(thr, color=INK2, lw=0.6, ls=":", label="label threshold")
                ax.set_ylabel(names[c] if c < len(names) else f"x{c}")
                verdict = (
                    f"model {'flips' if r['h_proposal'] == r['target'] else 'does not flip'}; "
                    f"world {'reaches' if r['world_replay'] == r['target'] else 'misses'} target"
                )
                ax.set_title(f"{short(m)}: {verdict}", fontsize=7, loc="left", color=INK)
        for ax in axes[-1]:
            ax.set_xlabel("t (shaded: action timesteps; vertical line: label site)")
        h, lab = axes[0, 0].get_legend_handles_labels()
        fig.legend(h, lab, loc="upper center", bbox_to_anchor=(0.5, 1.06), ncol=4, fontsize=7)
        fig.tight_layout()
        path = self._save(fig, "fig5_case_study")
        plt.close(fig)
        self.record(
            "Figure 5",
            path,
            f"Case study ({info['run_id']}, unit {unit}): the nearest-neighbour proposal flips the "
            "classifier, but its first edited slice, replayed in the world, misses the target; the "
            "declared action of the R4 method reaches it.",
            ["core"],
            f"run {run}; unit chosen by rule in configs/paper.yaml",
        )
        return path

    def fig6_tolerance(self) -> Path:
        plt = self._fig()
        rob = self.load("robustness")
        reg = self.regimes()
        cards = sorted(rob["cards"], key=lambda c: (reg.get(c["method"], "R9"), c["method"]))
        fig, axes = plt.subplots(1, 3, figsize=(7.6, 2.6))
        for i, c in enumerate(cards):
            tp = c["tolerance_profile"]
            taus = sorted(tp, key=float)
            x = [float(t) for t in taus]
            col = SLOT[i % len(SLOT)]
            axes[0].plot(
                x,
                [tp[t]["D"] for t in taus],
                "-o",
                ms=3,
                lw=1.4,
                color=col,
                label=short(c["method"]),
            )
            axes[1].plot(x, [tp[t]["cf_faith"] for t in taus], "-o", ms=3, lw=1.4, color=col)
        for ax, key, tol in ((axes[0], "D", 0.5), (axes[1], "cf_faith", 0.005)):
            note = _overlaps(cards, key, tol)
            if note:
                ax.text(
                    0.02, 0.5, note, transform=ax.transAxes, fontsize=5.5, color=INK2, va="center"
                )
        rs = rob["ranking_stability"]
        taus = sorted(rs, key=float)
        axes[2].plot([float(t) for t in taus], [rs[t] for t in taus], "-o", ms=3, lw=1.4, color=INK)
        axes[0].set_ylabel("do-complexity D")
        axes[1].set_ylabel("CF-faith (Pearl, hard)")
        axes[2].set_ylabel("Kendall τ of D ranking\nvs τ = 1e-3·scale")
        axes[2].set_ylim(0, 1.05)
        for ax in axes:
            ax.set_xscale("log")
            ax.set_xlabel("tolerance τ (× channel scale)")
        fig.legend(
            *axes[0].get_legend_handles_labels(),
            loc="upper center",
            bbox_to_anchor=(0.5, 1.12),
            ncol=4,
            fontsize=6.5,
        )
        fig.tight_layout()
        path = self._save(fig, "fig6_tolerance")
        plt.close(fig)
        self.record(
            "Figure 6",
            path,
            "Tolerance choices do not drive conclusions: D and CF-faith are flat for most methods "
            "from τ = 1e-5 to 1e-2; the action method's D falls from 19 (τ = 1e-3) to 12 (1e-2) "
            "and 8 (0.1) and its CF-faith rises at 0.1, but the D ranking stays stable across the "
            "range (Kendall τ ≥ 0.94).",
            ["robustness", "core_manifest"],
        )
        return path

    def fig7_graph_error(self) -> Path:
        plt = self._fig()
        d = self.load("discovery")
        rows = {r["method"]: r for r in d["rows"]}
        fig, ax = plt.subplots(figsize=(6.0, 3.2))
        groups = {"discovered graph (R4)": SLOT[0], "corrupted true graph (R4)": SLOT[1]}
        dense: list[tuple[float, float, str]] = []
        sparse: list[tuple[float, float, str]] = []
        for p in d["points"]:
            if (
                p["method"].startswith("ActionRecourse[R3")
                or "R5" in p["method"]
                or p["f1"] is None
            ):
                continue
            g = "corrupted true graph (R4)" if p["corrupted"] else "discovered graph (R4)"
            ax.plot(
                p["f1"], p["success"], "o", ms=4, color=groups[g], alpha=0.55, mec="white", mew=0.5
            )
        for m, r in rows.items():
            if r["regime"] != "R4" or r.get("graph_f1") is None:
                continue
            g = "corrupted true graph (R4)" if "corrupted" in m else "discovered graph (R4)"
            f1, w = r["graph_f1"][0], r["world_success_itt"]
            ax.plot([f1, f1], w[1:], color=groups[g], lw=1.2)
            ax.plot(f1, w[0], "D", ms=6, color=groups[g], mec=INK, mew=0.6, zorder=4)
            (dense if f1 > 0.7 else sparse).append((f1, w[0], short(m).replace("AR ", "")))
        _label_column(ax, dense, 1.04, 0.05)
        for f1, y, text in sparse:
            ax.annotate(
                text, (f1, y), xytext=(5, 3), textcoords="offset points", fontsize=6, color=INK
            )
        for m, ls in (
            ("ActionRecourse[R3 masked-linear]", "-"),
            ("ActionRecourse[R5 oracle]", ":"),
        ):
            if m in rows:
                y = rows[m]["world_success_itt"][0]
                ax.axhline(y, color=INK2, lw=0.8, ls=ls)
                ax.text(
                    0.01,
                    y + 0.015,
                    f"{short(m)} (true graph{'' if 'R3' in m else ', true mechanism'})",
                    fontsize=6,
                    color=INK2,
                )
        h = [plt.Line2D([], [], marker="o", ls="", color=c, label=g) for g, c in groups.items()]
        h.append(
            plt.Line2D(
                [], [], marker="D", ls="", color="white", mec=INK, label="method mean (95% CI)"
            )
        )
        ax.legend(handles=h, loc="lower left", bbox_to_anchor=(0.05, 0.0), fontsize=6.5)
        ax.set_xlim(-0.03, 1.32)
        ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
        ax.set_ylim(0, 1.05)
        ax.set_xlabel("graph F1 against the true graph (per world)")
        ax.set_ylabel("world success (ITT)")
        H1 = next(h for h in d["hypotheses"] if h["hypothesis"].startswith("H1"))
        ax.set_title(
            f"Spearman ρ(F1, success) = {_ci(H1['estimate'], '+.2f')}",
            fontsize=7,
            loc="left",
            color=INK,
        )
        path = self._save(fig, "fig7_graph_error")
        plt.close(fig)
        self.record(
            "Figure 7",
            path,
            "Recourse tolerates spurious edges but not missing ones: world success rises with "
            "graph F1 across discovered and corrupted graphs (H1, ρ = +0.36 [+0.11, +0.59]).",
            ["discovery", "discovery_frozen"],
        )
        return path

    # --------------------------------------------------------------------------- appendix
    def _write_appendix(self, name: str, lines: list[str]) -> Path:
        path = self.out / "appendix" / f"{name}.md"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return path

    def _run_infos(self) -> list[dict[str, Any]]:
        if "_run_infos" not in self._cache:
            self._cache["_run_infos"] = [
                {**read_json(Path(r) / "run_info.json"), "run_dir": r}
                for r in self.load("core")["runs"]
            ]
        return self._cache["_run_infos"]

    def appendix_classifiers(self) -> Path:
        """Appendix D: classifier accuracy and calibration per family × architecture."""
        rows: dict[tuple[str, str], list[tuple[float, ...]]] = {}
        for i in self._run_infos():
            c = i["classifier"]
            fam = Path(i["world_dir"]).name.split("_")[0]
            rows.setdefault((c["architecture"], fam), []).append(
                (
                    c["test"]["accuracy"],
                    c["test"]["ece"],
                    c["test"]["nll"],
                    c["shift_uniform_innovations"]["accuracy"],
                    c["spec"]["train_seconds"],
                )
            )
        lines = [
            "# Appendix table D: classifiers in the core study",
            "",
            "One classifier per world × architecture, trained once with seed 101 on the world's "
            "training split (4,000 units) and tested on its held-out split (1,000 units). "
            "Accuracy: mean [min, max] over the family's 20 test worlds. *Shifted*: accuracy on "
            "500 units simulated with uniform instead of the world's innovations. "
            "*< 0.6*: classifiers with test accuracy below 0.6.",
            "",
            "| architecture | family | worlds | test accuracy | < 0.6 | ECE | NLL | shifted accuracy "
            "| train s |",
            "|---|---|---|---|---|---|---|---|---|",
        ]
        for (arch, fam), v in sorted(rows.items()):
            a = np.array(v)
            lines.append(
                f"| {arch.upper()} | {fam} | {len(v)} | {a[:, 0].mean():.3f} "
                f"[{a[:, 0].min():.3f}, {a[:, 0].max():.3f}] | {int((a[:, 0] < 0.6).sum())} | "
                f"{a[:, 1].mean():.3f} | {a[:, 2].mean():.3f} | {a[:, 3].mean():.3f} | "
                f"{a[:, 4].mean():.0f} |"
            )
        allv = np.array([x for v in rows.values() for x in v])
        lines += [
            "",
            f"Overall: {len(allv)} classifiers, mean test accuracy {allv[:, 0].mean():.3f}; "
            f"{int((allv[:, 0] < 0.6).sum())} below 0.6, {int((allv[:, 0] < 0.55).sum())} below "
            f"0.55, {int((allv[:, 0] >= 0.7).sum())} at or above 0.7.",
        ]
        path = self._write_appendix("tableD_classifiers", lines)
        self.record(
            "Appendix table D",
            path,
            "Classifier accuracy varies by world: spring worlds are easy (≈ 0.95); 37 of 200 "
            "classifiers are below 0.6, most near chance.",
            ["core"],
            "per-run run_info.json of the 200 core runs listed in the core report",
        )
        return path

    def appendix_explainers(self) -> Path:
        """Appendix E: resolved explainer configurations of the core study."""
        cfg = read_json(Path(self.load("core")["runs"][0]) / "config.resolved.json")
        lines = [
            "# Appendix table E: explainer configurations (core study, resolved)",
            "",
            f"From `config.resolved.json` of the core runs. Budget per unit: "
            f"{cfg['budget']['max_queries']:,} model queries, {cfg['budget']['time_limit_s']} s, "
            f"{cfg['budget']['max_reference']} reference trajectories. Stochastic methods "
            "(Wachter, NativeGuide, LatentCF) run once per explainer seed (501–503); "
            "deterministic methods run once, with the first seed recorded.",
            "",
            "| # | method | regime | seed | mechanism | parameters |",
            "|---|---|---|---|---|---|",
        ]
        for n, e in enumerate(cfg["explainers"], 1):
            params = {k: v for k, v in (e.get("params") or {}).items() if k != "label"}
            label = (e.get("params") or {}).get("label") or e["name"]
            mech = e.get("mechanism")
            mech_s = (
                ", ".join(f"{k}={v}" for k, v in mech.items() if v is not None) if mech else "–"
            )
            ps = ", ".join(f"{k}={v}" for k, v in params.items()) or "defaults"
            lines.append(
                f"| {n} | {label} | {e.get('regime')} | {e.get('seed')} | {mech_s} | {ps} |"
            )
        ev = cfg.get("evaluation", {})
        lines += [
            "",
            f"Readings: {ev.get('readings')}; action-native methods also read as if undeclared: "
            f"{ev.get('readings_for_native')}. Constraints: {ev.get('constraints')}.",
        ]
        path = self._write_appendix("tableE_explainers", lines)
        self.record(
            "Appendix table E",
            path,
            "Every method ran under the same per-unit budget and reference data; settings are the "
            "frozen campaign configuration.",
            ["core"],
            "config.resolved.json of the first core run",
        )
        return path

    def appendix_failures(self) -> Path:
        """Appendix H: explainer status and outcome attribution (core study)."""
        core = self.load("core")
        mon = next(c for c in self.load("monitoring")["campaigns"] if c["name"] == "campaign_core")
        status, tax = mon["status"], core["taxonomy"]
        st_keys = sorted({k for v in status.values() for k in v})
        tx_keys = [
            "success",
            "replay_mismatch",
            "outcome_disagreement",
            "invalid_action",
            "optimization",
            "no_proposal",
            "no_action",
        ]
        order = sorted(tax, key=lambda m: (core["table"][m]["is_control"], m))
        lines = [
            "# Appendix table H: failure taxonomy (core study)",
            "",
            "**Explainer status** (explanations over all units and seeds; from the monitoring "
            "summary).",
            "",
            "| method | " + " | ".join(st_keys) + " |",
            "|---|" + "---|" * len(st_keys),
        ]
        for m in order:
            mark = " ‡" if core["table"][m]["is_control"] else ""
            lines.append(
                f"| {m}{mark} | "
                + " | ".join(f"{status.get(m, {}).get(k, 0):,}" for k in st_keys)
                + " |"
            )
        lines += [
            "",
            "**Outcome attribution** (`twist.evaluation.protocol.attribute_outcome`; share of flip "
            "candidates, checked in this order). *no_proposal*: nothing returned. "
            "*invalid_action*: the action failed validation. *no_action*: no action could be "
            "read. *success*: the replay reaches the world target. Otherwise: *optimization*, "
            "the proposal does not flip the classifier; *replay_mismatch*, it does but the "
            "replay does not; *outcome_disagreement*, the replay flips the classifier but "
            "misses the world target.",
            "",
            "| method | " + " | ".join(tx_keys) + " |",
            "|---|" + "---|" * len(tx_keys),
        ]
        for m in order:
            mark = " ‡" if core["table"][m]["is_control"] else ""
            lines.append(
                f"| {m}{mark} | " + " | ".join(f"{tax[m].get(k, 0):.3f}" for k in tx_keys) + " |"
            )
        skipped: dict[str, int] = {}
        for k, n in mon["skipped_explainers"].items():
            skipped[json.loads(k)["explainer"]] = skipped.get(json.loads(k)["explainer"], 0) + n
        lines += [
            "",
            "**Skipped by design** (runs; partially observed worlds, where these methods would "
            "abduct from observations with the oracle mechanism): "
            + ", ".join(f"{m} {n}" for m, n in sorted(skipped.items()))
            + ".",
            "",
            "‡ control.",
        ]
        path = self._write_appendix("tableH_failures", lines)
        self.record(
            "Appendix table H",
            path,
            "Trajectory explainers fail mainly by replay mismatch (32–79% of candidates); action "
            "methods mainly by invalid actions (12–15%) and outcome disagreement (14–19%).",
            ["core", "monitoring"],
        )
        return path

    def appendix_ablations(self) -> Path:
        """Appendix I: the kept ablations, from the frozen reports."""
        core, rob = self.load("core"), self.load("robustness")
        t, paired = core["table"], core["paired"]

        def pair(a: str, b: str) -> str:
            for p in paired:
                if (p["a"], p["b"]) == (a, b):
                    return _paired(p)
                if (p["a"], p["b"]) == (b, a):
                    q = dict(p)
                    q["mean_diff"] = -p["mean_diff"]
                    q["ci"] = [-p["ci"][1], -p["ci"][0]]
                    return _paired(q)
            return "–"

        r3, r4l = "ActionRecourse[R3 masked-linear]", "ActionRecourse[R4 lasso]"
        r4p, r5 = "ActionRecourse[R4 pcmci a=0.01]", "ActionRecourse[R5 oracle]"
        lines = [
            "# Appendix table I: ablations kept in the campaign",
            "",
            "## I.1 Exact against estimated mechanism, and true against discovered graph (core)",
            "",
            "Paired differences of ITT world success on shared units (R5 does not run on "
            "partially observed worlds, so its comparisons use the 80 observed-state worlds).",
            "",
            "| comparison | what changes | difference [95% CI] |",
            "|---|---|---|",
            f"| R5 oracle − R4 lasso | exact vs estimated mechanism | {pair(r5, r4l)} |",
            f"| R5 oracle − R3 masked-linear | exact vs fitted parameters, true graph | "
            f"{pair(r5, r3)} |",
            f"| R5 oracle − R4 PCMCI | exact vs discovered graph + fit | {pair(r5, r4p)} |",
            f"| R3 masked-linear − R4 PCMCI | true vs discovered graph, linear fit | "
            f"{pair(r3, r4p)} |",
            f"| R3 masked-linear − R4 lasso | true graph vs lasso-selected graph | "
            f"{pair(r3, r4l)} |",
            f"| R4 lasso − R4 PCMCI | two estimated graphs | {pair(r4l, r4p)} |",
            "",
            "## I.2 Declared action without vs with feasibility constraints (R5 vs R6)",
            "",
            "Not a clean ablation: the R6 control also plans on the world label (objective "
            "`world`), searches more start times and uses longer actions (Appendix E). It bounds "
            "the combined effect of constraints and world-objective planning. "
            "PearlSCMRecourse is the R5 positive control, for reference.",
            "",
            "| method | A | C | world success (ITT) | feasible | safe-world success |",
            "|---|---|---|---|---|---|",
        ]
        for m in (r5, "PearlSCMRecourse", "OracleActionRecourse"):
            v = t[m]
            lines.append(
                f"| {m} | {_ci(v['A'])} | {_ci(v['C'])} | {_ci(v['world_success_itt'])} | "
                f"{_ci(v['feasible'])} | {_ci(v['safe_world_success'])} |"
            )
        lines += [
            "",
            "## I.3 Feasibility without replay (core)",
            "",
            "A feasibility check alone accepts most actions; replaying them shows how few reach "
            "the world target. *gap* = feasible − safe-world success (point estimates).",
            "",
            "| method | feasible | safe-world success | gap |",
            "|---|---|---|---|",
        ]
        for m in sorted(t, key=lambda m: (t[m]["is_control"], m)):
            if m == "NoActionAbstain":
                continue
            f, sw = t[m]["feasible"], t[m]["safe_world_success"]
            mark = " ‡" if t[m]["is_control"] else ""
            lines.append(f"| {m}{mark} | {_ci(f)} | {_ci(sw)} | {f[0] - sw[0]:.2f} |")
        lines += [
            "",
            "## I.4 Tolerance range (robustness study, 20 worlds × GRU)",
            "",
            "`D` and hard Pearl CF-faith at change tolerance τ "
            "(× channel scale). Kendall τ of the `D` ranking against τ = 1e-3: "
            + ", ".join(
                f"{k}: {rob['ranking_stability'][k]:.2f}"
                for k in sorted(rob["ranking_stability"], key=float)
            )
            + ".",
            "",
        ]
        taus = sorted(rob["cards"][0]["tolerance_profile"], key=float)
        lines += [
            "| method | "
            + " | ".join(f"D @ {x}" for x in taus)
            + " | "
            + " | ".join(f"CF-faith @ {x}" for x in taus)
            + " |",
            "|---|" + "---|" * (2 * len(taus)),
        ]
        for c in rob["cards"]:
            tp = c["tolerance_profile"]
            lines.append(
                f"| {c['method']} | "
                + " | ".join(f"{tp[x]['D']:.1f}" for x in taus)
                + " | "
                + " | ".join(
                    "–"
                    if tp[x]["cf_faith"] is None or not np.isfinite(tp[x]["cf_faith"])
                    else f"{tp[x]['cf_faith']:.2f}"
                    for x in taus
                )
                + " |"
            )
        lines += [
            "",
            "## I.5 Uncertainty, stability and calibration (robustness study)",
            "",
            "| method | p_robust | action stability | calibration gap | ECE | brittle |",
            "|---|---|---|---|---|---|",
        ]
        for c in rob["cards"]:
            cal = c.get("calibration") or {}
            stab = (c.get("stability") or {}).get("action_stability")

            def num(v: Any) -> str:
                return "–" if v is None else f"{v:.2f}"

            lines.append(
                f"| {c['method']} | {_ci(c.get('p_robust'))} | {num(stab)} | "
                f"{num(cal.get('abs_gap'))} | {num(cal.get('ece'))} | "
                f"{'yes' if c.get('brittle') else 'no'} |"
            )
        lines += [
            "",
            "No-declaration (A1) and discovery results are appendix tables A1 and A2. Hard vs soft "
            "CF-faith and the label-site contrast are in `tableI_report_time.md`.",
        ]
        path = self._write_appendix("tableI_ablations", lines)
        self.record(
            "Appendix table I",
            path,
            "The exact mechanism adds little over a fitted one (R5 − R4 lasso +0.04 [0.02, 0.08]); "
            "feasibility checks alone accept most trajectory-explainer actions that replay shows "
            "fail; tolerance choices leave the D ranking stable.",
            ["core", "robustness"],
        )
        return path

    def appendix_report_time(self) -> Path | None:
        """Appendix I (cont.): report-time ablations and post hoc checks, if configured."""
        if "report_time" not in self.src:
            return None
        md = self.src["report_time"].with_suffix(".md")
        path = self.out / "appendix" / "tableI_report_time.md"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(md.read_text(encoding="utf-8"), encoding="utf-8")
        self.record(
            "Appendix table I (report-time)",
            path,
            str(self.cfg.get("report_time_claim", "")),
            ["report_time"],
            f"copy of {md}",
        )
        return path

    def appendix_compute(self) -> Path:
        """Appendix K: compute used by the campaign."""
        jobs = self.cfg.get("compute", {}).get("jobs", [])
        mon = self.load("monitoring")["campaigns"]
        lines = [
            "# Appendix table K: compute",
            "",
            str(self.cfg.get("compute", {}).get("hardware", "")),
            "",
            "| SLURM job | study | CPUs | elapsed | ≈ SBU | note |",
            "|---|---|---|---|---|---|",
        ]
        for j in jobs:
            lines.append(
                f"| {j['job']} | {j['study']} | {j['cpus']} | {j['elapsed']} | {j['sbu']} | "
                f"{j.get('note', '')} |"
            )
        lines += [
            "",
            f"Total ≈ {sum(j['sbu'] for j in jobs)} SBU.",
            "",
            "**Per-run wall clock** (one world × classifier task, one CPU thread):",
            "",
            "| study | runs | median s | p90 s | max s | total CPU h |",
            "|---|---|---|---|---|---|",
        ]
        for c in mon:
            rs = c.get("run_seconds") or {}
            if rs:
                lines.append(
                    f"| {c['name']} | {c['finished_runs']} | {rs['median']:.0f} | "
                    f"{rs['p90']:.0f} | {rs['max']:.0f} | {rs['total_cpu_h']:.1f} |"
                )
        core = next(c for c in mon if c["name"] == "campaign_core")
        lines += [
            "",
            "**Explainer seconds per explanation** (core study):",
            "",
            "| method | median | p90 | max |",
            "|---|---|---|---|",
        ]
        for m, v in sorted(core["runtime_per_explanation"].items()):
            lines.append(f"| {m} | {v['median']:.3f} | {v['p90']:.3f} | {v['max']:.3f} |")
        path = self._write_appendix("tableK_compute", lines)
        self.record(
            "Appendix table K",
            path,
            "The campaign used ≈ 182 SBU of CPU time (plus ≈ 22 SBU for the suite builds); no GPU.",
            ["monitoring"],
            "SLURM figures from sacct, listed in configs/paper.yaml",
        )
        return path

    # --------------------------------------------------------------------------- all
    def build(self) -> list[Path]:
        steps: list[Callable[[], Path]] = [
            self.table1_design,
            self.table2_outcomes,
            self.table3_robustness,
            self.table4_traceability,
            self.table_a1,
            self.table_discovery,
            self.fig1_flow,
            self.fig2_pareto,
            self.fig3_access,
            self.fig4_robustness,
            self.fig5_case_study,
            self.fig6_tolerance,
            self.fig7_graph_error,
            self.appendix_classifiers,
            self.appendix_explainers,
            self.appendix_failures,
            self.appendix_ablations,
            self.appendix_compute,
        ]
        out = [s() for s in steps]
        if (extra := self.appendix_report_time()) is not None:
            out.append(extra)
        out.append(self.write_manifest())
        (self.out / "BUILD.txt").write_text(
            f"built {utc_timestamp()} by scripts/make_paper_figures.py at {self.commit}\n",
            encoding="utf-8",
        )
        return out
