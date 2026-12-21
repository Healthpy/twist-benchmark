"""Week 10: strengthened controls (world-outcome R6, calibrated mechanism-wrong edit), the
no-declaration ablation reading, hidden-world opt-in and config-hash stability."""

import numpy as np
import pytest
import torch

from twist.config import EvaluationConfig
from twist.evaluation.protocol import evaluate_explanations
from twist.explainers.mechanism_access.regimes import build_context
from twist.explainers.registry import build_explainer
from twist.explainers.structural_controls.scm_recourse import effect_error
from twist.mechanisms.misspecification import misspecify
from twist.replay import replay_pearl
from twist.worlds.labels import (
    ExposureLabel,
    MultiOutputLabel,
    OnsetLabel,
    ThresholdLabel,
    margin_torch,
)
from twist.worlds.shifts import perturb_mechanism

FAST = {"steps": 40, "t0_fracs": [0.3, 0.5], "duration": 3, "action_form": "interval"}


@pytest.fixture(scope="module")
def setup(control_world, tiny_classifier):
    world, x, _ = control_world
    idx = np.flatnonzero(tiny_classifier.predict(x[200:]) == 0)[:4] + 200
    return world, tiny_classifier, x[idx], [str(i) for i in idx], np.ones(len(idx), int)


def test_margin_torch_matches_numpy_for_every_label_type() -> None:
    x = np.random.default_rng(0).normal(size=(6, 20, 3))
    labels = [
        ThresholdLabel(channel=1, t_label=12, threshold=0.1),
        ExposureLabel(channel=0, t_start=-6, t_end=-1, threshold=-0.2, weights="ramp"),
        OnsetLabel(channel=2, t_start=10, t_end=-1, threshold=0.5),
        MultiOutputLabel(
            conditions=[
                ThresholdLabel(channel=0, t_label=-1, threshold=0.0),
                OnsetLabel(channel=1, t_start=5, t_end=15, threshold=0.3),
            ],
            combine="and",
        ),
    ]
    for lab in labels:
        np.testing.assert_allclose(margin_torch(lab, torch.as_tensor(x)).numpy(), lab.margin(x))


def test_world_objective_solves_in_the_world(setup) -> None:
    world, clf, xs, ids, tg = setup
    ctx = build_context("R6", clf, world)
    ex = build_explainer("OracleActionRecourse", objective="world", **FAST).explain(
        xs, ids, tg, ctx
    )
    for e, xf in zip(ex, xs, strict=True):
        assert e.selection_objective["objective"] == "world"
        if e.status.value == "ok":  # a unit it reports as solved is solved in the world
            assert world.label(replay_pearl(xf, e.action, world)[None])[0] == e.target


def test_world_objective_needs_the_oracle_world(setup) -> None:
    world, clf, xs, ids, tg = setup
    ctx = build_context(
        "R4", clf, world, mechanism=misspecify(world, "coefficients", 0.0), mechanism_label="m"
    )
    with pytest.raises(PermissionError):
        build_explainer("EstimatedActionRecourse", objective="world", **FAST).explain(
            xs, ids, tg, ctx
        )


def test_calibrated_misspecification(setup) -> None:
    world, clf, xs, ids, tg = setup
    assert effect_error(world, world) == pytest.approx(0.0)
    weak = effect_error(world, perturb_mechanism(world, rel_scale=0.5, seed=1), seed=1)
    strong = effect_error(world, perturb_mechanism(world, rel_scale=4.0, seed=1), seed=1)
    assert strong > weak
    ex = build_explainer(
        "PlausibleButMechanismWrongEdit", target_effect_error=0.5, steps=20, t0_fracs=[0.5]
    ).explain(xs, ids, tg, build_context("R5", clf, world))
    label = ex[0].mechanism
    assert "rel_scale=" in label and "effect_error=" in label  # calibration is traceable
    err = float(label.split("effect_error=")[1].split(")")[0])
    assert err >= 0.5 or "rel_scale=6" in label


def test_readings_for_native_adds_ablation_readings_only_when_asked(setup) -> None:
    world, clf, xs, ids, tg = setup
    ex = build_explainer("PearlSCMRecourse", steps=20, t0_fracs=[0.5]).explain(
        xs, ids, tg, build_context("R5", clf, world)
    )
    base = evaluate_explanations(world, clf, xs, ex, EvaluationConfig())
    assert {r["reading"] for r in base} == {"native"}
    abl = evaluate_explanations(world, clf, xs, ex, EvaluationConfig(readings_for_native=True))
    assert {r["reading"] for r in abl} == {"native", "first_change_atomic", "full_changed_schedule"}
    assert all(r["native_action"] for r in abl)  # reports keep the native row as primary


def test_off_ablation_switch_is_not_serialized() -> None:
    assert "readings_for_native" not in EvaluationConfig().model_dump()
    assert EvaluationConfig(readings_for_native=True).model_dump()["readings_for_native"] is True


def test_a1_ablation_table_pairs_native_with_its_readings(setup) -> None:
    from twist.evaluation.study import KEEP, a1_ablation

    world, clf, xs, ids, tg = setup
    ex = build_explainer("PearlSCMRecourse", steps=20, t0_fracs=[0.5]).explain(
        xs, ids, tg, build_context("R5", clf, world)
    )
    recs = evaluate_explanations(world, clf, xs, ex, EvaluationConfig(readings_for_native=True))
    rows = []
    for r in recs:  # the slim study records, as load_study_records builds them
        s = {k: r.get(k) for k in KEEP}
        s.update(
            cost=(r.get("costs") or {}).get("magnitude"),
            T=xs.shape[1],
            world_id="w",
            architecture="a",
            unit=r["factual_id"],
            explainer_seed=0,
            is_control=True,
            method_reading=r["reading"] == "native",
        )
        rows.append(s)
    a1 = a1_ablation(rows, n_boot=20)
    assert a1["methods"] == ["PearlSCMRecourse"]
    assert set(a1["tables"]) == {"native", "first_change_atomic", "full_changed_schedule"}
    for rd in ("first_change_atomic", "full_changed_schedule"):
        assert a1["paired"]["PearlSCMRecourse"][rd]["n_units"] == len(ids)
    # without the ablation readings there is nothing to tabulate
    assert a1_ablation([r for r in rows if r["reading"] == "native"], n_boot=20)["methods"] == []
