"""Week 11: paper-output helpers (labels, overlap notes, paired cells, results manifest)."""

import csv
from itertools import pairwise

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from twist.reporting.paper import Paper, _label_column, _overlaps, _paired, short


def test_short_names() -> None:
    assert short("ActionRecourse[R4 lasso]") == "AR R4 lasso"
    assert short("ActionRecourse[R4 corrupted m=0.5 s=0.5]") == "AR corrupt m=0.5 s=0.5"
    assert short("WachterReference") == "Wachter-ref"


def test_label_column_keeps_order_and_gap() -> None:
    fig, ax = plt.subplots()
    items = [(1.0, 0.50, "a"), (1.0, 0.51, "b"), (1.0, 0.20, "c"), (1.0, 0.52, "d")]
    _label_column(ax, items, 2.0, 0.05)
    ys = {t.get_text(): t.xyann[1] for t in ax.texts}
    order = sorted(ys, key=ys.get)
    assert order == ["c", "a", "b", "d"]  # vertical order of the points is kept
    gaps = [ys[b] - ys[a] for a, b in pairwise(order)]
    assert min(gaps) >= 0.05 - 1e-12
    plt.close(fig)


def test_overlaps_and_paired_cells() -> None:
    prof = {"1e-3": {"D": 100.0}, "1e-2": {"D": 100.0}}
    cards = [
        {"method": "NUN", "tolerance_profile": prof},
        {"method": "Wachter", "tolerance_profile": prof},
        {"method": "COMTE", "tolerance_profile": {"1e-3": {"D": 20.0}, "1e-2": {"D": 10.0}}},
    ]
    assert _overlaps(cards, "D", 0.5) == "overlapping: NUN, Wachter"
    assert _paired({"mean_diff": 0.25, "ci": [0.1, 0.4]}) == "+0.250 [+0.100, +0.400]"
    assert _paired(None) == "–"


def test_results_manifest_records_sources(tmp_path) -> None:
    src, cfg = tmp_path / "r.json", tmp_path / "c.yaml"
    src.write_text("{}")
    cfg.write_text("name: x\n")
    p = Paper(
        {
            "output_dir": str(tmp_path / "paper"),
            "sources": {"core": str(src)},
            "configs": {"core": str(cfg)},
        }
    )
    p.record("Table 9", tmp_path / "t.md", "a claim", ["core"])
    rows = list(csv.DictReader(p.write_manifest().open()))
    assert rows[0]["table_id"] == "Table 9" and rows[0]["claim"] == "a claim"
    assert "sha256" in rows[0]["result_file"] and str(cfg) in rows[0]["config_hash"]
