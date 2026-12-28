"""Publication contracts on the same sealed synthetic inputs as Phase 9G.2."""

import csv
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import matplotlib as mpl
import numpy as np
import pytest
from matplotlib._pylab_helpers import Gcf
from matplotlib.backends.backend_agg import FigureCanvasAgg
from PIL import Image

from al_discovery import analysis_input
from al_discovery.analysis_export import run_analysis
from al_discovery.analysis_input import AnalysisConfig
from al_discovery.preflight_environment import ROOT
from al_discovery.visualization import figures
from al_discovery.visualization.inputs import Analysis, load_analysis
from al_discovery.visualization.publication import generate_publication
from al_discovery.visualization.style import STYLES
from test_analysis import _fixture_profile, _hashes, evidence

CLI = ROOT / "scripts/generate_figures.py"


@pytest.fixture(scope="module")
def exports(evidence: Path, tmp_path_factory: pytest.TempPathFactory) -> Path:
    folder = tmp_path_factory.mktemp("synthetic") / "analysis"
    with patch.object(analysis_input, "load_environment_profile", _fixture_profile):
        run_analysis(evidence, folder, AnalysisConfig())
    return folder


@pytest.fixture(scope="module")
def data(exports: Path) -> Analysis:
    return load_analysis(exports)


def _reseal(folder: Path, path: Path) -> None:
    manifest = folder / "manifest.json"
    values = json.loads(manifest.read_bytes())
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    values["tables"][path.name]["sha256"] = digest
    manifest.write_text(json.dumps(values))


@pytest.mark.parametrize("damage", [
    "missing", "extra", "link", "hash", "duplicate", "columns", "truncated",
    "count", "config", "bootstrap", "duplicate_header",
])
def test_bad_inputs(exports: Path, tmp_path: Path, damage: str) -> None:
    folder = shutil.copytree(exports, tmp_path / "input")
    path = folder / "learning_curves.csv"
    manifest = folder / "manifest.json"
    if damage == "missing":
        path.unlink()
    elif damage == "extra":
        (folder / "other.csv").touch()
    elif damage == "link":
        path.unlink()
        path.symlink_to(exports / path.name)
    elif damage == "hash":
        path.write_bytes(path.read_bytes() + b"\n")
    elif damage in ("count", "config", "bootstrap"):
        values = json.loads(manifest.read_bytes())
        if damage == "count":
            values["tables"][path.name]["rows"] -= 1
        elif damage == "bootstrap":
            values["bootstrap"]["quantiles"] = [0.05, 0.95]
        else:
            values["design"]["batch_size"] = 10
        manifest.write_text(json.dumps(values))
    else:
        lines = path.read_text().splitlines()
        if damage == "duplicate":
            lines[1] = lines[2]
        elif damage == "truncated":
            lines.pop()
        elif damage == "duplicate_header":
            lines[0] += ",strategy"
        else:
            lines[0] = lines[0].replace("accuracy_mean", "accuracy")
        path.write_text("\n".join(lines))
        _reseal(folder, path)
    before = _hashes(folder)
    output = tmp_path / "output"
    with pytest.raises(ValueError):
        generate_publication(folder, output)
    assert not output.exists()
    assert _hashes(folder) == before


@pytest.mark.parametrize(("name", "field", "value"), [
    ("learning_curves", "accuracy_mean", "NaN"),
    ("learning_curves", "accuracy_mean", "1.01"),
    ("discovery_curves", "discovery_probability", "0.5"),
    ("acquisition_curves", "acquired_missing_count_mean", "3"),
    ("strategy_summary", "unsuccessful_rate", "-1"),
    ("class_summary", "n", "9"),
    ("paired_runs", "right_censored", "False"),
    ("paired_effects", "ci_high", "-1"),
    ("paired_effects", "strategy_unsuccessful_rate", "0.5"),
    ("leave_one_seed_out", "n_pairs", "99"),
    ("leave_one_class_out", "difference", "0.3"),
    ("exploratory_associations", "correlation", "-1.2"),
    ("runtime_decomposition", "fit_seconds", "-1"),
    ("runtime_efficiency", "fit_seconds_share", "0.5"),
    ("pareto_membership", "nondominated", "True"),
])
def test_resealed_numerical_damage(
    exports: Path, tmp_path: Path, name: str, field: str, value: str
) -> None:
    folder = shutil.copytree(exports, tmp_path / "input")
    path = folder / f"{name}.csv"
    with path.open(newline="") as stream:
        rows = list(csv.reader(stream))
    rows[1][rows[0].index(field)] = value
    with path.open("w", newline="") as stream:
        csv.writer(stream).writerows(rows)
    _reseal(folder, path)
    with pytest.raises(ValueError):
        load_analysis(folder)


def test_strategy_identities_and_steps(data: Analysis) -> None:
    expected = [
        ("Random", "#475569", "o"), ("Least confidence", "#007967", "s"),
        ("Margin", "#3769C7", "^"), ("Entropy", "#A43882", "D"),
        ("Greedy k-center", "#CA570C", "v"),
    ]
    assert [s[:3] for s in STYLES.values()] == expected
    fig = figures.discovery_probability(data)
    assert isinstance(fig.canvas, FigureCanvasAgg)
    full, early = fig.axes
    assert len(full.lines) == len(early.lines) == 5
    for line, identity in zip(full.lines, expected, strict=True):
        assert (line.get_label(), line.get_color(), line.get_marker()) == identity
        assert line.get_drawstyle() == "steps-post"
        assert list(line.get_xdata()) == list(range(0, 101, 5))
    np.testing.assert_allclose(full.lines[0].get_ydata(), [0] * 10 + [80] * 10 + [90])
    assert list(early.lines[0].get_xdata()) == [0, 5, 10, 15, 20, 25]


def test_coordinate_units_and_intervals(data: Analysis) -> None:
    cost, area = figures.paired_effects(data).axes
    np.testing.assert_allclose(cost.lines[3].get_xdata(), [-53.5, -14.5])
    np.testing.assert_allclose(cost.lines[4].get_xdata(), [-32.5])
    np.testing.assert_allclose(area.lines[5].get_xdata(), [9.75, 9.75])
    np.testing.assert_allclose(area.lines[6].get_xdata(), [9.75])
    accuracy, f1 = figures.classification_learning(data).axes
    np.testing.assert_allclose(accuracy.lines[3].get_ydata(), [50] + [60] * 20)
    np.testing.assert_allclose(f1.lines[0].get_ydata(), [45] * 21)
    recall, quantity = figures.missing_class_learning(data).axes
    assert recall.lines[0].get_ydata()[-1] == pytest.approx(22.5)
    assert quantity.lines[0].get_ydata()[-1] == 0.9


def test_heatmaps(data: Analysis) -> None:
    a, b = figures.class_specific_performance(data).axes[:2]
    for ax, columns in ((a, 4), (b, 5)):
        assert [t.get_text() for t in ax.get_yticklabels()] == [
            "Airplane", "Automobile", "Bird", "Cat", "Deer",
            "Dog", "Frog", "Horse", "Ship", "Truck",
        ]
        assert len(ax.texts) == 10 * columns
    assert a.collections[0].norm(0) == 0.5
    values = a.collections[0].get_array().reshape(10, 4)
    np.testing.assert_allclose(values[:, 2], 9.75)
    np.testing.assert_allclose(b.collections[0].get_array().reshape(10, 5)[:, 0], 22.5)


def test_correlations_and_ranges(data: Analysis) -> None:
    first, second = figures.exploratory_associations(data).axes
    for ax in (first, second):
        assert ax.get_xlim() == (-1, 1)
        unavailable = [t for t in ax.texts if t.get_text() == "N/A"]
        dots = [line for line in ax.lines if line.get_marker() != "None"]
        assert len(unavailable) + len(dots) == 15
        assert any(t.get_position()[1] == 1 for t in unavailable)
    cost, area = figures.robustness(data).axes
    np.testing.assert_allclose(cost.lines[7].get_xdata(), [0, 0])
    np.testing.assert_allclose(cost.lines[8].get_xdata(), [-40 / 90, 40 / 90])
    np.testing.assert_allclose(area.lines[9].get_xdata(), [9.75])


def test_runtime_stacks_and_ties(data: Analysis) -> None:
    bars, scatter = figures.computational_efficiency(data).axes
    assert len(bars.containers) == 7
    assert all(len(group) == 5 for group in bars.containers)
    for i, group in enumerate(bars.containers):
        assert all(bar.get_width() == (4.5 if i == 6 else 0) for bar in group)
    rings = [line for line in scatter.lines if line.get_markerfacecolor() == "none"]
    assert len(rings) == 1
    assert rings[0].get_xdata()[0] == 4.5
    assert rings[0].get_ydata()[0] == pytest.approx(59.75)
    assert {s.label for s in STYLES.values()} <= {t.get_text() for t in scatter.texts}


def test_nonzero_components(data: Analysis, monkeypatch: pytest.MonkeyPatch) -> None:
    row = data.row("runtime_efficiency", "entropy")
    fields = ("initialization", "fit", "pool_prediction", "acquisition",
              "annotation", "evaluation", "bookkeeping")
    for i, field in enumerate(fields, 1):
        monkeypatch.setitem(row, f"{field}_seconds_mean", i / 10)
    bars = figures.computational_efficiency(data).axes[0]
    for i, group in enumerate(bars.containers, 1):
        assert group[3].get_width() == pytest.approx(i / 10)
        assert group[3].get_x() == pytest.approx(sum(range(i)) / 10)


def test_no_overwrite(exports: Path, tmp_path: Path) -> None:
    link = tmp_path / "alias"
    link.symlink_to(exports)
    for path in (exports, exports / "nested", link / "nested"):
        with pytest.raises(ValueError, match="outside"):
            generate_publication(exports, path)
    with pytest.raises(FileExistsError):
        generate_publication(exports, tmp_path)
    assert not (exports / "nested").exists()


def test_publication_package(exports: Path, tmp_path: Path) -> None:
    before = _hashes(exports)
    first, second = tmp_path / "first", tmp_path / "second"
    managers = Gcf.get_all_fig_managers()
    with mpl.rc_context({"font.size": 22, "axes.facecolor": "pink"}):
        generate_publication(exports, first)
        assert mpl.rcParams["font.size"] == 22
        assert mpl.rcParams["axes.facecolor"] == "pink"
    assert Gcf.get_all_fig_managers() == managers
    subprocess.run(
        [sys.executable, CLI, "--input-dir", exports, "--output-dir", second],
        env={**os.environ, "MPLBACKEND": "Agg", "DISPLAY": ""}, check=True,
    )
    assert _hashes(first) == _hashes(second)
    assert before == _hashes(exports)
    manifest = json.loads((first / "manifest.json").read_bytes())
    assert manifest["analysis_manifest_sha256"] == before[Path("manifest.json")]
    assert manifest["analysis"] == json.loads((exports / "manifest.json").read_bytes())
    for source, digest in manifest["source_sha256"].items():
        assert hashlib.sha256((ROOT / source).read_bytes()).hexdigest() == digest
    assert manifest["output_sha256"] == {
        p.as_posix(): h for p, h in _hashes(first).items() if p.name != "manifest.json"
    }
    assert len(manifest["output_sha256"]) == 29
    assert (first / "captions.md").read_text().count("## Figure ") == 8
    assert len(figures.FIGURES) == 8
    for name in figures.FIGURES:
        with Image.open(first / "figures" / f"{name}.png") as image:
            assert image.info["dpi"] == pytest.approx((300, 300), abs=0.01)
            image.verify()
        pdf = (first / "figures" / f"{name}.pdf").read_bytes()
        assert pdf.startswith(b"%PDF-") and pdf.rstrip().endswith(b"%%EOF")
        assert b"/FontFile2" in pdf and b"/Subtype /Image" not in pdf
        assert b"/CreationDate" not in pdf and b"/ModDate" not in pdf
    tables = sorted((first / "tables").glob("*.csv"))
    assert len(tables) == 6
    for i, path in enumerate(tables, start=1):
        assert path.name.startswith(f"T0{i}_")
        assert "| ---" in path.with_suffix(".md").read_text()
        with path.open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        assert rows and all(None not in row for row in rows)
        if i == 2:
            assert float(rows[0]["Misses (%)"]) == 10
        elif i == 3:
            assert float(rows[0]["Recall (%)"]) == 22.5
        elif i == 4:
            assert float(rows[6]["Full difference"]) == 100 * (0.5975 - 0.5)
        elif i == 5:
            assert float(rows[2]["Class max"]) == 40 / 90
        elif i == 6:
            assert rows[3]["nAULC frontier"] == "Yes"
            assert float(rows[0]["Bookkeeping (%)"]) == 100


def test_small_positive_recall_is_visible(data: Analysis, monkeypatch) -> None:
    row = data.row("class_summary", "random", 0)
    monkeypatch.setitem(row, "final_missing_recall_mean", 0.0004)
    panel = figures.class_specific_performance(data).axes[1]
    assert panel.texts[0].get_text() == "0.04"


def test_runtime_labels_include_both_coordinates(data: Analysis) -> None:
    panel = figures.computational_efficiency(data).axes[1]
    labels = [text.get_text() for text in panel.texts]
    for strategy in STYLES:
        row = data.row("pareto_membership", strategy, "naulc")
        value = f"{row['wall_seconds_mean']:.2f} s  /  {100 * row['metric_mean']:.2f}%"
        labels.remove(value)
