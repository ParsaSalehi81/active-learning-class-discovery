"""Headless diagnostic figures made solely from completed audit tables."""

from io import BytesIO
from pathlib import Path

from matplotlib import rc_context
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

from .random_audit import MethodResult
from .storage import publish

_STYLES = {
    "production": ("Production sampler", "#0072B2", "o"),
    "reference": ("Negative hypergeometric", "#D55E00", "x"),
}


def _style(axis: Axes) -> None:
    axis.spines[["top", "right"]].set_visible(False)
    axis.set_axisbelow(True)
    axis.grid(axis="y", color="#DBE1E6", linewidth=0.7)
    axis.xaxis.set_major_locator(MaxNLocator(nbins=10, integer=True))


def _save(figure: Figure, folder: Path, name: str) -> None:
    for extension in ("png", "pdf"):
        buffer = BytesIO()
        figure.savefig(buffer, format=extension, dpi=300)
        publish(folder / f"{name}.{extension}", buffer.getvalue())


def _probabilities(
    folder: Path, results: dict[str, MethodResult], survival: bool
) -> None:
    figure = Figure(figsize=(7.4, 4.8), layout="constrained")
    axis = figure.subplots()
    _style(axis)
    curve = results["production"].curve
    budgets = [row.budget for row in curve]
    theory = [
        row.theoretical_survival if survival else row.theoretical_discovery
        for row in curve
    ]
    zeros = []

    def positive(values: list[float], name: str) -> list[float | None]:
        if survival and 0 in values:
            zeros.append(f"{name} from {budgets[values.index(0)]}")
            return [value or None for value in values]
        return values

    axis.plot(
        budgets, positive(theory, "Theory"), color="#263643",
        label="Analytical reference", linewidth=1.6,
    )
    for method, (name, color, marker) in _STYLES.items():
        result = results[method]
        values = [
            row.empirical_survival if survival else row.empirical_discovery
            for row in result.curve
        ]
        axis.plot(
            budgets, positive(values, name), linestyle="none", marker=marker,
            color=color, markerfacecolor="none", markersize=7, markeredgewidth=1.4,
            label=f"{name} (n = {result.simulations:,})",
        )
    axis.set_xlabel("Additional annotations")
    if survival:
        axis.set_yscale("log")
        axis.set_xlim(-0.05 * budgets[-1], 1.05 * budgets[-1])
        axis.set_ylabel("Probability of no discovery (log scale)")
        axis.set_title("Survival without discovery", loc="left")
        if zeros:
            note = "Zero values omitted from the log scale\n" + " • ".join(zeros)
            figure.supxlabel(note, fontsize=9)
    else:
        axis.set_ylim(-0.025, 1.025)
        axis.set_ylabel("Cumulative discovery probability")
        axis.set_title("Discovery by completed batch", loc="left")
    axis.legend(frameon=False, loc="upper right" if survival else "lower right")
    _save(figure, folder, "survival" if survival else "discovery")


def _deviations(folder: Path, results: dict[str, MethodResult]) -> None:
    figure = Figure(figsize=(7.4, 5.6), layout="constrained")
    axes = figure.subplots(2, 1, sharex=True)
    for axis, (method, (name, color, marker)) in zip(axes, _STYLES.items()):
        _style(axis)
        result = results[method]
        axis.axhline(0, color="#263643", linewidth=1, linestyle="--")
        axis.plot(
            [row.budget for row in result.curve],
            [row.signed_difference for row in result.curve],
            color=color, marker=marker, markersize=5, linewidth=1.4,
        )
        axis.set_title(f"{name} (n = {result.simulations:,})", loc="left")
        axis.set_ylabel("Difference")
    axes[-1].set_xlabel("Additional annotations")
    figure.suptitle("Discovery probability  •  Empirical minus analytical")
    _save(figure, folder, "deviations")


def save_figures(folder: Path, results: dict[str, MethodResult]) -> None:
    """Publish three 300 DPI PNG and vector PDF pairs to a new directory."""
    folder.mkdir()
    style = {"font.size": 11, "pdf.fonttype": 42, "font.family": "DejaVu Sans"}
    with rc_context(style):
        _probabilities(folder, results, survival=False)
        _deviations(folder, results)
        _probabilities(folder, results, survival=True)
