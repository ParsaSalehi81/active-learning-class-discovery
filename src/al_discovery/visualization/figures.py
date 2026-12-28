"""Eight primary figures. Coordinates come from validated, unrounded rows."""

import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator

from ..analysis import COST, PRIMARY
from ..efficiency import COMPONENTS
from ..exploratory import METHODS, PREDICTORS
from .inputs import BUDGETS, CLASSES, Analysis, omission_range
from .style import (
    ALTERNATIVES, COMPONENT_LABELS, INK, MUTED, STYLES, canvas, legend, panels,
    strategy_rows,
)

EFFECT_TITLES = ("Capped discovery cost", "Normalized accuracy area")
EFFECT_UNITS = ("Difference (annotations)", "Difference (percentage points)")
COMPONENT_COLORS = (
    "#223C55", "#3879AA", "#65BBB4", "#E6AE50", "#BD6C41", "#80659D", "#A9B6C2",
)


def _curve(
    ax: Axes, data: Analysis, table: str, field: str, unit: str, *,
    step: bool = False, end: int = 100,
) -> None:
    budgets = [b for b in BUDGETS if b <= end]
    for i, (s, style) in enumerate(STYLES.items()):
        values = [data.row(table, s, "all", b)[field] for b in budgets]
        scale = 1 if table == "acquisition_curves" else 100
        ax.plot(
            budgets, np.asarray(values) * scale, label=style.label,
            color=style.color, ls=style.line, lw=1.85, marker=style.marker,
            ms=5.8, markeredgecolor="white", markeredgewidth=0.65,
            markevery=(i, 5), drawstyle="steps-post" if step else "default",
        )
    ax.set_xticks(range(0, end + 1, 5 if end < 100 else 20))
    ax.set_xlim(-0.02 * end, 1.02 * end)
    ax.set(xlabel="Additional annotations", ylabel=unit)
    ax.grid(axis="y")
    if step:
        ax.set_ylim(-3, 103)
        ax.set_yticks(range(0, 101, 20))
    else:
        ax.yaxis.set_major_locator(MaxNLocator(nbins=6, min_n_ticks=3))
        ax.margins(y=0.09)
        if ax.get_ylim()[0] < 0:
            ax.set_ylim(bottom=-0.025 * ax.get_ylim()[1])


def discovery_probability(data: Analysis) -> Figure:
    """Right-continuous discovery steps including all capped misses."""
    fig = canvas("Cumulative probability of missing-class discovery")
    axes = panels(fig, ("Full annotation budget", "First five batches"))
    for ax, end in zip(axes, (100, 25), strict=True):
        _curve(ax, data, "discovery_curves", "discovery_probability",
               "Discovery probability (%)", step=True, end=end)
    legend(fig, axes[0].lines, 5)
    return fig


def classification_learning(data: Analysis) -> Figure:
    """Display classification means at the actual budgets."""
    fig = canvas("Classification performance across annotation budgets")
    a, b = panels(fig, ("Overall test accuracy", "Macro F1"))
    _curve(a, data, "learning_curves", "accuracy_mean", "Accuracy (%)")
    _curve(b, data, "learning_curves", "macro_f1_mean", "Macro F1 (%)")
    legend(fig, a.lines, 5)
    return fig


def missing_class_learning(data: Analysis) -> Figure:
    """Separate recall from the number of examples acquired."""
    fig = canvas("Missing-class recall and acquisition across annotation budgets")
    a, b = panels(fig, ("Test recall", "Cumulative acquisition"))
    _curve(a, data, "learning_curves", "missing_recall_mean", "Recall (%)")
    _curve(b, data, "acquisition_curves", "acquired_missing_count_mean",
           "Missing-class examples (mean)")
    legend(fig, a.lines, 5)
    return fig


def _effect_axes(fig: Figure, top: float) -> tuple[Axes, Axes]:
    axes = panels(fig, EFFECT_TITLES, left=0.18, top=top, gap=0.15)
    for i, ax in enumerate(axes):
        strategy_rows(ax, ALTERNATIVES, labels=i == 0)
        ax.axvline(0, color=MUTED, lw=1.1, ls="--", zorder=1)
        ax.set_xlabel(EFFECT_UNITS[i])
        ax.margins(x=0.1)
    return axes


def paired_effects(data: Analysis) -> Figure:
    """Show endpoints directly, including asymmetric percentile intervals."""
    fig = canvas("Paired effects relative to random sampling", 4.6)
    for ax, metric, direction in zip(
        _effect_axes(fig, 0.73), PRIMARY,
        ("← Lower cost is favorable", "Higher area is favorable →"), strict=True,
    ):
        ax.set_xlabel(f"{ax.get_xlabel()}\n{direction}")
        for i, s in enumerate(ALTERNATIVES):
            style = STYLES[s]
            row = data.row("paired_effects", s, metric, "all")
            suffix = "" if metric == COST else "_pp"
            low, high = (row[k + suffix] for k in ("ci_low", "ci_high"))
            ax.plot([low, high], [i, i], color=style.color, lw=2,
                    marker="|", ms=9, markeredgewidth=1.4)
            ax.plot(row["difference" + suffix], i, style.marker, ms=8,
                    color=style.color, markeredgecolor="white")
    fig.text(0.035, 0.837, "Mean differences and paired 95% bootstrap intervals",
             color=MUTED)
    fig.subplots_adjust(bottom=0.195)
    return fig


def _heatmap(
    ax: Axes, values: np.ndarray, strategies: tuple[str, ...], signed: bool,
) -> None:
    span = float(np.abs(values).max()) or 1.0
    mesh = ax.pcolormesh(
        values, cmap="BrBG" if signed else "viridis",
        vmin=-span if signed else 0, vmax=span,
        edgecolors="white", linewidth=1, rasterized=False,
    )
    ax.invert_yaxis()
    ax.spines[:].set_visible(False)
    ax.set_yticks(np.arange(len(CLASSES)) + 0.5, CLASSES)
    ax.set_xticks(np.arange(len(strategies)) + 0.5, [
        STYLES[s].label.replace(" ", "\n") for s in strategies
    ], fontsize=9)
    for (i, j), value in np.ndenumerate(values):
        rgb = np.array(mesh.to_rgba(value)[:3])
        linear = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
        light = linear @ [0.2126, 0.7152, 0.0722]
        text = f"{value:+.2f}" if signed else f"{value:.2f}"
        ax.text(j + 0.5, i + 0.5, text if float(text) else ("0" if value == 0 else f"{value:.2g}"),
                color="black" if light > 0.179 else "white",
                ha="center", va="center", fontsize=9.5)
    bar = ax.figure.colorbar(mesh, ax=ax, location="bottom", fraction=0.045,
                             pad=0.145, aspect=32)
    bar.outline.set_visible(False)
    bar.solids.set_rasterized(False)
    bar.locator = MaxNLocator(nbins=5, symmetric=signed)
    bar.update_ticks()


def class_specific_performance(data: Analysis) -> Figure:
    """Rows are the ten original CIFAR-10 IDs in ascending order."""
    fig = canvas("Performance by initially missing class", 6.7)
    a, b = panels(
        fig, ("Paired nAULC difference (pp)", "Final missing-class recall (%)"),
        left=0.108, top=0.825, gap=0.32,
    )
    fig.subplots_adjust(bottom=0.09)
    _heatmap(a, np.array([
        [data.row("paired_effects", s, "naulc", c)["difference_pp"]
         for s in ALTERNATIVES] for c in range(len(CLASSES))
    ]), ALTERNATIVES, True)
    _heatmap(b, np.array([
        [100 * data.row("class_summary", s, c)["final_missing_recall_mean"]
         for s in STYLES] for c in range(len(CLASSES))
    ]), tuple(STYLES), False)
    return fig


def exploratory_associations(data: Analysis) -> Figure:
    """Keep distinct method rows, with absent correlations outside the scale."""
    fig = canvas("Exploratory associations with final missing-class recall", 6.4)
    axes = panels(fig, ("Earlier discovery", "More missing-class examples"),
                  top=0.82, left=0.292, right=0.935, gap=0.24)
    for j, (ax, predictor) in enumerate(zip(axes, PREDICTORS, strict=True)):
        strategy_rows(ax, tuple(STYLES), labels=j == 0)
        ax.tick_params(axis="y", pad=101)
        ax.set_xticks([-1, -0.5, 0, 0.5, 1])
        ax.set(xlim=(-1, 1), xlabel="Within-class correlation")
        ax.axvline(0, color=MUTED, lw=1)
        for i, (s, style) in enumerate(STYLES.items()):
            if i:
                ax.axhline(i - 0.5, color="#D8E0E7", lw=0.7)
            for k, method in enumerate(METHODS):
                y = i + (k - 1) * 0.28
                if j == 0:
                    label = ("Centered", "Discovered only", "Ranked")[k]
                    ax.text(-0.045, y, label, transform=ax.get_yaxis_transform(),
                            ha="right", va="center", fontsize=8.5, color=MUTED)
                r = data.row("exploratory_associations", s, predictor,
                             "final_missing_recall", method)["correlation"]
                if r is None:
                    ax.text(1.055, y, "N/A", transform=ax.get_yaxis_transform(),
                            va="center", ha="center", color=MUTED, fontsize=8)
                else:
                    ax.plot(r, y, style.marker, color=style.color, ms=6.5,
                            clip_on=False, zorder=3)
    fig.text(0.035, 0.882, "N/A indicates an undefined correlation.", color=MUTED)
    return fig


def robustness(data: Analysis) -> Figure:
    """Use separate rows for full estimates and both omission ranges."""
    fig = canvas("Sensitivity of paired effects to seed and class omissions", 5.1)
    legend(fig, [
        Line2D([], [], color=INK, marker="o", ls="", label="Full estimate"),
        Line2D([], [], color=INK, marker="|", label="Seed omission range"),
        Line2D([], [], color=INK, marker="|", ls="--", label="Class omission range"),
    ], 3)
    for ax, metric in zip(_effect_axes(fig, 0.71), PRIMARY, strict=True):
        for i, s in enumerate(ALTERNATIVES):
            style = STYLES[s]
            for axis, offset, line in (("seed", -0.2, "-"), ("class", 0.2, "--")):
                bounds = omission_range(data, s, metric, axis)
                ax.plot(bounds, [i + offset] * 2, color=style.color, lw=1.8,
                        ls=line, marker="|", ms=7, markeredgewidth=1.4)
            field = "difference" if metric == COST else "difference_pp"
            ax.plot(data.row("paired_effects", s, metric, "all")[field], i,
                    style.marker, color=style.color, ms=7)
    fig.text(0.965, 0.837, "Ranges are not confidence intervals.", ha="right",
             color=MUTED, fontsize=9)
    return fig


def computational_efficiency(data: Analysis) -> Figure:
    """Decompose mean seconds and label even coincident performance points."""
    fig = canvas("Recorded runtime and normalized accuracy area", 5.2)
    a, b = panels(fig, ("Mean time per run", "Runtime and nAULC"),
                  left=0.17, top=0.72, right=0.795, gap=0.38)
    strategy_rows(a, tuple(STYLES), True)
    left = np.zeros(len(STYLES))
    handles = []
    for c, label, color in zip(COMPONENTS, COMPONENT_LABELS, COMPONENT_COLORS,
                               strict=True):
        widths = [data.row("runtime_efficiency", s)[f"{c}_mean"] for s in STYLES]
        a.barh(range(len(STYLES)), widths, left=left, height=0.53, color=color)
        left += widths
        handles.append(Patch(color=color, label=label))
    legend(fig, handles, 7)
    a.set_xlim(left=0)
    a.set_xlabel("Mean wall time (s)")
    b.set(xlabel="Mean wall time (s)", ylabel="Mean nAULC (%)")
    b.grid()
    b.margins(x=0.15, y=0.14)
    points = [data.row("pareto_membership", s, "naulc") for s in STYLES]
    for i, row in enumerate(sorted(points, key=lambda p: -p["metric_mean"])):
        style = STYLES[row["strategy"]]
        x, y = row["wall_seconds_mean"], 100 * row["metric_mean"]
        if row["nondominated"]:
            b.plot(x, y, "o", ms=16, mfc="none", mec=INK, mew=1.2)
        b.plot(x, y, style.marker, ms=8, color=style.color, mec="white", mew=0.6)
        # A separate label lane keeps tied or near-identical coordinates visible.
        level = 0.9 - i * 0.2
        b.annotate("", (x, y), (1.055, level), textcoords="axes fraction",
                   arrowprops=dict(arrowstyle="-", color=style.color, lw=0.8,
                                   shrinkB=6), zorder=1.6)
        b.text(1.075, level, style.label, color=style.color, va="center",
               transform=b.transAxes, fontsize=9.5, weight="bold")
        b.text(1.075, level - 0.052, f"{x:.2f} s  /  {y:.2f}%", color=MUTED,
               transform=b.transAxes, fontsize=8.5, va="center")
        if row["nondominated"]:
            b.text(1.075, level - 0.104, "Pareto frontier", color=INK,
                   transform=b.transAxes, fontsize=8.5)
    return fig


FIGURES = {
    "01_discovery_probability": discovery_probability,
    "02_paired_effects": paired_effects,
    "03_classification_learning": classification_learning,
    "04_missing_class_learning": missing_class_learning,
    "05_class_specific_performance": class_specific_performance,
    "06_exploratory_associations": exploratory_associations,
    "07_robustness": robustness,
    "08_computational_efficiency": computational_efficiency,
}
