"""Shared publication identities and local rendering defaults."""

from typing import NamedTuple

from matplotlib.axes import Axes
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure


class Strategy(NamedTuple):
    """Fixed identity across panels, legends and tables."""

    label: str
    color: str
    marker: str
    line: str


STYLES = {
    "random": Strategy("Random", "#475569", "o", "--"),
    "least_confidence": Strategy("Least confidence", "#007967", "s", "-"),
    "margin": Strategy("Margin", "#3769C7", "^", "-."),
    "entropy": Strategy("Entropy", "#A43882", "D", ":"),
    "k_center": Strategy("Greedy k-center", "#CA570C", "v", "-"),
}
ALTERNATIVES = tuple(STYLES)[1:]
INK = "#172F46"
MUTED = "#41576A"
COMPONENT_LABELS = (
    "Initialization", "Fitting", "Pool prediction", "Acquisition",
    "Annotation", "Evaluation", "Bookkeeping",
)
DPI = 300
RC = {
    "font.family": "DejaVu Sans", "font.size": 10,
    "figure.facecolor": "white", "axes.facecolor": "white",
    "savefig.facecolor": "white", "savefig.transparent": False,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#BAC6D0", "axes.linewidth": 0.7,
    "axes.titleweight": "bold", "axes.titlesize": 11,
    "axes.titlepad": 11, "axes.labelpad": 7, "axes.axisbelow": True,
    "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": MUTED, "ytick.color": MUTED,
    "xtick.major.size": 0, "ytick.major.size": 0,
    "xtick.major.pad": 6, "ytick.major.pad": 6,
    "legend.frameon": False, "legend.fontsize": 9.5,
    "grid.color": "#E1E7EC", "grid.linewidth": 0.7,
    "pdf.fonttype": 42, "pdf.use14corefonts": False,
    "text.usetex": False,
}


def canvas(title: str, height: float = 4.9) -> Figure:
    """Create an unmanaged Agg figure without touching pyplot's backend."""
    figure = Figure(figsize=(10.8, height))
    FigureCanvasAgg(figure)
    figure.suptitle(title, x=0.035, y=1 - 0.23 / height, ha="left",
                    fontsize=15, fontweight="bold")
    return figure


def panels(
    fig: Figure, titles: tuple[str, str], *, left: float = 0.08,
    top: float = 0.71, gap: float = 0.26, right: float = 0.965,
) -> tuple[Axes, Axes]:
    """Align the two axes and their descriptive headings."""
    axes = fig.subplots(1, 2)
    fig.subplots_adjust(left=left, right=right, bottom=0.145, top=top, wspace=gap)
    for letter, ax, title in zip("AB", axes, titles, strict=True):
        ax.set_title(f"{letter}   {title}", loc="left")
    return axes[0], axes[1]


def legend(fig: Figure, handles: list, columns: int, y: float = 0.87) -> None:
    """Reserve a single reading-order key outside the data region."""
    fig.legend(handles=handles, ncols=columns, loc="upper left",
               bbox_to_anchor=(0.035, y), borderaxespad=0, columnspacing=1.8)


def strategy_rows(ax: Axes, strategies: tuple[str, ...], labels: bool) -> None:
    """Arrange categorical rows top to bottom in the approved order."""
    ax.set_ylim(len(strategies) - 0.5, -0.5)
    ax.set_yticks(range(len(strategies)), [STYLES[s].label for s in strategies])
    ax.tick_params(labelleft=labels)
    ax.spines["left"].set_visible(False)
    ax.grid(axis="x")
