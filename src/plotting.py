from __future__ import annotations

import os
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
_CACHE_ROOT = _ROOT / ".cache"
os.environ.setdefault("MPLCONFIGDIR", str(_CACHE_ROOT / "matplotlib"))
os.environ.setdefault("XDG_CACHE_HOME", str(_CACHE_ROOT))
(_CACHE_ROOT / "matplotlib").mkdir(parents=True, exist_ok=True)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import Colormap, Normalize
from matplotlib.text import Text

PALETTE = {
    "safe": "#2a9d8f",
    "conditional": "#f4a261",
    "risk": "#d1495b",
    "unsafe": "#7f1d1d",
    "direct": "#2a6f97",
    "graph": "#5f9e6e",
    "fusion": "#d08c28",
    "neutral": "#4c4c4c",
    "candidate": "#c7cdd4",
}

PAPER_FONT_CANDIDATES = ["Times New Roman", "Times", "Nimbus Roman", "TeX Gyre Termes", "DejaVu Serif"]

STYLE = {
    "spine_width": 1.25,
    "panel_label_size": 15,
    "line_width": 1.6,
    "marker_size": 6.5,
}


def pick_paper_font() -> str:
    available = {font.name for font in font_manager.fontManager.ttflist}
    return next((candidate for candidate in PAPER_FONT_CANDIDATES if candidate in available), "DejaVu Serif")


def apply_paper_style() -> str:
    font_name = pick_paper_font()
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": [font_name],
            "font.size": 15,
            "font.weight": "bold",
            "axes.labelsize": 15,
            "axes.labelweight": "bold",
            "axes.linewidth": STYLE["spine_width"],
            "axes.titlesize": 16,
            "axes.titleweight": "bold",
            "xtick.labelsize": 14,
            "ytick.labelsize": 14,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.major.width": 1.1,
            "ytick.major.width": 1.1,
            "xtick.major.size": 4.8,
            "ytick.major.size": 4.8,
            "legend.fontsize": 13,
            "legend.frameon": False,
            "axes.grid": False,
            "figure.dpi": 300,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "mathtext.fontset": "stix",
        }
    )
    return font_name


def style_axes(ax: plt.Axes, *, grid_axis: str | None = None) -> None:
    """Apply the transfer-kit full-border, no-grid manuscript style."""
    for spine in ax.spines.values():
        spine.set_linewidth(STYLE["spine_width"])
        spine.set_visible(True)
    if grid_axis:
        ax.grid(True, axis=grid_axis, linestyle="--", linewidth=0.6, alpha=0.18)
    else:
        ax.grid(False)


def add_panel_label(ax: plt.Axes, label: str) -> None:
    ax.text(
        0.02,
        0.98,
        label,
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=STYLE["panel_label_size"],
        fontweight="bold",
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.86, "pad": 1.8},
        zorder=10,
    )


def heatmap_text_color(
    value: float,
    vmin: float,
    vmax: float,
    *,
    cmap: Colormap | str = "viridis",
    luminance_threshold: float = 0.58,
) -> str:
    """Choose annotation contrast from rendered cell luminance, not raw value."""
    if vmax <= vmin:
        return "black"
    colormap = plt.get_cmap(cmap) if isinstance(cmap, str) else cmap
    red, green, blue, _ = colormap(Normalize(vmin=vmin, vmax=vmax)(value))
    luminance = 0.2126 * red + 0.7152 * green + 0.0722 * blue
    return "black" if luminance >= luminance_threshold else "white"


def _enforce_figure_text_style(fig: plt.Figure) -> None:
    """Keep downstream figures portable even when a plot function is called alone."""
    font_name = pick_paper_font()
    fig.canvas.draw()
    for text in fig.findobj(match=Text):
        text.set_fontfamily(font_name)
        text.set_fontweight("bold")


def save_figure(fig: plt.Figure, output_stem: str | Path) -> None:
    """Save publication figures through the shared transfer-kit presentation layer."""
    output_stem = Path(output_stem)
    output_stem.parent.mkdir(parents=True, exist_ok=True)
    apply_paper_style()
    _enforce_figure_text_style(fig)
    fig.savefig(output_stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(output_stem.with_suffix(".png"), bbox_inches="tight", dpi=300)
    plt.close(fig)
