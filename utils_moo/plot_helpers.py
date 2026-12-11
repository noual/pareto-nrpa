"""
Plot helpers for the matryoshka project.
All figures must go through configure() + apply_style() / make_fig() for consistent identity.
"""
import textwrap
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

_FONT_SIZE_NAMES = {
    "xx-small": 6, "x-small": 7, "small": 8, "medium": 10,
    "large": 12, "x-large": 14, "xx-large": 16,
}

# ---------------------------------------------------------------------------
# Palette and semantic role colors
# ---------------------------------------------------------------------------

PALETTE = [
    "#4F648F", "#E08042", "#54AB69", "#CE2F49", "#A26EBF",
    "#7D4948", "#D12AA2", "#E0D06F", "#6F9AA7", "#3359C4", "#76455B",
]

ROLES = {
    "ours":   "#4F648F",  
    "baseline":   "#E08042",  
    "reference":  "#54AB69",  
    "error":      "#CE2F49",  
    "highlight":  "#A26EBF",  
    "ablation_1": "#6F9AA7",
    "ablation_2": "#3359C4",
}

# Figure size defaults — updated by configure(mode)
FIG_SINGLE = 3.5
FIG_DOUBLE = 7.2
FIG_HEIGHT = 2.4

# ---------------------------------------------------------------------------
# Global rcParams — call once at the top of a script or notebook
# ---------------------------------------------------------------------------

_BAR_PATCHED = False


def _patch_bar_no_vgrid():
    """Wrap Axes.bar so every bar chart drops its vertical gridlines: bar categories are
    discrete/categorical, so gridlines between bars never carry information, only the
    horizontal (y) reference lines do. Patched once, globally, so call sites can keep
    calling plain ax.bar(...) with no per-plot boilerplate."""
    global _BAR_PATCHED
    if _BAR_PATCHED:
        return
    _orig_bar = mpl.axes.Axes.bar
    def _bar_no_vgrid(self, *args, **kwargs):
        bars = _orig_bar(self, *args, **kwargs)
        self.xaxis.grid(False)
        return bars
    mpl.axes.Axes.bar = _bar_no_vgrid
    _BAR_PATCHED = True


def configure(mode="paper", rc=None):
    """
    Set global rcParams for a consistent visual identity.

    mode="paper"        : serif font, compact sizes for single/double column figures.
    mode="presentation" : sans-serif, larger canvas, thicker lines, minimal text so
                          data dominates visually on a slide.
    rc                  : optional dict of rcParams applied on top of the mode, for per-script
                          adjustments without touching the shared identity.
    """
    global FIG_SINGLE, FIG_DOUBLE, FIG_HEIGHT
    _patch_bar_no_vgrid()

    base = {
        # Shared across modes
        "figure.dpi":             150,
        "figure.facecolor":       "white",
        "savefig.dpi":            300,
        "savefig.bbox":           "tight",
        "savefig.facecolor":      "white",
        "text.color":             "#333333",
        "axes.labelcolor":        "#333333",
        "xtick.color":            "#333333",
        "ytick.color":            "#333333",
        "axes.edgecolor":         "#E4E4E4",
        "axes.linewidth":         0.8,
        "axes.spines.top":        False,
        "axes.spines.right":      False,
        "axes.prop_cycle":        mpl.cycler(color=PALETTE),
        "axes.grid":              True,
        "grid.color":             "#E4E4E4",
        "xtick.direction":        "out",
        "ytick.direction":        "out",
        "xtick.major.size":       3,
        "ytick.major.size":       3,
        "xtick.major.width":      0.6,
        "ytick.major.width":      0.6,
        "legend.frameon":         True,
        "legend.edgecolor":       "#E4E4E4",
        "patch.linewidth":        0.5,
        "hatch.linewidth":        0.8,
    }

    if mode == "paper":
        # Compact serif figures sized for conference column widths.
        base.update({
            "font.family":            "serif",
            "font.serif":             ["TeX Gyre Termes", "Times New Roman",
                                       "DejaVu Serif", "Georgia", "Palatino"],
            "font.size":              9,
            "axes.titlesize":         10,
            "axes.labelsize":         9,
            "xtick.labelsize":        8,
            "ytick.labelsize":        8,
            "legend.fontsize":        8,
            "legend.title_fontsize":  9,
            "legend.framealpha":      0.9,
            "axes.facecolor":         "white",
            "grid.linewidth":         0.6,
            "grid.alpha":             0.5,
            "lines.linewidth":        1.5,
            "lines.markersize":       5,
        })
        FIG_SINGLE, FIG_DOUBLE, FIG_HEIGHT = 3.5, 7.2, 2.4

    elif mode == "presentation":
        # Larger canvas, data-forward: thin text, thick lines, minimal grid.
        # Figures are shown full-width on a 16:9 slide — data should dominate.
        base.update({
            "font.family":            "serif",
            "font.serif":             ["TeX Gyre Termes", "Times New Roman",
                                       "DejaVu Serif", "Georgia", "Palatino"],
            "font.size":              7,
            "axes.titlesize":         9,
            "axes.labelsize":         7,
            "xtick.labelsize":        6,
            "ytick.labelsize":        6,
            "legend.fontsize":        7,
            "legend.title_fontsize":  7,
            "legend.framealpha":      0.95,
            "axes.facecolor":         "white",
            "grid.linewidth":         0.4,
            "grid.alpha":             0.3,
            "lines.linewidth":        2.2,   # thick for projector visibility
            "lines.markersize":       6,
        })
        FIG_SINGLE, FIG_DOUBLE, FIG_HEIGHT = 5.0, 9.0, 3.5

    else:
        raise ValueError(f"Unknown mode '{mode}'. Use 'paper' or 'presentation'.")

    if rc:
        base.update(rc)
    mpl.rcParams.update(base)


# ---------------------------------------------------------------------------
# Per-axes styling — reads from rcParams so it respects the active mode
# ---------------------------------------------------------------------------

def apply_style(ax):
    """Apply project visual identity to an existing Axes."""
    ax.set_facecolor(mpl.rcParams["axes.facecolor"])
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["bottom"].set_color("#CCCCCC")
    ax.spines["left"].set_color("#CCCCCC")
    # axisbelow='line' (matplotlib's default) draws gridlines above patches (bars, filled
    # areas) — only above Line2D artists is respected. set_axisbelow(True) is what actually
    # keeps gridlines behind everything, bars included; ax.grid(zorder=0) alone doesn't do it.
    ax.set_axisbelow(True)
    ax.grid(
        True,
        alpha=mpl.rcParams["grid.alpha"],
        linewidth=mpl.rcParams["grid.linewidth"],
        color="#CCCCCC",
        zorder=0,
    )
    ax.tick_params(
        labelsize=mpl.rcParams["xtick.labelsize"],
        colors="#333333",
        length=mpl.rcParams["xtick.major.size"],
        width=mpl.rcParams["xtick.major.width"],
    )
    ax.xaxis.label.set_color("#333333")
    ax.yaxis.label.set_color("#333333")
    ax.title.set_color("#333333")


# ---------------------------------------------------------------------------
# Color helpers
# ---------------------------------------------------------------------------

def color(role: str) -> str:
    """Return the hex color for a named semantic role (baseline, ours, reference, ...)."""
    return ROLES[role]


def palette_n(n: int) -> list:
    """Return the first n colors from the project palette."""
    return PALETTE[:n]

# ---------------------------------------------------------------------------
# Per-graph specifics
# ---------------------------------------------------------------------------

# Line plot
def line_plot_params():
    params = {
        "marker": "o",
        "markersize": 4,
        "linewidth": 1.5
    }
    return params


def regline_ci(ax, x, y, color="#333333", ci=0.95, band_alpha=0.18, **line_kw):
    """Overlay an OLS fit y~x on `ax` with a mean-response confidence band.

    Returns (slope, intercept) or None. No-ops silently when there are fewer than 3 finite
    points or x has no spread (nothing to fit).
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    m = np.isfinite(x) & np.isfinite(y)
    x, y = x[m], y[m]
    n = len(x)
    if n < 3 or x.std() < 1e-9:
        return None
    slope, intercept = np.polyfit(x, y, 1)
    xs = np.linspace(x.min(), x.max(), 100)
    ys = intercept + slope * xs
    resid = y - (intercept + slope * x)
    s_e = np.sqrt((resid ** 2).sum() / (n - 2))
    xbar = x.mean()
    sxx = ((x - xbar) ** 2).sum()
    from scipy.stats import t as _t
    tcrit = _t.ppf(0.5 + ci / 2, n - 2)
    se = s_e * np.sqrt(1.0 / n + (xs - xbar) ** 2 / sxx)
    ax.plot(xs, ys, color=color, lw=1.5, zorder=4, **line_kw)
    ax.fill_between(xs, ys - tcrit * se, ys + tcrit * se,
                    color=color, alpha=band_alpha, lw=0, zorder=2)
    return slope, intercept


# ---------------------------------------------------------------------------
# Figure factories
# ---------------------------------------------------------------------------

def _patch_title_wrap(ax, col_width_inches):
    """Replace ax.set_title with a version that wraps text to fit the column width."""
    pts = mpl.rcParams.get("axes.titlesize", 10)
    if isinstance(pts, str):
        pts = _FONT_SIZE_NAMES.get(pts, mpl.rcParams.get("font.size", 10))
    # 0.8 accounts for subplot horizontal margins; 0.55 is avg char width relative to em
    chars = max(8, int(col_width_inches * 0.8 * 72 / (float(pts) * 0.55)))
    orig = ax.set_title
    def _set_title(label, *args, **kwargs):
        s = str(label)
        # A title that's a single self-contained $...$ formula must not be wrapped: textwrap
        # would insert a newline INSIDE the math expression, which mathtext can't parse and
        # silently falls back to printing the raw source (braces, backslashes and all).
        is_single_math = s.count('$') == 2 and s.strip().startswith('$') and s.strip().endswith('$')
        wrapped = s if is_single_math else textwrap.fill(s, chars)
        return orig(wrapped, *args, **kwargs)
    ax.set_title = _set_title


def make_fig(ncols=1, nrows=1, width=None, height=None, **kwargs):
    """
    Create a (fig, axes) pair with consistent sizing and styling applied.
    Sizes default to the values set by configure(mode) — call configure first.
    axes layout matches matplotlib conventions (scalar, 1-D, or 2-D array).
    """
    if width is None:
        width = FIG_DOUBLE if ncols > 1 else FIG_SINGLE
    if height is None:
        height = FIG_HEIGHT * nrows
    fig, axes = plt.subplots(nrows, ncols, figsize=(width, height), **kwargs)
    col_width = width / ncols
    for ax in np.array(axes).flatten():
        apply_style(ax)
        _patch_title_wrap(ax, col_width)
    return fig, axes


def make_image_grid(images, titles=None, ncols=4, img_size=2.2, cmap="gray"):
    """
    Lay out a list of images in a grid for paper result figures.

    images : list of H×W or H×W×3 uint8/float arrays
    titles : optional list of strings (no em-dashes)
    Returns (fig, axes) — axes is always shape (nrows, ncols).
    """
    n = len(images)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(
        nrows, ncols,
        figsize=(ncols * img_size, nrows * img_size),
        squeeze=False,
    )
    for i, ax in enumerate(axes.flatten()):
        if i < n:
            img = images[i]
            ax.imshow(img, cmap=cmap if img.ndim == 2 else None, interpolation="lanczos")
            if titles:
                ax.set_title(titles[i], fontsize=8, pad=3, color="#333333")
        ax.axis("off")
    fig.subplots_adjust(wspace=0.04, hspace=0.12)
    return fig, axes


# ---------------------------------------------------------------------------
# Save
# ---------------------------------------------------------------------------

def savefig(fig, path, dpi=300, also_pdf=False):
    """
    Save figure with consistent settings.
    also_pdf=True additionally saves a .pdf (vector) alongside the raster.
    """
    fig.tight_layout()
    fig.savefig(path, dpi=dpi, bbox_inches="tight", facecolor="white")
    if also_pdf:
        pdf_path = str(path).rsplit(".", 1)[0] + ".pdf"
        fig.savefig(pdf_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
