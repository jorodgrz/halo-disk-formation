"""Publication style for the N-body figures, following MNRAS conventions.

- Widths: single column 84 mm, double column 174 mm (MNRAS author guidelines). Figures are made at final size,
  so the 8-pt font is 8 pt in print.
- Serif text with STIX math (close to the journal's Times). Inward ticks on all four sides, with minor ticks.
  No in-figure titles: each figure's caption is in outputs/nbody/figure_captions.md. Panels are labelled
  (a), (b), ...
- Colours: the Okabe & Ito (2008) colour-blind-safe palette, always paired with distinct line styles or markers,
  so no information is carried by colour alone.
- Output: vector PDF (for the paper) and a 300-dpi PNG (for viewing).
"""
import string
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

MM = 1 / 25.4
SINGLE, DOUBLE = 84 * MM, 174 * MM        # inches

# Okabe & Ito (2008) palette
BLACK, ORANGE, SKY, GREEN, YELLOW, BLUE, VERMILION, PURPLE = (
    "#000000", "#E69F00", "#56B4E9", "#009E73", "#F0E442", "#0072B2", "#D55E00", "#CC79A7")
GREY = "#7F7F7F"

RC = {
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 8, "axes.labelsize": 8, "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "axes.linewidth": 0.6, "lines.linewidth": 1.0, "lines.markersize": 3,
    "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
    "xtick.minor.visible": True, "ytick.minor.visible": True,
    "xtick.major.size": 3.5, "ytick.major.size": 3.5, "xtick.minor.size": 2, "ytick.minor.size": 2,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.minor.width": 0.5, "ytick.minor.width": 0.5,
    "axes.grid": False, "legend.frameon": False, "legend.handlelength": 2.2,
    "savefig.dpi": 300, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
    "pdf.fonttype": 42, "axes.titlesize": 8,
}
plt.rcParams.update(RC)


def panel_labels(axes, x=0.04, y=0.95, **kw):
    """Write (a), (b), ... in the upper-left corner of each axis."""
    for ax, ch in zip(axes, string.ascii_lowercase):
        ax.text(x, y, f"({ch})", transform=ax.transAxes, ha="left", va="top", **kw)


def save(fig, outdir, stem):
    for ext in ("pdf", "png"):
        fig.savefig(outdir / f"{stem}.{ext}")
    plt.close(fig)
    print("wrote", outdir / f"{stem}.pdf", "+ .png")
