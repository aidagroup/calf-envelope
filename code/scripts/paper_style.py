"""One plotting style for every figure of the paper.

SciencePlots ``science`` style with LaTeX text in Times (newtx), the font of the IEEE Access body
text, so that labels and legends match the text.  Figures are drawn at the width at which they are
included (``TEXTWIDTH`` or ``COLUMNWIDTH``), so the font sizes below are the sizes on the page.
"""

from __future__ import annotations

import matplotlib.pyplot as plt

PT = 1 / 72.27  # TeX point in inches
TEXTWIDTH = 505.12177 * PT  # \textwidth of the IEEE Access class
COLUMNWIDTH = 242.67355 * PT  # \columnwidth

# agents, as in the learning curves
C_UNMOD = "#F76707"  # unmodified algorithm
C_RES = "#9C36B5"  # Residual RL
C_CALF = "#2BB24C"  # CALF (ours)
C_PI0 = "#495057"  # nominal policy (dashed)
C_GOAL = "#4DABF7"  # goal set (shaded)
LW = 1.05  # curve width
LW_REF = 0.75  # reference lines (pi_0, the rule omega = 1, ...)


def use():
    """Activate the style (call once, before creating figures)."""
    import scienceplots  # noqa: F401  registers the "science" style

    plt.style.use(["science"])
    plt.rcParams.update({
        "text.usetex": True,
        "text.latex.preamble": r"\usepackage{newtxtext}\usepackage{newtxmath}",
        "font.family": "serif",
        "font.size": 8,
        "axes.labelsize": 8,
        "axes.titlesize": 8,
        "legend.fontsize": 8,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "lines.linewidth": LW,
        "legend.frameon": False,
        "savefig.dpi": 300,
    })
