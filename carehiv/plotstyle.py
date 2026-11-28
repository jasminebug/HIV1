"""Shared publication figure style (colour-blind-safe, print-legible)."""
import matplotlib as mpl
import matplotlib.pyplot as plt

# Categorical palette validated for CVD separation and surface contrast.
CAT = ["#0072B2", "#D55E00", "#009E73", "#785EF0"]
SEQ = "Blues"
GREY = "#444444"
LIGHT_GREY = "#BBBBBB"

MODEL_COLOUR = {"LR": CAT[0], "RF": CAT[1], "HGB": CAT[2], "DRM-count": CAT[3]}
CAL_COLOUR = {"uncalibrated": CAT[1], "platt": CAT[0], "isotonic": CAT[2]}
SPLIT_COLOUR = {"random": CAT[0], "cluster": CAT[1]}
PANEL_COLOUR = {"PI": CAT[0], "NRTI": CAT[1], "NNRTI": CAT[2]}

LABEL = {"uncalibrated": "Uncalibrated", "platt": "Platt", "isotonic": "Isotonic",
         "random": "Random split", "cluster": "Cluster-aware split",
         "LR": "Logistic regression", "RF": "Random forest",
         "HGB": "Gradient boosting", "DRM-count": "Major-DRM count"}


def apply_style():
    mpl.rcParams.update({
        "figure.dpi": 150,
        "savefig.dpi": 600,
        "savefig.bbox": "tight",
        "font.family": "serif",
        "font.serif": ["DejaVu Serif", "Times New Roman"],
        "font.size": 8,
        "axes.titlesize": 9,
        "axes.labelsize": 8,
        "axes.linewidth": 0.7,
        "axes.edgecolor": GREY,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": "#E6E6E6",
        "grid.linewidth": 0.6,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "xtick.color": GREY,
        "ytick.color": GREY,
        "legend.fontsize": 7,
        "legend.frameon": False,
        "lines.linewidth": 1.4,
        "lines.markersize": 4,
    })


def save(fig, path):
    fig.savefig(f"{path}.png", dpi=600, bbox_inches="tight")
    fig.savefig(f"{path}.pdf", bbox_inches="tight")
    plt.close(fig)
