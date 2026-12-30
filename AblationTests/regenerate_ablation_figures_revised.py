"""Redraw the appendix ablation figures (A3/minute-level excluded) in the revised style:
original look + thick lines + distinct markers + darker grid. No experiments are run.

  SWM_TCI_skill_vs_q / SWM_matrix_skill_vs_q
      data: Table app_swm_horizon of the 12-11-2026 draft (horizon means over 9 (p,W)).
  daily_TCI_skill_vs_q / daily_matrix_skill_vs_q
      data: results/dy_daily_publication/consolidated_skill_table.csv
            (same averaging as results_reported.py Table 7).

Output: figures_revised/  (png + pdf)
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
OUT = HERE / "figures_revised"
OUT.mkdir(exist_ok=True)

LINEWIDTH = 3.5
MARKERSIZE = 9
MARKERS = ["o", "s", "^", "D", "v", "P"]
LINESTYLES = ["-", "--", ":", "-.", (0, (8, 2)), (0, (3, 1, 1, 1, 1, 1))]  # solid, dashed, dotted, dash-dot, long dash, dash-dot-dot


def plot(fname, q, series, ylabel, title):
    fig, ax = plt.subplots(figsize=(8, 5))
    for (label, y), m, ls in zip(series, MARKERS, LINESTYLES):
        ax.plot(q, y, marker=m, linestyle=ls, label=label, linewidth=LINEWIDTH, markersize=MARKERSIZE)
    ax.axhline(0, linewidth=1)
    ax.set_axisbelow(True)
    ax.grid(True, color="0.55", linewidth=0.9)
    ax.set_xlabel("Forecast horizon q")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend()
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{fname}.{ext}", dpi=300)
    plt.close(fig)
    print("wrote", OUT / f"{fname}.png")


# ---------------------------------------------------------------- SWM (hourly)
Q_H = [1, 5, 10, 22, 44, 72, 120, 168]
SWM = dict(  # columns of tab:app_swm_horizon
    tci=dict(SWM=[0.006, 0.016, 0.016, 0.078, 0.107, 0.114, 0.071, 0.043],
             SWMed=[0.071, 0.078, 0.079, 0.144, 0.173, 0.194, 0.192, 0.203],
             ResidualRaw=[1.038, 3.813, 4.456, 5.206, 4.751, 4.689, 3.769, 3.617],
             WMResidualRaw=[1.046, 3.591, 4.470, 5.278, 4.836, 4.788, 3.840, 3.655],
             MedResidualRaw=[1.062, 3.839, 4.478, 5.288, 4.845, 4.804, 3.891, 3.721]),
    matrix=dict(SWM=[0.000, -0.012, -0.014, -0.024, -0.038, -0.059, -0.104, -0.147],
                SWMed=[-0.011, -0.010, -0.015, -0.031, -0.051, -0.077, -0.116, -0.156],
                ResidualRaw=[0.072, 0.528, 0.692, 0.587, 0.320, 0.209, 0.000, -0.048],
                WMResidualRaw=[0.073, 0.483, 0.676, 0.559, 0.274, 0.141, -0.112, -0.198],
                MedResidualRaw=[0.059, 0.513, 0.673, 0.552, 0.263, 0.125, -0.123, -0.209]),
)
ORDER_SWM = ["SW0", "ResidualRaw", "SWM", "WMResidualRaw", "MedResidualRaw", "SWMed"]  # original legend order
for metric, ylabel, title in [("tci", "TCI skill vs SW0 (%)", "TCI skill vs forecast horizon"),
                              ("matrix", "Matrix skill vs SW0 (%)", "Matrix skill vs forecast horizon")]:
    d = dict(SWM[metric], SW0=[0.0] * len(Q_H))
    plot(f"SWM_{'TCI' if metric == 'tci' else 'matrix'}_skill_vs_q", Q_H,
         [(m, d[m]) for m in ORDER_SWM], ylabel, title)

# ---------------------------------------------------------------- daily
DAILY = HERE / "results" / "dy_daily_publication" / "consolidated_skill_table.csv"
ORDER_DAILY = ["SW0", "ResidualRaw", "ResidualRawGraph", "ResidualRawStructure",
               "ResidualStructure", "ResidualGraphFilter"]
if DAILY.exists():
    con = pd.read_csv(DAILY)
    qs = sorted(con["q"].unique())
    tab = {}
    for m in ORDER_DAILY:
        if m == "SW0":
            tab[m] = {"tci": [0.0] * len(qs), "matrix": [0.0] * len(qs)}
            continue
        g = con[con["model"] == m].groupby("q")
        tab[m] = {"tci": [g["tci_skill_vs_SW0"].mean().get(q, np.nan) * 100 for q in qs],
                  "matrix": [g["matrix_skill_vs_SW0"].mean().get(q, np.nan) * 100 for q in qs]}
    pd.DataFrame({f"{m}_{k}": v for m in ORDER_DAILY for k, v in tab[m].items()}, index=qs) \
        .to_csv(OUT / "daily_skill_by_q_used_for_plots.csv", index_label="q")
    plot("daily_TCI_skill_vs_q", qs, [(m, tab[m]["tci"]) for m in ORDER_DAILY],
         "TCI skill vs SW0 (%)", "TCI skill vs forecast horizon")
    plot("daily_matrix_skill_vs_q", qs, [(m, tab[m]["matrix"]) for m in ORDER_DAILY],
         "Matrix skill vs SW0 (%)", "Matrix skill vs forecast horizon")
else:
    print("daily results not found yet:", DAILY)
