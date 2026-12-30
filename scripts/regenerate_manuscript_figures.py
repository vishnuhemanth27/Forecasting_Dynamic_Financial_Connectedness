"""Regenerate the five manuscript figures from archived CSVs (no model refitting).

Usage (from the package root):
    python scripts/regenerate_manuscript_figures.py [output_dir]

Default output: figures_revised/. Same file names as the manuscript figures.
Every plotted value is computed from results/ exactly as in the original figures;
only the styling differs: thicker data lines and a darker background grid.
"""
from pathlib import Path
import sys
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "figures_revised"
OUT.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------- style
# Original manuscript look (default colours, o/s/^ markers, original sizes and titles),
# with two changes: thicker data lines and a darker background grid.
LINEWIDTH = 3.5
MARKERS = ["o", "s", "^", "D", "v"]
LINESTYLES = ["-", "--", ":", "-.", (0, (8, 2)), (0, (3, 1, 1, 1, 1, 1))]  # solid, dashed, dotted, dash-dot, long dash, dash-dot-dot
MARKERSIZE = 9          # slightly above the default 6 so markers stay visible on thick lines
HOURS_LABEL = "Connectedness forecast horizon q (hours)"


def plot(fname, x, series, ylabel, xlabel=HOURS_LABEL, title=None, figsize=(7.0, 4.4),
         legend_kw=None):
    fig, ax = plt.subplots(figsize=figsize)
    for (label, y), m, ls in zip(series, MARKERS, LINESTYLES):
        ax.plot(x, y, marker=m, linestyle=ls, label=label, linewidth=LINEWIDTH, markersize=MARKERSIZE)
    ax.axhline(0, color="gray", linewidth=0.9)
    ax.set_axisbelow(True)
    ax.grid(True, color="0.55", linewidth=0.9)       # darker grid boxes
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if title:
        ax.set_title(title)
    ax.legend(**(legend_kw or {}))
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{fname}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("saved", OUT / f"{fname}.pdf")


def skill_by_q(df, col, model, base="SW0"):
    """Mean over configurations of 100*(1 - model/base), grouped by q."""
    pv = df.pivot_table(index=["p", "W", "q"], columns="model", values=col)
    return (100 * (1 - pv[model] / pv[base])).groupby(level="q").mean()


# ---------------------------------------------------------------- Figure 1
h = pd.read_csv(RES / "calibration" / "DY_constant_correction_by_horizon.csv").sort_values("q")
plot("fig1_RR_vs_training_median", h.q,
     [("ResidualRaw ridge", h.ResidualRaw_skill_pct),
      ("Training-median TCI correction", h.scalar_median_skill_pct),
      ("Training-mean matrix correction", h.constant_matrix_skill_pct)],
     "Mean TCI MAE skill relative to SW0 (%)",
     title="Dynamic residual forecasting versus static calibration", figsize=(9, 5.0),
     legend_kw=dict(fontsize=9))

# ---------------------------------------------------------------- Figure 2a
s = pd.read_csv(RES / "forecasting" / "DY_submission_72_config_supplement.csv")
g = s.groupby("q")[["tci_skill_vs_SW0", "matrix_skill_vs_SW0"]].mean().mul(100)
plot("fig2_residualraw_scalar_matrix", g.index,
     [("TCI skill", g.tci_skill_vs_SW0), ("Full-matrix skill", g.matrix_skill_vs_SW0)],
     "Mean skill relative to SW0 (%)", legend_kw=dict(frameon=False))

# ---------------------------------------------------------------- Figure 2b
ia = pd.read_csv(RES / "diagnostics" / "intensity_allocation_counterfactuals.csv")
d, o = skill_by_q(ia, "diag_mae", "ResidualRaw"), skill_by_q(ia, "offdiag_mae", "ResidualRaw")
plot("fig2_diagonal_vs_offdiagonal", d.index,
     [("Diagonal-entry MAE skill", d), ("Off-diagonal-entry MAE skill", o)],
     "Mean MAE skill relative to SW0 (%)",
     title="Where matrix forecasting improvements occur", figsize=(9, 5))

# ---------------------------------------------------------------- Figure 3
lt = pd.read_csv(RES / "forecasting" / "core_large_transition_results.csv")
ev, od = skill_by_q(lt, "event_tci_mae", "ResidualRaw"), skill_by_q(lt, "ordinary_tci_mae", "ResidualRaw")
plot("fig3_event_vs_ordinary", ev.index,
     [("Top-decile transitions", ev), ("Other test observations", od)],
     "Mean ResidualRaw TCI skill vs SW0 (%)", legend_kw=dict(frameon=False))

# ---------------------------------------------------------------- Figure 4  (central spec p=2, W=720)
r = pd.read_csv(RES / "neural" / "tcn_matched_ridge_results.csv")
r = r[(r.p == 2) & (r.W == 720)].sort_values("q")
inf = pd.read_csv(RES / "neural" / "tcn_residual_ai_dependence_aware_inference.csv")
t = inf[(inf.p == 2) & (inf.W == 720) & (inf.metric == "TCI") & (inf.model_A == "ResidualAI_meanSeedLoss")
        & (inf.model_B == "SW0")].drop_duplicates("q").sort_values("q")
assert list(t.q) == list(r.q), "TCN and ridge horizons differ"
plot("fig4_tcn_vs_ridge", r.q,
     [("ResidualRaw ridge", 100 * r.tci_skill_vs_SW0.values),
      ("ResidualAI-TCN", 100 * t.skill_A_vs_B.values)],
     "TCI skill relative to SW0 (%)", xlabel="Forecast horizon q (hours)", figsize=(6.9, 4.2))

# ---------------------------------------------------------------- Figure 1 (alt, in figures/ but not cited in the .tex)
c = pd.read_csv(RES / "forecasting" / "core_core_model_results.csv")
tq = c.pivot_table(index="q", columns="model", values="tci_skill_vs_SW0", aggfunc="mean").mul(100)
plot("fig1_tci_skill_by_horizon", tq.index,
     [("ResidualRaw", tq.ResidualRaw), ("ResidualRawStructure", tq.ResidualRawStructure),
      ("ResidualStructure", tq.ResidualStructure), ("AR to DY", tq.AR_to_DY),
      ("VAR to DY", tq.VAR_to_DY)],
     "Mean TCI skill relative to SW0 (%)", legend_kw=dict(frameon=False, fontsize=8))
