"""Appendix A.1 tables (Tables 14-17): window-mean (SWM) and window-median (SWMed) fill, hourly data.

Reads the per-configuration results written by
Alt_Residual_DY_Connectedness_Complete_Experiments_SUBMISSION_AUDIT.ipynb
(WINDOW_FILL = "mean" and WINDOW_FILL = "median") and writes the tables to
results/dy_alternate_residuals_publication/reported_tables/.

Run from AblationTests/:  python results_reported_window_fill_revised.py

Skill of model m against benchmark b in one configuration (p, W, q) is 100 * (1 - MAE_m / MAE_b).
Tables report the unweighted mean / median / min / max over the 72 configurations
(Table 17: mean over the 9 (p, W) pairs at each q). A win is a configuration with skill > 0.
"""
from pathlib import Path

import pandas as pd

MEAN_DIR = Path("results/dy_alternate_residuals_publication")
MEDIAN_DIR = Path("results/dy_alternate_residuals_median_publication")
CALIBRATION_BY_Q = Path("../results/calibration/DY_constant_correction_by_horizon.csv")
OUTPUT_DIR = MEAN_DIR / "reported_tables"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

KEY = ["p", "W", "q"]
SPECS = ["ResidualRaw", "ResidualRawGraph", "ResidualGraphFilter", "ResidualRawStructure", "ResidualStructure"]
BASELINES = {"SW0": "", "SWM": "WM", "SWMed": "Med"}  # baseline -> model-name prefix of its residual models

mean_run = pd.read_csv(MEAN_DIR / "core_model_results.csv")
median_run = pd.read_csv(MEDIAN_DIR / "core_model_results.csv")


def wide(metric):
    """72 x models table of one error metric; window-median models taken from the median run."""
    a = mean_run.pivot_table(index=KEY, columns="model", values=metric, aggfunc="first")
    b = median_run.pivot_table(index=KEY, columns="model", values=metric, aggfunc="first")
    shared = sorted(set(a.columns) & set(b.columns))
    assert (a[shared] - b[shared]).abs().max().max() < 1e-9, "SW0-family models differ between the two runs"
    return a.join(b[[c for c in b.columns if c not in a.columns]])


MAE = {"TCI": wide("tci_mae"), "matrix": wide("matrix_mae")}
assert len(MAE["TCI"]) == 72


def skill(metric, model, bench):
    return 100 * (1 - MAE[metric][model] / MAE[metric][bench])


def save(df, name, decimals):
    df.to_csv(OUTPUT_DIR / f"{name}.csv")
    print(f"\n{name}\n{df.round(decimals).to_string()}")


# Table 14: baselines vs persistence
rows = {}
for b in BASELINES:
    r = {}
    for metric in ["TCI", "matrix"]:
        s = skill(metric, b, "Persistence")
        r.update({f"{metric}_mean": s.mean(), f"{metric}_median": s.median(), f"{metric}_min": s.min(), f"{metric}_max": s.max()})
    rows[b] = r
save(pd.DataFrame.from_dict(rows, orient="index"), "table14_baselines_vs_persistence", 2)

# Table 15: alternative baselines vs SW0
rows = {}
for m in ["ShiftMean", "SWM", "SWMed"]:
    t, x = skill("TCI", m, "SW0"), skill("matrix", m, "SW0")
    rows[m] = {"TCI_mean": t.mean(), "TCI_median": t.median(), "TCI_min": t.min(), "TCI_max": t.max(),
               "TCI_wins": int((t > 0).sum()), "matrix_mean": x.mean(), "matrix_wins": int((x > 0).sum())}
save(pd.DataFrame.from_dict(rows, orient="index"), "table15_baselines_vs_SW0", 3)

# Table 16: residual specifications on each baseline, all scored against SW0
rows = []
for spec in SPECS:
    for b, prefix in BASELINES.items():
        m = prefix + spec
        t, x = skill("TCI", m, "SW0"), skill("matrix", m, "SW0")
        r = {"specification": spec, "baseline": b, "model": m, "TCI_mean": t.mean(), "TCI_median": t.median(),
             "TCI_wins": int((t > 0).sum()), "matrix_mean": x.mean(), "matrix_wins": int((x > 0).sum())}
        if m != "ResidualRaw":  # configurations with lower MAE than ResidualRaw on SW0
            r["beats_RR_TCI"] = int((MAE["TCI"][m] < MAE["TCI"]["ResidualRaw"]).sum())
            r["beats_RR_matrix"] = int((MAE["matrix"][m] < MAE["matrix"]["ResidualRaw"]).sum())
        rows.append(r)
save(pd.DataFrame(rows).astype({"beats_RR_TCI": "Int64", "beats_RR_matrix": "Int64"}).set_index(["specification", "baseline"]), "table16_residual_models_by_baseline", 3)
for m in ["MedResidualRaw", "WMResidualRaw"]:
    n = int((MAE["matrix"]["ResidualRaw"] < MAE["matrix"][m]).sum())
    print(f"ResidualRaw on SW0 has lower matrix MAE than {m} in {n} of 72 configurations")

# Table 17: horizon means over the 9 (p, W) pairs
q = MAE["TCI"].index.get_level_values("q")
cols = {"SWM": "SWM", "SWMed": "SWMed", "RR": "ResidualRaw", "RR_SWM": "WMResidualRaw", "RR_SWMed": "MedResidualRaw"}
for metric in ["TCI", "matrix"]:
    tab = pd.DataFrame({c: skill(metric, m, "SW0").groupby(q).mean() for c, m in cols.items()})
    if metric == "TCI":  # training-median TCI correction (main-text Table 8)
        tab.insert(0, "median_correction", pd.read_csv(CALIBRATION_BY_Q).set_index("q")["scalar_median_skill_pct"])
    save(tab, f"table17_{metric}_skill_by_horizon", 3)
