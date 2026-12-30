from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# CONFIG
# ============================================================

RESULTS_DIR = Path("results/dy_daily_publication")

CONSOLIDATED_PATH = RESULTS_DIR / "consolidated_skill_table.csv"
CORE_PATH = RESULTS_DIR / "core_model_results.csv"

OUTPUT_DIR = RESULTS_DIR / "reported_tables"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ------------------------------------------------------------
# Model definitions
# ------------------------------------------------------------

# RR = ResidualRaw
RR_MODEL = "ResidualRaw"

# Correction models
CORRECTION_MODELS = [
    "ShiftMean",
]

# All models beginning with "Residual" are treated as
# residual models. This avoids manually maintaining the list.
# Expected:
#   ResidualRaw
#   ResidualStructure
#   ResidualRawStructure
#   ResidualGraphFilter
#   ResidualRawGraph
#
# RR itself is included here.
# ============================================================


# ============================================================
# LOAD DATA
# ============================================================

con = pd.read_csv(CONSOLIDATED_PATH)
core = pd.read_csv(CORE_PATH)

print("=" * 80)
print("FILES")
print("=" * 80)

print(f"Consolidated: {CONSOLIDATED_PATH}")
print(f"Shape: {con.shape}")

print(f"\nCore:         {CORE_PATH}")
print(f"Shape: {core.shape}")


# ============================================================
# BASIC INFORMATION
# ============================================================

print("\n" + "=" * 80)
print("COLUMNS — CONSOLIDATED")
print("=" * 80)

print(con.columns.tolist())


print("\n" + "=" * 80)
print("COLUMNS — CORE")
print("=" * 80)

print(core.columns.tolist())


print("\n" + "=" * 80)
print("MODELS IN CONSOLIDATED")
print("=" * 80)

models = sorted(con["model"].dropna().unique())

for model in models:
    print(model)


print("\n" + "=" * 80)
print("CONFIGURATIONS")
print("=" * 80)

configs = (
    con[["p", "W", "q"]]
    .drop_duplicates()
    .sort_values(["p", "W", "q"])
)

print(configs.to_string(index=False))

print(f"\nNumber of configurations: {len(configs)}")


# ============================================================
# IDENTIFY RESIDUAL MODELS
# ============================================================

RESIDUAL_MODELS = sorted(
    model
    for model in models
    if str(model).startswith("Residual")
)

print("\n" + "=" * 80)
print("RESIDUAL MODELS")
print("=" * 80)

for model in RESIDUAL_MODELS:
    print(model)


# ============================================================
# REQUIRED COLUMN CHECK
# ============================================================

required_consolidated = [
    "p",
    "W",
    "q",
    "model",
    "tci_mae",
    "matrix_mae",
    "tci_skill_vs_SW0",
    "matrix_skill_vs_SW0",
]

missing = [
    c
    for c in required_consolidated
    if c not in con.columns
]

if missing:
    raise ValueError(
        "Missing required columns from "
        "consolidated_skill_table.csv:\n"
        + "\n".join(missing)
    )


# ============================================================
# HELPER
# ============================================================

def select_model(df, model_name):
    """
    Case-insensitive model selection.
    """
    return df[
        df["model"].astype(str).str.lower()
        == model_name.lower()
    ].copy()


# ============================================================
# TABLE 3
#
# Baseline improvements relative to connectedness persistence
#
# Includes:
#   SW0
#   SWM / WindowMean, if present
#
# Improvement = 100 * [1 - MAE(Baseline) / MAE(Persistence)]
# ============================================================

persistence = select_model(con, "Persistence")

if persistence.empty:
    raise ValueError(
        "Persistence model not found."
    )


# ------------------------------------------------------------
# Identify baseline models
# ------------------------------------------------------------

BASELINE_ALIASES = {
    "SW0": ["SW0"],
    "SWM": ["SWM", "WindowMean", "WindowMeanBaseline"],
}

baseline_models = {}

for label, aliases in BASELINE_ALIASES.items():

    for alias in aliases:
        match = select_model(con, alias)

        if not match.empty:
            baseline_models[label] = alias
            break


print("\n" + "=" * 80)
print("BASELINE MODELS FOR TABLE 3")
print("=" * 80)

if not baseline_models:
    raise ValueError(
        "Neither SW0 nor SWM/WindowMean was found in the model list."
    )

for label, model_name in baseline_models.items():
    print(f"{label}: {model_name}")


# ------------------------------------------------------------
# Calculate improvements relative to Persistence
#
# Match configurations explicitly so that each baseline
# is compared against Persistence at the same (p,W,q).
# ------------------------------------------------------------

rows = []

for label, model_name in baseline_models.items():

    baseline = select_model(con, model_name)

    merged = baseline[
        ["p", "W", "q", "tci_mae", "matrix_mae"]
    ].merge(
        persistence[
            ["p", "W", "q", "tci_mae", "matrix_mae"]
        ],
        on=["p", "W", "q"],
        suffixes=("_baseline", "_persistence"),
        how="inner"
    )

    if merged.empty:
        print(
            f"WARNING: No matching configurations found "
            f"for {label}."
        )
        continue

    tci_improvement = (
        100
        * (
            1
            - merged["tci_mae_baseline"]
            / merged["tci_mae_persistence"]
        )
    )

    matrix_improvement = (
        100
        * (
            1
            - merged["matrix_mae_baseline"]
            / merged["matrix_mae_persistence"]
        )
    )

    rows.append({
        "Baseline": label,
        "Metric": "TCI MAE",
        "Mean (%)": tci_improvement.mean(),
        "Median (%)": tci_improvement.median(),
        "Minimum (%)": tci_improvement.min(),
        "Maximum (%)": tci_improvement.max(),
        "n_configs": tci_improvement.notna().sum(),
    })

    rows.append({
        "Baseline": label,
        "Metric": "Full-matrix MAE",
        "Mean (%)": matrix_improvement.mean(),
        "Median (%)": matrix_improvement.median(),
        "Minimum (%)": matrix_improvement.min(),
        "Maximum (%)": matrix_improvement.max(),
        "n_configs": matrix_improvement.notna().sum(),
    })


table3 = pd.DataFrame(rows)


# ------------------------------------------------------------
# Display
# ------------------------------------------------------------

print("\n" + "=" * 80)
print("TABLE 3 — Baseline improvement relative to Persistence")
print("=" * 80)

print(
    table3.to_string(
        index=False,
        float_format=lambda x: f"{x:.2f}"
    )
)


# ------------------------------------------------------------
# Save
# ------------------------------------------------------------

table3.to_csv(
    OUTPUT_DIR / "table3_baselines_vs_persistence.csv",
    index=False
)


print(
    "\nNotes: Improvement is "
    "100[1 − MAE(Baseline)/MAE(Persistence)]"
)

# ============================================================
# CONFIGURATIONS WHERE PERSISTENCE OUTPERFORMS SW0
#
# Negative SW0 skill = SW0 MAE > Persistence MAE
# ============================================================

sw0 = select_model(con, "SW0")

if sw0.empty:
    raise ValueError("SW0 model not found.")

comparison = sw0[
    ["p", "W", "q", "tci_mae", "matrix_mae"]
].merge(
    persistence[
        ["p", "W", "q", "tci_mae", "matrix_mae"]
    ],
    on=["p", "W", "q"],
    suffixes=("_SW0", "_Persistence"),
    how="inner"
)

# Skill of SW0 relative to Persistence (%)
comparison["TCI_SW0_skill_pct"] = 100 * (
    1 - comparison["tci_mae_SW0"]
    / comparison["tci_mae_Persistence"]
)

comparison["Matrix_SW0_skill_pct"] = 100 * (
    1 - comparison["matrix_mae_SW0"]
    / comparison["matrix_mae_Persistence"]
)

# Persistence outperforms SW0 when SW0 skill is negative
for metric, skill_col in [
    ("TCI MAE", "TCI_SW0_skill_pct"),
    ("Full-matrix MAE", "Matrix_SW0_skill_pct"),
]:
    worse = comparison[
        comparison[skill_col] < 0
    ].copy()

    worse = worse.sort_values(
        ["q", "W", "p"]
    )

    print("\n" + "=" * 80)
    print(f"PERSISTENCE OUTPERFORMS SW0 — {metric}")
    print("=" * 80)

    if worse.empty:
        print("No configurations found.")
        continue

    print(
        worse[
            [
                "p", "W", "q",
                skill_col
            ]
        ].to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}"
        )
    )

    print(f"\nConfigurations: {len(worse)}")


# ============================================================
# AVERAGE SW0 SKILL VS PERSISTENCE, GROUPED BY q
# ============================================================

import matplotlib.pyplot as plt

skill_cols = {
    "TCI MAE": "TCI_SW0_skill_pct",
    "Full-matrix MAE": "Matrix_SW0_skill_pct",
}

# Average over (p, W) configurations at each q
skill_by_q = (
    comparison
    .groupby("q")
    .agg(
        TCI_skill_mean=("TCI_SW0_skill_pct", "mean"),
        TCI_skill_std=("TCI_SW0_skill_pct", "std"),
        TCI_n=("TCI_SW0_skill_pct", "count"),
        Matrix_skill_mean=("Matrix_SW0_skill_pct", "mean"),
        Matrix_skill_std=("Matrix_SW0_skill_pct", "std"),
        Matrix_n=("Matrix_SW0_skill_pct", "count"),
    )
    .reset_index()
    .sort_values("q")
)

print("\n" + "=" * 80)
print("AVERAGE SW0 SKILL RELATIVE TO PERSISTENCE, BY FORECAST HORIZON")
print("=" * 80)

print(
    skill_by_q.to_string(
        index=False,
        float_format=lambda x: f"{x:.3f}"
    )
)

# Save the summary
skill_by_q.to_csv(
    OUTPUT_DIR / "sw0_skill_vs_persistence_by_q.csv",
    index=False
)

# ------------------------------------------------------------
# Plot: skill vs forecast horizon
# ------------------------------------------------------------

fig, ax = plt.subplots(figsize=(9, 5))

ax.plot(
    skill_by_q["q"],
    skill_by_q["TCI_skill_mean"],
    marker="o",
    label="TCI MAE"
)

ax.plot(
    skill_by_q["q"],
    skill_by_q["Matrix_skill_mean"],
    marker="s",
    label="Full-matrix MAE"
)

ax.axhline(0, linestyle="--", linewidth=1)

ax.set_xlabel("Forecast horizon q (days)")
ax.set_ylabel("Mean SW0 skill vs Persistence (%)")
ax.set_title("SW0 Skill Relative to Persistence vs Forecast Horizon")
ax.legend()
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(
    OUTPUT_DIR / "sw0_skill_vs_persistence_by_q.png",
    dpi=300,
    bbox_inches="tight"
)
plt.show()

# ============================================================
# SW0 SKILL RELATIVE TO PERSISTENCE — EVERY CONFIGURATION
# ============================================================

import matplotlib.pyplot as plt

# Skill = 100 * (1 - MAE_SW0 / MAE_Persistence)
comparison["TCI_SW0_skill_pct"] = 100 * (
    1 - comparison["tci_mae_SW0"]
    / comparison["tci_mae_Persistence"]
)

comparison["Matrix_SW0_skill_pct"] = 100 * (
    1 - comparison["matrix_mae_SW0"]
    / comparison["matrix_mae_Persistence"]
)

# ------------------------------------------------------------
# 1. Print skill for every (p, W, q)
# ------------------------------------------------------------

config_skill = comparison[
    [
        "p", "W", "q",
        "TCI_SW0_skill_pct",
        "Matrix_SW0_skill_pct",
    ]
].sort_values(["q", "W", "p"])

print("\n" + "=" * 90)
print("SW0 SKILL RELATIVE TO PERSISTENCE — EVERY CONFIGURATION")
print("=" * 90)

print(
    config_skill.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)

config_skill.to_csv(
    OUTPUT_DIR / "sw0_skill_vs_persistence_every_config.csv",
    index=False
)

# ------------------------------------------------------------
# 2. Average skill across configurations with the same q
# ------------------------------------------------------------

skill_by_q = (
    config_skill
    .groupby("q")
    .agg(
        TCI_skill_mean=("TCI_SW0_skill_pct", "mean"),
        TCI_n=("TCI_SW0_skill_pct", "count"),
        Matrix_skill_mean=("Matrix_SW0_skill_pct", "mean"),
        Matrix_n=("Matrix_SW0_skill_pct", "count"),
    )
    .reset_index()
    .sort_values("q")
)

print("\n" + "=" * 90)
print("MEAN SW0 SKILL BY FORECAST HORIZON")
print("=" * 90)

print(
    skill_by_q.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)

skill_by_q.to_csv(
    OUTPUT_DIR / "sw0_skill_vs_persistence_by_q.csv",
    index=False
)

# ------------------------------------------------------------
# 3. Plot mean skill vs q
# ------------------------------------------------------------

fig, ax = plt.subplots(figsize=(9, 5))

ax.plot(
    skill_by_q["q"],
    skill_by_q["TCI_skill_mean"],
    marker="o",
    label="TCI MAE"
)

ax.plot(
    skill_by_q["q"],
    skill_by_q["Matrix_skill_mean"],
    marker="s",
    label="Full-matrix MAE"
)

ax.axhline(0, linestyle="--", linewidth=1)
ax.set_xlabel("Forecast horizon q (days)")
ax.set_ylabel("Mean SW0 skill vs Persistence (%)")
ax.set_title("SW0 Skill Relative to Persistence vs Forecast Horizon")
ax.legend()
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(
    OUTPUT_DIR / "sw0_skill_vs_persistence_by_q.png",
    dpi=300,
    bbox_inches="tight"
)
plt.show()


# ============================================================
# AR_to_DY / VAR_to_DY SKILL RELATIVE TO PERSISTENCE
# Compare their performance against SW0 for every (p, W, q)
# ============================================================

import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

CONFIG_COLS = ["p", "W", "q"]
METRICS = {
    "TCI MAE": "tci_mae",
    "Full-matrix MAE": "matrix_mae",
}

# ------------------------------------------------------------
# Select models
# ------------------------------------------------------------

persistence = select_model(con, "Persistence")
sw0 = select_model(con, "SW0")
ar = select_model(con, "AR_to_DY")
var = select_model(con, "VAR_to_DY")

for name, df in [
    ("Persistence", persistence),
    ("SW0", sw0),
    ("AR_to_DY", ar),
    ("VAR_to_DY", var),
]:
    if df.empty:
        raise ValueError(f"{name} model not found.")

# Keep one row per configuration to avoid accidental many-to-many merges.
def get_model_metrics(df, model_name):
    cols = CONFIG_COLS + list(METRICS.values())
    out = df[cols].copy()

    if out.duplicated(CONFIG_COLS).any():
        raise ValueError(
            f"{model_name} has duplicate (p, W, q) configurations. "
            "Check whether results need aggregation before comparison."
        )

    return out


persistence = get_model_metrics(persistence, "Persistence").rename(
    columns={
        "tci_mae": "tci_mae_Persistence",
        "matrix_mae": "matrix_mae_Persistence",
    }
)

sw0 = get_model_metrics(sw0, "SW0").rename(
    columns={
        "tci_mae": "tci_mae_SW0",
        "matrix_mae": "matrix_mae_SW0",
    }
)

ar = get_model_metrics(ar, "AR_to_DY").rename(
    columns={
        "tci_mae": "tci_mae_AR",
        "matrix_mae": "matrix_mae_AR",
    }
)

var = get_model_metrics(var, "VAR_to_DY").rename(
    columns={
        "tci_mae": "tci_mae_VAR",
        "matrix_mae": "matrix_mae_VAR",
    }
)

# Compare only configurations available for all four models.
comparison = (
    persistence
    .merge(sw0, on=CONFIG_COLS, how="inner")
    .merge(ar, on=CONFIG_COLS, how="inner")
    .merge(var, on=CONFIG_COLS, how="inner")
)

if comparison.empty:
    raise ValueError(
        "No common (p, W, q) configurations found across "
        "Persistence, SW0, AR_to_DY, and VAR_to_DY."
    )

print(f"Common configurations: {len(comparison)}")

# ------------------------------------------------------------
# Calculate skill relative to Persistence
# Positive skill = better than Persistence
# Negative skill = worse than Persistence
# ------------------------------------------------------------

for metric in ["tci_mae", "matrix_mae"]:
    persistence_col = f"{metric}_Persistence"

    for model in ["SW0", "AR", "VAR"]:
        model_col = f"{metric}_{model}"
        skill_col = f"{metric}_{model}_skill_pct"

        comparison[skill_col] = (
            100
            * (
                1
                - comparison[model_col]
                / comparison[persistence_col]
            )
        )

# ------------------------------------------------------------
# Direct skill difference relative to SW0
# Positive = AR/VAR has better skill than SW0
# ------------------------------------------------------------

for metric in ["tci_mae", "matrix_mae"]:
    for model in ["AR", "VAR"]:
        comparison[f"{metric}_{model}_minus_SW0_skill_pp"] = (
            comparison[f"{metric}_{model}_skill_pct"]
            - comparison[f"{metric}_SW0_skill_pct"]
        )

# ------------------------------------------------------------
# 1. Print per-configuration performance
# ------------------------------------------------------------

detail_cols = CONFIG_COLS + [
    "tci_mae_SW0_skill_pct",
    "tci_mae_AR_skill_pct",
    "tci_mae_VAR_skill_pct",
    "tci_mae_AR_minus_SW0_skill_pp",
    "tci_mae_VAR_minus_SW0_skill_pp",
    "matrix_mae_SW0_skill_pct",
    "matrix_mae_AR_skill_pct",
    "matrix_mae_VAR_skill_pct",
    "matrix_mae_AR_minus_SW0_skill_pp",
    "matrix_mae_VAR_minus_SW0_skill_pp",
]

detail = comparison[detail_cols].sort_values(["q", "W", "p"])

print("\n" + "=" * 120)
print("PER-CONFIGURATION SKILL RELATIVE TO PERSISTENCE")
print("=" * 120)
print(detail.to_string(index=False, float_format=lambda x: f"{x:.3f}"))

detail.to_csv(
    OUTPUT_DIR / "ar_var_sw0_vs_persistence_every_config.csv",
    index=False,
)

# ------------------------------------------------------------
# 2. Aggregate across configurations with constant q
# ------------------------------------------------------------

summary_rows = []

for q, group in comparison.groupby("q"):
    for metric_label, metric in METRICS.items():
        for model in ["SW0", "AR", "VAR"]:
            skill_col = f"{metric}_{model}_skill_pct"
            values = group[skill_col].dropna()

            summary_rows.append({
                "q": q,
                "Metric": metric_label,
                "Model": model,
                "Mean skill (%)": values.mean(),
                "Median skill (%)": values.median(),
                "Configs better than Persistence (%)":
                    100 * (values > 0).mean(),
                "Configs better than SW0 (%)": (
                    np.nan if model == "SW0" else
                    100 * (
                        group[
                            f"{metric}_{model}_minus_SW0_skill_pp"
                        ].dropna() > 0
                    ).mean()
                ),
                "n_configs": values.count(),
            })

summary = pd.DataFrame(summary_rows)

print("\n" + "=" * 120)
print("AVERAGE SKILL BY HORIZON q")
print("=" * 120)
print(summary.to_string(index=False, float_format=lambda x: f"{x:.3f}"))

summary.to_csv(
    OUTPUT_DIR / "ar_var_sw0_skill_summary_by_q.csv",
    index=False,
)

# ------------------------------------------------------------
# 3. Plot average skill vs q
# ------------------------------------------------------------

for metric_label, metric in METRICS.items():
    fig, ax = plt.subplots(figsize=(9, 5))

    for model, marker in [
        ("SW0", "o"),
        ("AR", "s"),
        ("VAR", "^"),
    ]:
        subset = summary[
            (summary["Metric"] == metric_label)
            & (summary["Model"] == model)
        ].sort_values("q")

        ax.plot(
            subset["q"],
            subset["Mean skill (%)"],
            marker=marker,
            label=model,
        )

    ax.axhline(0, linestyle="--", linewidth=1)
    ax.set_xlabel("Forecast horizon q (days)")
    ax.set_ylabel("Mean skill vs Persistence (%)")
    ax.set_title(f"{metric_label}: AR / VAR / SW0 vs Persistence")
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    filename = (
        "ar_var_sw0_tci_skill_by_q.png"
        if metric == "tci_mae"
        else "ar_var_sw0_matrix_skill_by_q.png"
    )
    plt.savefig(OUTPUT_DIR / filename, dpi=300, bbox_inches="tight")
    plt.show()

# ------------------------------------------------------------
# 4. Print configurations where AR/VAR beats SW0
# ------------------------------------------------------------

for metric_label, metric in METRICS.items():
    for model in ["AR", "VAR"]:
        diff_col = f"{metric}_{model}_minus_SW0_skill_pp"
        better = comparison[comparison[diff_col] > 0].sort_values(
            ["q", "W", "p"]
        )

        print("\n" + "=" * 100)
        print(f"{model} OUTPERFORMS SW0 — {metric_label}")
        print("=" * 100)

        if better.empty:
            print("No configurations found.")
        else:
            print(
                better[
                    CONFIG_COLS
                    + [
                        f"{metric}_SW0_skill_pct",
                        f"{metric}_{model}_skill_pct",
                        diff_col,
                    ]
                ].to_string(
                    index=False,
                    float_format=lambda x: f"{x:.3f}",
                )
            )

# ============================================================
# ALL MODELS: SKILL RELATIVE TO PERSISTENCE, BY HORIZON q
# Average across (p, W) configurations at each fixed q
# ============================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

CONFIG_COLS = ["p", "W", "q"]
METRICS = {
    "TCI MAE": "tci_mae",
    "Full-matrix MAE": "matrix_mae",
}

persistence = select_model(con, "Persistence")

if persistence.empty:
    raise ValueError("Persistence model not found.")

persistence_metrics = persistence[
    CONFIG_COLS + list(METRICS.values())
].copy()

if persistence_metrics.duplicated(CONFIG_COLS).any():
    raise ValueError(
        "Persistence has duplicate (p, W, q) configurations."
    )

model_names = [
    model
    for model in con["model"].dropna().unique()
    if model not in {"Persistence", "ShiftMean"}
]

rows = []

for model_name in model_names:
    model_df = select_model(con, model_name)

    if model_df.empty:
        continue

    model_metrics = model_df[
        CONFIG_COLS + list(METRICS.values())
    ].copy()

    if model_metrics.duplicated(CONFIG_COLS).any():
        print(
            f"Skipping {model_name}: duplicate (p, W, q) configurations."
        )
        continue

    # Match each model with Persistence at identical (p, W, q).
    merged = model_metrics.merge(
        persistence_metrics,
        on=CONFIG_COLS,
        suffixes=("_model", "_persistence"),
        how="inner",
    )

    for metric_label, metric_col in METRICS.items():
        model_mae = merged[f"{metric_col}_model"]
        persistence_mae = merged[f"{metric_col}_persistence"]

        valid = (
            model_mae.notna()
            & persistence_mae.notna()
            & (persistence_mae > 0)
        )

        valid_rows = merged.loc[valid, CONFIG_COLS].copy()
        valid_rows["skill_pct"] = 100 * (
            1
            - model_mae.loc[valid].to_numpy()
            / persistence_mae.loc[valid].to_numpy()
        )

        # Average skill over (p, W), keeping q fixed.
        for q, group in valid_rows.groupby("q"):
            rows.append({
                "Model": model_name,
                "Metric": metric_label,
                "q": q,
                "Mean skill (%)": group["skill_pct"].mean(),
                "n_configs": group["skill_pct"].count(),
            })

skill_by_q = pd.DataFrame(rows)

if skill_by_q.empty:
    raise ValueError("No valid model–Persistence comparisons found.")

# Print summary table
print("\n" + "=" * 100)
print("MEAN MODEL SKILL VS PERSISTENCE, BY FORECAST HORIZON")
print("=" * 100)

print(
    skill_by_q.sort_values(["Metric", "q", "Model"]).to_string(
        index=False,
        float_format=lambda x: f"{x:.3f}",
    )
)

skill_by_q.to_csv(
    OUTPUT_DIR / "all_models_skill_vs_persistence_by_q.csv",
    index=False,
)

# ------------------------------------------------------------
# Plot all models on the same axes, separately for each metric
# ------------------------------------------------------------

for metric_label in METRICS:
    plot_df = skill_by_q[
        skill_by_q["Metric"] == metric_label
    ]

    fig, ax = plt.subplots(figsize=(11, 6))

    for model_name, group in plot_df.groupby("Model"):
        group = group.sort_values("q")

        ax.plot(
            group["q"],
            group["Mean skill (%)"],
            marker="o",
            linewidth=1.5,
            label=model_name,
        )

    ax.axhline(0, linestyle="--", linewidth=1)
    ax.set_xlabel("Forecast horizon q (days)")
    ax.set_ylabel("Mean skill relative to Persistence (%)")
    ax.set_title(f"{metric_label}: Model Skill vs Persistence by Horizon")
    ax.legend(
        bbox_to_anchor=(1.02, 1),
        loc="upper left",
        fontsize=8,
    )
    ax.grid(True, alpha=0.3)

    plt.tight_layout()

    filename = (
        "all_models_tci_skill_vs_persistence_by_q.png"
        if metric_label == "TCI MAE"
        else "all_models_matrix_skill_vs_persistence_by_q.png"
    )

    plt.savefig(
        OUTPUT_DIR / filename,
        dpi=300,
        bbox_inches="tight",
    )
    plt.show()