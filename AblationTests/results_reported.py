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
# TABLE 4
#
# All models vs SW0
#
# Skill:
#     100 * [1 - MAE(model) / MAE(reference)]
#
# Wins:
#     TCI win    = model TCI MAE < reference TCI MAE
#     Matrix win = model matrix MAE < reference matrix MAE
#
# Comparisons are performed separately for every matching
# (p, W, q) configuration.
#
# Special cases:
#   SW0:
#       wins_vs_SW0 = empty
#
#   ResidualRaw:
#       RR_wins = empty
#
# ALL OTHER MODELS:
#       compared against both SW0 and ResidualRaw.
#
# Includes validation checks for:
#   - duplicate configurations
#   - missing configurations
#   - NaN / non-finite MAEs
#   - unmatched configurations
#   - number of actual pairwise comparisons
# ============================================================


CONFIG_COLS = ["p", "W", "q"]
MAE_COLS = ["tci_mae", "matrix_mae"]


# ------------------------------------------------------------
# Get all models
# ------------------------------------------------------------

all_models = con["model"].dropna().unique().tolist()

table4_rows = []


# ------------------------------------------------------------
# Reference models
# ------------------------------------------------------------

sw0_reference = select_model(con, "SW0")
rr_reference = select_model(con, "ResidualRaw")

if sw0_reference.empty:
    raise ValueError("SW0 model was not found.")

if rr_reference.empty:
    raise ValueError("ResidualRaw model was not found.")


# ============================================================
# Helper: validate a model's configuration table
# ============================================================

def validate_model_configs(df, model_name):

    required_cols = CONFIG_COLS + MAE_COLS

    missing_cols = [
        c for c in required_cols
        if c not in df.columns
    ]

    if missing_cols:
        print(
            f"WARNING [{model_name}]: missing columns "
            f"{missing_cols}"
        )
        return

    # --------------------------------------------------------
    # Duplicate configurations
    # --------------------------------------------------------

    duplicates = (
        df.groupby(CONFIG_COLS)
        .size()
        .reset_index(name="count")
    )

    duplicates = duplicates[
        duplicates["count"] > 1
    ]

    if not duplicates.empty:

        print(
            f"WARNING [{model_name}]: "
            f"{len(duplicates)} duplicate (p,W,q) configurations "
            f"found."
        )

        print(
            duplicates.to_string(index=False)
        )

    # --------------------------------------------------------
    # Missing / non-finite MAEs
    # --------------------------------------------------------

    for col in MAE_COLS:

        bad = (
            ~np.isfinite(
                pd.to_numeric(
                    df[col],
                    errors="coerce"
                )
            )
        )

        if bad.any():

            print(
                f"WARNING [{model_name}]: "
                f"{bad.sum()} rows have missing/non-finite "
                f"{col}."
            )


# ------------------------------------------------------------
# Validate reference models
# ------------------------------------------------------------

validate_model_configs(
    sw0_reference,
    "SW0"
)

validate_model_configs(
    rr_reference,
    "ResidualRaw"
)


# ============================================================
# Helper: pair two models configuration-by-configuration
# ============================================================

def compare_model_to_reference(
    model_df,
    reference_df,
    model_name,
    reference_name
):

    # --------------------------------------------------------
    # Keep only required columns
    # --------------------------------------------------------

    left = model_df[
        CONFIG_COLS + MAE_COLS
    ].copy()

    right = reference_df[
        CONFIG_COLS + MAE_COLS
    ].copy()


    # --------------------------------------------------------
    # Configuration sets
    # --------------------------------------------------------

    left_configs = set(
        map(
            tuple,
            left[CONFIG_COLS].itertuples(
                index=False,
                name=None
            )
        )
    )

    right_configs = set(
        map(
            tuple,
            right[CONFIG_COLS].itertuples(
                index=False,
                name=None
            )
        )
    )


    # --------------------------------------------------------
    # Check missing configurations
    # --------------------------------------------------------

    only_model = left_configs - right_configs
    only_reference = right_configs - left_configs

    if only_model:

        print(
            f"WARNING [{model_name} vs {reference_name}]: "
            f"{len(only_model)} configurations exist in "
            f"{model_name} but not in {reference_name}."
        )

        print(
            "  Model-only configs:",
            sorted(only_model)[:20]
        )


    if only_reference:

        print(
            f"WARNING [{model_name} vs {reference_name}]: "
            f"{len(only_reference)} configurations exist in "
            f"{reference_name} but not in {model_name}."
        )

        print(
            "  Reference-only configs:",
            sorted(only_reference)[:20]
        )


    # --------------------------------------------------------
    # Merge exact configuration pairs
    # --------------------------------------------------------

    merged = left.merge(
        right,
        on=CONFIG_COLS,
        suffixes=("_model", "_reference"),
        how="inner"
    )


    # --------------------------------------------------------
    # Check matching count
    # --------------------------------------------------------

    expected_matches = len(
        left_configs & right_configs
    )

    actual_matches = len(merged)

    if actual_matches != expected_matches:

        print(
            f"WARNING [{model_name} vs {reference_name}]: "
            f"expected {expected_matches} matched configurations "
            f"but merge produced {actual_matches}."
        )


    # --------------------------------------------------------
    # Check missing/non-finite MAEs in matched pairs
    # --------------------------------------------------------

    valid_tci = (
        np.isfinite(merged["tci_mae_model"])
        &
        np.isfinite(merged["tci_mae_reference"])
    )

    valid_matrix = (
        np.isfinite(merged["matrix_mae_model"])
        &
        np.isfinite(merged["matrix_mae_reference"])
    )


    invalid_tci = (~valid_tci).sum()
    invalid_matrix = (~valid_matrix).sum()

    if invalid_tci:

        print(
            f"WARNING [{model_name} vs {reference_name}]: "
            f"{invalid_tci} matched configurations have "
            f"invalid TCI MAE."
        )

    if invalid_matrix:

        print(
            f"WARNING [{model_name} vs {reference_name}]: "
            f"{invalid_matrix} matched configurations have "
            f"invalid matrix MAE."
        )


    # --------------------------------------------------------
    # Remove invalid pairs for actual calculations
    # --------------------------------------------------------

    tci = merged.loc[
        valid_tci,
        ["p", "W", "q", "tci_mae_model", "tci_mae_reference"]
    ]

    matrix = merged.loc[
        valid_matrix,
        ["p", "W", "q",
         "matrix_mae_model",
         "matrix_mae_reference"]
    ]


    # --------------------------------------------------------
    # Percentage skill
    # --------------------------------------------------------

    tci_skill = (
        100
        * (
            1
            - tci["tci_mae_model"]
            / tci["tci_mae_reference"]
        )
    )

    matrix_skill = (
        100
        * (
            1
            - matrix["matrix_mae_model"]
            / matrix["matrix_mae_reference"]
        )
    )


    # --------------------------------------------------------
    # Wins
    # --------------------------------------------------------

    tci_wins = (
        tci["tci_mae_model"]
        < tci["tci_mae_reference"]
    ).sum()

    matrix_wins = (
        matrix["matrix_mae_model"]
        < matrix["matrix_mae_reference"]
    ).sum()


    # --------------------------------------------------------
    # Final consistency check
    # --------------------------------------------------------

    print(
        f"[CHECK] {model_name} vs {reference_name}: "
        f"{actual_matches} matched configs, "
        f"{len(tci)} valid TCI comparisons, "
        f"{len(matrix)} valid matrix comparisons, "
        f"TCI wins={tci_wins}, "
        f"Matrix wins={matrix_wins}"
    )


    return {
        "tci_skill": tci_skill,
        "matrix_skill": matrix_skill,
        "tci_wins": tci_wins,
        "matrix_wins": matrix_wins,
        "n_matched": actual_matches,
        "n_tci_valid": len(tci),
        "n_matrix_valid": len(matrix),
    }


# ============================================================
# Process every model
# ============================================================

for model in all_models:

    df = select_model(con, model)

    if df.empty:

        print(
            f"\nWARNING: Model '{model}' was not found "
            f"in consolidated_skill_table.csv"
        )

        continue


    print("\n" + "-" * 80)
    print(f"CHECKING MODEL: {model}")
    print("-" * 80)


    validate_model_configs(
        df,
        model
    )


    # ========================================================
    # VS SW0
    # ========================================================

    if model == "SW0":

        # Reference against itself is not reported.
        sw0_result = None

        tci_skill = pd.Series(dtype=float)
        matrix_skill = pd.Series(dtype=float)

        tci_wins_vs_sw0 = np.nan
        matrix_wins_vs_sw0 = np.nan

        print(
            "[CHECK] SW0: wins vs SW0 intentionally left empty "
            "(reference model)."
        )

    else:

        sw0_result = compare_model_to_reference(
            df,
            sw0_reference,
            model,
            "SW0"
        )

        tci_skill = sw0_result["tci_skill"]
        matrix_skill = sw0_result["matrix_skill"]

        tci_wins_vs_sw0 = (
            sw0_result["tci_wins"]
        )

        matrix_wins_vs_sw0 = (
            sw0_result["matrix_wins"]
        )


    # ========================================================
    # VS ResidualRaw
    # ========================================================

    if model == "ResidualRaw":

        # Reference against itself is not reported.
        rr_result = None

        rr_wins_tci = np.nan
        rr_wins_matrix = np.nan

        print(
            "[CHECK] ResidualRaw: RR wins intentionally left "
            "empty (reference model)."
        )

    else:
        rr_result = compare_model_to_reference(
            df,
            rr_reference,
            model,
            "ResidualRaw"
        )

        rr_wins_tci = (
            rr_result["tci_wins"]
        )

        rr_wins_matrix = (
            rr_result["matrix_wins"]
        )


    # ========================================================
    # Build row
    # ========================================================

    table4_rows.append({

        "model": model,

        # ----------------------------------------------------
        # TCI skill vs SW0 (%)
        # ----------------------------------------------------

        "TCI_mean_skill_vs_SW0":
            tci_skill.mean()
            if not tci_skill.empty else np.nan,

        "TCI_median_skill_vs_SW0":
            tci_skill.median()
            if not tci_skill.empty else np.nan,

        "TCI_min_skill_vs_SW0":
            tci_skill.min()
            if not tci_skill.empty else np.nan,

        "TCI_max_skill_vs_SW0":
            tci_skill.max()
            if not tci_skill.empty else np.nan,


        # ----------------------------------------------------
        # Matrix skill vs SW0 (%)
        # ----------------------------------------------------

        "Matrix_mean_skill_vs_SW0":
            matrix_skill.mean()
            if not matrix_skill.empty else np.nan,

        "Matrix_median_skill_vs_SW0":
            matrix_skill.median()
            if not matrix_skill.empty else np.nan,

        "Matrix_min_skill_vs_SW0":
            matrix_skill.min()
            if not matrix_skill.empty else np.nan,

        "Matrix_max_skill_vs_SW0":
            matrix_skill.max()
            if not matrix_skill.empty else np.nan,


        # ----------------------------------------------------
        # Number of configurations in original model
        # ----------------------------------------------------

        "n_configs":
            len(df),


        # ----------------------------------------------------
        # Wins vs SW0
        # ----------------------------------------------------

        "TCI_wins_vs_SW0":
            tci_wins_vs_sw0,

        "Matrix_wins_vs_SW0":
            matrix_wins_vs_sw0,


        # ----------------------------------------------------
        # Wins vs ResidualRaw
        # ----------------------------------------------------

        "RR_wins_TCI":
            rr_wins_tci,

        "RR_wins_Matrix":
            rr_wins_matrix,
    })


# ============================================================
# Build final table
# ============================================================

table4 = pd.DataFrame(table4_rows)


# ============================================================
# Final table-level checks
# ============================================================

print("\n" + "=" * 80)
print("TABLE 4 — FINAL CHECKS")
print("=" * 80)

print(
    f"Models included: {len(table4)}"
)

print(
    "Models:",
    table4["model"].tolist()
)

print(
    "\nModels with missing TCI skill:"
)

missing_tci = table4[
    table4["TCI_mean_skill_vs_SW0"].isna()
]["model"].tolist()

print(
    missing_tci if missing_tci else "None"
)

print(
    "\nModels with missing Matrix skill:"
)

missing_matrix = table4[
    table4["Matrix_mean_skill_vs_SW0"].isna()
]["model"].tolist()

print(
    missing_matrix if missing_matrix else "None"
)


# ============================================================
# Display
# ============================================================

print("\n" + "=" * 80)
print("TABLE 4 — All models vs SW0")
print("=" * 80)

if table4.empty:

    print("No models found.")

else:

    print(
        table4.to_string(
            index=False,
            float_format=lambda x: f"{x:.3f}"
        )
    )


# ============================================================
# Save
# ============================================================

table4.to_csv(
    OUTPUT_DIR / "table4_all_models_vs_SW0.csv",
    index=False
)

# ============================================================
# TABLE 5
#
# Averaged across all configurations:
#
#   - mean TCI MAE
#   - median TCI MAE
#   - mean matrix MAE
#   - median matrix MAE
#   - number of TCI wins
#   - number of matrix wins
# ============================================================

table5 = (
    con.groupby("model")
    .agg(
        mean_TCI_MAE=("tci_mae", "mean"),
        median_TCI_MAE=("tci_mae", "median"),

        mean_matrix_MAE=("matrix_mae", "mean"),
        median_matrix_MAE=("matrix_mae", "median"),

        n_configs=("model", "size"),
    )
    .reset_index()
)


# ------------------------------------------------------------
# Count configuration wins
#
# For each (p, W, q), the model with the lowest MAE wins.
#
# If there is an exact tie, each tied model receives a win.
# ------------------------------------------------------------

def get_wins(df, metric):

    winners = []

    for _, group in df.groupby(
        ["p", "W", "q"],
        sort=False
    ):

        group = group.dropna(
            subset=[metric]
        )

        if group.empty:
            continue

        min_value = group[metric].min()

        winning_models = group.loc[
            group[metric] == min_value,
            "model"
        ]

        winners.extend(
            winning_models.tolist()
        )

    if not winners:
        return pd.Series(
            dtype=int
        )

    return pd.Series(
        winners
    ).value_counts()


tci_wins = get_wins(
    con,
    "tci_mae"
)

matrix_wins = get_wins(
    con,
    "matrix_mae"
)


table5["TCI_wins"] = (
    table5["model"]
    .map(tci_wins)
    .fillna(0)
    .astype(int)
)

table5["Matrix_wins"] = (
    table5["model"]
    .map(matrix_wins)
    .fillna(0)
    .astype(int)
)


table5 = (
    table5
    .sort_values("mean_TCI_MAE")
    .reset_index(drop=True)
)


print("\n" + "=" * 80)
print("TABLE 5 — Average performance across configurations")
print("=" * 80)

print(table5.to_string(index=False))


table5.to_csv(
    OUTPUT_DIR / "table5_average_performance.csv",
    index=False
)


# ============================================================
# TABLE 6
#
# Aggregated skill vs horizon for RR.
#
# RR = ResidualRaw
#
# For each q, average over all available p and W.
#
# Skill is reported as PERCENTAGE.
# ============================================================

rr = select_model(
    con,
    RR_MODEL
)


if rr.empty:

    print("\n" + "=" * 80)
    print("TABLE 6 — RR skill vs horizon")
    print("=" * 80)

    print(
        f"WARNING: RR model '{RR_MODEL}' "
        "was not found."
    )

    table6 = pd.DataFrame()

else:

    table6 = (
        rr.groupby("q")
        .agg(
            mean_TCI_skill_vs_SW0=(
                "tci_skill_vs_SW0",
                "mean"
            ),

            median_TCI_skill_vs_SW0=(
                "tci_skill_vs_SW0",
                "median"
            ),

            min_TCI_skill_vs_SW0=(
                "tci_skill_vs_SW0",
                "min"
            ),

            max_TCI_skill_vs_SW0=(
                "tci_skill_vs_SW0",
                "max"
            ),

            mean_matrix_skill_vs_SW0=(
                "matrix_skill_vs_SW0",
                "mean"
            ),

            median_matrix_skill_vs_SW0=(
                "matrix_skill_vs_SW0",
                "median"
            ),

            min_matrix_skill_vs_SW0=(
                "matrix_skill_vs_SW0",
                "min"
            ),

            max_matrix_skill_vs_SW0=(
                "matrix_skill_vs_SW0",
                "max"
            ),

            n_configs=("model", "size"),
        )
        .reset_index()
        .sort_values("q")
    )


    # --------------------------------------------------------
    # Convert skill from fraction to percentage
    # --------------------------------------------------------

    skill_columns = [
        "mean_TCI_skill_vs_SW0",
        "median_TCI_skill_vs_SW0",
        "min_TCI_skill_vs_SW0",
        "max_TCI_skill_vs_SW0",
        "mean_matrix_skill_vs_SW0",
        "median_matrix_skill_vs_SW0",
        "min_matrix_skill_vs_SW0",
        "max_matrix_skill_vs_SW0",
    ]

    table6[skill_columns] *= 100


    print("\n" + "=" * 80)
    print("TABLE 6 — RR skill vs horizon (%)")
    print("=" * 80)

    print(
        table6.to_string(
            index=False
        )
    )


table6.to_csv(
    OUTPUT_DIR / "table6_RR_skill_vs_horizon.csv",
    index=False
)


# ============================================================
# TABLE 7
#
# Skill vs horizon for multiple models.
#
# For each q:
#   average skill across p and W.
#
# Skill is reported as PERCENTAGE.
#
# Models:
#   SW0
#   ResidualRaw
#   SWM
#   ShiftMean
#   WMResidualRaw
#   ResidualRawGraph
#   WMResidualRawGraph
# ============================================================

table7_models = [
    "SW0",
    "ResidualRaw",
    # "SWM",
    # "ShiftMean",
    # "WMResidualRaw",
    "ResidualRawGraph",
    # "WMResidualRawGraph",
    "ResidualRawStructure",
    "ResidualStructure",
    "ResidualGraphFilter",
]


# ------------------------------------------------------------
# Check which requested models actually exist
# ------------------------------------------------------------

available_models = set(
    con["model"].dropna().unique()
)

print("\n" + "=" * 80)
print("TABLE 7 MODEL CHECK")
print("=" * 80)

for model in table7_models:

    if model in available_models:
        print(
            f"[OK] {model}: found"
        )
    else:
        print(
            f"[WARNING] {model}: NOT found in consolidated_skill_table.csv"
        )


# ------------------------------------------------------------
# Build Table 7
# ------------------------------------------------------------

table7_rows = []


for q, group in con.groupby(
    "q",
    sort=True
):

    row = {
        "q": q,
    }

    for model in table7_models:

        df = select_model(
            group,
            model
        )

        if df.empty:

            # ------------------------------------------------
            # SW0 is always the zero-skill reference.
            # Other missing models remain NaN.
            # ------------------------------------------------

            if model == "SW0":

                row[
                    f"{model}_TCI_skill"
                ] = 0.0

                row[
                    f"{model}_matrix_skill"
                ] = 0.0

            else:

                row[
                    f"{model}_TCI_skill"
                ] = np.nan

                row[
                    f"{model}_matrix_skill"
                ] = np.nan

        else:

            # ------------------------------------------------
            # Reported skill is assumed to be stored as a
            # fraction, so convert to percentage.
            # ------------------------------------------------

            row[
                f"{model}_TCI_skill"
            ] = (
                df["tci_skill_vs_SW0"].mean()
                * 100
            )

            row[
                f"{model}_matrix_skill"
            ] = (
                df["matrix_skill_vs_SW0"].mean()
                * 100
            )

    table7_rows.append(row)


table7 = pd.DataFrame(
    table7_rows
)


# ============================================================
# TABLE 7 OUTPUT
# ============================================================

print("\n" + "=" * 80)
print("TABLE 7 — Model skill vs SW0 by horizon (%)")
print("=" * 80)

print(
    table7.to_string(
        index=False,
        float_format=lambda x: f"{x:.3f}"
    )
)


table7.to_csv(
    OUTPUT_DIR
    / "table7_RR_vs_SW0_skill_by_horizon.csv",
    index=False
)


# ============================================================
# TABLE 7 GRAPH — TCI
#
# Skill vs q, averaged across p and W.
# ============================================================

plt.figure(
    figsize=(8, 5)
)


for model in table7_models:

    column = (
        f"{model}_TCI_skill"
    )

    if column not in table7.columns:
        continue

    valid = (
        table7[column].notna()
    )

    if valid.any():

        plt.plot(
            table7.loc[
                valid,
                "q"
            ],
            table7.loc[
                valid,
                column
            ],
            marker="o",
            label=model,
        )


plt.axhline(
    0,
    linewidth=1,
)

plt.xlabel(
    "Forecast horizon q"
)

plt.ylabel(
    "TCI skill vs SW0 (%)"
)

plt.title(
    "TCI skill vs forecast horizon"
)

plt.legend()

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR
    / "table7_TCI_skill_vs_q.png",
    dpi=300,
)

plt.show()


# ============================================================
# TABLE 7 GRAPH — MATRIX
#
# Skill vs q, averaged across p and W.
# ============================================================

plt.figure(
    figsize=(8, 5)
)


for model in table7_models:

    column = (
        f"{model}_matrix_skill"
    )

    if column not in table7.columns:
        continue

    valid = (
        table7[column].notna()
    )

    if valid.any():

        plt.plot(
            table7.loc[
                valid,
                "q"
            ],
            table7.loc[
                valid,
                column
            ],
            marker="o",
            label=model,
        )


plt.axhline(
    0,
    linewidth=1,
)

plt.xlabel(
    "Forecast horizon q"
)

plt.ylabel(
    "Matrix skill vs SW0 (%)"
)

plt.title(
    "Matrix skill vs forecast horizon"
)

plt.legend()

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR
    / "table7_matrix_skill_vs_q.png",
    dpi=300,
)

plt.show()


# ============================================================
# ADDITIONAL DIAGNOSTIC
#
# Show the raw skill values stored in the CSV.
#
# These are NOT recalculated here.
# ============================================================

print("\n" + "=" * 80)
print("SKILL DATA CHECK")
print("=" * 80)

print(
    con[
        [
            "p",
            "W",
            "q",
            "model",
            "tci_skill_vs_SW0",
            "matrix_skill_vs_SW0",
        ]
    ]
    .head(20)
    .to_string(index=False)
)


# ============================================================
# FINAL
# ============================================================

print("\n" + "=" * 80)
print("DONE")
print("=" * 80)

print(
    f"Output directory:\n{OUTPUT_DIR}"
)

print("\nFiles generated:")

for file in sorted(
    OUTPUT_DIR.iterdir()
):
    print(
        " ",
        file.name
    )


# ============================================================
# TABLES 8–11 + FIGURES 8–11
#
# SW0 vs SWM FAMILY COMPARISON
#
# Comparisons:
#   SWM                  vs SW0
#   WMResidualRaw        vs ResidualRaw
#   WMResidualRawGraph   vs ResidualRawGraph
#
# Every comparison is paired on the exact same:
#   (p, W, q)
#
# Positive improvement (%) means the SWM-based model has
# LOWER MAE than the corresponding SW0-based model.
# ============================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# CONFIGURATION
# ============================================================

SWM_PAIRINGS = [
    {
        "baseline": "SW0",
        "wm": "SWM",
        "label": "SWM vs SW0",
    },
    {
        "baseline": "ResidualRaw",
        "wm": "WMResidualRaw",
        "label": "WMResidualRaw vs ResidualRaw",
    },
    {
        "baseline": "ResidualRawGraph",
        "wm": "WMResidualRawGraph",
        "label": "WMResidualRawGraph vs ResidualRawGraph",
    },
]

CONFIG_COLS = ["p", "W", "q"]

TCI_COL = "tci_mae"
MATRIX_COL = "matrix_mae"


# ============================================================
# VALIDATION HELPERS
# ============================================================

def validate_pair_model(df, model_name):

    required = CONFIG_COLS + [
        "model",
        TCI_COL,
        MATRIX_COL,
    ]

    missing = [
        c for c in required
        if c not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing columns for {model_name}: {missing}"
        )

    model_df = df[
        df["model"] == model_name
    ].copy()

    if model_df.empty:
        print(
            f"[WARNING] Model not found: {model_name}"
        )
        return model_df

    duplicate_mask = model_df.duplicated(
        CONFIG_COLS,
        keep=False
    )

    if duplicate_mask.any():

        duplicates = (
            model_df.loc[
                duplicate_mask,
                CONFIG_COLS
            ]
            .drop_duplicates()
        )

        raise ValueError(
            f"Duplicate configurations found for "
            f"{model_name}:\n{duplicates}"
        )

    for col in [TCI_COL, MATRIX_COL]:

        bad = ~np.isfinite(
            model_df[col].to_numpy(dtype=float)
        )

        if bad.any():

            print(
                f"[WARNING] {model_name}: "
                f"{bad.sum()} non-finite values in {col}"
            )

    return model_df


def make_paired_comparison(
    con,
    baseline_name,
    wm_name,
    pair_label,
):

    base = validate_pair_model(
        con,
        baseline_name
    )

    wm = validate_pair_model(
        con,
        wm_name
    )

    if base.empty or wm.empty:
        return pd.DataFrame()

    base = base[
        CONFIG_COLS + [
            TCI_COL,
            MATRIX_COL,
        ]
    ].rename(
        columns={
            TCI_COL: "baseline_tci_mae",
            MATRIX_COL: "baseline_matrix_mae",
        }
    )

    wm = wm[
        CONFIG_COLS + [
            TCI_COL,
            MATRIX_COL,
        ]
    ].rename(
        columns={
            TCI_COL: "wm_tci_mae",
            MATRIX_COL: "wm_matrix_mae",
        }
    )

    paired = base.merge(
        wm,
        on=CONFIG_COLS,
        how="inner",
        validate="one_to_one",
    )

    base_configs = set(
        map(
            tuple,
            base[CONFIG_COLS].to_numpy()
        )
    )

    wm_configs = set(
        map(
            tuple,
            wm[CONFIG_COLS].to_numpy()
        )
    )

    only_base = base_configs - wm_configs
    only_wm = wm_configs - base_configs

    if only_base:
        print(
            f"[WARNING] {pair_label}: "
            f"{len(only_base)} configurations only in "
            f"{baseline_name}"
        )

    if only_wm:
        print(
            f"[WARNING] {pair_label}: "
            f"{len(only_wm)} configurations only in "
            f"{wm_name}"
        )

    if paired.empty:
        print(
            f"[WARNING] {pair_label}: "
            "no matched configurations."
        )
        return paired

    # --------------------------------------------------------
    # Percentage improvement
    #
    # Positive = WM model has lower error.
    # --------------------------------------------------------

    paired["tci_improvement_pct"] = (
        100.0
        * (
            1.0
            - paired["wm_tci_mae"]
            / paired["baseline_tci_mae"]
        )
    )

    paired["matrix_improvement_pct"] = (
        100.0
        * (
            1.0
            - paired["wm_matrix_mae"]
            / paired["baseline_matrix_mae"]
        )
    )

    # --------------------------------------------------------
    # Win indicators
    # --------------------------------------------------------

    paired["tci_wm_win"] = (
        paired["wm_tci_mae"]
        < paired["baseline_tci_mae"]
    )

    paired["matrix_wm_win"] = (
        paired["wm_matrix_mae"]
        < paired["baseline_matrix_mae"]
    )

    paired["tci_tie"] = (
        paired["wm_tci_mae"]
        == paired["baseline_tci_mae"]
    )

    paired["matrix_tie"] = (
        paired["wm_matrix_mae"]
        == paired["baseline_matrix_mae"]
    )

    paired["pair"] = pair_label
    paired["baseline_model"] = baseline_name
    paired["wm_model"] = wm_name

    return paired


# ============================================================
# BUILD ALL PAIRED DATA
# ============================================================

paired_frames = []

print("\n" + "=" * 90)
print("SW0 vs SWM PAIRED COMPARISON")
print("=" * 90)

for pair in SWM_PAIRINGS:

    paired = make_paired_comparison(
        con=con,
        baseline_name=pair["baseline"],
        wm_name=pair["wm"],
        pair_label=pair["label"],
    )

    if paired.empty:
        continue

    paired_frames.append(paired)

    print(
        f"[CHECK] {pair['label']}: "
        f"{len(paired)} matched configurations"
    )

if paired_frames:

    swm_pairs = pd.concat(
        paired_frames,
        ignore_index=True
    )

else:

    swm_pairs = pd.DataFrame()


if swm_pairs.empty:

    print(
        "\n[WARNING] No paired SW0/SWM comparisons "
        "could be constructed."
    )

else:

    # ========================================================
    # TABLE 8
    #
    # WIN COUNTS AND WIN PERCENTAGES
    # ========================================================

    table8_rows = []

    for pair in SWM_PAIRINGS:

        label = pair["label"]

        df = swm_pairs[
            swm_pairs["pair"] == label
        ]

        if df.empty:
            continue

        n = len(df)

        tci_wins = int(
            df["tci_wm_win"].sum()
        )

        matrix_wins = int(
            df["matrix_wm_win"].sum()
        )

        tci_ties = int(
            df["tci_tie"].sum()
        )

        matrix_ties = int(
            df["matrix_tie"].sum()
        )

        table8_rows.append({
            "Comparison": label,

            "n_configs": n,

            "TCI_WM_wins": tci_wins,
            "TCI_baseline_wins": int(
                n - tci_wins - tci_ties
            ),
            "TCI_ties": tci_ties,
            "TCI_WM_win_%": (
                100 * tci_wins / n
            ),

            "Matrix_WM_wins": matrix_wins,
            "Matrix_baseline_wins": int(
                n - matrix_wins - matrix_ties
            ),
            "Matrix_ties": matrix_ties,
            "Matrix_WM_win_%": (
                100 * matrix_wins / n
            ),
        })

    table8 = pd.DataFrame(
        table8_rows
    )

    print("\n" + "=" * 90)
    print("TABLE 8 — SWM FAMILY WIN COUNTS")
    print("=" * 90)

    print(
        table8.to_string(
            index=False,
            float_format=lambda x: f"{x:.2f}"
        )
    )

    table8.to_csv(
        OUTPUT_DIR
        / "table8_swm_family_win_counts.csv",
        index=False
    )


    # ========================================================
    # TABLE 9
    #
    # MAGNITUDE OF PAIRED IMPROVEMENT
    #
    # Positive = WM model better.
    # ========================================================

    table9_rows = []

    for pair in SWM_PAIRINGS:

        label = pair["label"]

        df = swm_pairs[
            swm_pairs["pair"] == label
        ]

        if df.empty:
            continue

        for metric, col in [
            ("TCI MAE", "tci_improvement_pct"),
            ("Matrix MAE", "matrix_improvement_pct"),
        ]:

            values = df[col].dropna()

            table9_rows.append({
                "Comparison": label,
                "Metric": metric,
                "Mean improvement (%)": values.mean(),
                "Median improvement (%)": values.median(),
                "Minimum (%)": values.min(),
                "Maximum (%)": values.max(),
                "Std (%)": values.std(ddof=1),
                "n_configs": len(values),
            })

    table9 = pd.DataFrame(
        table9_rows
    )

    print("\n" + "=" * 90)
    print("TABLE 9 — MAGNITUDE OF PAIRED IMPROVEMENT")
    print("=" * 90)

    print(
        table9.to_string(
            index=False,
            float_format=lambda x: f"{x:.3f}"
        )
    )

    table9.to_csv(
        OUTPUT_DIR
        / "table9_swm_family_paired_improvement.csv",
        index=False
    )


    # ========================================================
    # TABLE 10
    #
    # IMPROVEMENT BY FORECAST HORIZON
    #
    # Average across p and W for each q.
    # ========================================================

    table10_rows = []

    for pair in SWM_PAIRINGS:

        label = pair["label"]

        df = swm_pairs[
            swm_pairs["pair"] == label
        ]

        if df.empty:
            continue

        grouped = (
            df.groupby("q")
            .agg(
                TCI_mean_improvement=(
                    "tci_improvement_pct",
                    "mean"
                ),
                TCI_median_improvement=(
                    "tci_improvement_pct",
                    "median"
                ),
                Matrix_mean_improvement=(
                    "matrix_improvement_pct",
                    "mean"
                ),
                Matrix_median_improvement=(
                    "matrix_improvement_pct",
                    "median"
                ),
                TCI_WM_wins=(
                    "tci_wm_win",
                    "sum"
                ),
                Matrix_WM_wins=(
                    "matrix_wm_win",
                    "sum"
                ),
                n_configs=(
                    "pair",
                    "size"
                ),
            )
            .reset_index()
        )

        grouped["Comparison"] = label

        grouped["TCI_WM_win_%"] = (
            100
            * grouped["TCI_WM_wins"]
            / grouped["n_configs"]
        )

        grouped["Matrix_WM_win_%"] = (
            100
            * grouped["Matrix_WM_wins"]
            / grouped["n_configs"]
        )

        table10_rows.append(
            grouped[
                [
                    "Comparison",
                    "q",
                    "TCI_mean_improvement",
                    "TCI_median_improvement",
                    "TCI_WM_win_%",
                    "Matrix_mean_improvement",
                    "Matrix_median_improvement",
                    "Matrix_WM_win_%",
                    "n_configs",
                ]
            ]
        )

    table10 = pd.concat(
        table10_rows,
        ignore_index=True
    )

    print("\n" + "=" * 90)
    print("TABLE 10 — SWM IMPROVEMENT BY FORECAST HORIZON (%)")
    print("=" * 90)

    print(
        table10.to_string(
            index=False,
            float_format=lambda x: f"{x:.3f}"
        )
    )

    table10.to_csv(
        OUTPUT_DIR
        / "table10_swm_family_improvement_by_horizon.csv",
        index=False
    )


    # ========================================================
    # TABLE 11
    #
    # ABSOLUTE PAIRED MAE
    #
    # This complements the percentage improvement table.
    # ========================================================

    table11_rows = []

    for pair in SWM_PAIRINGS:

        label = pair["label"]

        df = swm_pairs[
            swm_pairs["pair"] == label
        ]

        if df.empty:
            continue

        table11_rows.append({
            "Comparison": label,

            "Baseline mean TCI MAE":
                df["baseline_tci_mae"].mean(),

            "WM mean TCI MAE":
                df["wm_tci_mae"].mean(),

            "Baseline median TCI MAE":
                df["baseline_tci_mae"].median(),

            "WM median TCI MAE":
                df["wm_tci_mae"].median(),

            "Baseline mean Matrix MAE":
                df["baseline_matrix_mae"].mean(),

            "WM mean Matrix MAE":
                df["wm_matrix_mae"].mean(),

            "Baseline median Matrix MAE":
                df["baseline_matrix_mae"].median(),

            "WM median Matrix MAE":
                df["wm_matrix_mae"].median(),

            "n_configs":
                len(df),
        })

    table11 = pd.DataFrame(
        table11_rows
    )

    print("\n" + "=" * 90)
    print("TABLE 11 — ABSOLUTE PAIRED MAE")
    print("=" * 90)

    print(
        table11.to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}"
        )
    )

    table11.to_csv(
        OUTPUT_DIR
        / "table11_swm_family_absolute_mae.csv",
        index=False
    )


    # ========================================================
    # FIGURE 8
    #
    # PAIRED TCI MAE SCATTER
    #
    # x = SW0-family MAE
    # y = SWM-family MAE
    #
    # Below y=x -> SWM better
    # Above y=x -> SW0 better
    # ========================================================

    plt.figure(figsize=(8, 6))

    for pair in SWM_PAIRINGS:

        label = pair["label"]

        df = swm_pairs[
            swm_pairs["pair"] == label
        ]

        if df.empty:
            continue

        plt.scatter(
            df["baseline_tci_mae"],
            df["wm_tci_mae"],
            alpha=0.75,
            label=label,
        )

    all_x = swm_pairs[
        "baseline_tci_mae"
    ].to_numpy()

    all_y = swm_pairs[
        "wm_tci_mae"
    ].to_numpy()

    lo = min(
        np.nanmin(all_x),
        np.nanmin(all_y)
    )

    hi = max(
        np.nanmax(all_x),
        np.nanmax(all_y)
    )

    margin = 0.03 * (hi - lo)

    plt.plot(
        [lo - margin, hi + margin],
        [lo - margin, hi + margin],
        linestyle="--",
        linewidth=1,
        label="Equal MAE",
    )

    plt.xlabel(
        "SW0-family TCI MAE"
    )

    plt.ylabel(
        "SWM-family TCI MAE"
    )

    plt.title(
        "Paired TCI MAE: SWM family vs SW0 family"
    )

    plt.legend()
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR
        / "figure8_paired_tci_mae_swm_vs_sw0.png",
        dpi=300,
    )

    plt.show()


    # ========================================================
    # FIGURE 9
    #
    # PAIRED MATRIX MAE SCATTER
    # ========================================================

    plt.figure(figsize=(8, 6))

    for pair in SWM_PAIRINGS:

        label = pair["label"]

        df = swm_pairs[
            swm_pairs["pair"] == label
        ]

        if df.empty:
            continue

        plt.scatter(
            df["baseline_matrix_mae"],
            df["wm_matrix_mae"],
            alpha=0.75,
            label=label,
        )

    all_x = swm_pairs[
        "baseline_matrix_mae"
    ].to_numpy()

    all_y = swm_pairs[
        "wm_matrix_mae"
    ].to_numpy()

    lo = min(
        np.nanmin(all_x),
        np.nanmin(all_y)
    )

    hi = max(
        np.nanmax(all_x),
        np.nanmax(all_y)
    )

    margin = 0.03 * (hi - lo)

    plt.plot(
        [lo - margin, hi + margin],
        [lo - margin, hi + margin],
        linestyle="--",
        linewidth=1,
        label="Equal MAE",
    )

    plt.xlabel(
        "SW0-family matrix MAE"
    )

    plt.ylabel(
        "SWM-family matrix MAE"
    )

    plt.title(
        "Paired matrix MAE: SWM family vs SW0 family"
    )

    plt.legend()
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR
        / "figure9_paired_matrix_mae_swm_vs_sw0.png",
        dpi=300,
    )

    plt.show()


    # ========================================================
    # FIGURE 10
    #
    # TCI IMPROVEMENT VS FORECAST HORIZON
    # ========================================================

    plt.figure(figsize=(8, 6))

    for pair in SWM_PAIRINGS:

        label = pair["label"]

        df = (
            swm_pairs[
                swm_pairs["pair"] == label
            ]
            .groupby("q")[
                "tci_improvement_pct"
            ]
            .mean()
            .reset_index()
        )

        if df.empty:
            continue

        plt.plot(
            df["q"],
            df["tci_improvement_pct"],
            marker="o",
            label=label,
        )

    plt.axhline(
        0,
        linestyle="--",
        linewidth=1,
    )

    plt.xlabel(
        "Forecast horizon q"
    )

    plt.ylabel(
        "TCI MAE improvement (%)"
    )

    plt.title(
        "SWM-family improvement over SW0-family by horizon"
    )

    plt.legend()
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR
        / "figure10_tci_swm_improvement_vs_horizon.png",
        dpi=300,
    )

    plt.show()


    # ========================================================
    # FIGURE 11
    #
    # MATRIX IMPROVEMENT VS FORECAST HORIZON
    # ========================================================

    plt.figure(figsize=(8, 6))

    for pair in SWM_PAIRINGS:

        label = pair["label"]

        df = (
            swm_pairs[
                swm_pairs["pair"] == label
            ]
            .groupby("q")[
                "matrix_improvement_pct"
            ]
            .mean()
            .reset_index()
        )

        if df.empty:
            continue

        plt.plot(
            df["q"],
            df["matrix_improvement_pct"],
            marker="o",
            label=label,
        )

    plt.axhline(
        0,
        linestyle="--",
        linewidth=1,
    )

    plt.xlabel(
        "Forecast horizon q"
    )

    plt.ylabel(
        "Matrix MAE improvement (%)"
    )

    plt.title(
        "SWM-family improvement over SW0-family by horizon"
    )

    plt.legend()
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR
        / "figure11_mat_swm_improvement_vs_horizon.png",
        dpi=300,
    )

    plt.show()


    # ========================================================
    # FINAL PAIRED DATA CHECK
    # ========================================================

    print("\n" + "=" * 90)
    print("PAIRED DATA CHECK")
    print("=" * 90)

    print(
        swm_pairs[
            [
                "p",
                "W",
                "q",
                "pair",
                "baseline_tci_mae",
                "wm_tci_mae",
                "tci_improvement_pct",
                "baseline_matrix_mae",
                "wm_matrix_mae",
                "matrix_improvement_pct",
            ]
        ]
        .head(30)
        .to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}"
        )
    )

    print("\n" + "=" * 90)
    print("SW0 vs SWM COMPARISON COMPLETE")
    print("=" * 90)

    print(
        f"Output directory:\n{OUTPUT_DIR}"
    )

    print("\nFiles generated:")

    swm_output_files = [
        "table8_swm_family_win_counts.csv",
        "table9_swm_family_paired_improvement.csv",
        "table10_swm_family_improvement_by_horizon.csv",
        "table11_swm_family_absolute_mae.csv",
        "figure8_paired_tci_mae_swm_vs_sw0.png",
        "figure9_paired_matrix_mae_swm_vs_sw0.png",
        "figure10_tci_swm_improvement_vs_horizon.png",
        "figure11_mat_swm_improvement_vs_horizon.png",
    ]

    for filename in swm_output_files:

        path = OUTPUT_DIR / filename

        if path.exists():
            print(" ", filename)

        else:

            print(
                "\nNo SW0/SWM output files were generated."
            )

