"""MediTrack step 1: load, inspect, clean, explore and export data for Tableau and the website."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.colors import LinearSegmentedColormap

from style import COLORS, OUTCOME_COLORS, apply_style

BASE = Path(__file__).parent
DATA_FILE = BASE / "data" / "diabetes.csv"
OUT = BASE / "outputs"
FIG = BASE / "static" / "images"  # charts are saved here so the website can show them
OUT.mkdir(exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)
apply_style()

FEATURES = ["Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
            "Insulin", "BMI", "DiabetesPedigreeFunction", "Age"]
ZERO_IS_MISSING = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]  # 0 is impossible here

# ---------- 1. Load and inspect ----------
df = pd.read_csv(DATA_FILE)
if "Outcome" not in df.columns:  # original UCI-style file without a header row
    df = pd.read_csv(DATA_FILE, header=None, names=FEATURES + ["Outcome"])
missing_cols = set(FEATURES + ["Outcome"]) - set(df.columns)
if missing_cols:
    raise SystemExit(f"diabetes.csv is missing columns: {missing_cols}\nFound: {list(df.columns)}")

print("Shape:", df.shape)
print("\nColumn info:")
df.info()
print("\nNull values per column:\n", df.isna().sum())
print("\nDuplicate rows:", df.duplicated().sum())
print("\nZero values per column (0 is only invalid for the 5 columns below):\n", (df[FEATURES] == 0).sum())
print("\nNegative values:", int((df[FEATURES] < 0).sum().sum()))

# ---------- 2. Clean ----------
n_duplicates = int(df.duplicated().sum())
df = df.drop_duplicates().reset_index(drop=True)
df.insert(0, "PatientID", range(1, len(df) + 1))
df[ZERO_IS_MISSING] = df[ZERO_IS_MISSING].replace(0, np.nan)
zero_cells = int(df[ZERO_IS_MISSING].isna().sum().sum())
print("\nInvalid zeros converted to missing:\n", df[ZERO_IS_MISSING].isna().sum())

# ML copy: missing values kept as NaN. Imputation happens inside the ML pipeline
# (after the train/test split) so that no test information leaks into training.
df.to_csv(OUT / "ml_ready_data.csv", index=False)

# EDA/Tableau copy: outliers capped (1.5 x IQR rule, measured on real values only), then median-imputed
clean = df.copy()
outliers = []
for col in FEATURES:
    q1, q3 = clean[col].quantile([0.25, 0.75])
    low, high = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
    n_out = int(((clean[col] < low) | (clean[col] > high)).sum())
    outliers.append({"Feature": col, "Lower_Bound": round(low, 2), "Upper_Bound": round(high, 2),
                     "Outliers_Capped": n_out})
    clean[col] = clean[col].clip(low, high)
clean[ZERO_IS_MISSING] = clean[ZERO_IS_MISSING].fillna(clean[ZERO_IS_MISSING].median())
clean[["Pregnancies", "Age"]] = clean[["Pregnancies", "Age"]].round().astype(int)
pd.DataFrame(outliers).to_csv(OUT / "outlier_report.csv", index=False)
print("\nOutliers capped:\n", pd.DataFrame(outliers).to_string(index=False))

# Friendly labels and groups for Tableau
clean["Outcome_Label"] = clean["Outcome"].map({0: "Non-diabetic", 1: "Diabetic"})
clean["AgeGroup"] = pd.cut(clean["Age"], [20, 30, 40, 50, 60, 120],
                           labels=["21-30", "31-40", "41-50", "51-60", "61+"]).astype(str)
clean["BMI_Category"] = pd.cut(clean["BMI"], [0, 18.5, 25, 30, 200],
                               labels=["Underweight", "Normal", "Overweight", "Obese"]).astype(str)
clean["BP_Category"] = pd.cut(clean["BloodPressure"], [0, 80, 90, 300], right=False,
                              labels=["Normal (<80)", "Elevated (80-89)", "High (90+)"]).astype(str)
clean["Glucose_Category"] = pd.cut(clean["Glucose"], [0, 140, 200, 1000], right=False,
                                   labels=["Normal (<140)", "Impaired (140-199)", "Diabetic range (200+)"]).astype(str)
clean.round(3).to_csv(OUT / "cleaned_data.csv", index=False)

# ---------- 3. Summary tables for Tableau and the website ----------
n_diab = int(clean["Outcome"].sum())
overview = pd.DataFrame({"Metric": ["Total records", "Diabetic records", "Non-diabetic records",
                                    "Diabetic share (%)", "Invalid zeros treated as missing",
                                    "Duplicate rows removed", "Average age", "Average BMI"],
                         "Value": [len(clean), n_diab, len(clean) - n_diab,
                                   round(100 * n_diab / len(clean), 1), zero_cells,
                                   n_duplicates, round(clean["Age"].mean(), 1), round(clean["BMI"].mean(), 1)]})
overview.to_csv(OUT / "dataset_overview.csv", index=False)

groups = {"All": clean, "Diabetic": clean[clean["Outcome"] == 1], "Non-diabetic": clean[clean["Outcome"] == 0]}
summary = []
for name, part in groups.items():
    s = part[FEATURES].agg(["count", "mean", "median", "std", "min", "max"]).T.reset_index()
    s.columns = ["Feature"] + list(s.columns[1:])
    s.insert(1, "Group", name)
    summary.append(s)
eda = pd.concat(summary).round(2)
eda.to_csv(OUT / "eda_summary.csv", index=False)
print("\nSummary statistics (all patients):\n", eda[eda["Group"] == "All"].drop(columns="Group").to_string(index=False))

corr = clean[FEATURES + ["Outcome"]].corr()
corr.stack().rename_axis(["Feature_1", "Feature_2"]).reset_index(name="Correlation").round(3).to_csv(
    OUT / "correlation_long.csv", index=False)
print("\nTarget distribution:\n", clean["Outcome_Label"].value_counts())
print("\nCorrelation with Outcome:\n", corr["Outcome"].drop("Outcome").sort_values(ascending=False).round(3))

# ---------- 4. Visualisations (Seaborn + Matplotlib) ----------
ORDER = ["Non-diabetic", "Diabetic"]

# Age, glucose and BMI distributions by outcome
fig, axes = plt.subplots(1, 3, figsize=(14, 4))
for ax, col in zip(axes, ["Age", "Glucose", "BMI"]):
    sns.histplot(data=clean, x=col, hue="Outcome_Label", hue_order=ORDER, palette=OUTCOME_COLORS,
                 bins=20, alpha=0.85, edgecolor=COLORS["ivory"], legend=(col == "Age"), ax=ax)
    ax.set_title(f"{col} distribution")
    ax.set_ylabel("Patients" if col == "Age" else "")
sns.move_legend(axes[0], "upper right", title="")
fig.savefig(FIG / "01_distributions.png")

# Target balance
counts = clean["Outcome_Label"].value_counts()[ORDER]
fig, ax = plt.subplots(figsize=(5, 4))
bars = ax.bar(counts.index, counts.values, color=[OUTCOME_COLORS[k] for k in counts.index], width=0.55)
ax.bar_label(bars, labels=[f"{v}  ({100 * v / counts.sum():.1f}%)" for v in counts.values], padding=3)
ax.set_title("Diabetes vs non-diabetes")
ax.set_ylabel("Patients")
ax.grid(axis="x", visible=False)
fig.savefig(FIG / "02_outcome_balance.png")

# Correlation heatmap
cmap = LinearSegmentedColormap.from_list("meditrack", [COLORS["blue"], COLORS["ivory"], OUTCOME_COLORS["Diabetic"]])
fig, ax = plt.subplots(figsize=(8, 6.5))
sns.heatmap(corr, annot=True, fmt=".2f", cmap=cmap, vmin=-1, vmax=1, square=True, linewidths=1,
            linecolor=COLORS["ivory"], annot_kws={"size": 8}, cbar_kws={"shrink": 0.75}, ax=ax)
ax.set_title("Correlation between health indicators")
plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
fig.savefig(FIG / "03_correlation.png")

# Every indicator split by outcome
fig, axes = plt.subplots(2, 4, figsize=(14, 7))
for ax, col in zip(axes.flat, FEATURES):
    sns.boxplot(data=clean, x="Outcome_Label", y=col, order=ORDER, hue="Outcome_Label", palette=OUTCOME_COLORS,
                legend=False, width=0.55, linecolor=COLORS["charcoal"], linewidth=1, ax=ax)
    ax.set_title(col, fontsize=11)
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.tick_params(axis="x", labelsize=8)
fig.savefig(FIG / "04_indicators_by_outcome.png")

print("\nDone. Tableau CSVs saved in:", OUT, "\nCharts saved in:", FIG)
