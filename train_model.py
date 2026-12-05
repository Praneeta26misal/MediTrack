"""MediTrack step 2: train, tune, evaluate and compare Logistic Regression vs Random Forest."""
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.colors import LinearSegmentedColormap
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from style import COLORS, MODEL_COLORS, apply_style

RANDOM_STATE = 42
SELECT_BY = "f1"  # metric used to pick the best hyperparameters; try "recall" or "roc_auc" to compare
BASE = Path(__file__).parent
OUT, FIG, MODEL_DIR = BASE / "outputs", BASE / "static" / "images", BASE / "models"
FIG.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(exist_ok=True)
apply_style()

# ---------- 1. Data and stratified split ----------
df = pd.read_csv(OUT / "ml_ready_data.csv", index_col="PatientID")
X, y = df.drop(columns="Outcome"), df["Outcome"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)
print(f"Train: {len(X_train)} rows | Test: {len(X_test)} rows | Diabetic share train/test: "
      f"{y_train.mean():.3f} / {y_test.mean():.3f}")

# ---------- 2. Pipelines (imputer and scaler are fitted on training data only) ----------
impute = lambda: SimpleImputer(strategy="median")
models = {
    "Logistic Regression": (
        Pipeline([("imputer", impute()), ("scaler", StandardScaler()),
                  ("model", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE))]),
        {"model__C": [0.01, 0.1, 1, 10, 100]}),
    "Random Forest": (
        Pipeline([("imputer", impute()),
                  ("model", RandomForestClassifier(class_weight="balanced", random_state=RANDOM_STATE))]),
        {"model__n_estimators": [100, 300], "model__max_depth": [3, 5, 8, None],
         "model__min_samples_leaf": [1, 3, 5]}),
}

# ---------- 3. Cross-validated tuning, then evaluation on the untouched test set ----------
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
clean = pd.read_csv(OUT / "cleaned_data.csv", index_col="PatientID")  # only used for readable columns in exports
best, metric_rows, cm_rows, roc_rows, pred_rows, param_rows, imp_rows = {}, [], [], [], [], [], []

for name, (pipe, grid) in models.items():
    search = GridSearchCV(pipe, grid, cv=cv, n_jobs=-1, refit=SELECT_BY,
                          scoring={"f1": "f1", "recall": "recall", "roc_auc": "roc_auc"})
    search.fit(X_train, y_train)
    model = best[name] = search.best_estimator_
    i = search.best_index_
    param_rows.append({"Model": name, "Best_Params": str(search.best_params_),
                       "CV_F1": round(search.cv_results_["mean_test_f1"][i], 4),
                       "CV_Recall": round(search.cv_results_["mean_test_recall"][i], 4),
                       "CV_ROC_AUC": round(search.cv_results_["mean_test_roc_auc"][i], 4)})

    pred, prob = model.predict(X_test), model.predict_proba(X_test)[:, 1]
    scores = {"Accuracy": accuracy_score(y_test, pred), "Precision": precision_score(y_test, pred),
              "Recall": recall_score(y_test, pred), "F1-score": f1_score(y_test, pred),
              "ROC-AUC": roc_auc_score(y_test, prob)}
    metric_rows += [{"Model": name, "Metric": k, "Value": round(v, 4)} for k, v in scores.items()]

    tn, fp, fn, tp = confusion_matrix(y_test, pred).ravel()
    for actual, predicted, count, result in [(0, 0, tn, "True Negative"), (0, 1, fp, "False Positive"),
                                             (1, 0, fn, "False Negative"), (1, 1, tp, "True Positive")]:
        cm_rows.append({"Model": name, "Actual": actual, "Predicted": predicted,
                        "Actual_Label": "Diabetic" if actual else "Non-diabetic",
                        "Predicted_Label": "Diabetic" if predicted else "Non-diabetic",
                        "Count": int(count), "Result": result})

    fpr, tpr, thr = roc_curve(y_test, prob)
    roc_rows.append(pd.DataFrame({"Model": name, "FPR": fpr, "TPR": tpr, "Threshold": np.clip(thr, 0, 1)}))

    p = pd.DataFrame({"Model": name, "Actual": y_test, "Predicted": pred, "Risk_Probability": prob.round(4)})
    p = p.join(clean.loc[X_test.index, ["Age", "AgeGroup", "Glucose", "BMI"]])
    p["Actual_Label"] = p["Actual"].map({0: "Non-diabetic", 1: "Diabetic"})
    p["Predicted_Label"] = p["Predicted"].map({0: "Non-diabetic", 1: "Diabetic"})
    p["Result"] = np.select([(p.Actual == 1) & (p.Predicted == 1), (p.Actual == 0) & (p.Predicted == 0),
                             (p.Actual == 0) & (p.Predicted == 1)],
                            ["True Positive", "True Negative", "False Positive"], "False Negative")
    p["Correct"] = np.where(p.Actual == p.Predicted, "Correct", "Incorrect")
    pred_rows.append(p.reset_index())

    # Feature importance: |coefficient| for Logistic Regression, impurity importance for Random Forest
    raw = np.abs(model["model"].coef_[0]) if name == "Logistic Regression" else model["model"].feature_importances_
    imp_rows.append(pd.DataFrame({"Model": name, "Feature": X.columns, "Importance": (raw / raw.sum()).round(4)}))

# ---------- 4. Export for Tableau and the website ----------
metrics = pd.DataFrame(metric_rows)
metrics.to_csv(OUT / "model_metrics.csv", index=False)
pd.DataFrame(cm_rows).to_csv(OUT / "confusion_matrix.csv", index=False)
pd.concat(roc_rows).round(4).to_csv(OUT / "roc_curve.csv", index=False)
pd.concat(pred_rows).to_csv(OUT / "predictions.csv", index=False)
pd.concat(imp_rows).to_csv(OUT / "feature_importance.csv", index=False)
pd.DataFrame(param_rows).to_csv(OUT / "best_params.csv", index=False)
ranges = {c: (float(X[c].min()), float(X[c].max())) for c in X.columns}  # lets the website warn about unusual inputs
joblib.dump({"models": best, "features": list(X.columns), "ranges": ranges}, MODEL_DIR / "trained_models.pkl")

# ---------- 5. Console report (all numbers come from the run) ----------
table = metrics.pivot(index="Model", columns="Metric", values="Value")[["Accuracy", "Precision", "Recall", "F1-score", "ROC-AUC"]]
print("\nTest-set comparison:\n", table.to_string())
print("\nCross-validation (training data) and chosen settings:\n", pd.DataFrame(param_rows).to_string(index=False))
print("\nConfusion matrices (rows = actual, columns = predicted):")
for name in best:
    c = pd.DataFrame(cm_rows).query("Model == @name").pivot(index="Actual_Label", columns="Predicted_Label", values="Count")
    print(f"\n{name}\n{c}")
print("\nBest model per metric:", table.idxmax().to_dict())
print(f"Test set has only {len(y_test)} patients ({int(y_test.sum())} diabetic), so small gaps may be noise.")

# ---------- 6. Figures ----------
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 4.8))
x, w = np.arange(len(table.columns)), 0.38
for k, (name, row) in enumerate(table.iterrows()):
    bars = ax1.bar(x + (k - 0.5) * w, row.values, w, label=name, color=MODEL_COLORS[name])
    ax1.bar_label(bars, fmt="%.2f", fontsize=8, padding=2)
ax1.set_xticks(x, table.columns)
ax1.set_ylim(0, 1.2)
ax1.set_title("Model comparison (test set)")
ax1.legend(loc="upper left", ncol=2)
ax1.grid(axis="x", visible=False)
for name, r in pd.concat(roc_rows).groupby("Model"):
    auc = table.loc[name, "ROC-AUC"]
    ax2.plot(r["FPR"], r["TPR"], lw=2.2, color=MODEL_COLORS[name], label=f"{name} (AUC {auc:.2f})")
ax2.plot([0, 1], [0, 1], ls="--", color="#B8B2A4")
ax2.set(xlabel="False positive rate", ylabel="True positive rate (recall)", title="ROC curves")
ax2.legend(loc="lower right")
fig.savefig(FIG / "05_model_comparison_roc.png")

fig, axes = plt.subplots(1, 2, figsize=(10, 4.4))
for ax, name in zip(axes, best):
    cm = confusion_matrix(y_test, best[name].predict(X_test))
    sns.heatmap(cm, annot=True, fmt="d", cbar=False, square=True, linewidths=2, linecolor=COLORS["ivory"],
                cmap=LinearSegmentedColormap.from_list("m", [COLORS["ivory"], MODEL_COLORS[name]]),
                annot_kws={"size": 16, "weight": "bold"}, xticklabels=["Non-diabetic", "Diabetic"],
                yticklabels=["Non-diabetic", "Diabetic"], ax=ax)
    ax.set(xlabel="Predicted", ylabel="Actual", title=name)
fig.savefig(FIG / "06_confusion_matrices.png")

fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
for ax, (name, imp) in zip(axes, pd.concat(imp_rows).groupby("Model")):
    imp = imp.sort_values("Importance")
    ax.barh(imp["Feature"], imp["Importance"], color=MODEL_COLORS[name])
    ax.set_title(f"{name}: feature importance")
    ax.grid(axis="y", visible=False)
fig.savefig(FIG / "07_feature_importance.png")
print("\nDone. Files saved in:", OUT, "and", MODEL_DIR)
