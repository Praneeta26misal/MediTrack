"""MediTrack Flask website: home, Tableau analytics, model insights, risk prediction and about pages."""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from flask import Flask, render_template, request

# After publishing your dashboard to Tableau Public, paste its link here (must start with https://)
# Example: "https://public.tableau.com/views/MediTrack/Dashboard"
TABLEAU_URL = "https://public.tableau.com/views/MediTrackHealthcareAnalyticsDashboard/MediTrackdashboard"

BASE = Path(__file__).parent
OUT = BASE / "outputs"
app = Flask(__name__)

try:
    bundle = joblib.load(BASE / "models" / "trained_models.pkl")
except FileNotFoundError:
    bundle = None  # the site still opens; the prediction page explains what to run

# name, label, min, max, step, required, hint
FIELDS = [
    ("Pregnancies", "Number of pregnancies", 0, 20, 1, True, "Whole number. 0 is valid."),
    ("Glucose", "Glucose (mg/dL)", 40, 300, 1, True, "Plasma glucose, 2-hour oral glucose tolerance test."),
    ("BloodPressure", "Blood pressure (mm Hg)", 30, 150, 1, True, "Diastolic blood pressure."),
    ("SkinThickness", "Skin thickness (mm)", 1, 100, 1, False, "Triceps skin fold. Leave blank if unknown."),
    ("Insulin", "Insulin (mu U/ml)", 1, 900, 1, False, "2-hour serum insulin. Leave blank if unknown."),
    ("BMI", "BMI", 12, 70, 0.1, True, "Body mass index (kg/m²)."),
    ("DiabetesPedigreeFunction", "Diabetes pedigree function", 0.05, 2.5, 0.001, True, "Family-history score, usually 0.1 to 1.5."),
    ("Age", "Age (years)", 18, 100, 1, True, "The training data covers adults only."),
]
FIELDS = [dict(zip(("name", "label", "min", "max", "step", "required", "hint"), f)) for f in FIELDS]


@app.context_processor
def inject_stats():
    """Dataset counts shown on several pages, read from the CSV that data_analysis.py created."""
    try:
        s = pd.read_csv(OUT / "dataset_overview.csv").set_index("Metric")["Value"]
        return {"stats": {"records": int(s["Total records"]), "diabetic": int(s["Diabetic records"]),
                          "non": int(s["Non-diabetic records"]), "share": float(s["Diabetic share (%)"]),
                          "zeros": int(s["Invalid zeros treated as missing"])}}
    except (FileNotFoundError, KeyError):
        return {"stats": None}


def validate(form):
    """Return (values, errors). Optional fields left blank become NaN; the model's imputer fills them."""
    values, errors = {}, {}
    for f in FIELDS:
        raw = form.get(f["name"], "").strip()
        if not raw:
            if f["required"]:
                errors[f["name"]] = "This field is required."
            values[f["name"]] = np.nan
            continue
        try:
            v = float(raw)
        except ValueError:
            errors[f["name"]] = "Enter a number."
            continue
        if not f["min"] <= v <= f["max"]:
            errors[f["name"]] = f"Enter a value between {f['min']} and {f['max']}."
        elif f["name"] == "Pregnancies" and v != int(v):
            errors[f["name"]] = "Enter a whole number."
        values[f["name"]] = v
    return values, errors


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/analytics")
def analytics():
    return render_template("analytics.html", tableau_url=TABLEAU_URL)


@app.route("/models")
def models():
    try:
        table = pd.read_csv(OUT / "model_metrics.csv").pivot(index="Model", columns="Metric", values="Value")
        cm = pd.read_csv(OUT / "confusion_matrix.csv")
        fi = pd.read_csv(OUT / "feature_importance.csv").query("Model == 'Random Forest'")
        params = pd.read_csv(OUT / "best_params.csv").set_index("Model")
    except FileNotFoundError:
        return render_template("models.html", ready=False)
    metrics = ["Accuracy", "Precision", "Recall", "F1-score", "ROC-AUC"]
    table = table[metrics]
    fi = fi.sort_values("Importance", ascending=False)
    return render_template(
        "models.html", ready=True, metrics=metrics, scores=table.to_dict("index"), best=table.idxmax().to_dict(),
        cms={m: dict(zip(g["Result"], g["Count"])) for m, g in cm.groupby("Model")},
        params=params.to_dict("index"), features=fi[["Feature", "Importance"]].to_dict("records"),
        top=float(fi["Importance"].max()))


@app.route("/predict", methods=["GET", "POST"])
def predict():
    errors, results, warnings = {}, None, []
    if request.method == "POST":
        values, errors = validate(request.form)
        if not errors and bundle:
            row = pd.DataFrame([values], columns=bundle["features"])  # same columns as training
            results = []
            for name, model in bundle["models"].items():  # each model is a full pipeline: impute, scale, predict
                prob = float(model.predict_proba(row)[0, 1])
                results.append({"model": name, "high": int(model.predict(row)[0]) == 1, "pct": round(100 * prob, 1)})
            for col, (lo, hi) in bundle["ranges"].items():
                if not np.isnan(values[col]) and not lo <= values[col] <= hi:
                    warnings.append(f"{col} = {values[col]:g} is outside the range seen in training ({lo:g} to {hi:g}).")
    return render_template("predict.html", fields=FIELDS, form=request.form, errors=errors, results=results,
                           warnings=warnings, ready=bundle is not None)


@app.route("/about")
def about():
    return render_template("about.html")


if __name__ == "__main__":
    app.run(debug=True, port=5001)  # 5001 because macOS uses port 5000 for AirPlay
