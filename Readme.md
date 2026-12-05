# MediTrack
### Healthcare Analytics and Diabetes Risk Prediction System

MediTrack is a machine learning-based healthcare analytics platform developed to analyse diabetes-related health indicators, explore patterns in patient data, and generate individual diabetes risk predictions.

The project integrates data preprocessing, exploratory data analysis, machine learning models, and interactive data visualisation through a Flask-based web application.

**Live Application:** [MediTrack](https://meditrack-k4yu.onrender.com)

**Interactive Dashboard:** [MediTrack – Tableau Public](https://public.tableau.com/app/profile/praneeta.misal/viz/MediTrackHealthcareAnalyticsDashboard/MediTrackdashboard)

---

## 1. Project Overview

The project focuses on using data analytics and machine learning techniques to explore relationships between health indicators and diabetes outcomes.

Users can explore healthcare data through an interactive Tableau dashboard, examine machine learning model performance, and enter health-related parameters to obtain diabetes risk predictions.

## 2. Objectives

- Analyse diabetes-related health data using Python.
- Perform data cleaning, preprocessing, and exploratory data analysis.
- Identify patterns and relationships between health indicators.
- Develop classification models for diabetes risk prediction.
- Compare model performance using standard evaluation metrics.
- Build an interactive healthcare analytics dashboard.
- Deploy the application as a web-based platform.

## 3. Key Features

**Healthcare Analytics Dashboard**

An interactive Tableau dashboard containing six visualisations covering diabetes outcomes, age, glucose, BMI, blood pressure, and relationships between health indicators.

**Exploratory Data Analysis**

Data cleaning, preprocessing, statistical analysis, and visualisation using Python.

**Machine Learning Models**

Implementation of Logistic Regression and Random Forest classifiers for diabetes risk prediction.

**Model Evaluation**

Comparison of model performance using Accuracy, Precision, Recall, F1-score, ROC-AUC, and confusion matrices.

**Individual Risk Prediction**

A web-based form that accepts health-related inputs and displays predictions from both trained models.

**Model Insights**

A dedicated section presenting model evaluation results, confusion matrices, and feature importance.

## 4. Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Data Analysis | Pandas, NumPy |
| Machine Learning | Scikit-learn |
| Data Visualisation | Matplotlib, Seaborn |
| Interactive Dashboard | Tableau Public |
| Backend | Flask |
| Frontend | HTML, CSS |
| Model Persistence | Joblib |
| Deployment | Render |
| Version Control | GitHub |

## 5. Machine Learning Models

Two classification algorithms are implemented:

1. Logistic Regression
2. Random Forest Classifier

The models are evaluated using the following metrics:

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC
- Confusion Matrix

Recall is given particular consideration because identifying positive cases is an important aspect of diabetes risk prediction.

## 6. Dataset

The project uses the Pima Indians Diabetes Dataset, a publicly available dataset containing health-related attributes and diabetes outcome labels.

The dataset includes the following features:

- Pregnancies
- Glucose
- Blood Pressure
- Skin Thickness
- Insulin
- BMI
- Diabetes Pedigree Function
- Age

**Target Variable:** Outcome (Diabetic / Non-diabetic)

## 7. Project Structure

```text
MediTrack/
│
├── app.py
├── data_analysis.py
├── train_model.py
├── requirements.txt
│
├── models/
│   └── trained_models.pkl
│
├── outputs/
│   ├── cleaned_data.csv
│   ├── dataset_overview.csv
│   ├── model_metrics.csv
│   ├── confusion_matrix.csv
│   ├── feature_importance.csv
│   └── best_params.csv
│
├── static/
│   └── style.css
│
└── templates/
    ├── base.html
    ├── index.html
    ├── analytics.html
    ├── models.html
    ├── predict.html
    └── about.html
```

## 8. Running the Project Locally

**Step 1: Clone the repository**

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd MediTrack
```

**Step 2: Create a virtual environment**

```bash
python -m venv venv
```

**Step 3: Activate the environment**

For macOS/Linux:

```bash
source venv/bin/activate
```

For Windows:

```bash
venv\Scripts\activate
```

**Step 4: Install dependencies**

```bash
pip install -r requirements.txt
```

**Step 5: Run the application**

```bash
python app.py
```

Open the application at:

`http://127.0.0.1:5001`

## 9. Deployment

The Flask application is deployed using Render.

**Live Website:** https://meditrack-k4yu.onrender.com

The interactive healthcare analytics dashboard is published separately using Tableau Public and embedded into the Flask application.

## 10. Limitations and Disclaimer

MediTrack is an academic project developed for educational and demonstration purposes. The predictions are based on a publicly available dataset and are not intended for clinical use.

The application should not be considered a substitute for professional medical advice, diagnosis, or treatment.

## 11. Project Contributors

- Ashmita Jaiswal
- Praneeta Misal
- Susannah Varghese

**Degree:** Bachelor of Engineering  
**Branch:** Electronics and Computer Science Engineering

---

*Developed as an academic project combining healthcare analytics, machine learning, and interactive data visualisation.*