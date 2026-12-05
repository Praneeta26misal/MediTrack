
MediTrack – Healthcare Analytics & Diabetes Risk Prediction System
<p align="center"> **An interactive healthcare analytics platform powered by Machine Learning and Data Visualization.** </p>
<p align="center"> <a href="https://meditrack-k4yu.onrender.com">🌐 Live Demo</a> • <a href="https://public.tableau.com/app/profile/praneeta.misal/viz/MediTrackHealthcareAnalyticsDashboard/MediTrackdashboard">📊 Tableau Dashboard</a> </p>

📌 About the Project
MediTrack is a healthcare analytics and diabetes risk prediction system developed to explore diabetes-related health indicators using data analytics and machine learning.
The project combines data preprocessing, exploratory data analysis, machine learning models and interactive visualizations through a Flask-based web application.
It allows users to explore healthcare data, understand model performance and enter health-related parameters to receive diabetes risk predictions.
🎯 Objectives
* Analyze diabetes-related health data using Python.
* Identify patterns and relationships between different health indicators.
* Develop machine learning models for diabetes risk prediction.
* Compare model performance using evaluation metrics.
* Build an interactive dashboard for healthcare data visualization.
* Deploy the application as a web-based platform.
✨ Key Features
* Healthcare Analytics: Interactive Tableau dashboard containing six visualizations.
* Data Analysis: Data cleaning, preprocessing and exploratory data analysis.
* Machine Learning: Diabetes prediction using Logistic Regression and Random Forest.
* Model Evaluation: Comparison using Accuracy, Precision, Recall, F1-score and ROC-AUC.
* Risk Prediction: Interactive form that accepts health-related inputs and displays model predictions.
* Model Insights: View model performance, confusion matrices and feature importance.
🛠️ Technology Stack
Category	Technologies
Programming Language	Python
Data Analysis	Pandas, NumPy
Machine Learning	Scikit-learn
Data Visualization	Matplotlib, Seaborn
Interactive Dashboard	Tableau Public
Backend	Flask
Frontend	HTML, CSS
Model Storage	Joblib
Deployment	Render
Version Control	GitHub
🤖 Machine Learning Models
MediTrack uses two classification algorithms:
1. Logistic Regression
2. Random Forest Classifier
The models are evaluated using:
* Accuracy
* Precision
* Recall
* F1-score
* ROC-AUC
* Confusion Matrix
Recall is given particular importance because identifying positive diabetes cases is an important consideration in risk prediction.
📊 Dataset
The project uses the Pima Indians Diabetes Dataset, a publicly available dataset containing health-related attributes and diabetes outcome labels.
The dataset includes features such as:
* Pregnancies
* Glucose
* Blood Pressure
* Skin Thickness
* Insulin
* BMI
* Diabetes Pedigree Function
* Age
Target variable: Outcome (Diabetic / Non-diabetic)
🏗️ Project Structure
MediTrack/
│
├── app.py
├── data_analysis.py
├── train_model.py
├── requirements.txt
│
├── data/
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
🚀 Running the Project Locally
1. Clone the repository
git clone YOUR_GITHUB_REPOSITORY_URL
cd MediTrack
2. Create a virtual environment
python -m venv venv
3. Activate the environment
Mac/Linux:
source venv/bin/activate
Windows:
venv\Scripts\activate
4. Install dependencies
pip install -r requirements.txt
5. Run the application
python app.py
Open the following URL in your browser:
http://127.0.0.1:5001
🌐 Live Application
MediTrack: https://meditrack-k4yu.onrender.com
Tableau Dashboard: View Interactive Dashboard
⚠️ Disclaimer
MediTrack is an academic project developed for educational and demonstration purposes. Its predictions are based on a publicly available dataset and should not be considered medical advice or a substitute for professional medical diagnosis.
👩‍💻 Developed By
* Ashmita Jaiswal
* Praneeta Misal
* Susannah Varghese
Bachelor of Engineering – Electronics and Computer Science Engineering
Project: MediTrack – Healthcare Analytics and Diabetes Risk Prediction System

<p align="center"> Made with ❤️ using Python, Machine Learning and Tableau. </p>
