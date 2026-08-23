Heart Disease Prediction

## 🚀 Live Demo

[Try the Live Application](https://heart-disease-prediction-dcfispuqm7mt3bcgqfeplk.streamlit.app)

An end-to-end Machine Learning project that predicts the likelihood of heart disease from patient clinical and physiological features.

🚀 Project Overview

This project builds a complete Machine Learning pipeline for binary heart disease prediction and provides an interactive Streamlit web application for making predictions.

Disclaimer: This project is for educational and demonstration purposes only. It is not a medical diagnostic system and should not replace professional medical advice.

🎯 Objectives

Perform Exploratory Data Analysis (EDA)

Split data into training and testing sets

Handle missing and invalid values

Perform feature engineering

Perform feature selection

Apply numerical scaling and categorical encoding

Train multiple classification models

Perform 5-fold cross-validation

Evaluate and compare models

Select the best-performing model

Build an interactive Streamlit application

Provide Docker-ready deployment

🛠️ Tech Stack

Python

Pandas, NumPy

Matplotlib, Seaborn

Scikit-learn

Joblib

Streamlit

Docker

Git & GitHub

🔄 Machine Learning Pipeline

Raw Dataset
     ↓
Data Ingestion
     ↓
EDA
     ↓
Train / Test Split
     ↓
Data Cleaning
     ↓
Feature Engineering
     ↓
Feature Selection
     ↓
Data Transformation
     ├── Standard Scaling
     ├── One-Hot Encoding
     └── Ordinal Encoding
     ↓
Model Training
     ↓
Cross Validation
     ↓
Model Evaluation
     ↓
Model Selection
     ↓
Best Model
     ↓
Streamlit Application
     ↓
Docker / Cloud Deployment

📊 Dataset

The dataset contains patient clinical information.

Feature

Description

Age

Patient age

Sex

Patient sex

ChestPainType

Type of chest pain

RestingBP

Resting blood pressure

Cholesterol

Cholesterol level

FastingBS

Fasting blood sugar

RestingECG

Resting ECG result

MaxHR

Maximum heart rate

ExerciseAngina

Exercise-induced angina

Oldpeak

ST depression

ST_Slope

Slope of ST segment

HeartDisease

Target variable

Target

0 → No Heart Disease
1 → Heart Disease

🔍 Exploratory Data Analysis

EDA includes:

Dataset shape and data types

Missing-value analysis

Duplicate detection

Statistical summary

Target distribution

Correlation heatmap

Histograms

Boxplots

Categorical distributions

Heart disease vs Sex

Heart disease vs Chest Pain Type

Heart disease vs ST Slope

Age vs Maximum Heart Rate

Pairplot

Outlier analysis

Unique-value analysis

EDA outputs are stored in:

artifacts/
├── eda_report.txt
└── figures/

🧹 Data Cleaning

The cleaning stage handles invalid and missing values.

Numerical missing values → Median

Categorical missing values → Most Frequent Value / Mode

Values are learned from training data and applied to test data to reduce data leakage.

⚙️ Feature Engineering

The project creates:

Age Group

Age < 40       → Young
40–59          → Middle
Age >= 60      → Senior

Blood Pressure Category

< 90           → Low
90–119         → Normal
120–129        → Elevated
>= 130         → High

Cholesterol Category

< 200          → Normal
200–239        → BorderLine
>= 240         → High

Maximum Heart Rate / Age Ratio

MaxHR_Age_Ratio = MaxHR / Age

🎯 Feature Selection

Feature selection uses:

Correlation Analysis

ANOVA

Variance Inflation Factor (VIF)

Random Forest Feature Importance

🔄 Data Transformation

Numerical Features

StandardScaler

Nominal Categorical Features

OneHotEncoder

Examples:

Sex
ChestPainType
RestingECG
ExerciseAngina

Ordinal Categorical Features

OrdinalEncoder

Examples:

Age Group
BP_Category
Cholesterol_Category
ST_Slope

The fitted preprocessing pipeline is saved as:

artifacts/preprocessor.pkl

🤖 Models Used

The project trains and compares:

Logistic Regression

Decision Tree

Random Forest

K-Nearest Neighbors (KNN)

Support Vector Machine (SVM)

🔁 Cross Validation

5-fold cross-validation is performed on the training data.

Primary metric:

F1 Score

Results:

artifacts/cross_validation_results.csv

📈 Model Evaluation

Models are evaluated using:

Accuracy

Precision

Recall

F1 Score

ROC-AUC

Confusion Matrix

Classification Report

Results:

artifacts/model_evaluation_results.csv

🏆 Model Selection

The best-performing model is saved as:

artifacts/best_model.pkl

The preprocessing pipeline is saved as:

artifacts/preprocessor.pkl

🖥️ Streamlit Application

The project includes an interactive Streamlit application.

Users can enter:

Age

Sex

Chest Pain Type

Resting Blood Pressure

Cholesterol

Fasting Blood Sugar

Resting ECG

Maximum Heart Rate

Exercise Angina

Oldpeak

ST Slope

The application displays the prediction and, when supported by the model, the predicted probability.

▶️ Run the ML Pipeline

python main.py

This executes the complete pipeline:

Data Ingestion
→ EDA
→ Train/Test Split
→ Data Cleaning
→ Feature Engineering
→ Feature Selection
→ Data Transformation
→ Model Training
→ Cross Validation
→ Model Evaluation
→ Model Selection

🌐 Run Streamlit Locally

Install dependencies:

pip install -r requirements.txt

Start the application:

streamlit run app.py

Open:

http://localhost:8501

🐳 Docker

A Dockerfile is included for containerizing the Streamlit application.

Note: Docker deployment is included as a deployment option. It should only be described as tested after successfully building and running the image locally.

Build

docker build -t heart-disease-app .

Run

docker run -p 8501:8501 heart-disease-app

Then open:

http://localhost:8501

☁️ Deployment

The application is deployment-ready for a cloud platform that supports Streamlit or Docker.

Live Demo

Replace after deployment:

https://YOUR-LIVE-URL

GitHub Repository

https://github.com/YOUR_USERNAME/Heart_Disease_Prediction

📁 Project Structure

Heart_Disease_Prediction/
│
├── data/
│   └── Heart_dataset.csv
│
├── src/
│   ├── __init__.py
│   ├── data_ingestion.py
│   ├── eda.py
│   ├── data_spliter.py
│   ├── data_cleaning.py
│   ├── feature_engineering.py
│   ├── feature_selection.py
│   ├── data_transformation.py
│   ├── model_training.py
│   ├── cross_validation.py
│   ├── model_evaluation.py
│   └── model_selection.py
│
├── artifacts/
│   ├── raw.csv
│   ├── cleaned_train.csv
│   ├── cleaned_test.csv
│   ├── feature_engineered_train.csv
│   ├── feature_engineered_test.csv
│   ├── preprocessor.pkl
│   ├── trained_models.pkl
│   ├── best_model.pkl
│   ├── cross_validation_results.csv
│   └── model_evaluation_results.csv
│
├── app.py
├── main.py
├── Dockerfile
├── requirements.txt
├── .gitignore
└── README.md

🔐 Data Leakage Prevention

The pipeline follows a leakage-aware workflow:

Train/test split is performed before model training.

Feature selection is based on training data.

Preprocessing is fitted on training data.

Test data is transformed using the fitted preprocessor.

Models are trained using training data only.

Final evaluation uses unseen test data.

📌 Key Highlights

End-to-end Machine Learning pipeline

Multiple classification algorithms

Feature engineering

Feature selection

Automated preprocessing

5-fold cross-validation

Model comparison

Model serialization

Interactive Streamlit application

Docker-ready deployment

Cloud deployment ready

Leakage-aware preprocessing

👨‍💻 Author

Anshu Kumar Mathuri

B.Tech Information Technology

GitHub: https://github.com/AnshuMathuri

LinkedIn: https://www.linkedin.com/in/anshu-mathuri-bb73a5386

⚠️ Disclaimer

This application is intended for educational and demonstration purposes. Predictions should not be interpreted as me