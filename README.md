# Supervised Learning for Early Diagnosis of Neurological Disorders

A machine learning project and interactive Streamlit web application for early screening of Alzheimer's disease using structured patient health, lifestyle, clinical, and cognitive data.

## Overview
- **Model:** `GradientBoostingClassifier` (Scikit-learn), serialized as `gradient_boosting_model.pkl` via `joblib`.
- **Dataset:** `alzheimers_disease_rawdata(33cols).csv` sourced from Kaggle (**2,149 patients**, **32 input features**, and **1 binary target label** `Diagnosis`, after dropping `PatientID` and `DoctorInCharge`).
- **Web Interface:** Interactive 32-input Streamlit app (`app.py`) that maps dropdowns and sliders to numeric features and displays diagnosis predictions with `predict_proba()` confidence scores.

## Feature Domains (32 Inputs)
- **Demographics:** Age, Gender, Ethnicity, EducationLevel
- **Lifestyle:** BMI, Smoking, AlcoholConsumption, PhysicalActivity, DietQuality, SleepQuality
- **Medical History:** FamilyHistoryAlzheimers, CardiovascularDisease, Diabetes, Depression, HeadInjury, Hypertension
- **Clinical Measurements:** SystolicBP, DiastolicBP, CholesterolTotal, CholesterolLDL, CholesterolHDL, CholesterolTriglycerides
- **Cognitive & Functional Assessments:** MMSE, FunctionalAssessment, MemoryComplaints, BehavioralProblems, ADL
- **Symptoms:** Confusion, Disorientation, PersonalityChanges, DifficultyCompletingTasks, Forgetfulness

## Preprocessing & Training Pipeline
1. Loaded `alzheimers_disease_rawdata(33cols).csv` with `keep_default_na=False` so `"None"` in `EducationLevel` is preserved as a valid category rather than `NaN`.
2. Dropped `PatientID` and `DoctorInCharge`.
3. Encoded categorical text columns (`Ethnicity`, `EducationLevel`) using `LabelEncoder`.
4. Analyzed feature relationships with a correlation heatmap.
5. Performed train/test split **without feature scaling** (tree-based models are scale-invariant) and trained `GradientBoostingClassifier`.
6. Saved the trained model to `gradient_boosting_model.pkl` using `joblib`.

## Project Structure
```text
├── alzheimers_disease_rawdata(33cols).csv
├── notebook.ipynb                 # EDA, preprocessing, and model training
├── gradient_boosting_model.pkl    # Serialized GradientBoostingClassifier
├── app.py                         # Interactive 32-input Streamlit web app
├── requirements.txt
└── README.md
```

## Execution Guide

### Option 1: Directly Use the Trained Model
```bash

# 1. Clone the repository
git clone [https://github.com/Aniket-Kumar42/Supervised-ml-for-early-diagnosis-of-neurological-disorder]
cd <your-repo-name>

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the Streamlit app
streamlit run app.py
```

### Option 2: Make the Whole Project from Scratch
1. Open the cloned project folder in **VS Code** or **Jupyter Notebook**.
2. Delete the pre-trained model (`gradient_boosting_model.pkl`), `README.md`, and `requirements.txt`, then unzip the dataset.
3. Run each notebook cell one by one sequentially until the last cell where the model is saved via `joblib`.
   > **Note:** A new `gradient_boosting_model.pkl` file will be created in the same folder after saving the model.
4. Open the terminal in the project folder and run:
   ```bash
   streamlit run app.py
   ```

## Tech Stack
Python · Pandas · Scikit-learn · Matplotlib · Seaborn · Joblib · Streamlit

## Disclaimer
This application is built for academic and educational purposes only and is not a substitute for professional medical advice, diagnosis, or treatment.

## Author
**Aniket Kumar** — B.Tech CSE, Lovely Professional University