# Supervised Learning for Early Diagnosis of Neurological Disorders

A machine learning project and interactive Streamlit web application for early screening of Alzheimer's disease using structured patient health, lifestyle, clinical, and cognitive data.

---

## Overview
- **Model:** `GradientBoostingClassifier` (Scikit-learn), serialized as `gradient_boosting_model.pkl` via `joblib`.
- **Dataset:** `alzheimers_disease_rawdata(33cols).csv` sourced from Kaggle (**2,149 patients**, **32 input features**, and **1 binary target label** `Diagnosis`, after dropping `PatientID` and `DoctorInCharge`).
- **Web Interface:** Interactive 32-input Streamlit app (`app.py`) that maps dropdowns and sliders to numeric features and displays diagnosis predictions with `predict_proba()` confidence scores.

---

## Feature Domains (32 Inputs)
- **Demographics:** Age, Gender, Ethnicity, EducationLevel
- **Lifestyle:** BMI, Smoking, AlcoholConsumption, PhysicalActivity, DietQuality, SleepQuality
- **Medical History:** FamilyHistoryAlzheimers, CardiovascularDisease, Diabetes, Depression, HeadInjury, Hypertension
- **Clinical Measurements:** SystolicBP, DiastolicBP, CholesterolTotal, CholesterolLDL, CholesterolHDL, CholesterolTriglycerides
- **Cognitive & Functional Assessments:** MMSE, FunctionalAssessment, MemoryComplaints, BehavioralProblems, ADL
- **Symptoms:** Confusion, Disorientation, PersonalityChanges, DifficultyCompletingTasks, Forgetfulness

---

## Preprocessing & Training Pipeline
1. Loaded `alzheimers_disease_rawdata(33cols).csv` and restored `"None"` in `EducationLevel` via `fillna('None')` (since pandas parses literal `"None"` as `NaN` by default), then imputed missing values in `MMSE` (mean) and `Gender` (mode).
2. Encoded binary columns via mapping and categorical text columns (`Ethnicity`, `EducationLevel`) using `LabelEncoder`.
3. Analyzed feature relationships with a correlation heatmap.
4. Performed train/test split **without feature scaling** (tree-based models are scale-invariant) and trained `GradientBoostingClassifier`.
5. Saved the trained model to `gradient_boosting_model.pkl` using `joblib`.

---

## Project Structure
```text
├── alzheimers_disease_rawdata(33cols).csv.zip   # Compressed dataset
├── Project.ipynb                                # EDA, preprocessing, and model training
├── gradient_boosting_model.pkl                  # Serialized GradientBoostingClassifier
├── app.py                                       # Interactive 32-input Streamlit web app
├── requirements.txt
└── README.md
```

---

## Tech Stack
Python · Pandas · Scikit-learn · Matplotlib · Seaborn · Joblib · Streamlit

## Disclaimer
This application is built for academic and educational purposes only and is not a substitute for professional medical advice, diagnosis, or treatment.

## Author
**Aniket Kumar** — B.Tech CSE, Lovely Professional University

---

## Execution Guide

### Prerequisites
- **Git**
- **Python 3.12** (tested, with `venv` support; other 3.x versions may fail to install pinned wheels)
- **Jupyter** (VS Code Jupyter extension or JupyterLab/Notebook)

### Clone the repository
```bash
git clone <your-github-repo-url>
cd <repo-folder>
```

### Option 1: Directly Use the Trained Model

#### (i) Create and activate a virtual environment
**macOS / Linux:**
```bash
python3 -m venv venv
source venv/bin/activate
```

**Windows (Command Prompt / PowerShell):**
```powershell
python -m venv venv
.\venv\Scripts\activate
```

#### (ii) Install dependencies
```bash
pip install -r requirements.txt
```

#### (iii) Launch the Streamlit app
Make sure your `venv` is active (or invoke `./venv/bin/streamlit` on macOS/Linux, `.\venv\Scripts\streamlit` on Windows) so Streamlit uses the virtual environment with the installed project dependencies:

```bash
streamlit run app.py
```

---

### Option 2: Make the Whole Project from Scratch

#### (i) Set up the environment
Create and activate `venv`, then install dependencies (same as steps **(i)** and **(ii)** in Option 1).  
If you plan to run the notebook outside VS Code (or don't have the kernel installed yet), also install Jupyter in `venv`:
```bash
pip install jupyter ipykernel
```

#### (ii) Extract the dataset
The raw CSV is gitignored, so extract it from the zip archive in the project root and confirm that `alzheimers_disease_rawdata(33cols).csv` sits in the same folder as `Project.ipynb`.  
*(Optional: delete `gradient_boosting_model.pkl` if you want to verify it is regenerated from scratch — running the final cell will overwrite it otherwise.)*

#### (iii) Run the notebook (`Project.ipynb`)
1. Open `Project.ipynb` in VS Code (or Jupyter).
2. Select the **`venv`** Python interpreter/kernel.
3. Click **Run All** (or execute all cells in order).
This will:
- Load, clean, encode, and analyze the dataset.
- Display all EDA plots, evaluation metrics, and the confusion matrix.
- Create and save `gradient_boosting_model.pkl`.

#### (iv) Launch the Streamlit app
Make sure your `venv` is active (or invoke `./venv/bin/streamlit` on macOS/Linux, `.\venv\Scripts\streamlit` on Windows):

```bash
streamlit run app.py
```

---
