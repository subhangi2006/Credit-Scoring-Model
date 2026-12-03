# Disease Prediction from Medical Data

**CodeAlpha Task 4 — Disease Prediction from Medical Data**

## Objective
Build a binary classification demonstration that predicts the possibility of heart disease from structured patient data.

## Dataset
- **UCI Machine Learning Repository — Heart Disease**, dataset ID 45.
- The training script retrieves the dataset using the `ucimlrepo` package.
- The original target values are converted to a binary label: `0` means no disease; values greater than `0` mean disease present.
- The dataset includes clinical attributes such as age, sex, chest-pain type, resting blood pressure, cholesterol, maximum heart rate, and exercise-related measurements.

## Algorithms
- Logistic Regression
- Random Forest
- Support Vector Machine (SVM)
- XGBoost

All models use a preprocessing pipeline with median imputation and standard scaling. The data is split into training and testing sets using stratified sampling. The model with the highest test ROC-AUC is saved as `models/best_model.joblib`.

## Project structure
```text
Disease-Prediction-from-Medical-Data/
├── models/                 # Generated model files (not committed)
├── reports/                # Generated evaluation metrics
├── app.py                  # Streamlit interface
├── train.py                # Dataset retrieval, training and evaluation
├── requirements.txt
└── README.md
```

## Setup
Python 3.10 or later is recommended.

```bash
python -m venv .venv
```

Windows:
```bash
.venv\Scripts\activate
```

Install dependencies and train:
```bash
pip install -r requirements.txt
python train.py
```

Launch the interface:
```bash
streamlit run app.py
```

The first training run requires an internet connection to retrieve the dataset from the UCI repository.

## Evaluation
Training writes accuracy, precision, recall, F1-score, ROC-AUC, confusion matrices, and classification reports for each algorithm to `reports/metrics.json`. Actual scores should be taken from that generated report; no results are pre-reported here.

## Responsible use
This is an educational machine-learning project, not a clinically validated diagnostic tool. Predictions may be wrong and must not be used for diagnosis, treatment, or healthcare decisions. The dataset is relatively small and may not represent all patient populations. Consult qualified healthcare professionals for medical advice.

## Dataset reference
UCI Machine Learning Repository, Heart Disease (ID 45): https://archive.ics.uci.edu/dataset/45/heart+disease
