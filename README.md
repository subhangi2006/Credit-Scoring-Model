# Credit Scoring Model

A machine learning project that predicts whether a credit card client is likely to default on the next payment. The project compares Logistic Regression and Random Forest using a reproducible preprocessing and evaluation pipeline.

## Project status

This repository contains the project structure and training pipeline. Model metrics and trained model files are generated locally when the pipeline is run; no performance results are claimed in advance.

## Dataset

Use the **Default of Credit Card Clients** dataset. Download the dataset from the [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients) and place the CSV or Excel file in `data/`.

Expected target column: `default.payment.next.month` (also accepts `default payment next month`). The script also accepts common UCI feature columns such as `LIMIT_BAL`, `SEX`, `EDUCATION`, `MARRIAGE`, `AGE`, `PAY_0`–`PAY_6`, `BILL_AMT1`–`BILL_AMT6`, and `PAY_AMT1`–`PAY_AMT6`.

> Do not upload private customer financial data. The public UCI dataset is intended for this educational project.

## Setup

```bash
git clone https://github.com/subhangi2006/Credit-Scoring-Model.git
cd Credit-Scoring-Model
python -m venv .venv
```

Activate the environment:

- Windows PowerShell: `.venv\\Scripts\\Activate.ps1`
- macOS/Linux: `source .venv/bin/activate`

Install dependencies and run training:

```bash
pip install -r requirements.txt
python src/train.py --data data/default_of_credit_card_clients.csv
```

For an Excel dataset, pass its path with `--data`, for example:

```bash
python src/train.py --data data/default_of_credit_card_clients.xls
```

## What the pipeline does

1. Loads the dataset and identifies the target column.
2. Removes identifier columns when present.
3. Splits the data into stratified training and test sets.
4. Imputes missing values and scales numeric features; categorical features are one-hot encoded.
5. Trains Logistic Regression and Random Forest models.
6. Reports accuracy, precision, recall, F1-score, ROC-AUC, and a confusion matrix.
7. Saves the best model pipeline and evaluation metrics under `models/` and `reports/`.

Preprocessing is fitted only on the training data through scikit-learn pipelines to avoid data leakage.

## Repository structure

```text
Credit-Scoring-Model/
├── data/                 # Place the downloaded dataset here (not committed)
├── models/               # Generated model artifacts (not committed)
├── reports/              # Generated evaluation metrics
├── src/
│   └── train.py          # End-to-end training and evaluation
├── .gitignore
├── requirements.txt
└── README.md
```

## Important note

This is an academic machine learning demonstration, not a real credit-underwriting system. Credit decisions are high impact and require fairness testing, explainability, data governance, and human oversight before any real-world use.