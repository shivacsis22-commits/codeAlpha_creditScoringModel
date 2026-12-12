# CodeAlpha Credit Scoring Model

**CodeAlpha Machine Learning Internship — Task 1**

Predict an individual's creditworthiness (`Creditworthy` vs. `High Risk`) from past financial history using feature engineering and supervised classification models (**Logistic Regression**, **Decision Tree**, and **Random Forest**).

## Project Structure

```text
CodeAlpha_CreditScoringModel/
├── main.py                  # End-to-end entry point (train, evaluate, sample inference)
├── requirements.txt         # Python dependencies
├── README.md
├── src/
│   ├── __init__.py
│   ├── data_generator.py    # Reproducible financial dataset generator / CSV loader
│   ├── features.py          # Financial feature engineering & preprocessing pipeline
│   ├── train.py             # Model training, 5-fold CV, metric comparison & plots
│   └── predict.py           # Reusable inference module & CLI for applicant scoring
└── tests/
    └── test_pipeline.py     # Unit and end-to-end integration tests
```

## Features & Financial History Engineering

The raw applicant record includes income, monthly debt, existing debt, credit limit & balance, credit history length, open accounts, 12-month late payments, historical defaults, 6-month credit inquiries, employment years, requested loan amount/term, home ownership, and loan purpose.

`src/features.py` derives 10 domain-specific financial ratios and risk indicators inside a leak-free `scikit-learn` pipeline:
- `debt_to_income_ratio` — annualized monthly debt divided by annual income
- `total_debt_to_income` — total existing debt relative to annual income
- `credit_utilization_ratio` — credit balance divided by credit limit
- `loan_to_income_ratio` — requested loan amount relative to annual income
- `estimated_monthly_installment` — requested loan amount divided by loan term
- `post_loan_dti` — projected debt-to-income ratio after adding the requested loan
- `late_payment_rate` — 12-month late payments normalized by open accounts
- `delinquency_severity_score` — weighted score combining late payments, defaults, and recent inquiries
- `credit_history_years` — credit history converted from months to years
- `income_per_account` — annual income normalized by account count

## Models & Evaluation Metrics

`src/train.py` compares three classification algorithms using 5-fold stratified cross-validation on the training set and held-out test set evaluation:
- **Logistic Regression** (`class_weight="balanced"`)
- **Decision Tree** (`max_depth=6`, `min_samples_leaf=20`, `class_weight="balanced"`)
- **Random Forest** (`n_estimators=250`, `max_depth=10`, `min_samples_leaf=8`, `class_weight="balanced"`)

Assessed metrics:
- **Accuracy**
- **Precision**
- **Recall**
- **F1-Score**
- **ROC-AUC**

Running the pipeline exports:
- `data/credit_data.csv` — generated financial dataset (or use `--data-path` with your own CSV)
- `models/best_credit_scoring_model.joblib` — best-performing pipeline selected by test ROC-AUC
- `reports/metrics_comparison.csv` & `reports/metrics_summary.json`
- `reports/figures/roc_curves.png`
- `reports/figures/confusion_matrices.png`
- `reports/figures/model_metrics_comparison.png`
- `reports/figures/feature_importance.png`

## Results & Visualizations

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Logistic Regression** *(Best)* | 0.7020 | 0.9104 | 0.7061 | 0.7953 | **0.7823** |
| **Random Forest** | 0.7570 | 0.8862 | 0.8073 | 0.8449 | 0.7487 |
| **Decision Tree** | 0.6760 | 0.8937 | 0.6866 | 0.7766 | 0.6761 |

![ROC Curves](reports/figures/roc_curves.png)
![Model Metrics Comparison](reports/figures/model_metrics_comparison.png)
![Confusion Matrices](reports/figures/confusion_matrices.png)
![Feature Importance](reports/figures/feature_importance.png)

## Setup & Usage

### Option A: Run in Google Colab (Recommended)
Upload [notebooks/CodeAlpha_CreditScoringModel_Colab.ipynb](notebooks/CodeAlpha_CreditScoringModel_Colab.ipynb) to [Google Colab](https://colab.research.google.com/) and click **Runtime → Run all**. It is self-contained and generates the dataset, trains all three models, prints evaluation metrics, displays plots inline, and scores sample applicants.

### Option B: Run Locally

1. **Create a virtual environment and install dependencies** (Python 3.10+):
   ```bash
   python -m venv .venv
   # Windows PowerShell:
   .venv\Scripts\Activate.ps1
   # macOS/Linux:
   # source .venv/bin/activate

   pip install -r requirements.txt
   ```

2. **Run the full pipeline** (trains models, evaluates metrics, saves plots, and scores sample applicants):
   ```bash
   python main.py
   ```

3. **Run training with custom options**:
   ```bash
   python -m src.train --n-samples 5000 --regenerate-data
   ```

4. **Score applicants from a JSON file**:
   ```bash
   python -m src.predict --input-json applicant.json
   ```

5. **Run unit & integration tests**:
   ```bash
   pytest -v
   ```
