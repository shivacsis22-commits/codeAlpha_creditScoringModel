"""Feature engineering and preprocessing pipeline for Credit Scoring."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler


TARGET_COLUMN = "creditworthy"

RAW_NUMERIC_FEATURES = [
    "age",
    "annual_income",
    "monthly_debt",
    "total_existing_debt",
    "credit_limit",
    "credit_balance",
    "credit_history_months",
    "num_open_accounts",
    "num_late_payments_12m",
    "num_defaults_history",
    "num_credit_inquiries_6m",
    "employment_years",
    "loan_amount_requested",
    "loan_term_months",
]

ENGINEERED_FEATURES = [
    "debt_to_income_ratio",
    "total_debt_to_income",
    "credit_utilization_ratio",
    "loan_to_income_ratio",
    "estimated_monthly_installment",
    "post_loan_dti",
    "late_payment_rate",
    "delinquency_severity_score",
    "credit_history_years",
    "income_per_account",
]

NUMERIC_FEATURES = RAW_NUMERIC_FEATURES + ENGINEERED_FEATURES

CATEGORICAL_FEATURES = [
    "home_ownership",
    "loan_purpose",
]


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create domain-specific financial features from applicant history.

    Computes ratios and risk indicators safely (avoiding division by zero)
    without mutating the caller's DataFrame.
    """
    out = df.copy()

    safe_income = np.maximum(out["annual_income"].astype(float), 1.0)
    safe_limit = np.maximum(out["credit_limit"].astype(float), 1.0)
    safe_accounts = np.maximum(out["num_open_accounts"].astype(float), 1.0)
    safe_term = np.maximum(out["loan_term_months"].astype(float), 1.0)

    out["debt_to_income_ratio"] = (out["monthly_debt"] * 12.0) / safe_income
    out["total_debt_to_income"] = out["total_existing_debt"] / safe_income
    out["credit_utilization_ratio"] = np.clip(out["credit_balance"] / safe_limit, 0.0, 2.0)
    out["loan_to_income_ratio"] = out["loan_amount_requested"] / safe_income
    out["estimated_monthly_installment"] = out["loan_amount_requested"] / safe_term
    out["post_loan_dti"] = (
        (out["monthly_debt"] + out["estimated_monthly_installment"]) * 12.0
    ) / safe_income
    out["late_payment_rate"] = out["num_late_payments_12m"] / safe_accounts
    out["delinquency_severity_score"] = (
        1.5 * out["num_late_payments_12m"]
        + 3.0 * out["num_defaults_history"]
        + 0.75 * out["num_credit_inquiries_6m"]
    )
    out["credit_history_years"] = out["credit_history_months"] / 12.0
    out["income_per_account"] = safe_income / (safe_accounts + 1.0)

    return out


def build_preprocessor() -> Pipeline:
    """Build a leak-free sklearn preprocessing pipeline including feature engineering."""
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    column_transformer = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, NUMERIC_FEATURES),
            ("cat", categorical_transformer, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )

    return Pipeline(
        steps=[
            ("feature_engineering", FunctionTransformer(engineer_features, validate=False)),
            ("column_transform", column_transformer),
        ]
    )


def get_feature_names(fitted_preprocessor: Pipeline) -> list[str]:
    """Extract output feature names from a fitted preprocessor pipeline."""
    col_tf: ColumnTransformer = fitted_preprocessor.named_steps["column_transform"]
    cat_encoder: OneHotEncoder = col_tf.named_transformers_["cat"].named_steps["encoder"]
    cat_names = list(cat_encoder.get_feature_names_out(CATEGORICAL_FEATURES))
    return list(NUMERIC_FEATURES) + cat_names
