"""Inference helper and CLI for predicting applicant creditworthiness."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import joblib
import pandas as pd


DEFAULT_MODEL_PATH = Path("models/best_credit_scoring_model.joblib")


SAMPLE_APPLICANTS: list[dict[str, Any]] = [
    {
        "profile_name": "Low-Risk Prime Applicant",
        "age": 38,
        "annual_income": 98000.0,
        "monthly_debt": 1100.0,
        "total_existing_debt": 18000.0,
        "credit_limit": 40000.0,
        "credit_balance": 4800.0,
        "credit_history_months": 168,
        "num_open_accounts": 6,
        "num_late_payments_12m": 0,
        "num_defaults_history": 0,
        "num_credit_inquiries_6m": 0,
        "employment_years": 11.0,
        "loan_amount_requested": 15000.0,
        "loan_term_months": 36,
        "home_ownership": "MORTGAGE",
        "loan_purpose": "HOME_IMPROVEMENT",
    },
    {
        "profile_name": "Moderate-Risk Applicant",
        "age": 29,
        "annual_income": 54000.0,
        "monthly_debt": 1350.0,
        "total_existing_debt": 28000.0,
        "credit_limit": 16000.0,
        "credit_balance": 7800.0,
        "credit_history_months": 66,
        "num_open_accounts": 5,
        "num_late_payments_12m": 1,
        "num_defaults_history": 0,
        "num_credit_inquiries_6m": 2,
        "employment_years": 4.0,
        "loan_amount_requested": 14000.0,
        "loan_term_months": 48,
        "home_ownership": "RENT",
        "loan_purpose": "DEBT_CONSOLIDATION",
    },
    {
        "profile_name": "High-Risk Subprime Applicant",
        "age": 24,
        "annual_income": 31000.0,
        "monthly_debt": 1450.0,
        "total_existing_debt": 42000.0,
        "credit_limit": 7000.0,
        "credit_balance": 6650.0,
        "credit_history_months": 18,
        "num_open_accounts": 8,
        "num_late_payments_12m": 4,
        "num_defaults_history": 1,
        "num_credit_inquiries_6m": 5,
        "employment_years": 1.0,
        "loan_amount_requested": 16000.0,
        "loan_term_months": 60,
        "home_ownership": "RENT",
        "loan_purpose": "PERSONAL",
    },
]


def assign_risk_band(creditworthy_prob: float) -> str:
    """Map predicted creditworthiness probability to an interpretable risk band."""
    if creditworthy_prob >= 0.80:
        return "Grade A (Very Low Risk)"
    if creditworthy_prob >= 0.60:
        return "Grade B (Low-Moderate Risk)"
    if creditworthy_prob >= 0.40:
        return "Grade C (Elevated Risk)"
    return "Grade D (High Risk)"


def predict_creditworthiness(
    model: Any,
    applicants: list[dict[str, Any]] | pd.DataFrame,
) -> list[dict[str, Any]]:
    """Predict creditworthiness class, probability, and risk band for one or more applicants."""
    df = pd.DataFrame(applicants) if not isinstance(applicants, pd.DataFrame) else applicants.copy()
    profile_names = df.pop("profile_name").tolist() if "profile_name" in df.columns else None

    preds = model.predict(df)
    probs = model.predict_proba(df)[:, 1]

    outputs: list[dict[str, Any]] = []
    for idx, (pred, prob) in enumerate(zip(preds, probs)):
        prob_val = float(prob)
        entry: dict[str, Any] = {
            "applicant_index": idx,
            "prediction": "Creditworthy" if int(pred) == 1 else "High Risk",
            "creditworthy_label": int(pred),
            "creditworthy_probability": round(prob_val, 4),
            "risk_band": assign_risk_band(prob_val),
        }
        if profile_names is not None:
            entry["profile_name"] = profile_names[idx]
        outputs.append(entry)
    return outputs


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Credit Scoring predictions.")
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument(
        "--input-json",
        type=Path,
        default=None,
        help="Optional path to a JSON file containing a single applicant dict or list of dicts.",
    )
    args = parser.parse_args()

    model = joblib.load(args.model_path)
    if args.input_json is not None:
        raw = json.loads(args.input_json.read_text(encoding="utf-8"))
        records = raw if isinstance(raw, list) else [raw]
    else:
        records = SAMPLE_APPLICANTS

    predictions = predict_creditworthiness(model, records)
    print(json.dumps(predictions, indent=2))


if __name__ == "__main__":
    main()
