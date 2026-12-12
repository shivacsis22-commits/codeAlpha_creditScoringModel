"""Unit and integration tests for the Credit Scoring Model pipeline."""

from __future__ import annotations

from pathlib import Path
import pandas as pd

from src.data_generator import generate_credit_dataset
from src.features import ENGINEERED_FEATURES, build_preprocessor, engineer_features
from src.predict import SAMPLE_APPLICANTS, predict_creditworthiness
from src.train import train_and_evaluate


def test_feature_engineering_adds_expected_columns_without_nans() -> None:
    df = generate_credit_dataset(n_samples=60, random_state=7)
    engineered = engineer_features(df.drop(columns=["creditworthy"]))

    for col in ENGINEERED_FEATURES:
        assert col in engineered.columns
        assert not engineered[col].isna().any()

    assert (engineered["debt_to_income_ratio"] >= 0).all()
    assert (engineered["credit_utilization_ratio"] >= 0).all()


def test_preprocessor_handles_zero_denominators() -> None:
    sample = pd.DataFrame(
        [
            {
                "age": 30,
                "annual_income": 0.0,
                "monthly_debt": 500.0,
                "total_existing_debt": 5000.0,
                "credit_limit": 0.0,
                "credit_balance": 100.0,
                "credit_history_months": 24,
                "num_open_accounts": 0,
                "num_late_payments_12m": 1,
                "num_defaults_history": 0,
                "num_credit_inquiries_6m": 1,
                "employment_years": 2.0,
                "loan_amount_requested": 2000.0,
                "loan_term_months": 0,
                "home_ownership": "RENT",
                "loan_purpose": "PERSONAL",
            }
        ]
    )
    preprocessor = build_preprocessor()
    transformed = preprocessor.fit_transform(sample)
    assert transformed.shape[0] == 1
    assert not pd.isna(transformed).any()


def test_end_to_end_training_and_prediction(tmp_path: Path) -> None:
    data_path = tmp_path / "credit_data.csv"
    model_path = tmp_path / "model.joblib"
    reports_dir = tmp_path / "reports"

    summary = train_and_evaluate(
        data_path=data_path,
        model_path=model_path,
        reports_dir=reports_dir,
        n_samples=400,
        random_state=123,
    )

    assert model_path.exists()
    assert (reports_dir / "metrics_comparison.csv").exists()
    assert (reports_dir / "metrics_summary.json").exists()
    assert (reports_dir / "figures" / "roc_curves.png").exists()
    assert (reports_dir / "figures" / "confusion_matrices.png").exists()
    assert len(summary["metrics"]) == 3

    import joblib

    model = joblib.load(model_path)
    preds = predict_creditworthiness(model, SAMPLE_APPLICANTS)
    assert len(preds) == len(SAMPLE_APPLICANTS)
    for item in preds:
        assert 0.0 <= item["creditworthy_probability"] <= 1.0
        assert item["prediction"] in {"Creditworthy", "High Risk"}
