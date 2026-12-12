"""Synthetic financial dataset generator for the Credit Scoring Model."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd


HOME_OWNERSHIP_OPTIONS = ("RENT", "MORTGAGE", "OWN")
LOAN_PURPOSE_OPTIONS = (
    "DEBT_CONSOLIDATION",
    "HOME_IMPROVEMENT",
    "EDUCATION",
    "PERSONAL",
    "BUSINESS",
)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    """Compute numerically stable logistic sigmoid."""
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def generate_credit_dataset(
    n_samples: int = 5000,
    random_state: int = 42,
) -> pd.DataFrame:
    """Generate a realistic synthetic dataset of individual credit applicants.

    The target column ``creditworthy`` (1 = creditworthy, 0 = high credit risk)
    is sampled from a latent log-odds model driven by debt-to-income ratio,
    credit utilization, payment delinquency history, credit age, income, and
    loan burden, plus realistic noise.
    """
    rng = np.random.default_rng(random_state)

    age = rng.integers(21, 71, size=n_samples)
    employment_years = np.clip(
        rng.normal(loc=(age - 20) * 0.42, scale=4.0),
        0.0,
        45.0,
    ).round(1)

    # Log-normal annual income (roughly $22k to $220k+)
    annual_income = np.clip(
        rng.lognormal(mean=10.95, sigma=0.52, size=n_samples),
        18000.0,
        350000.0,
    ).round(2)

    monthly_income = annual_income / 12.0
    dti_base = rng.beta(a=2.2, b=5.0, size=n_samples) * 0.65
    monthly_debt = np.clip(monthly_income * dti_base, 0.0, 15000.0).round(2)

    total_existing_debt = np.clip(
        monthly_debt * rng.uniform(14.0, 42.0, size=n_samples),
        0.0,
        450000.0,
    ).round(2)

    credit_limit = np.clip(
        annual_income * rng.uniform(0.15, 0.75, size=n_samples),
        1500.0,
        150000.0,
    ).round(2)

    utilization_raw = rng.beta(a=1.8, b=3.2, size=n_samples)
    credit_balance = np.clip(credit_limit * utilization_raw, 0.0, credit_limit * 1.05).round(2)

    credit_history_months = np.clip(
        rng.normal(loc=(age - 19) * 8.5, scale=36.0),
        6,
        540,
    ).astype(int)

    num_open_accounts = np.clip(
        rng.poisson(lam=5.5, size=n_samples) + 1,
        1,
        22,
    )

    # Risk-correlated delinquency and inquiry counts
    risk_propensity = np.clip(
        0.35 * utilization_raw + 0.45 * (dti_base / 0.65) + rng.normal(0.0, 0.15, n_samples),
        0.05,
        1.5,
    )
    num_late_payments_12m = rng.poisson(lam=0.85 * risk_propensity, size=n_samples)
    num_defaults_history = rng.binomial(n=2, p=np.clip(0.10 * risk_propensity, 0.01, 0.55))
    num_credit_inquiries_6m = rng.poisson(lam=1.3 * risk_propensity, size=n_samples)

    loan_amount_requested = np.clip(
        annual_income * rng.uniform(0.06, 0.55, size=n_samples),
        1000.0,
        100000.0,
    ).round(2)
    loan_term_months = rng.choice([12, 24, 36, 48, 60], size=n_samples, p=[0.1, 0.2, 0.35, 0.2, 0.15])

    home_ownership = rng.choice(HOME_OWNERSHIP_OPTIONS, size=n_samples, p=[0.42, 0.43, 0.15])
    loan_purpose = rng.choice(
        LOAN_PURPOSE_OPTIONS,
        size=n_samples,
        p=[0.35, 0.20, 0.12, 0.23, 0.10],
    )

    # Latent log-odds for creditworthiness (1 = good, 0 = default risk)
    dti_ratio = (monthly_debt * 12.0) / annual_income
    util_ratio = credit_balance / credit_limit
    loan_to_inc = loan_amount_requested / annual_income
    home_bonus = np.where(home_ownership == "OWN", 0.35, np.where(home_ownership == "MORTGAGE", 0.20, -0.10))

    log_odds = (
        2.35
        - 3.40 * dti_ratio
        - 2.15 * util_ratio
        - 0.85 * num_late_payments_12m
        - 1.55 * num_defaults_history
        - 0.30 * num_credit_inquiries_6m
        - 1.15 * loan_to_inc
        + 0.004 * credit_history_months
        + 0.045 * employment_years
        + 0.35 * np.log1p(annual_income / 30000.0)
        + home_bonus
        + rng.normal(0.0, 0.55, size=n_samples)
    )

    prob_creditworthy = _sigmoid(log_odds)
    creditworthy = rng.binomial(n=1, p=prob_creditworthy)

    df = pd.DataFrame(
        {
            "age": age,
            "annual_income": annual_income,
            "monthly_debt": monthly_debt,
            "total_existing_debt": total_existing_debt,
            "credit_limit": credit_limit,
            "credit_balance": credit_balance,
            "credit_history_months": credit_history_months,
            "num_open_accounts": num_open_accounts,
            "num_late_payments_12m": num_late_payments_12m,
            "num_defaults_history": num_defaults_history,
            "num_credit_inquiries_6m": num_credit_inquiries_6m,
            "employment_years": employment_years,
            "loan_amount_requested": loan_amount_requested,
            "loan_term_months": loan_term_months,
            "home_ownership": home_ownership,
            "loan_purpose": loan_purpose,
            "creditworthy": creditworthy,
        }
    )
    return df


def save_or_load_dataset(
    csv_path: Path | str,
    n_samples: int = 5000,
    random_state: int = 42,
    regenerate: bool = False,
) -> pd.DataFrame:
    """Load dataset from CSV if present, otherwise generate and save it."""
    path = Path(csv_path)
    if path.exists() and not regenerate:
        return pd.read_csv(path)

    path.parent.mkdir(parents=True, exist_ok=True)
    df = generate_credit_dataset(n_samples=n_samples, random_state=random_state)
    df.to_csv(path, index=False)
    return df
