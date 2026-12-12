"""Train, evaluate, compare, and persist Credit Scoring classification models."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import joblib
import matplotlib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from src.data_generator import save_or_load_dataset
from src.features import TARGET_COLUMN, build_preprocessor, get_feature_names


DEFAULT_DATA_PATH = Path("data/credit_data.csv")
DEFAULT_MODEL_PATH = Path("models/best_credit_scoring_model.joblib")
DEFAULT_REPORTS_DIR = Path("reports")


def build_candidate_models(random_state: int = 42) -> dict[str, Any]:
    """Return the three classification algorithms specified for Credit Scoring."""
    return {
        "Logistic Regression": LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=random_state,
        ),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=6,
            min_samples_leaf=20,
            class_weight="balanced",
            random_state=random_state,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=250,
            max_depth=10,
            min_samples_leaf=8,
            class_weight="balanced",
            random_state=random_state,
            n_jobs=-1,
        ),
    }


def _extract_feature_importances(pipeline: Pipeline) -> pd.DataFrame | None:
    """Extract normalized feature importances or absolute coefficients from a fitted pipeline."""
    clf = pipeline.named_steps["classifier"]
    feature_names = get_feature_names(pipeline.named_steps["preprocessor"])

    if hasattr(clf, "feature_importances_"):
        values = np.asarray(clf.feature_importances_, dtype=float)
    elif hasattr(clf, "coef_"):
        values = np.abs(np.asarray(clf.coef_[0], dtype=float))
        total = values.sum()
        if total > 0:
            values = values / total
    else:
        return None

    return (
        pd.DataFrame({"feature": feature_names, "importance": values})
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )


def _save_roc_plot(
    roc_data: dict[str, tuple[np.ndarray, np.ndarray, float]],
    output_path: Path,
) -> None:
    plt.figure(figsize=(8, 6))
    for name, (fpr, tpr, auc_val) in roc_data.items():
        plt.plot(fpr, tpr, linewidth=2, label=f"{name} (AUC = {auc_val:.4f})")
    plt.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Random Baseline")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curves — Credit Scoring Models")
    plt.legend(loc="lower right")
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def _save_confusion_matrices_plot(
    confusion_matrices: dict[str, np.ndarray],
    output_path: Path,
) -> None:
    n_models = len(confusion_matrices)
    fig, axes = plt.subplots(1, n_models, figsize=(5 * n_models, 4.2))
    if n_models == 1:
        axes = [axes]

    labels = ["High Risk (0)", "Creditworthy (1)"]
    for ax, (name, cm) in zip(axes, confusion_matrices.items()):
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            cbar=False,
            xticklabels=labels,
            yticklabels=labels,
            ax=ax,
        )
        ax.set_title(name)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")

    plt.suptitle("Confusion Matrices on Test Set", y=1.02)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()


def _save_metrics_bar_plot(metrics_df: pd.DataFrame, output_path: Path) -> None:
    metric_cols = ["precision", "recall", "f1_score", "roc_auc"]
    melted = metrics_df.melt(
        id_vars="model",
        value_vars=metric_cols,
        var_name="metric",
        value_name="score",
    )
    melted["metric"] = melted["metric"].str.upper().str.replace("_", "-")

    plt.figure(figsize=(9, 5.5))
    sns.barplot(data=melted, x="metric", y="score", hue="model")
    plt.ylim(0.0, 1.05)
    plt.ylabel("Score")
    plt.xlabel("Evaluation Metric")
    plt.title("Credit Scoring Model Comparison")
    plt.legend(title="Model", loc="lower right")
    plt.grid(axis="y", alpha=0.25)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def _save_feature_importance_plot(
    importance_df: pd.DataFrame,
    model_name: str,
    output_path: Path,
    top_n: int = 15,
) -> None:
    top_df = importance_df.head(top_n).iloc[::-1]
    plt.figure(figsize=(9, 6))
    plt.barh(top_df["feature"], top_df["importance"], color="#2b6cb0")
    plt.xlabel("Relative Importance")
    plt.title(f"Top {len(top_df)} Features — {model_name}")
    plt.grid(axis="x", alpha=0.25)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def train_and_evaluate(
    data_path: Path = DEFAULT_DATA_PATH,
    model_path: Path = DEFAULT_MODEL_PATH,
    reports_dir: Path = DEFAULT_REPORTS_DIR,
    n_samples: int = 5000,
    test_size: float = 0.2,
    random_state: int = 42,
    regenerate_data: bool = False,
) -> dict[str, Any]:
    """Run the full training, cross-validation, evaluation, and artifact export pipeline."""
    df = save_or_load_dataset(
        csv_path=data_path,
        n_samples=n_samples,
        random_state=random_state,
        regenerate=regenerate_data,
    )

    X = df.drop(columns=[TARGET_COLUMN])
    y = df[TARGET_COLUMN].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        stratify=y,
        random_state=random_state,
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
    candidates = build_candidate_models(random_state=random_state)

    results: list[dict[str, Any]] = []
    fitted_pipelines: dict[str, Pipeline] = {}
    roc_data: dict[str, tuple[np.ndarray, np.ndarray, float]] = {}
    confusion_matrices: dict[str, np.ndarray] = {}
    classification_reports: dict[str, str] = {}

    for name, estimator in candidates.items():
        pipeline = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                ("classifier", estimator),
            ]
        )

        cv_scores = cross_validate(
            pipeline,
            X_train,
            y_train,
            cv=cv,
            scoring={"roc_auc": "roc_auc", "f1": "f1"},
            n_jobs=1,
        )

        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_test)
        y_prob = pipeline.predict_proba(X_test)[:, 1]

        acc = float(accuracy_score(y_test, y_pred))
        prec = float(precision_score(y_test, y_pred, zero_division=0))
        rec = float(recall_score(y_test, y_pred, zero_division=0))
        f1 = float(f1_score(y_test, y_pred, zero_division=0))
        roc_auc = float(roc_auc_score(y_test, y_prob))

        fpr, tpr, _ = roc_curve(y_test, y_prob)
        roc_data[name] = (fpr, tpr, roc_auc)
        confusion_matrices[name] = confusion_matrix(y_test, y_pred)
        classification_reports[name] = classification_report(
            y_test,
            y_pred,
            target_names=["High Risk (0)", "Creditworthy (1)"],
            digits=4,
        )
        fitted_pipelines[name] = pipeline

        results.append(
            {
                "model": name,
                "accuracy": round(acc, 4),
                "precision": round(prec, 4),
                "recall": round(rec, 4),
                "f1_score": round(f1, 4),
                "roc_auc": round(roc_auc, 4),
                "cv_roc_auc_mean": round(float(np.mean(cv_scores["test_roc_auc"])), 4),
                "cv_f1_mean": round(float(np.mean(cv_scores["test_f1"])), 4),
            }
        )

    metrics_df = pd.DataFrame(results).sort_values("roc_auc", ascending=False).reset_index(drop=True)
    best_model_name = str(metrics_df.iloc[0]["model"])
    best_pipeline = fitted_pipelines[best_model_name]

    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_pipeline, model_path)

    figures_dir = reports_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    metrics_df.to_csv(reports_dir / "metrics_comparison.csv", index=False)

    _save_roc_plot(roc_data, figures_dir / "roc_curves.png")
    _save_confusion_matrices_plot(confusion_matrices, figures_dir / "confusion_matrices.png")
    _save_metrics_bar_plot(metrics_df, figures_dir / "model_metrics_comparison.png")

    importance_df = _extract_feature_importances(best_pipeline)
    top_features: list[dict[str, Any]] = []
    if importance_df is not None:
        importance_df.to_csv(reports_dir / "feature_importances.csv", index=False)
        _save_feature_importance_plot(
            importance_df,
            best_model_name,
            figures_dir / "feature_importance.png",
        )
        top_features = importance_df.head(10).to_dict(orient="records")

    summary = {
        "dataset_rows": int(len(df)),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "positive_class_rate": round(float(y.mean()), 4),
        "best_model": best_model_name,
        "model_path": str(model_path),
        "metrics": metrics_df.to_dict(orient="records"),
        "top_features": top_features,
        "classification_reports": classification_reports,
    }
    (reports_dir / "metrics_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate Credit Scoring models.")
    parser.add_argument("--data-path", type=Path, default=DEFAULT_DATA_PATH)
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--reports-dir", type=Path, default=DEFAULT_REPORTS_DIR)
    parser.add_argument("--n-samples", type=int, default=5000)
    parser.add_argument("--regenerate-data", action="store_true")
    args = parser.parse_args()

    summary = train_and_evaluate(
        data_path=args.data_path,
        model_path=args.model_path,
        reports_dir=args.reports_dir,
        n_samples=args.n_samples,
        regenerate_data=args.regenerate_data,
    )

    print("=== Credit Scoring Model Evaluation Summary ===")
    print(f"Dataset size: {summary['dataset_rows']} rows (Positive rate: {summary['positive_class_rate']:.2%})")
    print(f"Best model (by ROC-AUC): {summary['best_model']}")
    print(pd.DataFrame(summary["metrics"]).to_string(index=False))


if __name__ == "__main__":
    main()
