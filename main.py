"""Single entry point to run training, evaluation, and sample predictions."""

from __future__ import annotations

import json
import joblib

from src.predict import SAMPLE_APPLICANTS, predict_creditworthiness
from src.train import DEFAULT_MODEL_PATH, train_and_evaluate


def main() -> None:
    summary = train_and_evaluate()
    print("=== Model Comparison (Sorted by ROC-AUC) ===")
    for row in summary["metrics"]:
        print(
            f"- {row['model']}: Accuracy={row['accuracy']:.4f}, "
            f"Precision={row['precision']:.4f}, Recall={row['recall']:.4f}, "
            f"F1={row['f1_score']:.4f}, ROC-AUC={row['roc_auc']:.4f}"
        )

    print(f"\nBest model saved to: {summary['model_path']} ({summary['best_model']})")
    model = joblib.load(DEFAULT_MODEL_PATH)
    predictions = predict_creditworthiness(model, SAMPLE_APPLICANTS)
    print("\n=== Sample Applicant Predictions ===")
    print(json.dumps(predictions, indent=2))


if __name__ == "__main__":
    main()
