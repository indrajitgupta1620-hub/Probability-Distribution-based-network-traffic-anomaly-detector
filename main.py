"""Evaluate the saved probability-distribution anomaly detector on cleaned Tuesday traffic."""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.stats import multivariate_normal
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def evaluate_saved_models(project_dir: Path | None = None) -> pd.DataFrame:
    """Load the saved detector bundle and evaluate all models on Tuesday traffic."""
    root = project_dir or Path(__file__).resolve().parent
    bundle_path = root / "models" / "anomaly_detector_bundle.joblib"
    tuesday_path = root / "data" / "processed" / "tuesday_clean.csv"

    if not bundle_path.exists():
        raise FileNotFoundError(
            f"Missing trained bundle at {bundle_path}. Execute notebooks/02_preprocessing.ipynb first."
        )
    if not tuesday_path.exists():
        raise FileNotFoundError(
            f"Missing cleaned Tuesday dataset at {tuesday_path}. Execute notebooks/02_preprocessing.ipynb first."
        )

    bundle = joblib.load(bundle_path)
    df_tuesday = pd.read_csv(tuesday_path, low_memory=False)

    feature_cols = bundle["feature_cols"]
    X_tuesday = df_tuesday[feature_cols]
    y_true = (df_tuesday["Label"] != "BENIGN").astype(int).to_numpy()

    X_tuesday_gauss = bundle["quantile_transformer"].transform(X_tuesday)
    X_tuesday_iso = bundle["iso_scaler"].transform(np.log1p(X_tuesday))

    gaussian_model = bundle["gaussian_model"]
    scores = {
        "Multivariate Gaussian": -multivariate_normal.logpdf(
            X_tuesday_gauss,
            mean=gaussian_model.location_,
            cov=gaussian_model.covariance_,
        ),
        "GMM": -bundle["gmm_model"].score_samples(X_tuesday_gauss),
        "Isolation Forest": -bundle["iso_model"].score_samples(X_tuesday_iso),
    }

    thresholds = bundle["thresholds"]
    thr_map = {
        "Multivariate Gaussian": thresholds["gaussian"],
        "GMM": thresholds["gmm"],
        "Isolation Forest": thresholds["iso"],
    }

    rows = []
    for name, model_scores in scores.items():
        thr = thr_map[name]
        preds = (model_scores > thr).astype(int)
        rows.append(
            {
                "Model": name,
                "Threshold": thr,
                "Precision": precision_score(y_true, preds, zero_division=0),
                "Recall": recall_score(y_true, preds, zero_division=0),
                "F1": f1_score(y_true, preds, zero_division=0),
                "ROC-AUC": roc_auc_score(y_true, model_scores),
                "AP": average_precision_score(y_true, model_scores),
            }
        )

    return pd.DataFrame(rows)


if __name__ == "__main__":
    summary = evaluate_saved_models()
    print(summary.round(4).to_string(index=False))
