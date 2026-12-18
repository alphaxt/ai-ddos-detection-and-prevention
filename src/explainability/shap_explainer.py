"""SHAP TreeExplainer wrappers for per-alert and global feature attribution."""

from typing import Any, Dict, List
import numpy as np
import shap


def _extract_class_shap_vector(
    shap_values: Any, sample_idx: int, class_idx: int
) -> np.ndarray:
    """Normalize SHAP output across binary, multi-class list, and 3D ndarray formats."""
    if isinstance(shap_values, list):
        arr = np.asarray(shap_values[class_idx], dtype=np.float64)
        return arr[sample_idx]

    arr = np.asarray(shap_values, dtype=np.float64)
    if arr.ndim == 3:
        return arr[sample_idx, :, class_idx]
    if arr.ndim == 2:
        return arr[sample_idx]
    raise ValueError(f"Unsupported SHAP array shape: {arr.shape}")


def explain_single_prediction(
    model: Any,
    X_row_scaled: np.ndarray,
    predicted_class_idx: int,
    feature_names: List[str],
    top_k: int = 6,
) -> List[Dict[str, float | str]]:
    """Return the top_k most influential features for one classified network flow."""
    row_2d = np.atleast_2d(X_row_scaled)
    explainer = shap.TreeExplainer(model)
    raw_shap = explainer.shap_values(row_2d)

    vec = _extract_class_shap_vector(raw_shap, sample_idx=0, class_idx=predicted_class_idx)
    order = np.argsort(np.abs(vec))[::-1][:top_k]

    return [
        {
            "feature": feature_names[idx],
            "shap_value": round(float(vec[idx]), 5),
            "abs_impact": round(float(abs(vec[idx])), 5),
        }
        for idx in order
    ]


def compute_global_shap_importance(
    model: Any,
    X_sample: np.ndarray,
    feature_names: List[str],
    max_samples: int = 150,
    random_state: int = 42,
) -> List[Dict[str, float | str]]:
    """Compute mean absolute SHAP importance across a reproducible sample of flows."""
    if len(X_sample) > max_samples:
        rng = np.random.default_rng(random_state)
        indices = rng.choice(len(X_sample), size=max_samples, replace=False)
        subset = X_sample[indices]
    else:
        subset = X_sample

    explainer = shap.TreeExplainer(model)
    raw_shap = explainer.shap_values(subset)

    if isinstance(raw_shap, list):
        # Average |SHAP| over classes and samples -> shape (n_features,)
        stacked = np.stack([np.abs(np.asarray(cls_arr, dtype=np.float64)) for cls_arr in raw_shap], axis=0)
        mean_abs = stacked.mean(axis=(0, 1))
    else:
        arr = np.abs(np.asarray(raw_shap, dtype=np.float64))
        if arr.ndim == 3:
            mean_abs = arr.mean(axis=(0, 2))
        elif arr.ndim == 2:
            mean_abs = arr.mean(axis=0)
        else:
            raise ValueError(f"Unsupported SHAP array shape: {arr.shape}")

    order = np.argsort(mean_abs)[::-1]
    return [
        {"feature": feature_names[idx], "mean_abs_shap": round(float(mean_abs[idx]), 6)}
        for idx in order
    ]
