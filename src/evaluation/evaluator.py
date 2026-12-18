"""Performance metrics (Accuracy, Precision, Recall, F1, FPR, Latency) and plots."""

from pathlib import Path
import json
import time
from typing import Any, Dict, List
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)


def compute_binary_fpr(y_true_bin: np.ndarray, y_pred_bin: np.ndarray) -> float:
    """Compute False Positive Rate = FP / (FP + TN) for Benign (0) vs Attack (1)."""
    tn, fp, _, _ = confusion_matrix(y_true_bin, y_pred_bin, labels=[0, 1]).ravel()
    denom = fp + tn
    return float(fp / denom) if denom > 0 else 0.0


def evaluate_supervised_model(
    name: str,
    model: Any,
    X_test: np.ndarray,
    y_test: np.ndarray,
    y_test_binary: np.ndarray,
    benign_id: int,
    class_names: List[str],
) -> Dict[str, Any]:
    """Evaluate a multi-class supervised classifier and measure detection latency."""
    t0 = time.perf_counter()
    y_pred = model.predict(X_test)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    latency_per_flow = elapsed_ms / max(1, len(X_test))

    y_pred_bin = (y_pred != benign_id).astype(int)
    cm = confusion_matrix(y_test, y_pred, labels=list(range(len(class_names))))
    report = classification_report(
        y_test,
        y_pred,
        labels=list(range(len(class_names))),
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )

    return {
        "model": name,
        "task": "Multi-Class + Binary",
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "precision_weighted": round(float(precision_score(y_test, y_pred, average="weighted", zero_division=0)), 4),
        "recall_weighted": round(float(recall_score(y_test, y_pred, average="weighted", zero_division=0)), 4),
        "f1_weighted": round(float(f1_score(y_test, y_pred, average="weighted", zero_division=0)), 4),
        "false_positive_rate": round(compute_binary_fpr(y_test_binary, y_pred_bin), 4),
        "detection_latency_ms_per_flow": round(latency_per_flow, 5),
        "total_inference_ms": round(elapsed_ms, 3),
        "confusion_matrix": cm.tolist(),
        "labels": class_names,
        "classification_report": report,
    }


def evaluate_isolation_forest(
    model: Any,
    X_test: np.ndarray,
    y_test_binary: np.ndarray,
) -> Dict[str, Any]:
    """Evaluate unsupervised Isolation Forest on binary BENIGN (0) vs Attack (1)."""
    t0 = time.perf_counter()
    raw_preds = model.predict(X_test)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    latency_per_flow = elapsed_ms / max(1, len(X_test))

    y_pred_bin = (raw_preds == -1).astype(int)
    cm = confusion_matrix(y_test_binary, y_pred_bin, labels=[0, 1])

    return {
        "model": "isolation_forest",
        "task": "Binary Anomaly Detection",
        "accuracy": round(float(accuracy_score(y_test_binary, y_pred_bin)), 4),
        "precision_weighted": round(float(precision_score(y_test_binary, y_pred_bin, zero_division=0)), 4),
        "recall_weighted": round(float(recall_score(y_test_binary, y_pred_bin, zero_division=0)), 4),
        "f1_weighted": round(float(f1_score(y_test_binary, y_pred_bin, zero_division=0)), 4),
        "false_positive_rate": round(compute_binary_fpr(y_test_binary, y_pred_bin), 4),
        "detection_latency_ms_per_flow": round(latency_per_flow, 5),
        "total_inference_ms": round(elapsed_ms, 3),
        "confusion_matrix": cm.tolist(),
        "labels": ["BENIGN", "ANOMALY"],
    }


def _plot_confusion_matrix(cm: List[List[int]], labels: List[str], title: str, out_path: Path) -> None:
    """Save a readable heatmap for a confusion matrix."""
    fig, ax = plt.subplots(figsize=(max(6, len(labels) * 0.9), max(5, len(labels) * 0.75)))
    sns.heatmap(
        np.asarray(cm),
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=labels,
        yticklabels=labels,
        ax=ax,
    )
    ax.set_title(title)
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    plt.xticks(rotation=35, ha="right")
    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_model_comparison(comparison_df: pd.DataFrame, out_path: Path) -> None:
    """Save grouped bar chart comparing Accuracy, Precision, Recall, F1, and FPR."""
    metrics = ["accuracy", "precision_weighted", "recall_weighted", "f1_weighted", "false_positive_rate"]
    melted = comparison_df.melt(
        id_vars=["model"],
        value_vars=metrics,
        var_name="Metric",
        value_name="Score",
    )
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.barplot(data=melted, x="Metric", y="Score", hue="model", ax=ax)
    ax.set_ylim(0.0, 1.08)
    ax.set_title("Model Performance Comparison (Held-Out Test Set)")
    plt.xticks(rotation=20, ha="right")
    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_shap_importance(shap_rows: List[Dict[str, float | str]], out_path: Path, top_n: int = 12) -> None:
    """Save horizontal bar chart of global mean |SHAP| feature importance."""
    top = shap_rows[:top_n][::-1]
    features = [str(r["feature"]) for r in top]
    values = [float(r["mean_abs_shap"]) for r in top]
    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.barh(features, values, color="#2563eb")
    ax.set_xlabel("Mean |SHAP Value| (Impact on Model Output)")
    ax.set_title("Top Global Feature Importances (SHAP)")
    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def save_evaluation_reports(
    results: List[Dict[str, Any]],
    reports_dir: Path,
    global_shap: List[Dict[str, float | str]] | None = None,
) -> Path:
    """Write comparison CSV, JSON summary, confusion matrices, and comparison charts."""
    reports_dir.mkdir(parents=True, exist_ok=True)

    summary_rows = [
        {
            "model": r["model"],
            "task": r["task"],
            "accuracy": r["accuracy"],
            "precision_weighted": r["precision_weighted"],
            "recall_weighted": r["recall_weighted"],
            "f1_weighted": r["f1_weighted"],
            "false_positive_rate": r["false_positive_rate"],
            "detection_latency_ms_per_flow": r["detection_latency_ms_per_flow"],
        }
        for r in results
    ]
    comparison_df = pd.DataFrame(summary_rows)
    comparison_df.to_csv(reports_dir / "model_comparison.csv", index=False)

    payload = {"models": results, "global_shap_top": global_shap or []}
    summary_path = reports_dir / "evaluation_summary.json"
    summary_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    _plot_model_comparison(comparison_df, reports_dir / "model_comparison.png")
    for r in results:
        _plot_confusion_matrix(
            r["confusion_matrix"],
            r["labels"],
            f"Confusion Matrix — {r['model']}",
            reports_dir / f"confusion_matrix_{r['model']}.png",
        )
    if global_shap:
        _plot_shap_importance(global_shap, reports_dir / "shap_global_importance.png")

    return summary_path
