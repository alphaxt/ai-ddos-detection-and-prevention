"""Unified detection engine integrating preprocessing, supervised models, and anomaly checks."""

from dataclasses import dataclass
from pathlib import Path
import time
from typing import Any, Dict, List, Optional
import numpy as np
import pandas as pd

from src.detection.trainers import load_model_bundle
from src.preprocessing.preprocessor import LeakFreePreprocessor


@dataclass
class InferenceBatchResult:
    """Predictions, probabilities, anomaly flags, and latency measurements for a batch."""

    scaled_features: np.ndarray
    predicted_labels: List[str]
    predicted_indices: np.ndarray
    confidences: np.ndarray
    anomaly_flags: np.ndarray
    anomaly_scores: np.ndarray
    total_latency_ms: float
    latency_ms_per_flow: float


class DetectionEngine:
    """Loads persisted preprocessor and ML models to score network flows."""

    def __init__(
        self,
        preprocessor: LeakFreePreprocessor,
        models: Dict[str, Any],
    ) -> None:
        self.preprocessor = preprocessor
        self.models = models

    @classmethod
    def from_artifacts(cls, models_dir: Path) -> "DetectionEngine":
        """Load preprocessor and trained models from models_dir."""
        prep_path = models_dir / "preprocessor.joblib"
        if not prep_path.exists():
            raise FileNotFoundError(f"Preprocessor artifact not found: {prep_path}")
        preprocessor = LeakFreePreprocessor.load(prep_path)
        models = load_model_bundle(models_dir)
        return cls(preprocessor=preprocessor, models=models)

    def available_models(self) -> List[str]:
        """Return supervised model names loaded in the engine."""
        return [m for m in ("xgboost", "random_forest") if m in self.models]

    def predict_batch(
        self,
        df: pd.DataFrame,
        model_name: str = "xgboost",
    ) -> InferenceBatchResult:
        """Transform features and run supervised + Isolation Forest detection with timing."""
        if model_name not in self.models:
            raise ValueError(
                f"Model {model_name!r} is not loaded. Available: {list(self.models.keys())}"
            )
        if df.empty:
            return InferenceBatchResult(
                scaled_features=np.empty((0, len(self.preprocessor.feature_columns))),
                predicted_labels=[],
                predicted_indices=np.empty(0, dtype=int),
                confidences=np.empty(0, dtype=float),
                anomaly_flags=np.empty(0, dtype=bool),
                anomaly_scores=np.empty(0, dtype=float),
                total_latency_ms=0.0,
                latency_ms_per_flow=0.0,
            )

        X_scaled = self.preprocessor.transform_features(df)
        clf = self.models[model_name]

        t0 = time.perf_counter()
        probs = clf.predict_proba(X_scaled)
        pred_indices = np.argmax(probs, axis=1)
        confidences = np.max(probs, axis=1)

        if "isolation_forest" in self.models:
            iso = self.models["isolation_forest"]
            iso_preds = iso.predict(X_scaled)
            anomaly_flags = iso_preds == -1
            anomaly_scores = -iso.decision_function(X_scaled)
        else:
            anomaly_flags = np.zeros(len(X_scaled), dtype=bool)
            anomaly_scores = np.zeros(len(X_scaled), dtype=float)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        labels = list(self.preprocessor.label_encoder.inverse_transform(pred_indices))
        per_flow = elapsed_ms / max(1, len(X_scaled))

        return InferenceBatchResult(
            scaled_features=X_scaled,
            predicted_labels=labels,
            predicted_indices=pred_indices,
            confidences=confidences,
            anomaly_flags=anomaly_flags,
            anomaly_scores=anomaly_scores,
            total_latency_ms=elapsed_ms,
            latency_ms_per_flow=per_flow,
        )
