"""Trainers and persistence helpers for Random Forest, XGBoost, and Isolation Forest."""

from pathlib import Path
from typing import Any, Dict
import joblib
import numpy as np
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from xgboost import XGBClassifier


def train_random_forest(
    X_train: np.ndarray,
    y_train: np.ndarray,
    random_state: int = 42,
    n_estimators: int = 120,
    max_depth: int = 20,
    n_jobs: int = -1,
) -> RandomForestClassifier:
    """Train a multi-class Random Forest intrusion classifier."""
    model = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        random_state=random_state,
        n_jobs=n_jobs,
    )
    model.fit(X_train, y_train)
    return model


def train_xgboost(
    X_train: np.ndarray,
    y_train: np.ndarray,
    random_state: int = 42,
    n_estimators: int = 150,
    max_depth: int = 6,
    learning_rate: float = 0.1,
    n_jobs: int = -1,
) -> XGBClassifier:
    """Train a multi-class XGBoost intrusion classifier."""
    n_classes = int(len(np.unique(y_train)))
    objective = "multi:softprob" if n_classes > 2 else "binary:logistic"
    model = XGBClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        learning_rate=learning_rate,
        objective=objective,
        eval_metric="mlogloss" if n_classes > 2 else "logloss",
        random_state=random_state,
        n_jobs=n_jobs,
    )
    model.fit(X_train, y_train)
    return model


def train_isolation_forest(
    X_train_benign: np.ndarray,
    random_state: int = 42,
    n_estimators: int = 150,
    contamination: float = 0.05,
    n_jobs: int = -1,
) -> IsolationForest:
    """Train an unsupervised Isolation Forest anomaly detector on BENIGN traffic only."""
    if len(X_train_benign) == 0:
        raise ValueError("Cannot train IsolationForest without BENIGN training samples.")
    model = IsolationForest(
        n_estimators=n_estimators,
        contamination=contamination,
        random_state=random_state,
        n_jobs=n_jobs,
    )
    model.fit(X_train_benign)
    return model


def save_model_bundle(models: Dict[str, Any], models_dir: Path) -> Dict[str, Path]:
    """Save trained models to models_dir and return a mapping of saved file paths."""
    models_dir.mkdir(parents=True, exist_ok=True)
    saved: Dict[str, Path] = {}
    for name, model in models.items():
        target = models_dir / f"{name}.joblib"
        joblib.dump(model, target)
        saved[name] = target
    return saved


def load_model_bundle(models_dir: Path) -> Dict[str, Any]:
    """Load saved Random Forest, XGBoost, and Isolation Forest models from disk."""
    expected = ("random_forest", "xgboost", "isolation_forest")
    loaded: Dict[str, Any] = {}
    for name in expected:
        target = models_dir / f"{name}.joblib"
        if target.exists():
            loaded[name] = joblib.load(target)
    if not loaded:
        raise FileNotFoundError(f"No trained model files found in {models_dir}")
    return loaded
