"""Data cleaning, leak-free train/test splitting, scaling, encoding, and SMOTE."""

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import joblib
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, RobustScaler

from src.config import FEATURE_COLUMNS


@dataclass
class PreparedSplits:
    """Container holding leak-free train/test feature matrices and encoded targets."""

    X_train: np.ndarray
    X_test: np.ndarray
    y_train: np.ndarray
    y_test: np.ndarray
    y_train_binary: np.ndarray
    y_test_binary: np.ndarray
    feature_names: List[str]
    class_names: List[str]
    benign_encoded_id: int
    cleaning_stats: Dict[str, int]


def clean_dataframe(df: pd.DataFrame, require_label: bool = True) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """Strip column names, coerce numeric features, drop duplicates and +/-inf/NaN rows."""
    cleaned = df.copy()
    cleaned.columns = [str(c).strip() for c in cleaned.columns]

    initial_rows = len(cleaned)
    for col in FEATURE_COLUMNS:
        if col not in cleaned.columns:
            raise ValueError(f"Missing required feature column: {col}")
        cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce")

    cleaned.replace([np.inf, -np.inf], np.nan, inplace=True)

    # Drop rows where all features are NaN or target label is missing.
    if require_label:
        if "Label" not in cleaned.columns:
            raise ValueError("Expected 'Label' column in training dataset.")
        cleaned = cleaned.dropna(subset=["Label"])

    inf_or_nan_rows = int(cleaned[FEATURE_COLUMNS].isna().any(axis=1).sum())
    cleaned = cleaned.dropna(subset=FEATURE_COLUMNS)

    before_dedup = len(cleaned)
    cleaned = cleaned.drop_duplicates(subset=FEATURE_COLUMNS + (["Label"] if require_label else []))
    duplicates_removed = before_dedup - len(cleaned)

    stats = {
        "initial_rows": initial_rows,
        "inf_or_nan_rows_removed": inf_or_nan_rows,
        "duplicates_removed": duplicates_removed,
        "final_rows": len(cleaned),
    }
    return cleaned.reset_index(drop=True), stats


class LeakFreePreprocessor:
    """Fits imputation, scaling, and encoding strictly on the training split."""

    def __init__(self, feature_columns: Optional[List[str]] = None) -> None:
        self.feature_columns = list(feature_columns or FEATURE_COLUMNS)
        self.imputer = SimpleImputer(strategy="median")
        self.scaler = RobustScaler()
        self.label_encoder = LabelEncoder()
        self.is_fitted = False

    def fit_transform_split(
        self,
        df: pd.DataFrame,
        test_size: float = 0.2,
        random_state: int = 42,
        use_smote: bool = True,
        benign_label: str = "BENIGN",
    ) -> PreparedSplits:
        """Clean data, perform stratified split FIRST, then fit transforms on train only."""
        cleaned, stats = clean_dataframe(df, require_label=True)
        X = cleaned[self.feature_columns].to_numpy(dtype=np.float64)
        y_raw = cleaned["Label"].astype(str).to_numpy()

        X_train_raw, X_test_raw, y_train_raw, y_test_raw = train_test_split(
            X,
            y_raw,
            test_size=test_size,
            random_state=random_state,
            stratify=y_raw,
        )

        # Fit transforms strictly on training split to prevent data leakage.
        X_train_imp = self.imputer.fit_transform(X_train_raw)
        X_train_scaled = self.scaler.fit_transform(X_train_imp)

        X_test_imp = self.imputer.transform(X_test_raw)
        X_test_scaled = self.scaler.transform(X_test_imp)

        y_train_enc = self.label_encoder.fit_transform(y_train_raw)
        y_test_enc = self.label_encoder.transform(y_test_raw)

        if benign_label not in self.label_encoder.classes_:
            raise ValueError(f"Benign label {benign_label!r} not found in training labels.")
        benign_id = int(self.label_encoder.transform([benign_label])[0])

        if use_smote:
            unique_counts = np.bincount(y_train_enc)
            min_count = int(unique_counts[unique_counts > 0].min())
            if min_count >= 2:
                k_neighbors = min(5, min_count - 1)
                smote = SMOTE(random_state=random_state, k_neighbors=k_neighbors)
                X_train_scaled, y_train_enc = smote.fit_resample(X_train_scaled, y_train_enc)

        self.is_fitted = True

        y_train_bin = (y_train_enc != benign_id).astype(int)
        y_test_bin = (y_test_enc != benign_id).astype(int)

        return PreparedSplits(
            X_train=X_train_scaled,
            X_test=X_test_scaled,
            y_train=y_train_enc,
            y_test=y_test_enc,
            y_train_binary=y_train_bin,
            y_test_binary=y_test_bin,
            feature_names=self.feature_columns,
            class_names=list(self.label_encoder.classes_),
            benign_encoded_id=benign_id,
            cleaning_stats=stats,
        )

    def transform_features(self, df: pd.DataFrame) -> np.ndarray:
        """Transform inference/monitoring feature DataFrame using fitted imputer & scaler."""
        if not self.is_fitted:
            raise RuntimeError("Preprocessor must be fitted before calling transform_features().")
        frame = df.copy()
        frame.columns = [str(c).strip() for c in frame.columns]
        X = frame[self.feature_columns].apply(pd.to_numeric, errors="coerce")
        X.replace([np.inf, -np.inf], np.nan, inplace=True)
        X_imp = self.imputer.transform(X.to_numpy(dtype=np.float64))
        return self.scaler.transform(X_imp)

    def save(self, path: Path) -> Path:
        """Persist fitted preprocessor state to disk."""
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)
        return path

    @classmethod
    def load(cls, path: Path) -> "LeakFreePreprocessor":
        """Load a previously saved LeakFreePreprocessor instance."""
        return joblib.load(path)
