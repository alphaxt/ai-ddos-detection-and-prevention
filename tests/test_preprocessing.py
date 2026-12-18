"""Tests for dataset label normalization, cleaning, and leak-free preprocessing."""

import numpy as np
import pandas as pd
import pytest

from src.collection.dataset_loader import normalize_attack_label
from src.collection.synthetic_generator import generate_synthetic_cicids2017
from src.config import FEATURE_COLUMNS
from src.preprocessing.preprocessor import LeakFreePreprocessor, clean_dataframe


def test_normalize_attack_label_variants() -> None:
    assert normalize_attack_label("BENIGN") == "BENIGN"
    assert normalize_attack_label("DoS Hulk") == "DoS"
    assert normalize_attack_label("Heartbleed") == "DoS"
    assert normalize_attack_label("DDoS") == "DDoS"
    assert normalize_attack_label("PortScan") == "PortScan"
    assert normalize_attack_label("FTP-Patator") == "Brute Force"
    assert normalize_attack_label("SSH-Patator") == "Brute Force"
    assert normalize_attack_label("Web Attack \x96 Brute Force") == "Web Attacks"
    assert normalize_attack_label("Web Attack - XSS") == "Web Attacks"
    assert normalize_attack_label("Bot") == "Botnet"
    assert normalize_attack_label("Infiltration") == "Infiltration"
    with pytest.raises(ValueError):
        normalize_attack_label("UNKNOWN_CLASS")


def test_clean_dataframe_removes_inf_nan_and_duplicates() -> None:
    df = generate_synthetic_cicids2017(
        class_counts={"BENIGN": 10, "DDoS": 10},
        random_state=7,
    )
    dirty = pd.concat([df, df.iloc[[0]]], ignore_index=True)
    dirty.loc[1, "Flow Bytes/s"] = np.inf
    dirty.loc[2, "Flow Packets/s"] = np.nan

    cleaned, stats = clean_dataframe(dirty, require_label=True)
    assert stats["inf_or_nan_rows_removed"] == 2
    assert stats["duplicates_removed"] == 1
    assert len(cleaned) == 18
    assert not np.isinf(cleaned[FEATURE_COLUMNS].to_numpy()).any()


def test_leak_free_preprocessor_keeps_test_set_untouched_by_smote() -> None:
    df = generate_synthetic_cicids2017(
        class_counts={"BENIGN": 80, "DDoS": 20, "PortScan": 20},
        random_state=11,
    )
    prep = LeakFreePreprocessor(feature_columns=FEATURE_COLUMNS)
    splits = prep.fit_transform_split(df, test_size=0.25, random_state=11, use_smote=True)

    # 25% of 120 rows = 30 held-out test samples; SMOTE must only resample training split.
    assert len(splits.X_test) == 30
    assert len(splits.y_test) == 30
    unique, counts = np.unique(splits.y_train, return_counts=True)
    assert len(unique) == 3
    assert len(set(counts)) == 1

    transformed = prep.transform_features(df.iloc[:5])
    assert transformed.shape == (5, len(FEATURE_COLUMNS))
