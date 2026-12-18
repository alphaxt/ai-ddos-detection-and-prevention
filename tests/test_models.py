"""Tests for ML training, detection engine, SHAP explainability, and evaluation."""

from src.classification.classifier import classify_flows
from src.collection.synthetic_generator import generate_synthetic_cicids2017
from src.config import FEATURE_COLUMNS
from src.detection.engine import DetectionEngine
from src.detection.trainers import (
    train_isolation_forest,
    train_random_forest,
    train_xgboost,
)
from src.evaluation.evaluator import evaluate_isolation_forest, evaluate_supervised_model
from src.explainability.shap_explainer import explain_single_prediction
from src.preprocessing.preprocessor import LeakFreePreprocessor


def test_training_inference_shap_and_evaluation() -> None:
    df = generate_synthetic_cicids2017(
        class_counts={
            "BENIGN": 120,
            "DoS": 40,
            "DDoS": 40,
            "PortScan": 40,
        },
        random_state=42,
    )
    prep = LeakFreePreprocessor(feature_columns=FEATURE_COLUMNS)
    splits = prep.fit_transform_split(df, test_size=0.25, random_state=42, use_smote=True)

    rf = train_random_forest(splits.X_train, splits.y_train, n_estimators=20, max_depth=8, n_jobs=1)
    xgb = train_xgboost(splits.X_train, splits.y_train, n_estimators=20, max_depth=4, n_jobs=1)
    benign_mask = splits.y_train == splits.benign_encoded_id
    iso = train_isolation_forest(splits.X_train[benign_mask], n_estimators=30, contamination=0.05, n_jobs=1)

    rf_res = evaluate_supervised_model(
        "random_forest",
        rf,
        splits.X_test,
        splits.y_test,
        splits.y_test_binary,
        splits.benign_encoded_id,
        splits.class_names,
    )
    xgb_res = evaluate_supervised_model(
        "xgboost",
        xgb,
        splits.X_test,
        splits.y_test,
        splits.y_test_binary,
        splits.benign_encoded_id,
        splits.class_names,
    )
    iso_res = evaluate_isolation_forest(iso, splits.X_test, splits.y_test_binary)

    assert rf_res["accuracy"] >= 0.70
    assert xgb_res["accuracy"] >= 0.70
    assert 0.0 <= iso_res["false_positive_rate"] <= 1.0

    engine = DetectionEngine(
        preprocessor=prep,
        models={"random_forest": rf, "xgboost": xgb, "isolation_forest": iso},
    )
    sample = df.iloc[:10]
    batch = engine.predict_batch(sample, model_name="xgboost")
    classified = classify_flows(sample, batch, confidence_threshold=0.55)
    assert len(classified) == 10
    assert batch.latency_ms_per_flow >= 0.0

    shap_top = explain_single_prediction(
        xgb,
        batch.scaled_features[0],
        int(batch.predicted_indices[0]),
        FEATURE_COLUMNS,
        top_k=4,
    )
    assert len(shap_top) == 4
    assert all("feature" in item and "shap_value" in item for item in shap_top)
