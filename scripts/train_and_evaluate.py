"""Train Random Forest, XGBoost, and Isolation Forest and export evaluation reports."""

import argparse
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.collection.dataset_loader import load_dataset, summarize_labels
from src.collection.synthetic_generator import generate_synthetic_cicids2017
from src.config import FEATURE_COLUMNS, get_paths, load_settings
from src.detection.trainers import (
    save_model_bundle,
    train_isolation_forest,
    train_random_forest,
    train_xgboost,
)
from src.evaluation.evaluator import (
    evaluate_isolation_forest,
    evaluate_supervised_model,
    save_evaluation_reports,
)
from src.explainability.shap_explainer import compute_global_shap_importance
from src.preprocessing.preprocessor import LeakFreePreprocessor


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate IDS/IPS ML models.")
    parser.add_argument(
        "--source",
        choices=["auto", "raw", "synthetic"],
        default="auto",
        help="Dataset source ('raw' for CIC-IDS2017 CSVs, 'synthetic', or 'auto').",
    )
    args = parser.parse_args()

    settings = load_settings()
    paths = get_paths(settings)
    seed = int(settings["project"]["random_state"])
    ds_cfg = settings["dataset"]

    if args.source in ("auto", "synthetic") and not any(paths.raw_data_dir.glob("*.csv")):
        syn_csv = paths.synthetic_data_dir / "synthetic_cicids2017.csv"
        if not syn_csv.exists():
            generate_synthetic_cicids2017(output_path=syn_csv, random_state=seed)

    df, used_source = load_dataset(
        raw_dir=paths.raw_data_dir,
        synthetic_dir=paths.synthetic_data_dir,
        source=args.source,
        max_samples_per_class=ds_cfg.get("max_samples_per_class"),
        random_state=seed,
    )
    print(f"Loaded dataset from '{used_source}': {len(df)} total rows")
    print("Class distribution:", summarize_labels(df))

    preprocessor = LeakFreePreprocessor(feature_columns=FEATURE_COLUMNS)
    splits = preprocessor.fit_transform_split(
        df=df,
        test_size=float(ds_cfg["test_size"]),
        random_state=seed,
        use_smote=bool(ds_cfg["use_smote"]),
        benign_label=str(ds_cfg["binary_benign_label"]),
    )
    print("Cleaning stats:", splits.cleaning_stats)
    print(f"Train shape (after leak-free split & SMOTE): {splits.X_train.shape}")
    print(f"Test shape (held-out): {splits.X_test.shape}")

    rf_cfg = settings["models"]["random_forest"]
    xgb_cfg = settings["models"]["xgboost"]
    iso_cfg = settings["models"]["isolation_forest"]

    rf_model = train_random_forest(splits.X_train, splits.y_train, random_state=seed, **rf_cfg)
    xgb_model = train_xgboost(splits.X_train, splits.y_train, random_state=seed, **xgb_cfg)

    benign_mask = splits.y_train == splits.benign_encoded_id
    iso_model = train_isolation_forest(
        splits.X_train[benign_mask],
        random_state=seed,
        n_estimators=int(iso_cfg["n_estimators"]),
        contamination=0.05,
        n_jobs=int(iso_cfg["n_jobs"]),
    )

    preprocessor.save(paths.models_dir / "preprocessor.joblib")
    save_model_bundle(
        {
            "random_forest": rf_model,
            "xgboost": xgb_model,
            "isolation_forest": iso_model,
        },
        paths.models_dir,
    )

    rf_metrics = evaluate_supervised_model(
        "random_forest",
        rf_model,
        splits.X_test,
        splits.y_test,
        splits.y_test_binary,
        splits.benign_encoded_id,
        splits.class_names,
    )
    xgb_metrics = evaluate_supervised_model(
        "xgboost",
        xgb_model,
        splits.X_test,
        splits.y_test,
        splits.y_test_binary,
        splits.benign_encoded_id,
        splits.class_names,
    )
    iso_metrics = evaluate_isolation_forest(iso_model, splits.X_test, splits.y_test_binary)

    global_shap = compute_global_shap_importance(
        xgb_model,
        splits.X_test,
        splits.feature_names,
        max_samples=150,
        random_state=seed,
    )

    summary_path = save_evaluation_reports(
        [rf_metrics, xgb_metrics, iso_metrics],
        paths.reports_dir,
        global_shap=global_shap,
    )
    print(f"Saved models to {paths.models_dir} and evaluation summary to {summary_path}")
    for m in (rf_metrics, xgb_metrics, iso_metrics):
        print(
            f"[{m['model']}] Acc={m['accuracy']:.4f} Prec={m['precision_weighted']:.4f} "
            f"Rec={m['recall_weighted']:.4f} F1={m['f1_weighted']:.4f} "
            f"FPR={m['false_positive_rate']:.4f} Latency={m['detection_latency_ms_per_flow']:.5f} ms/flow"
        )


if __name__ == "__main__":
    main()
