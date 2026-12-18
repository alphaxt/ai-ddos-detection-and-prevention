# Academic Documentation & Presentation Outline

## 1. System Overview
- **Title:** AI-Based Network Intrusion Detection and Prevention System (IDS/IPS) Using Machine Learning
- **Supported Attack Categories:** `BENIGN`, `DoS`, `DDoS`, `PortScan`, `Brute Force`, `Web Attacks`, `Botnet`, `Infiltration` (+ unsupervised `Anomaly` flag for zero-day deviations).

## 2. Module-by-Module Architecture
1. **Network Traffic Monitoring** (`src/monitoring/packet_sniffer.py`) — Scapy live capture & PCAP reader scoped to `authorized_cidrs`.
2. **Network Data Collection** (`src/collection/dataset_loader.py`, `src/collection/synthetic_generator.py`) — CIC-IDS2017 CSV ingestion, label normalization, and synthetic/PCAP lab generator.
3. **Feature Extraction** (`src/features/flow_extractor.py`) — Bidirectional packet-to-flow aggregation aligned to 32 CIC-IDS2017 `FEATURE_COLUMNS`.
4. **Data Preprocessing** (`src/preprocessing/preprocessor.py`) — Numeric coercion, `±inf`/`NaN`/duplicate removal, and leak-free stratified split prior to `SimpleImputer`, `RobustScaler`, `LabelEncoder`, and `SMOTE`.
5. **ML Detection Engine** (`src/detection/trainers.py`, `src/detection/engine.py`) — Random Forest, XGBoost, and Isolation Forest training, persistence, and timed batch inference.
6. **Attack Classification** (`src/classification/classifier.py`) — Hybrid supervised confidence + unsupervised anomaly categorization.
7. **Explainable AI** (`src/explainability/shap_explainer.py`) — Global and per-alert SHAP `TreeExplainer` attributions.
8. **Alert Management** (`src/alerts/alert_manager.py`) — Severity mapping (`CRITICAL`, `HIGH`, `MEDIUM`) and per-(source, category) cooldown deduplication.
9. **Intrusion Prevention Engine** (`src/prevention/ips_engine.py`) — Allowlist-protected `simulation` mode (default) and gated `lab_firewall` mode.
10. **Database & Event Logging** (`src/storage/database.py`) — SQLite persistence for `detection_events`, `alerts`, `prevention_actions`, and `allowlist`.
11. **Security Dashboard & Reporting** (`dashboard/app.py`, `src/evaluation/evaluator.py`) — Interactive Streamlit UI, metric comparison, confusion matrices, and SHAP plots.

## 3. Reproducible Experimental Results (CIC-IDS2017)
- **Dataset Loaded:** `78,017` sampled rows across all 8 canonical classes (`BENIGN`: 15,000, `DoS`: 15,000, `DDoS`: 15,000, `PortScan`: 15,000, `Brute Force`: 13,835, `Web Attacks`: 2,180, `Botnet`: 1,966, `Infiltration`: 36).
- **Cleaning:** Removed `67` `inf`/`NaN` rows and `9,571` duplicates → `68,379` clean rows.
- **Leak-Free Split:** `95,984` training rows (after SMOTE on training split only) and `13,676` held-out test rows.

| Model | Task | Accuracy | Precision (Weighted) | Recall (Weighted) | F1-Score (Weighted) | False Positive Rate | Detection Latency (ms/flow) |
|---|---|---:|---:|---:|---:|---:|---:|
| **XGBoost** | Multi-Class + Binary | `0.9936` | `0.9938` | `0.9936` | `0.9936` | `0.0203` | `0.00676` |
| **Random Forest** | Multi-Class + Binary | `0.9920` | `0.9923` | `0.9920` | `0.9920` | `0.0247` | `0.00730` |
| **Isolation Forest** | Binary Anomaly (`BENIGN` baseline) | `0.3715` | `0.9393` | `0.2121` | `0.3460` | `0.0498` | `0.01581` |

*Key Observation:* Supervised ensemble models (**XGBoost** and **Random Forest**) achieve >99.2% F1-score with sub-millisecond per-flow latency, whereas unsupervised **Isolation Forest** (trained solely on `BENIGN` flows) achieves high precision (`0.9393`) with a `4.98%` false positive rate as a zero-day anomaly baseline.

## 4. Testing Procedures
1. Run `pytest -v` to verify preprocessing leakage guards, flow extraction, ML model training/inference/SHAP, alert cooldowns, SQLite persistence, and IPS allowlist protections.
2. Run `python scripts/train_and_evaluate.py --source raw` and inspect `reports/model_comparison.csv`, `reports/evaluation_summary.json`, confusion matrices, and `reports/shap_global_importance.png`.
3. Run `python scripts/run_monitor.py --pcap data/pcaps/lab_sample.pcap` and inspect recorded detections, alerts, SHAP explanations, and simulated blocks in `dashboard/app.py`.

## 5. Presentation Slide Outline (10 Slides)
1. **Title & Objectives** — Problem statement, limitations of signature-only IDS, project goals.
2. **System Architecture** — 9-stage pipeline from traffic capture to Streamlit dashboard.
3. **Dataset & Feature Engineering** — CIC-IDS2017 categories, 32 flow features, Scapy/CICFlowMeter alignment.
4. **Data Preprocessing & Leakage Prevention** — Cleaning pipeline, stratified split before scaling & SMOTE.
5. **Machine Learning Models** — Random Forest, XGBoost, and Isolation Forest (unsupervised baseline).
6. **Experimental Evaluation** — Accuracy, Precision, Recall, F1-score, FPR, Confusion Matrices, Detection Latency (`reports/model_comparison.csv`).
7. **Explainable AI (SHAP)** — Global feature importance and per-alert transparency.
8. **Alert Management & Controlled IPS** — Severity mapping, cooldown deduplication, allowlist & simulation vs. gated lab blocking.
9. **Live Demo / Dashboard Walkthrough** — PCAP replay, alert triage, SHAP inspection, SQLite audit log.
10. **Limitations, Ethics & Future Work** — Dataset bias, encrypted payloads, authorized testing scope, deep/federated learning.
