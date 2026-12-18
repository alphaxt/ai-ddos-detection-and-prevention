# AI-Based Network Intrusion Detection and Prevention System (IDS/IPS)

An academic Information Security course project implementing an end-to-end Machine Learning IDS/IPS using **Random Forest**, **XGBoost**, **Isolation Forest**, **SHAP** explainability, **Scapy** traffic/PCAP analysis, **SQLite** event logging, controlled **IPS** defensive mechanisms, and a **Streamlit** dashboard.

> **Authorized Lab Use Only:** All monitoring, PCAP replay, and prevention features are designed strictly for educational use in isolated, authorized laboratory environments. Prevention defaults to `simulation` mode.

## Project Structure

- `config/settings.yaml` — Paths, authorized lab CIDRs, model hyperparameters, alert thresholds, and IPS allowlist/mode.
- `src/collection/` — CIC-IDS2017 CSV loader (`dataset_loader.py`) and CIC-IDS2017-schema synthetic/PCAP generator (`synthetic_generator.py`).
- `src/monitoring/` — Authorized Scapy live capture and PCAP reader (`packet_sniffer.py`).
- `src/features/` — Bidirectional packet-to-flow 32-feature extractor (`flow_extractor.py`).
- `src/preprocessing/` — Data cleaning (`inf`/`NaN`/duplicate removal) and leak-free train/test splitting + `RobustScaler` + `SMOTE` (`preprocessor.py`).
- `src/detection/` — Model trainers (`trainers.py`) and timed inference engine (`engine.py`).
- `src/classification/` — Hybrid supervised + anomaly attack categorization (`classifier.py`).
- `src/explainability/` — Global and per-alert SHAP `TreeExplainer` attributions (`shap_explainer.py`).
- `src/alerts/` — Severity scoring and cooldown deduplication (`alert_manager.py`).
- `src/prevention/` — Allowlist-protected simulated and gated lab IPS (`ips_engine.py`).
- `src/storage/` — SQLite persistence for flows, alerts, prevention actions, and allowlist (`database.py`).
- `src/evaluation/` — Accuracy, Precision, Recall, F1, False Positive Rate, detection latency, confusion matrices, and plots (`evaluator.py`).
- `dashboard/app.py` — Interactive Streamlit monitoring and triage dashboard.
- `scripts/` — CLI scripts for sample generation, model training/evaluation, and traffic monitoring.
- `tests/` — Automated `pytest` verification suite.

## Setup & Installation

```powershell
cd k:\information_security_project
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### Dataset Options
1. **Real CIC-IDS2017 Dataset (Recommended):** Download all 8 `MachineLearningCVE` CSV files automatically into `data\raw\`:
   ```powershell
   python scripts\download_cicids2017.py
   ```
   *(Or manually place the 8 `*.pcap_ISCX.csv` files from https://www.unb.ca/cic/datasets/ids-2017.html inside `data\raw\`.)*
2. **Synthetic / Lab Sample Mode:** Generate a CIC-IDS2017-schema dataset and sample PCAP:
   ```powershell
   python scripts\generate_sample_data.py
   ```

## Running the Project

1. **Train & Evaluate Models (Random Forest, XGBoost, Isolation Forest + SHAP):**
   ```powershell
   python scripts\train_and_evaluate.py
   ```
   Outputs trained models to `models/` and metrics/charts to `reports/`.

2. **Run Traffic Monitoring on Sample PCAP (or Authorized Live Interface):**
   ```powershell
   python scripts\run_monitor.py --pcap data\pcaps\lab_sample.pcap --model xgboost
   ```
   *(Optional live lab capture with Administrator privileges & Npcap:)*
   ```powershell
   python scripts\run_monitor.py --live --count 100 --timeout 10
   ```

3. **Launch Interactive Streamlit Dashboard:**
   ```powershell
   streamlit run dashboard\app.py
   ```

4. **Run Automated Tests:**
   ```powershell
   pytest -v
   ```
