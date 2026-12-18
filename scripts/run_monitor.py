"""Run IDS/IPS detection, SHAP explanation, alert logging, and prevention on PCAP or live traffic."""

import argparse
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.alerts.alert_manager import AlertManager
from src.classification.classifier import classify_flows
from src.config import FEATURE_COLUMNS, get_paths, load_settings
from src.detection.engine import DetectionEngine
from src.explainability.shap_explainer import explain_single_prediction
from src.features.flow_extractor import extract_flows_from_packets
from src.monitoring.packet_sniffer import capture_live_packets, read_pcap_packets
from src.prevention.ips_engine import IPSEngine
from src.storage.database import DatabaseManager


def run_pipeline_on_packets(
    packets: list,
    model_name: str = "xgboost",
    lab_firewall_approved: bool = False,
) -> dict:
    """Process packets end-to-end: feature extraction -> ML -> SHAP -> alerts -> SQLite -> IPS."""
    settings = load_settings()
    paths = get_paths(settings)

    flows_df = extract_flows_from_packets(
        packets,
        flow_timeout_seconds=float(settings["monitoring"]["flow_timeout_seconds"]),
    )
    if flows_df.empty:
        return {"flows": 0, "malicious": 0, "alerts": 0, "blocks": 0}

    engine = DetectionEngine.from_artifacts(paths.models_dir)
    inference = engine.predict_batch(flows_df, model_name=model_name)
    classified = classify_flows(
        flows_df,
        inference,
        confidence_threshold=float(settings["alerts"]["confidence_threshold"]),
        benign_label=str(settings["dataset"]["binary_benign_label"]),
    )

    db = DatabaseManager(paths.database_path)
    alert_mgr = AlertManager(
        db=db,
        severity_map=settings["alerts"]["severity_map"],
        cooldown_seconds=int(settings["alerts"]["cooldown_seconds"]),
    )
    ips = IPSEngine(
        db=db,
        mode=str(settings["prevention"]["mode"]),
        auto_block_severities=settings["prevention"]["auto_block_severities"],
        block_duration_seconds=int(settings["prevention"]["block_duration_seconds"]),
        allowlist_ips=settings["prevention"]["allowlist_ips"],
        lab_firewall_approved=lab_firewall_approved,
    )

    db_events = []
    alerts_count = 0
    blocks_count = 0

    for i, item in enumerate(classified):
        db_events.append(
            {
                "timestamp": item.timestamp,
                "flow_id": item.flow_id,
                "src_ip": item.src_ip,
                "dst_ip": item.dst_ip,
                "dst_port": item.dst_port,
                "protocol": item.protocol,
                "predicted_category": item.final_category,
                "supervised_label": item.supervised_label,
                "confidence": item.confidence,
                "is_anomaly": int(item.is_anomaly),
                "anomaly_score": item.anomaly_score,
                "model_used": model_name,
                "latency_ms": round(inference.latency_ms_per_flow, 5),
            }
        )

        if item.is_malicious:
            shap_top = explain_single_prediction(
                engine.models[model_name],
                inference.scaled_features[i],
                int(inference.predicted_indices[i]),
                FEATURE_COLUMNS,
                top_k=5,
            )
            alert = alert_mgr.process_flow(item, shap_summary=shap_top)
            if alert is not None:
                alerts_count += 1
                decision = ips.handle_alert(alert)
                if decision.status == "ACTIVE":
                    blocks_count += 1

    db.log_detection_events(db_events)
    return {
        "flows": len(classified),
        "malicious": sum(1 for c in classified if c.is_malicious),
        "alerts": alerts_count,
        "blocks": blocks_count,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run IDS/IPS traffic monitor.")
    parser.add_argument("--pcap", type=str, default=None, help="Path to a .pcap file to analyze.")
    parser.add_argument("--live", action="store_true", help="Capture live authorized traffic.")
    parser.add_argument("--iface", type=str, default=None, help="Network interface for live capture.")
    parser.add_argument("--count", type=int, default=100, help="Max packets for live capture.")
    parser.add_argument("--timeout", type=int, default=10, help="Seconds before stopping live capture.")
    parser.add_argument("--model", choices=["xgboost", "random_forest"], default="xgboost")
    args = parser.parse_args()

    settings = load_settings()
    paths = get_paths(settings)
    cidrs = settings["monitoring"]["authorized_cidrs"]

    if args.live:
        packets = capture_live_packets(
            interface=args.iface,
            count=args.count,
            timeout=args.timeout,
            authorized_cidrs=cidrs,
        )
    else:
        pcap_path = Path(args.pcap) if args.pcap else (paths.pcaps_dir / "lab_sample.pcap")
        packets = read_pcap_packets(pcap_path, authorized_cidrs=cidrs)

    summary = run_pipeline_on_packets(packets, model_name=args.model)
    print("Monitoring run complete:", summary)


if __name__ == "__main__":
    main()
