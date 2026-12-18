"""Interactive Streamlit Security Monitoring Dashboard for AI IDS/IPS."""

import json
from pathlib import Path
import sys

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.run_monitor import run_pipeline_on_packets
from src.collection.synthetic_generator import generate_sample_pcap
from src.config import get_paths, load_settings
from src.monitoring.packet_sniffer import read_pcap_packets
from src.prevention.ips_engine import IPSEngine
from src.storage.database import DatabaseManager

st.set_page_config(
    page_title="AI Network IDS/IPS Dashboard",
    page_icon="🛡️",
    layout="wide",
)

settings = load_settings()
paths = get_paths(settings)
db = DatabaseManager(paths.database_path)
ips = IPSEngine(
    db=db,
    mode=str(settings["prevention"]["mode"]),
    auto_block_severities=settings["prevention"]["auto_block_severities"],
    block_duration_seconds=int(settings["prevention"]["block_duration_seconds"]),
    allowlist_ips=settings["prevention"]["allowlist_ips"],
)

st.title("AI-Based Network Intrusion Detection & Prevention System (IDS/IPS)")
st.caption(
    f"Mode: **{settings['prevention']['mode'].upper()}** | "
    f"Authorized CIDRs: `{', '.join(settings['monitoring']['authorized_cidrs'])}`"
)

kpis = db.get_summary_counts()
col1, col2, col3, col4 = st.columns(4)
col1.metric("Total Flows Analyzed", kpis["total_flows"])
col2.metric("Malicious / Anomalous Flows", kpis["malicious_flows"])
col3.metric("Open Security Alerts", kpis["open_alerts"])
col4.metric("Active Prevention Blocks", kpis["active_blocks"])

tab_monitor, tab_alerts, tab_ips, tab_eval = st.tabs(
    [
        "Traffic Monitoring & Replay",
        "Alerts & SHAP Explainability",
        "Intrusion Prevention & Allowlist",
        "Model Comparison & Reports",
    ]
)

with tab_monitor:
    st.subheader("Authorized PCAP / Lab Traffic Replay")
    model_choice = st.selectbox("Detection Model", ["xgboost", "random_forest"], index=0)
    sample_pcap = paths.pcaps_dir / "lab_sample.pcap"

    c_btn1, c_btn2 = st.columns([1, 2])
    with c_btn1:
        if st.button("Run Detection on Lab Sample PCAP", type="primary"):
            if not sample_pcap.exists():
                generate_sample_pcap(sample_pcap, random_state=int(settings["project"]["random_state"]))
            pkts = read_pcap_packets(sample_pcap, authorized_cidrs=settings["monitoring"]["authorized_cidrs"])
            summary = run_pipeline_on_packets(pkts, model_name=model_choice)
            st.success(
                f"Processed {summary['flows']} flows | Malicious: {summary['malicious']} | "
                f"Alerts: {summary['alerts']} | Blocks: {summary['blocks']}"
            )
            st.rerun()

    uploaded = st.file_uploader("Or upload an authorized .pcap file", type=["pcap", "pcapng"])
    if uploaded is not None and st.button("Analyze Uploaded PCAP"):
        tmp_pcap = paths.pcaps_dir / f"uploaded_{uploaded.name}"
        tmp_pcap.write_bytes(uploaded.getvalue())
        pkts = read_pcap_packets(tmp_pcap, authorized_cidrs=settings["monitoring"]["authorized_cidrs"])
        summary = run_pipeline_on_packets(pkts, model_name=model_choice)
        st.success(f"Analyzed {uploaded.name}: {summary}")
        st.rerun()

    events_df = db.fetch_table_df("detection_events", limit=200)
    if events_df.empty:
        st.info("No flow detection events recorded yet. Run detection on a PCAP above.")
    else:
        st.markdown("#### Attack Category Breakdown")
        st.bar_chart(events_df["predicted_category"].value_counts())
        st.markdown("#### Recent Flow Events")
        st.dataframe(events_df, use_container_width=True)

with tab_alerts:
    st.subheader("Security Alerts & Explainable AI (SHAP)")
    alerts_df = db.fetch_table_df("alerts", limit=200)
    if alerts_df.empty:
        st.info("No security alerts generated yet.")
    else:
        sev_filter = st.multiselect(
            "Filter by Severity",
            options=sorted(alerts_df["severity"].unique().tolist()),
            default=sorted(alerts_df["severity"].unique().tolist()),
        )
        filtered = alerts_df[alerts_df["severity"].isin(sev_filter)]
        st.dataframe(
            filtered[["id", "timestamp", "src_ip", "dst_ip", "dst_port", "category", "severity", "confidence", "status"]],
            use_container_width=True,
        )

        selected_id = st.selectbox("Inspect Alert SHAP Explanation (Alert ID)", filtered["id"].tolist())
        row = filtered[filtered["id"] == selected_id].iloc[0]
        shap_items = json.loads(row["shap_summary_json"] or "[]")
        if shap_items:
            st.markdown(f"**Top SHAP Feature Drivers for Alert #{selected_id} ({row['category']} from {row['src_ip']}):**")
            shap_df = pd.DataFrame(shap_items)
            st.dataframe(shap_df, use_container_width=True)
            st.bar_chart(shap_df.set_index("feature")["abs_impact"])

        a_col1, a_col2 = st.columns(2)
        if a_col1.button("Acknowledge Selected Alert"):
            db.update_alert_status(int(selected_id), "ACKNOWLEDGED")
            st.rerun()
        if a_col2.button("Resolve Selected Alert"):
            db.update_alert_status(int(selected_id), "RESOLVED")
            st.rerun()

with tab_ips:
    st.subheader("Controlled Intrusion Prevention Engine")
    actions_df = db.fetch_table_df("prevention_actions", limit=200)
    if actions_df.empty:
        st.info("No prevention actions recorded yet.")
    else:
        st.dataframe(actions_df, use_container_width=True)
        active_ips = sorted(actions_df[actions_df["status"] == "ACTIVE"]["src_ip"].unique().tolist())
        if active_ips:
            revoke_ip = st.selectbox("Revoke Active Block for IP", active_ips)
            if st.button("Unblock Selected IP"):
                ips.unblock_ip(revoke_ip)
                st.success(f"Revoked block for {revoke_ip}")
                st.rerun()

    st.markdown("#### Protected Allowlist IPs")
    allow_df = db.fetch_table_df("allowlist", limit=200)
    st.dataframe(allow_df, use_container_width=True)
    with st.form("add_allowlist_form"):
        new_ip = st.text_input("Add IP to Allowlist (e.g. 192.168.1.50)")
        note = st.text_input("Note", value="Lab workstation")
        if st.form_submit_button("Add Allowlist Entry") and new_ip.strip():
            db.add_allowlist_ip(new_ip.strip(), note=note.strip() or "Dashboard entry")
            st.rerun()

with tab_eval:
    st.subheader("Model Performance Comparison & Academic Evaluation")
    comp_csv = paths.reports_dir / "model_comparison.csv"
    if not comp_csv.exists():
        st.warning("Evaluation reports not found. Run `python scripts/train_and_evaluate.py` first.")
    else:
        comp_df = pd.read_csv(comp_csv)
        st.dataframe(comp_df, use_container_width=True)

        for img_name, caption in (
            ("model_comparison.png", "Model Performance Comparison"),
            ("shap_global_importance.png", "Global SHAP Feature Importance (XGBoost)"),
            ("confusion_matrix_xgboost.png", "Confusion Matrix — XGBoost"),
            ("confusion_matrix_random_forest.png", "Confusion Matrix — Random Forest"),
            ("confusion_matrix_isolation_forest.png", "Confusion Matrix — Isolation Forest"),
        ):
            img_path = paths.reports_dir / img_name
            if img_path.exists():
                st.image(str(img_path), caption=caption, use_container_width=True)
