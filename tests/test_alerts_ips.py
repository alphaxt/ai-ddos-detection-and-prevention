"""Tests for SQLite logging, alert cooldown deduplication, and safe IPS controls."""

from pathlib import Path

from src.alerts.alert_manager import AlertManager
from src.classification.classifier import ClassifiedFlow
from src.prevention.ips_engine import IPSEngine
from src.storage.database import DatabaseManager


def _make_flow(src_ip: str, category: str = "DDoS", malicious: bool = True) -> ClassifiedFlow:
    return ClassifiedFlow(
        flow_id="f-1",
        src_ip=src_ip,
        dst_ip="192.168.1.200",
        dst_port=80,
        protocol=6,
        timestamp="2026-01-15T09:00:00+00:00",
        supervised_label=category,
        final_category=category,
        is_malicious=malicious,
        is_anomaly=malicious,
        confidence=0.95,
        anomaly_score=0.25,
    )


def test_alert_cooldown_and_ips_allowlist_safety(tmp_path: Path) -> None:
    db = DatabaseManager(tmp_path / "test_ids.db")
    alert_mgr = AlertManager(db=db, cooldown_seconds=30)
    ips = IPSEngine(
        db=db,
        mode="simulation",
        auto_block_severities=("CRITICAL", "HIGH"),
        block_duration_seconds=300,
        allowlist_ips=("127.0.0.1", "192.168.1.1"),
    )

    # First DDoS alert from attacker IP succeeds; second within cooldown is deduplicated.
    first = alert_mgr.process_flow(_make_flow("10.0.2.99", "DDoS"), now_epoch=1000.0)
    second = alert_mgr.process_flow(_make_flow("10.0.2.99", "DDoS"), now_epoch=1005.0)
    assert first is not None
    assert second is None

    decision = ips.handle_alert(first)
    assert decision.action_taken == "SIMULATED_BLOCK"
    assert decision.status == "ACTIVE"

    # Allowlisted/loopback IP must never be blocked.
    loopback_alert = alert_mgr.process_flow(_make_flow("127.0.0.1", "DDoS"), now_epoch=1010.0)
    assert loopback_alert is not None
    loopback_decision = ips.handle_alert(loopback_alert)
    assert loopback_decision.action_taken == "ALLOWLIST_PROTECTED"
    assert loopback_decision.status == "SKIPPED"

    # Revoking active block marks it REVOKED in SQLite.
    ips.unblock_ip("10.0.2.99")
    counts = db.get_summary_counts()
    assert counts["active_blocks"] == 0
    assert counts["open_alerts"] == 2
