"""Alert scoring, cooldown deduplication, and SQLite alert persistence."""

from dataclasses import dataclass
from datetime import datetime, timezone
import time
from typing import Any, Dict, List, Optional, Tuple

from src.classification.classifier import ClassifiedFlow
from src.storage.database import DatabaseManager


@dataclass(frozen=True)
class GeneratedAlert:
    """Alert object produced for a malicious or anomalous flow."""

    alert_id: int
    timestamp: str
    src_ip: str
    dst_ip: str
    dst_port: int
    category: str
    severity: str
    confidence: float
    shap_summary: List[Dict[str, Any]]


class AlertManager:
    """Generates severity-ranked alerts with per-(source, category) cooldown deduplication."""

    def __init__(
        self,
        db: DatabaseManager,
        severity_map: Optional[Dict[str, str]] = None,
        cooldown_seconds: int = 30,
    ) -> None:
        self.db = db
        self.severity_map = severity_map or {
            "DDoS": "CRITICAL",
            "DoS": "HIGH",
            "Botnet": "CRITICAL",
            "Infiltration": "CRITICAL",
            "Web Attacks": "HIGH",
            "Brute Force": "MEDIUM",
            "PortScan": "MEDIUM",
            "Anomaly": "MEDIUM",
        }
        self.cooldown_seconds = cooldown_seconds
        self._last_alert_epoch: Dict[Tuple[str, str], float] = {}

    def resolve_severity(self, category: str) -> str:
        """Map an attack category to a severity level."""
        return self.severity_map.get(category, "MEDIUM")

    def process_flow(
        self,
        flow: ClassifiedFlow,
        shap_summary: Optional[List[Dict[str, Any]]] = None,
        now_epoch: Optional[float] = None,
    ) -> Optional[GeneratedAlert]:
        """Create and persist an alert if flow is malicious and not within cooldown."""
        if not flow.is_malicious:
            return None

        ts_epoch = now_epoch if now_epoch is not None else time.time()
        key = (flow.src_ip, flow.final_category)
        last = self._last_alert_epoch.get(key)
        if last is not None and (ts_epoch - last) < self.cooldown_seconds:
            return None

        self._last_alert_epoch[key] = ts_epoch
        severity = self.resolve_severity(flow.final_category)
        ts_iso = flow.timestamp or datetime.now(timezone.utc).isoformat()

        alert_id = self.db.insert_alert(
            timestamp=ts_iso,
            src_ip=flow.src_ip,
            dst_ip=flow.dst_ip,
            dst_port=flow.dst_port,
            category=flow.final_category,
            severity=severity,
            confidence=flow.confidence,
            shap_summary=shap_summary,
        )

        return GeneratedAlert(
            alert_id=alert_id,
            timestamp=ts_iso,
            src_ip=flow.src_ip,
            dst_ip=flow.dst_ip,
            dst_port=flow.dst_port,
            category=flow.final_category,
            severity=severity,
            confidence=flow.confidence,
            shap_summary=shap_summary or [],
        )
