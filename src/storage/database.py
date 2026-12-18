"""SQLite database manager for IDS/IPS events, alerts, prevention logs, and allowlists."""

from contextlib import contextmanager
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
from typing import Any, Dict, Iterator, List, Optional, Sequence
import pandas as pd


class DatabaseManager:
    """Thread-safe SQLite repository for IDS/IPS telemetry and defensive records."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=15.0)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS detection_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    flow_id TEXT NOT NULL,
                    src_ip TEXT NOT NULL,
                    dst_ip TEXT NOT NULL,
                    dst_port INTEGER NOT NULL,
                    protocol INTEGER NOT NULL,
                    predicted_category TEXT NOT NULL,
                    supervised_label TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    is_anomaly INTEGER NOT NULL,
                    anomaly_score REAL NOT NULL,
                    model_used TEXT NOT NULL,
                    latency_ms REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS alerts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    src_ip TEXT NOT NULL,
                    dst_ip TEXT NOT NULL,
                    dst_port INTEGER NOT NULL,
                    category TEXT NOT NULL,
                    severity TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    status TEXT NOT NULL DEFAULT 'OPEN',
                    shap_summary_json TEXT
                );

                CREATE TABLE IF NOT EXISTS prevention_actions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    src_ip TEXT NOT NULL,
                    reason TEXT NOT NULL,
                    mode TEXT NOT NULL,
                    action_taken TEXT NOT NULL,
                    status TEXT NOT NULL,
                    expires_at TEXT
                );

                CREATE TABLE IF NOT EXISTS allowlist (
                    ip TEXT PRIMARY KEY,
                    note TEXT NOT NULL,
                    added_at TEXT NOT NULL
                );
                """
            )

    def seed_allowlist(self, ips: Sequence[str], note: str = "Configured default") -> None:
        """Ensure default protected IPs exist in the allowlist table."""
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            for ip in ips:
                conn.execute(
                    "INSERT OR IGNORE INTO allowlist (ip, note, added_at) VALUES (?, ?, ?)",
                    (str(ip), note, now),
                )

    def get_allowlist(self) -> List[str]:
        """Return all allowlisted IP addresses."""
        with self._connect() as conn:
            rows = conn.execute("SELECT ip FROM allowlist ORDER BY ip").fetchall()
        return [str(r["ip"]) for r in rows]

    def add_allowlist_ip(self, ip: str, note: str = "User added") -> None:
        """Add or update an IP address in the allowlist."""
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO allowlist (ip, note, added_at) VALUES (?, ?, ?)",
                (ip, note, now),
            )

    def remove_allowlist_ip(self, ip: str) -> None:
        """Remove an IP address from the allowlist."""
        with self._connect() as conn:
            conn.execute("DELETE FROM allowlist WHERE ip = ?", (ip,))

    def log_detection_events(self, events: Sequence[Dict[str, Any]]) -> None:
        """Insert a batch of flow detection records."""
        if not events:
            return
        with self._connect() as conn:
            conn.executemany(
                """
                INSERT INTO detection_events (
                    timestamp, flow_id, src_ip, dst_ip, dst_port, protocol,
                    predicted_category, supervised_label, confidence, is_anomaly,
                    anomaly_score, model_used, latency_ms
                ) VALUES (
                    :timestamp, :flow_id, :src_ip, :dst_ip, :dst_port, :protocol,
                    :predicted_category, :supervised_label, :confidence, :is_anomaly,
                    :anomaly_score, :model_used, :latency_ms
                )
                """,
                events,
            )

    def insert_alert(
        self,
        timestamp: str,
        src_ip: str,
        dst_ip: str,
        dst_port: int,
        category: str,
        severity: str,
        confidence: float,
        shap_summary: Optional[List[Dict[str, Any]]] = None,
    ) -> int:
        """Insert a security alert and return its row id."""
        shap_json = json.dumps(shap_summary or [])
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO alerts (
                    timestamp, src_ip, dst_ip, dst_port, category, severity,
                    confidence, status, shap_summary_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, 'OPEN', ?)
                """,
                (timestamp, src_ip, dst_ip, dst_port, category, severity, confidence, shap_json),
            )
            return int(cur.lastrowid)

    def update_alert_status(self, alert_id: int, status: str) -> None:
        """Update alert lifecycle status ('OPEN', 'ACKNOWLEDGED', 'RESOLVED')."""
        with self._connect() as conn:
            conn.execute("UPDATE alerts SET status = ? WHERE id = ?", (status, alert_id))

    def insert_prevention_action(
        self,
        timestamp: str,
        src_ip: str,
        reason: str,
        mode: str,
        action_taken: str,
        status: str,
        expires_at: Optional[str] = None,
    ) -> int:
        """Record a simulated or lab-firewall prevention action."""
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO prevention_actions (
                    timestamp, src_ip, reason, mode, action_taken, status, expires_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (timestamp, src_ip, reason, mode, action_taken, status, expires_at),
            )
            return int(cur.lastrowid)

    def revoke_prevention_action(self, src_ip: str) -> None:
        """Mark active prevention actions for src_ip as REVOKED."""
        with self._connect() as conn:
            conn.execute(
                "UPDATE prevention_actions SET status = 'REVOKED' WHERE src_ip = ? AND status = 'ACTIVE'",
                (src_ip,),
            )

    def fetch_table_df(self, table: str, limit: int = 500) -> pd.DataFrame:
        """Query recent rows from an allowed table into a pandas DataFrame."""
        allowed = {"detection_events", "alerts", "prevention_actions", "allowlist"}
        if table not in allowed:
            raise ValueError(f"Unsupported table name: {table}")
        order_col = "ip" if table == "allowlist" else "id DESC"
        with self._connect() as conn:
            return pd.read_sql_query(f"SELECT * FROM {table} ORDER BY {order_col} LIMIT ?", conn, params=(limit,))

    def get_summary_counts(self) -> Dict[str, int]:
        """Return aggregate counts for dashboard KPIs."""
        with self._connect() as conn:
            total_flows = conn.execute("SELECT COUNT(*) FROM detection_events").fetchone()[0]
            malicious_flows = conn.execute(
                "SELECT COUNT(*) FROM detection_events WHERE predicted_category != 'BENIGN'"
            ).fetchone()[0]
            open_alerts = conn.execute(
                "SELECT COUNT(*) FROM alerts WHERE status = 'OPEN'"
            ).fetchone()[0]
            active_blocks = conn.execute(
                "SELECT COUNT(*) FROM prevention_actions WHERE status = 'ACTIVE'"
            ).fetchone()[0]
        return {
            "total_flows": int(total_flows),
            "malicious_flows": int(malicious_flows),
            "open_alerts": int(open_alerts),
            "active_blocks": int(active_blocks),
        }
