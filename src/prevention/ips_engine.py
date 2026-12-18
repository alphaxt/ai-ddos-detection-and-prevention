"""Safe, allowlist-protected IPS engine supporting simulation and gated lab firewall modes."""

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import ipaddress
import subprocess
from typing import Iterable, Optional, Set

from src.alerts.alert_manager import GeneratedAlert
from src.storage.database import DatabaseManager


@dataclass(frozen=True)
class PreventionDecision:
    """Outcome of evaluating an alert in the IPS engine."""

    src_ip: str
    action_taken: str
    status: str
    mode: str
    reason: str
    expires_at: Optional[str]


class IPSEngine:
    """Applies controlled, reversible defensive blocks protected by an allowlist."""

    def __init__(
        self,
        db: DatabaseManager,
        mode: str = "simulation",
        auto_block_severities: Iterable[str] = ("CRITICAL", "HIGH"),
        block_duration_seconds: int = 300,
        allowlist_ips: Iterable[str] = ("127.0.0.1", "::1", "0.0.0.0"),
        lab_firewall_approved: bool = False,
    ) -> None:
        if mode not in ("simulation", "lab_firewall"):
            raise ValueError(f"Unsupported IPS mode: {mode!r}")
        self.db = db
        self.mode = mode
        self.auto_block_severities: Set[str] = {s.upper() for s in auto_block_severities}
        self.block_duration_seconds = block_duration_seconds
        self.lab_firewall_approved = lab_firewall_approved
        self.db.seed_allowlist(list(allowlist_ips))

    @staticmethod
    def _validate_ip(ip_str: str) -> str:
        """Validate IP address format to prevent invalid inputs or shell injection."""
        return str(ipaddress.ip_address(ip_str.strip()))

    def is_allowlisted(self, ip_str: str) -> bool:
        """Return True if ip_str is protected by the allowlist or is loopback/unspecified."""
        try:
            ip_obj = ipaddress.ip_address(ip_str.strip())
        except ValueError:
            return True
        if ip_obj.is_loopback or ip_obj.is_unspecified or ip_obj.is_multicast:
            return True
        return str(ip_obj) in set(self.db.get_allowlist())

    def _apply_windows_firewall_block(self, ip_str: str) -> tuple[bool, str]:
        """Create a scoped Windows Firewall inbound block rule for an isolated lab host."""
        rule_name = f"AI_IDS_IPS_BLOCK_{ip_str}"
        cmd = [
            "netsh",
            "advfirewall",
            "firewall",
            "add",
            "rule",
            f"name={rule_name}",
            "dir=in",
            "action=block",
            f"remoteip={ip_str}",
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if res.returncode == 0:
            return True, f"FIREWALL_RULE_ADDED:{rule_name}"
        return False, f"FIREWALL_DENIED:{res.stderr.strip() or res.stdout.strip()}"

    def _remove_windows_firewall_block(self, ip_str: str) -> None:
        rule_name = f"AI_IDS_IPS_BLOCK_{ip_str}"
        subprocess.run(
            ["netsh", "advfirewall", "firewall", "delete", "rule", f"name={rule_name}"],
            capture_output=True,
            text=True,
            check=False,
        )

    def handle_alert(self, alert: GeneratedAlert) -> PreventionDecision:
        """Evaluate an alert and perform a simulated or approved defensive block."""
        now = datetime.now(timezone.utc)
        now_iso = now.isoformat()

        try:
            valid_ip = self._validate_ip(alert.src_ip)
        except ValueError:
            return PreventionDecision(
                src_ip=alert.src_ip,
                action_taken="SKIPPED_INVALID_IP",
                status="SKIPPED",
                mode=self.mode,
                reason=f"Invalid source IP for {alert.category}",
                expires_at=None,
            )

        if self.is_allowlisted(valid_ip):
            reason = f"Allowlisted IP protected from block ({alert.category})"
            self.db.insert_prevention_action(
                timestamp=now_iso,
                src_ip=valid_ip,
                reason=reason,
                mode=self.mode,
                action_taken="ALLOWLIST_PROTECTED",
                status="SKIPPED",
                expires_at=None,
            )
            return PreventionDecision(
                src_ip=valid_ip,
                action_taken="ALLOWLIST_PROTECTED",
                status="SKIPPED",
                mode=self.mode,
                reason=reason,
                expires_at=None,
            )

        if alert.severity.upper() not in self.auto_block_severities:
            reason = f"Severity {alert.severity} below auto-block threshold ({alert.category})"
            self.db.insert_prevention_action(
                timestamp=now_iso,
                src_ip=valid_ip,
                reason=reason,
                mode=self.mode,
                action_taken="MONITOR_ONLY",
                status="LOGGED",
                expires_at=None,
            )
            return PreventionDecision(
                src_ip=valid_ip,
                action_taken="MONITOR_ONLY",
                status="LOGGED",
                mode=self.mode,
                reason=reason,
                expires_at=None,
            )

        expires_at = (now + timedelta(seconds=self.block_duration_seconds)).isoformat()
        reason = f"{alert.severity} {alert.category} (conf={alert.confidence:.2f})"

        if self.mode == "lab_firewall" and self.lab_firewall_approved:
            ok, fw_action = self._apply_windows_firewall_block(valid_ip)
            status = "ACTIVE" if ok else "FAILED"
            action_taken = fw_action
        else:
            action_taken = "SIMULATED_BLOCK"
            status = "ACTIVE"

        self.db.insert_prevention_action(
            timestamp=now_iso,
            src_ip=valid_ip,
            reason=reason,
            mode=self.mode,
            action_taken=action_taken,
            status=status,
            expires_at=expires_at,
        )
        return PreventionDecision(
            src_ip=valid_ip,
            action_taken=action_taken,
            status=status,
            mode=self.mode,
            reason=reason,
            expires_at=expires_at,
        )

    def unblock_ip(self, ip_str: str) -> None:
        """Revoke active block status in SQLite and remove firewall rule if in lab mode."""
        valid_ip = self._validate_ip(ip_str)
        if self.mode == "lab_firewall" and self.lab_firewall_approved:
            self._remove_windows_firewall_block(valid_ip)
        self.db.revoke_prevention_action(valid_ip)
