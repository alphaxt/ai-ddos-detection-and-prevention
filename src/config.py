"""Configuration loader, project paths, and canonical CIC-IDS2017 schema."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List
import yaml


PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Unified 32-feature schema present in CIC-IDS2017 CSVs and extractable from Scapy flows.
FEATURE_COLUMNS: List[str] = [
    "Destination Port",
    "Flow Duration",
    "Total Fwd Packets",
    "Total Backward Packets",
    "Total Length of Fwd Packets",
    "Total Length of Bwd Packets",
    "Fwd Packet Length Max",
    "Fwd Packet Length Min",
    "Fwd Packet Length Mean",
    "Fwd Packet Length Std",
    "Bwd Packet Length Max",
    "Bwd Packet Length Min",
    "Bwd Packet Length Mean",
    "Bwd Packet Length Std",
    "Flow Bytes/s",
    "Flow Packets/s",
    "Flow IAT Mean",
    "Flow IAT Std",
    "Flow IAT Max",
    "Flow IAT Min",
    "Fwd IAT Total",
    "Fwd IAT Mean",
    "Bwd IAT Total",
    "Bwd IAT Mean",
    "FIN Flag Count",
    "SYN Flag Count",
    "RST Flag Count",
    "PSH Flag Count",
    "ACK Flag Count",
    "URG Flag Count",
    "Down/Up Ratio",
    "Average Packet Size",
]

CANONICAL_LABELS: List[str] = [
    "BENIGN",
    "DoS",
    "DDoS",
    "PortScan",
    "Brute Force",
    "Web Attacks",
    "Botnet",
    "Infiltration",
]


@dataclass(frozen=True)
class ProjectPaths:
    """Resolved filesystem paths for data, models, reports, and database."""

    root: Path
    raw_data_dir: Path
    synthetic_data_dir: Path
    processed_data_dir: Path
    pcaps_dir: Path
    models_dir: Path
    reports_dir: Path
    database_path: Path

    def ensure_all(self) -> None:
        """Create required project directories if they do not exist."""
        for directory in (
            self.raw_data_dir,
            self.synthetic_data_dir,
            self.processed_data_dir,
            self.pcaps_dir,
            self.models_dir,
            self.reports_dir,
            self.database_path.parent,
        ):
            directory.mkdir(parents=True, exist_ok=True)


def load_settings(config_path: Path | None = None) -> Dict[str, Any]:
    """Load YAML settings from config/settings.yaml."""
    target = config_path or (PROJECT_ROOT / "config" / "settings.yaml")
    with target.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def get_paths(settings: Dict[str, Any] | None = None) -> ProjectPaths:
    """Resolve all project paths from settings and ensure directories exist."""
    cfg = settings or load_settings()
    raw_paths = cfg["paths"]
    paths = ProjectPaths(
        root=PROJECT_ROOT,
        raw_data_dir=PROJECT_ROOT / raw_paths["raw_data_dir"],
        synthetic_data_dir=PROJECT_ROOT / raw_paths["synthetic_data_dir"],
        processed_data_dir=PROJECT_ROOT / raw_paths["processed_data_dir"],
        pcaps_dir=PROJECT_ROOT / raw_paths["pcaps_dir"],
        models_dir=PROJECT_ROOT / raw_paths["models_dir"],
        reports_dir=PROJECT_ROOT / raw_paths["reports_dir"],
        database_path=PROJECT_ROOT / raw_paths["database_path"],
    )
    paths.ensure_all()
    return paths
