"""Dataset loader and label normalizer for CIC-IDS2017 and synthetic CSV files."""

from pathlib import Path
from typing import Dict, List, Optional
import pandas as pd

from src.config import CANONICAL_LABELS, FEATURE_COLUMNS


# Exact and substring mappings from CIC-IDS2017 raw labels to the 8 canonical categories.
_LABEL_RULES: List[tuple[str, str]] = [
    ("benign", "BENIGN"),
    ("ddos", "DDoS"),
    ("dos", "DoS"),
    ("heartbleed", "DoS"),
    ("portscan", "PortScan"),
    ("patator", "Brute Force"),
    ("brute force", "Brute Force"),
    ("web attack", "Web Attacks"),
    ("xss", "Web Attacks"),
    ("sql injection", "Web Attacks"),
    ("bot", "Botnet"),
    ("infiltration", "Infiltration"),
]

METADATA_COLUMNS: List[str] = [
    "Flow ID",
    "Source IP",
    "Destination IP",
    "Source Port",
    "Protocol",
    "Timestamp",
]


def normalize_attack_label(raw_label: object) -> str:
    """Map raw CIC-IDS2017 label strings into one of the 8 canonical categories."""
    text = str(raw_label).strip().lower()
    if text == "web attack \x96 brute force" or ("web attack" in text):
        return "Web Attacks"
    for needle, canonical in _LABEL_RULES:
        if needle in text:
            return canonical
    raise ValueError(f"Unrecognized traffic label: {raw_label!r}")


def _downsample_by_class(
    df: pd.DataFrame, max_per_class: Optional[int], random_state: int
) -> pd.DataFrame:
    """Cap samples per class reproducibly while keeping all minority samples."""
    if not max_per_class or max_per_class <= 0:
        return df
    parts: List[pd.DataFrame] = []
    for _, group in df.groupby("Label", sort=True):
        if len(group) > max_per_class:
            parts.append(group.sample(n=max_per_class, random_state=random_state))
        else:
            parts.append(group)
    return pd.concat(parts, ignore_index=True)


def load_csv_directory(
    directory: Path,
    max_samples_per_class: Optional[int] = None,
    random_state: int = 42,
) -> pd.DataFrame:
    """Load and align all CSV files in a directory to the canonical feature schema."""
    csv_files = sorted(directory.glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No CSV files found in {directory}")

    frames: List[pd.DataFrame] = []
    for csv_path in csv_files:
        df = pd.read_csv(csv_path, low_memory=False)
        df.columns = [str(col).strip() for col in df.columns]
        if "Label" not in df.columns:
            raise ValueError(f"Missing 'Label' column in {csv_path}")

        missing_features = [col for col in FEATURE_COLUMNS if col not in df.columns]
        if missing_features:
            raise ValueError(
                f"CSV {csv_path.name} is missing required columns: {missing_features[:5]}"
            )

        keep_cols = [c for c in METADATA_COLUMNS if c in df.columns] + FEATURE_COLUMNS + ["Label"]
        df = df[keep_cols].copy()
        df["Label"] = df["Label"].map(normalize_attack_label)
        frames.append(df)

    combined = pd.concat(frames, ignore_index=True)
    combined = _downsample_by_class(combined, max_samples_per_class, random_state)
    return combined


def load_dataset(
    raw_dir: Path,
    synthetic_dir: Path,
    source: str = "auto",
    max_samples_per_class: Optional[int] = None,
    random_state: int = 42,
) -> tuple[pd.DataFrame, str]:
    """Load CIC-IDS2017 CSVs if present, or fall back to synthetic lab CSVs.

    Returns (dataframe, source_used) where source_used is 'cicids2017' or 'synthetic'.
    """
    has_raw = any(raw_dir.glob("*.csv"))
    has_synthetic = any(synthetic_dir.glob("*.csv"))

    if source == "raw" or (source == "auto" and has_raw):
        return (
            load_csv_directory(raw_dir, max_samples_per_class, random_state),
            "cicids2017",
        )
    if source == "synthetic" or (source == "auto" and has_synthetic):
        return (
            load_csv_directory(synthetic_dir, max_samples_per_class, random_state),
            "synthetic",
        )

    raise FileNotFoundError(
        f"No dataset CSVs found in {raw_dir} or {synthetic_dir}. "
        "Place CIC-IDS2017 CSVs in data/raw/ or run scripts/generate_sample_data.py."
    )


def summarize_labels(df: pd.DataFrame) -> Dict[str, int]:
    """Return ordered class counts for canonical labels present in the DataFrame."""
    counts = df["Label"].value_counts().to_dict()
    return {label: int(counts[label]) for label in CANONICAL_LABELS if label in counts}
