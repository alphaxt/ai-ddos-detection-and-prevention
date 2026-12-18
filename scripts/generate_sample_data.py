"""Generate synthetic CIC-IDS2017-schema CSV and sample PCAP for lab testing."""

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.collection.synthetic_generator import (
    generate_sample_pcap,
    generate_synthetic_cicids2017,
)
from src.config import get_paths, load_settings


def main() -> None:
    settings = load_settings()
    paths = get_paths(settings)
    seed = int(settings["project"]["random_state"])

    csv_path = paths.synthetic_data_dir / "synthetic_cicids2017.csv"
    df = generate_synthetic_cicids2017(output_path=csv_path, random_state=seed)
    print(f"Generated synthetic dataset: {csv_path} ({len(df)} rows)")
    print(df["Label"].value_counts().to_string())

    pcap_path = paths.pcaps_dir / "lab_sample.pcap"
    generate_sample_pcap(output_path=pcap_path, random_state=seed)
    print(f"Generated sample PCAP: {pcap_path}")


if __name__ == "__main__":
    main()
