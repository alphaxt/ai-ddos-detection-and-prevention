"""Tests for authorized packet filtering and flow feature extraction."""

from pathlib import Path
import numpy as np

from src.collection.synthetic_generator import generate_sample_pcap
from src.config import FEATURE_COLUMNS
from src.features.flow_extractor import extract_flows_from_packets
from src.monitoring.packet_sniffer import is_authorized_ip, read_pcap_packets


def test_is_authorized_ip_scope() -> None:
    cidrs = ["192.168.1.0/24", "10.0.0.0/8"]
    assert is_authorized_ip("192.168.1.25", cidrs) is True
    assert is_authorized_ip("10.0.2.99", cidrs) is True
    assert is_authorized_ip("8.8.8.8", cidrs) is False
    assert is_authorized_ip("not-an-ip", cidrs) is False


def test_pcap_flow_extraction_schema(tmp_path: Path) -> None:
    pcap_path = tmp_path / "sample.pcap"
    generate_sample_pcap(pcap_path, random_state=42)

    pkts = read_pcap_packets(pcap_path, authorized_cidrs=["192.168.0.0/16", "10.0.0.0/8"])
    assert len(pkts) > 20

    flows_df = extract_flows_from_packets(pkts, flow_timeout_seconds=15.0)
    assert not flows_df.empty
    for col in FEATURE_COLUMNS:
        assert col in flows_df.columns
    values = flows_df[FEATURE_COLUMNS].to_numpy(dtype=float)
    assert np.isfinite(values).all()
