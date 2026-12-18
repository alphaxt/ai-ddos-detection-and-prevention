"""CIC-IDS2017-schema synthetic lab traffic & PCAP generator for offline testing."""

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, List, Optional
import numpy as np
import pandas as pd
from scapy.layers.inet import IP, TCP, UDP
from scapy.packet import Packet, Raw
from scapy.utils import wrpcap

from src.config import FEATURE_COLUMNS


@dataclass(frozen=True)
class TrafficProfile:
    """Statistical profile for generating realistic flow distributions per class."""

    dst_ports: tuple[int, ...]
    duration_us: tuple[float, float]
    fwd_pkts: tuple[float, float]
    bwd_pkts: tuple[float, float]
    fwd_pkt_len: tuple[float, float]
    bwd_pkt_len: tuple[float, float]
    syn_rate: float
    ack_rate: float
    rst_rate: float
    psh_rate: float
    fin_rate: float
    urg_rate: float


_PROFILES: Dict[str, TrafficProfile] = {
    "BENIGN": TrafficProfile(
        dst_ports=(80, 443, 53, 22, 8080),
        duration_us=(45_000, 1_800_000),
        fwd_pkts=(4, 24),
        bwd_pkts=(3, 22),
        fwd_pkt_len=(60, 420),
        bwd_pkt_len=(80, 950),
        syn_rate=0.18,
        ack_rate=0.72,
        rst_rate=0.03,
        psh_rate=0.30,
        fin_rate=0.16,
        urg_rate=0.0,
    ),
    "DoS": TrafficProfile(
        dst_ports=(80, 443, 8080),
        duration_us=(2_000_000, 12_000_000),
        fwd_pkts=(45, 220),
        bwd_pkts=(1, 10),
        fwd_pkt_len=(260, 720),
        bwd_pkt_len=(0, 80),
        syn_rate=0.65,
        ack_rate=0.25,
        rst_rate=0.12,
        psh_rate=0.45,
        fin_rate=0.05,
        urg_rate=0.0,
    ),
    "DDoS": TrafficProfile(
        dst_ports=(80, 443),
        duration_us=(1_500_000, 9_000_000),
        fwd_pkts=(120, 600),
        bwd_pkts=(0, 8),
        fwd_pkt_len=(400, 1200),
        bwd_pkt_len=(0, 64),
        syn_rate=0.82,
        ack_rate=0.15,
        rst_rate=0.08,
        psh_rate=0.18,
        fin_rate=0.02,
        urg_rate=0.0,
    ),
    "PortScan": TrafficProfile(
        dst_ports=(21, 22, 23, 25, 80, 139, 443, 445, 3389, 8080),
        duration_us=(80, 4_500),
        fwd_pkts=(1, 3),
        bwd_pkts=(0, 2),
        fwd_pkt_len=(40, 74),
        bwd_pkt_len=(0, 60),
        syn_rate=0.92,
        ack_rate=0.10,
        rst_rate=0.75,
        psh_rate=0.02,
        fin_rate=0.05,
        urg_rate=0.0,
    ),
    "Brute Force": TrafficProfile(
        dst_ports=(21, 22),
        duration_us=(120_000, 2_500_000),
        fwd_pkts=(10, 35),
        bwd_pkts=(8, 28),
        fwd_pkt_len=(64, 180),
        bwd_pkt_len=(64, 210),
        syn_rate=0.22,
        ack_rate=0.80,
        rst_rate=0.28,
        psh_rate=0.62,
        fin_rate=0.18,
        urg_rate=0.0,
    ),
    "Web Attacks": TrafficProfile(
        dst_ports=(80, 443, 8080),
        duration_us=(80_000, 1_400_000),
        fwd_pkts=(6, 20),
        bwd_pkts=(4, 16),
        fwd_pkt_len=(320, 1100),
        bwd_pkt_len=(180, 820),
        syn_rate=0.18,
        ack_rate=0.82,
        rst_rate=0.06,
        psh_rate=0.75,
        fin_rate=0.18,
        urg_rate=0.0,
    ),
    "Botnet": TrafficProfile(
        dst_ports=(8080, 443, 6667, 8443),
        duration_us=(600_000, 6_000_000),
        fwd_pkts=(8, 30),
        bwd_pkts=(6, 25),
        fwd_pkt_len=(75, 220),
        bwd_pkt_len=(70, 240),
        syn_rate=0.14,
        ack_rate=0.78,
        rst_rate=0.04,
        psh_rate=0.52,
        fin_rate=0.10,
        urg_rate=0.02,
    ),
    "Infiltration": TrafficProfile(
        dst_ports=(4444, 445, 3389, 443),
        duration_us=(3_000_000, 18_000_000),
        fwd_pkts=(18, 85),
        bwd_pkts=(16, 80),
        fwd_pkt_len=(180, 950),
        bwd_pkt_len=(140, 760),
        syn_rate=0.10,
        ack_rate=0.88,
        rst_rate=0.02,
        psh_rate=0.68,
        fin_rate=0.08,
        urg_rate=0.04,
    ),
}

DEFAULT_CLASS_COUNTS: Dict[str, int] = {
    "BENIGN": 1800,
    "DoS": 450,
    "DDoS": 450,
    "PortScan": 350,
    "Brute Force": 250,
    "Web Attacks": 200,
    "Botnet": 180,
    "Infiltration": 120,
}


def _sample_flow_row(
    rng: np.random.Generator,
    label: str,
    profile: TrafficProfile,
    timestamp: datetime,
    index: int,
) -> Dict[str, object]:
    """Generate one synthetic flow record with CIC-IDS2017 feature consistency."""
    dst_port = int(rng.choice(profile.dst_ports))
    src_port = int(rng.integers(1024, 65535))
    duration = float(max(10.0, rng.uniform(*profile.duration_us)))
    fwd_pkts = int(max(1, round(rng.uniform(*profile.fwd_pkts))))
    bwd_pkts = int(max(0, round(rng.uniform(*profile.bwd_pkts))))
    total_pkts = fwd_pkts + bwd_pkts

    fwd_mean = float(max(40.0, rng.normal(np.mean(profile.fwd_pkt_len), 0.22 * np.ptp(profile.fwd_pkt_len) + 5.0)))
    fwd_std = float(abs(rng.normal(fwd_mean * 0.25, fwd_mean * 0.08)))
    fwd_max = float(max(fwd_mean, fwd_mean + fwd_std * rng.uniform(0.8, 2.0)))
    fwd_min = float(max(20.0, min(fwd_mean, fwd_mean - fwd_std * rng.uniform(0.4, 1.2))))
    fwd_total_len = float(round(fwd_mean * fwd_pkts, 2))

    if bwd_pkts > 0:
        bwd_mean = float(max(40.0, rng.normal(np.mean(profile.bwd_pkt_len), 0.22 * np.ptp(profile.bwd_pkt_len) + 5.0)))
        bwd_std = float(abs(rng.normal(bwd_mean * 0.25, bwd_mean * 0.08)))
        bwd_max = float(max(bwd_mean, bwd_mean + bwd_std * rng.uniform(0.8, 2.0)))
        bwd_min = float(max(20.0, min(bwd_mean, bwd_mean - bwd_std * rng.uniform(0.4, 1.2))))
        bwd_total_len = float(round(bwd_mean * bwd_pkts, 2))
    else:
        bwd_mean = bwd_std = bwd_max = bwd_min = bwd_total_len = 0.0

    dur_sec = duration / 1_000_000.0
    total_bytes = fwd_total_len + bwd_total_len
    flow_bytes_s = total_bytes / dur_sec
    flow_pkts_s = total_pkts / dur_sec

    flow_iat_mean = duration / max(1, total_pkts - 1)
    flow_iat_std = flow_iat_mean * float(rng.uniform(0.15, 0.85))
    flow_iat_max = flow_iat_mean + flow_iat_std * float(rng.uniform(0.5, 2.0))
    flow_iat_min = max(1.0, flow_iat_mean * float(rng.uniform(0.05, 0.5)))

    fwd_iat_total = duration * float(rng.uniform(0.75, 1.0)) if fwd_pkts > 1 else 0.0
    fwd_iat_mean = fwd_iat_total / max(1, fwd_pkts - 1) if fwd_pkts > 1 else 0.0
    bwd_iat_total = duration * float(rng.uniform(0.55, 0.95)) if bwd_pkts > 1 else 0.0
    bwd_iat_mean = bwd_iat_total / max(1, bwd_pkts - 1) if bwd_pkts > 1 else 0.0

    src_ip = (
        f"192.168.1.{int(rng.integers(10, 60))}"
        if label == "BENIGN"
        else f"10.0.{int(rng.integers(1, 5))}.{int(rng.integers(20, 220))}"
    )
    dst_ip = f"192.168.1.{int(rng.integers(200, 210))}"

    return {
        "Flow ID": f"{src_ip}-{dst_ip}-{src_port}-{dst_port}-6-{index}",
        "Source IP": src_ip,
        "Destination IP": dst_ip,
        "Source Port": src_port,
        "Protocol": 17 if dst_port == 53 else 6,
        "Timestamp": timestamp.isoformat(),
        "Destination Port": dst_port,
        "Flow Duration": round(duration, 2),
        "Total Fwd Packets": fwd_pkts,
        "Total Backward Packets": bwd_pkts,
        "Total Length of Fwd Packets": fwd_total_len,
        "Total Length of Bwd Packets": bwd_total_len,
        "Fwd Packet Length Max": round(fwd_max, 2),
        "Fwd Packet Length Min": round(fwd_min, 2),
        "Fwd Packet Length Mean": round(fwd_mean, 2),
        "Fwd Packet Length Std": round(fwd_std, 2),
        "Bwd Packet Length Max": round(bwd_max, 2),
        "Bwd Packet Length Min": round(bwd_min, 2),
        "Bwd Packet Length Mean": round(bwd_mean, 2),
        "Bwd Packet Length Std": round(bwd_std, 2),
        "Flow Bytes/s": round(flow_bytes_s, 4),
        "Flow Packets/s": round(flow_pkts_s, 4),
        "Flow IAT Mean": round(flow_iat_mean, 4),
        "Flow IAT Std": round(flow_iat_std, 4),
        "Flow IAT Max": round(flow_iat_max, 4),
        "Flow IAT Min": round(flow_iat_min, 4),
        "Fwd IAT Total": round(fwd_iat_total, 4),
        "Fwd IAT Mean": round(fwd_iat_mean, 4),
        "Bwd IAT Total": round(bwd_iat_total, 4),
        "Bwd IAT Mean": round(bwd_iat_mean, 4),
        "FIN Flag Count": int(rng.binomial(max(1, total_pkts // 4), profile.fin_rate)),
        "SYN Flag Count": int(rng.binomial(max(1, fwd_pkts), profile.syn_rate)),
        "RST Flag Count": int(rng.binomial(max(1, total_pkts // 3), profile.rst_rate)),
        "PSH Flag Count": int(rng.binomial(max(1, total_pkts // 2), profile.psh_rate)),
        "ACK Flag Count": int(rng.binomial(max(1, total_pkts), profile.ack_rate)),
        "URG Flag Count": int(rng.binomial(max(1, fwd_pkts // 4), profile.urg_rate)),
        "Down/Up Ratio": round(bwd_pkts / max(1, fwd_pkts), 4),
        "Average Packet Size": round(total_bytes / max(1, total_pkts), 4),
        "Label": label,
    }


def generate_synthetic_cicids2017(
    output_path: Optional[Path] = None,
    class_counts: Optional[Dict[str, int]] = None,
    random_state: int = 42,
) -> pd.DataFrame:
    """Generate a synthetic CIC-IDS2017-schema dataset for reproducible lab testing."""
    rng = np.random.default_rng(random_state)
    counts = class_counts or DEFAULT_CLASS_COUNTS
    base_ts = datetime(2026, 1, 15, 9, 0, 0, tzinfo=timezone.utc)

    rows: List[Dict[str, object]] = []
    idx = 0
    for label, count in counts.items():
        if label not in _PROFILES:
            raise ValueError(f"Unsupported class label: {label}")
        profile = _PROFILES[label]
        for _ in range(count):
            ts = base_ts + timedelta(seconds=idx * 0.25)
            rows.append(_sample_flow_row(rng, label, profile, ts, idx))
            idx += 1

    df = pd.DataFrame(rows)
    df = df.sample(frac=1.0, random_state=random_state).reset_index(drop=True)

    # Inject a small fraction of duplicate/NaN rows only if generating large sets? No, keep clean;
    # preprocessing unit tests explicitly test dirty inputs separately.
    ordered_cols = [
        "Flow ID",
        "Source IP",
        "Destination IP",
        "Source Port",
        "Protocol",
        "Timestamp",
        *FEATURE_COLUMNS,
        "Label",
    ]
    df = df[ordered_cols]

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(output_path, index=False)

    return df


def generate_sample_pcap(output_path: Path, random_state: int = 42) -> Path:
    """Generate a safe, self-contained synthetic PCAP with benign, DDoS, and PortScan flows."""
    rng = np.random.default_rng(random_state)
    packets: List[Packet] = []
    t0 = 1_768_467_600.0

    def _add_pkt(pkt: Packet, offset_sec: float) -> None:
        pkt.time = t0 + offset_sec
        packets.append(pkt)

    # 1) Normal HTTPS lab flows (2 multi-packet bidirectional sessions)
    for flow_idx, sport in enumerate((51001, 51002)):
        base = flow_idx * 0.8
        _add_pkt(IP(src="192.168.1.25", dst="192.168.1.200") / TCP(sport=sport, dport=443, flags="S"), base)
        _add_pkt(IP(src="192.168.1.200", dst="192.168.1.25") / TCP(sport=443, dport=sport, flags="SA"), base + 0.01)
        for i in range(1, 9):
            _add_pkt(
                IP(src="192.168.1.25", dst="192.168.1.200")
                / TCP(sport=sport, dport=443, flags="PA")
                / Raw(load=b"GET /api/data HTTP/1.1\r\n" * 6),
                base + i * 0.06,
            )
            _add_pkt(
                IP(src="192.168.1.200", dst="192.168.1.25")
                / TCP(sport=443, dport=sport, flags="PA")
                / Raw(load=b"HTTP/1.1 200 OK\r\n" * 20),
                base + i * 0.06 + 0.015,
            )
        _add_pkt(IP(src="192.168.1.25", dst="192.168.1.200") / TCP(sport=sport, dport=443, flags="FA"), base + 0.55)
        _add_pkt(IP(src="192.168.1.200", dst="192.168.1.25") / TCP(sport=443, dport=sport, flags="FA"), base + 0.56)

    # 2) Simulated DDoS flood flow from authorized lab subnet 10.0.2.99 -> 192.168.1.200:80
    for i in range(160):
        payload = b"X" * int(rng.integers(500, 950))
        _add_pkt(
            IP(src="10.0.2.99", dst="192.168.1.200")
            / TCP(sport=40001, dport=80, flags="S")
            / Raw(load=payload),
            2.0 + i * 0.015,
        )

    # 3) Simulated PortScan from 10.0.3.77 across common service ports
    for idx, port in enumerate([21, 22, 23, 25, 80, 139, 443, 445, 3389, 8080]):
        _add_pkt(
            IP(src="10.0.3.77", dst="192.168.1.200")
            / TCP(sport=60100, dport=port, flags="S"),
            5.0 + idx * 0.001,
        )
        _add_pkt(
            IP(src="192.168.1.200", dst="10.0.3.77")
            / TCP(sport=port, dport=60100, flags="RA"),
            5.0 + idx * 0.001 + 0.0004,
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    wrpcap(str(output_path), packets)
    return output_path
