"""Aggregate Scapy packets into bidirectional flows and extract CIC-IDS2017 features."""

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Dict, List, Sequence, Tuple
import numpy as np
import pandas as pd
from scapy.layers.inet import IP, TCP, UDP
from scapy.packet import Packet

from src.config import FEATURE_COLUMNS


@dataclass
class _FlowAccumulator:
    """Mutable packet accumulator for a single bidirectional flow."""

    flow_id: str
    src_ip: str
    dst_ip: str
    src_port: int
    dst_port: int
    protocol: int
    start_time: float
    last_time: float
    all_times: List[float] = field(default_factory=list)
    fwd_times: List[float] = field(default_factory=list)
    bwd_times: List[float] = field(default_factory=list)
    fwd_lengths: List[int] = field(default_factory=list)
    bwd_lengths: List[int] = field(default_factory=list)
    fin_count: int = 0
    syn_count: int = 0
    rst_count: int = 0
    psh_count: int = 0
    ack_count: int = 0
    urg_count: int = 0


def _extract_ports_and_flags(pkt: Packet) -> Tuple[int, int, int, int]:
    """Return (src_port, dst_port, protocol_num, tcp_flags_int)."""
    if TCP in pkt:
        tcp = pkt[TCP]
        return int(tcp.sport), int(tcp.dport), 6, int(tcp.flags)
    if UDP in pkt:
        udp = pkt[UDP]
        return int(udp.sport), int(udp.dport), 17, 0
    return 0, 0, int(pkt[IP].proto), 0


def _stats_summary(values: Sequence[float]) -> Tuple[float, float, float, float]:
    """Return (max, min, mean, std) for a sequence, or zeros if empty."""
    if not values:
        return 0.0, 0.0, 0.0, 0.0
    arr = np.asarray(values, dtype=np.float64)
    return (
        float(np.max(arr)),
        float(np.min(arr)),
        float(np.mean(arr)),
        float(np.std(arr, ddof=0)),
    )


def _iat_microseconds(timestamps: Sequence[float]) -> List[float]:
    """Compute sorted inter-arrival times in microseconds."""
    if len(timestamps) < 2:
        return []
    ordered = np.sort(np.asarray(timestamps, dtype=np.float64))
    return list(np.diff(ordered) * 1_000_000.0)


def _accumulator_to_record(acc: _FlowAccumulator) -> Dict[str, object]:
    """Convert an accumulated flow into a CIC-IDS2017-aligned feature dictionary."""
    duration_us = max(1.0, (acc.last_time - acc.start_time) * 1_000_000.0)
    duration_sec = duration_us / 1_000_000.0

    fwd_pkts = len(acc.fwd_lengths)
    bwd_pkts = len(acc.bwd_lengths)
    total_pkts = fwd_pkts + bwd_pkts

    fwd_total_len = float(sum(acc.fwd_lengths))
    bwd_total_len = float(sum(acc.bwd_lengths))
    total_bytes = fwd_total_len + bwd_total_len

    fwd_max, fwd_min, fwd_mean, fwd_std = _stats_summary(acc.fwd_lengths)
    bwd_max, bwd_min, bwd_mean, bwd_std = _stats_summary(acc.bwd_lengths)

    flow_iats = _iat_microseconds(acc.all_times)
    iat_max, iat_min, iat_mean, iat_std = _stats_summary(flow_iats)

    fwd_iats = _iat_microseconds(acc.fwd_times)
    bwd_iats = _iat_microseconds(acc.bwd_times)
    fwd_iat_total = float(sum(fwd_iats))
    fwd_iat_mean = float(np.mean(fwd_iats)) if fwd_iats else 0.0
    bwd_iat_total = float(sum(bwd_iats))
    bwd_iat_mean = float(np.mean(bwd_iats)) if bwd_iats else 0.0

    ts_iso = datetime.fromtimestamp(acc.start_time, tz=timezone.utc).isoformat()

    return {
        "Flow ID": acc.flow_id,
        "Source IP": acc.src_ip,
        "Destination IP": acc.dst_ip,
        "Source Port": acc.src_port,
        "Protocol": acc.protocol,
        "Timestamp": ts_iso,
        "Destination Port": acc.dst_port,
        "Flow Duration": round(duration_us, 2),
        "Total Fwd Packets": fwd_pkts,
        "Total Backward Packets": bwd_pkts,
        "Total Length of Fwd Packets": fwd_total_len,
        "Total Length of Bwd Packets": bwd_total_len,
        "Fwd Packet Length Max": fwd_max,
        "Fwd Packet Length Min": fwd_min,
        "Fwd Packet Length Mean": round(fwd_mean, 4),
        "Fwd Packet Length Std": round(fwd_std, 4),
        "Bwd Packet Length Max": bwd_max,
        "Bwd Packet Length Min": bwd_min,
        "Bwd Packet Length Mean": round(bwd_mean, 4),
        "Bwd Packet Length Std": round(bwd_std, 4),
        "Flow Bytes/s": round(total_bytes / duration_sec, 4),
        "Flow Packets/s": round(total_pkts / duration_sec, 4),
        "Flow IAT Mean": round(iat_mean, 4),
        "Flow IAT Std": round(iat_std, 4),
        "Flow IAT Max": round(iat_max, 4),
        "Flow IAT Min": round(iat_min, 4),
        "Fwd IAT Total": round(fwd_iat_total, 4),
        "Fwd IAT Mean": round(fwd_iat_mean, 4),
        "Bwd IAT Total": round(bwd_iat_total, 4),
        "Bwd IAT Mean": round(bwd_iat_mean, 4),
        "FIN Flag Count": acc.fin_count,
        "SYN Flag Count": acc.syn_count,
        "RST Flag Count": acc.rst_count,
        "PSH Flag Count": acc.psh_count,
        "ACK Flag Count": acc.ack_count,
        "URG Flag Count": acc.urg_count,
        "Down/Up Ratio": round(bwd_pkts / max(1, fwd_pkts), 4),
        "Average Packet Size": round(total_bytes / max(1, total_pkts), 4),
    }


def extract_flows_from_packets(
    packets: Sequence[Packet],
    flow_timeout_seconds: float = 15.0,
) -> pd.DataFrame:
    """Group Scapy packets into bidirectional flows and return a feature DataFrame."""
    ordered_cols = [
        "Flow ID",
        "Source IP",
        "Destination IP",
        "Source Port",
        "Protocol",
        "Timestamp",
        *FEATURE_COLUMNS,
    ]
    if not packets:
        return pd.DataFrame(columns=ordered_cols)

    active: Dict[Tuple[str, str, int, int, int], _FlowAccumulator] = {}
    completed: List[_FlowAccumulator] = []

    sorted_pkts = sorted((p for p in packets if IP in p), key=lambda p: float(p.time))
    for pkt in sorted_pkts:
        ip_layer = pkt[IP]
        src_ip = str(ip_layer.src)
        dst_ip = str(ip_layer.dst)
        src_port, dst_port, proto, flags = _extract_ports_and_flags(pkt)
        pkt_time = float(pkt.time)
        pkt_len = int(len(pkt))

        fwd_key = (src_ip, dst_ip, src_port, dst_port, proto)
        rev_key = (dst_ip, src_ip, dst_port, src_port, proto)

        if fwd_key in active:
            acc = active[fwd_key]
            active_key = fwd_key
            is_fwd = True
        elif rev_key in active:
            acc = active[rev_key]
            active_key = rev_key
            is_fwd = False
        else:
            flow_id = f"{src_ip}-{dst_ip}-{src_port}-{dst_port}-{proto}-{int(pkt_time)}"
            acc = _FlowAccumulator(
                flow_id=flow_id,
                src_ip=src_ip,
                dst_ip=dst_ip,
                src_port=src_port,
                dst_port=dst_port,
                protocol=proto,
                start_time=pkt_time,
                last_time=pkt_time,
            )
            active[fwd_key] = acc
            active_key = fwd_key
            is_fwd = True

        if (pkt_time - acc.last_time) > flow_timeout_seconds:
            completed.append(acc)
            flow_id = f"{src_ip}-{dst_ip}-{src_port}-{dst_port}-{proto}-{int(pkt_time)}"
            acc = _FlowAccumulator(
                flow_id=flow_id,
                src_ip=src_ip,
                dst_ip=dst_ip,
                src_port=src_port,
                dst_port=dst_port,
                protocol=proto,
                start_time=pkt_time,
                last_time=pkt_time,
            )
            active[active_key] = acc
            is_fwd = active_key == fwd_key

        acc.last_time = max(acc.last_time, pkt_time)
        acc.all_times.append(pkt_time)
        if is_fwd:
            acc.fwd_times.append(pkt_time)
            acc.fwd_lengths.append(pkt_len)
        else:
            acc.bwd_times.append(pkt_time)
            acc.bwd_lengths.append(pkt_len)

        if proto == 6:
            acc.fin_count += int(bool(flags & 0x01))
            acc.syn_count += int(bool(flags & 0x02))
            acc.rst_count += int(bool(flags & 0x04))
            acc.psh_count += int(bool(flags & 0x08))
            acc.ack_count += int(bool(flags & 0x10))
            acc.urg_count += int(bool(flags & 0x20))

    completed.extend(active.values())
    records = [_accumulator_to_record(acc) for acc in completed]
    return pd.DataFrame(records, columns=ordered_cols)
