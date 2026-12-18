"""Packet capture and PCAP replay wrappers scoped to authorized lab networks."""

import ipaddress
from pathlib import Path
from typing import List, Optional, Sequence
from scapy.all import get_if_list, rdpcap, sniff
from scapy.layers.inet import IP
from scapy.packet import Packet


def is_authorized_ip(ip_str: str, authorized_cidrs: Sequence[str]) -> bool:
    """Return True if ip_str belongs to at least one authorized CIDR range."""
    try:
        ip_obj = ipaddress.ip_address(ip_str)
    except ValueError:
        return False

    for cidr in authorized_cidrs:
        if ip_obj in ipaddress.ip_network(cidr, strict=False):
            return True
    return False


def filter_authorized_packets(
    packets: Sequence[Packet], authorized_cidrs: Sequence[str]
) -> List[Packet]:
    """Keep only IP packets whose source or destination lies in authorized lab CIDRs."""
    kept: List[Packet] = []
    for pkt in packets:
        if IP not in pkt:
            continue
        src = pkt[IP].src
        dst = pkt[IP].dst
        if is_authorized_ip(src, authorized_cidrs) and is_authorized_ip(dst, authorized_cidrs):
            kept.append(pkt)
    return kept


def read_pcap_packets(
    pcap_path: Path,
    authorized_cidrs: Optional[Sequence[str]] = None,
    max_packets: Optional[int] = None,
) -> List[Packet]:
    """Read packets from a PCAP/PCAPNG file, optionally filtered to authorized CIDRs."""
    if not pcap_path.exists():
        raise FileNotFoundError(f"PCAP file not found: {pcap_path}")

    packets = list(rdpcap(str(pcap_path), count=max_packets if max_packets else -1))
    if authorized_cidrs:
        return filter_authorized_packets(packets, authorized_cidrs)
    return packets


def list_interfaces() -> List[str]:
    """List available network interfaces discovered by Scapy/Npcap."""
    return list(get_if_list())


def capture_live_packets(
    interface: Optional[str] = None,
    count: int = 100,
    timeout: int = 10,
    bpf_filter: str = "ip",
    authorized_cidrs: Optional[Sequence[str]] = None,
) -> List[Packet]:
    """Capture live packets on an authorized interface with explicit count/timeout bounds."""
    try:
        packets = list(
            sniff(
                iface=interface,
                count=count,
                timeout=timeout,
                filter=bpf_filter,
                store=True,
            )
        )
    except PermissionError as exc:
        raise PermissionError(
            "Live packet capture requires administrator privileges and Npcap."
        ) from exc
    except OSError as exc:
        raise RuntimeError(
            f"Unable to capture packets on interface {interface!r}: {exc}"
        ) from exc

    if authorized_cidrs:
        return filter_authorized_packets(packets, authorized_cidrs)
    return packets
