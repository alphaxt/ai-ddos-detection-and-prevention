"""Hybrid attack classification logic for supervised and anomaly detections."""

from dataclasses import dataclass
from typing import List
import pandas as pd

from src.detection.engine import InferenceBatchResult


@dataclass(frozen=True)
class ClassifiedFlow:
    """Enriched classification decision for a single network flow."""

    flow_id: str
    src_ip: str
    dst_ip: str
    dst_port: int
    protocol: int
    timestamp: str
    supervised_label: str
    final_category: str
    is_malicious: bool
    is_anomaly: bool
    confidence: float
    anomaly_score: float


def classify_flows(
    flow_df: pd.DataFrame,
    inference: InferenceBatchResult,
    confidence_threshold: float = 0.60,
    benign_label: str = "BENIGN",
) -> List[ClassifiedFlow]:
    """Combine supervised class probabilities with Isolation Forest anomaly flags."""
    results: List[ClassifiedFlow] = []
    for i in range(len(flow_df)):
        row = flow_df.iloc[i]
        sup_label = str(inference.predicted_labels[i])
        conf = float(inference.confidences[i])
        is_anom = bool(inference.anomaly_flags[i])
        anom_score = float(inference.anomaly_scores[i])

        if sup_label != benign_label and conf >= confidence_threshold:
            final_cat = sup_label
            is_malicious = True
        elif is_anom:
            final_cat = "Anomaly"
            is_malicious = True
        else:
            final_cat = benign_label
            is_malicious = False

        results.append(
            ClassifiedFlow(
                flow_id=str(row.get("Flow ID", f"flow-{i}")),
                src_ip=str(row.get("Source IP", "unknown")),
                dst_ip=str(row.get("Destination IP", "unknown")),
                dst_port=int(row.get("Destination Port", 0)),
                protocol=int(row.get("Protocol", 6)),
                timestamp=str(row.get("Timestamp", "")),
                supervised_label=sup_label,
                final_category=final_cat,
                is_malicious=is_malicious,
                is_anomaly=is_anom,
                confidence=round(conf, 4),
                anomaly_score=round(anom_score, 4),
            )
        )
    return results
