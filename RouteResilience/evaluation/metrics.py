from __future__ import annotations

import csv
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import networkx as nx
import numpy as np

logger = logging.getLogger("RouteResilience")


def compute_iou(pred: np.ndarray, target: np.ndarray) -> float:
    pred_bin = (pred > 0).astype(np.uint8)
    target_bin = (target > 0).astype(np.uint8)
    intersection = np.sum((pred_bin & target_bin))
    union = np.sum((pred_bin | target_bin))
    return float(intersection / max(union, 1))


def compute_dice(pred: np.ndarray, target: np.ndarray) -> float:
    pred_bin = (pred > 0).astype(np.uint8)
    target_bin = (target > 0).astype(np.uint8)
    intersection = np.sum((pred_bin & target_bin))
    return float(2.0 * intersection / max(np.sum(pred_bin) + np.sum(target_bin), 1))


def compute_precision_recall(pred: np.ndarray, target: np.ndarray) -> Tuple[float, float]:
    pred_bin = (pred > 0).astype(np.uint8)
    target_bin = (target > 0).astype(np.uint8)
    tp = np.sum((pred_bin == 1) & (target_bin == 1))
    fp = np.sum((pred_bin == 1) & (target_bin == 0))
    fn = np.sum((pred_bin == 0) & (target_bin == 1))
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    return float(precision), float(recall)


def compute_f1(pred: np.ndarray, target: np.ndarray) -> float:
    precision, recall = compute_precision_recall(pred, target)
    return float(2.0 * precision * recall / max(precision + recall, 1e-8))


def connectivity_ratio(G: nx.Graph) -> float:
    components = list(nx.connected_components(G))
    if not components:
        return 0.0
    lcc = max(len(c) for c in components)
    return float(lcc / max(G.number_of_nodes(), 1))


def largest_connected_component_ratio(G: nx.Graph) -> float:
    return connectivity_ratio(G)


def average_path_length_error(G_pred: nx.Graph, G_gt: nx.Graph) -> float:
    def _apl_safe(G: nx.Graph) -> float:
        if G.number_of_nodes() < 2:
            return 0.0
        try:
            return nx.average_shortest_path_length(G, weight="weight")
        except Exception:
            return 0.0
    return abs(_apl_safe(G_pred) - _apl_safe(G_gt))


def road_length_completeness(G_pred: nx.Graph, G_gt: nx.Graph) -> float:
    total_gt = sum(d.get("length", 0) for _, _, d in G_gt.edges(data=True))
    total_pred = sum(d.get("length", 0) for _, _, d in G_pred.edges(data=True))
    if total_gt == 0:
        return 0.0
    return float(min(total_pred / total_gt, 1.0))


def relaxed_iou(pred: np.ndarray, target: np.ndarray, tolerance: int = 3) -> float:
    from scipy.ndimage import binary_dilation
    from skimage.morphology import disk

    pred_bin = (pred > 0).astype(np.uint8)
    target_bin = (target > 0).astype(np.uint8)
    struct = disk(tolerance)
    dilated_target = binary_dilation(target_bin, struct).astype(np.uint8)
    intersection = np.sum((pred_bin & dilated_target))
    union = np.sum((pred_bin | target_bin))
    return float(intersection / max(union, 1))


def graph_similarity(G_pred: nx.Graph, G_gt: nx.Graph) -> float:
    n_pred, n_gt = G_pred.number_of_nodes(), G_gt.number_of_nodes()
    m_pred, m_gt = G_pred.number_of_edges(), G_gt.number_of_edges()

    if n_gt == 0 or m_gt == 0:
        return 0.0

    node_ratio = min(n_pred, n_gt) / max(n_pred, n_gt) if max(n_pred, n_gt) > 0 else 0.0
    edge_ratio = min(m_pred, m_gt) / max(m_pred, m_gt) if max(m_pred, m_gt) > 0 else 0.0

    return float(0.5 * node_ratio + 0.5 * edge_ratio)


def compute_all_metrics(
    pred_mask: Optional[np.ndarray] = None,
    target_mask: Optional[np.ndarray] = None,
    G_pred: Optional[nx.Graph] = None,
    G_gt: Optional[nx.Graph] = None,
) -> Dict[str, float]:
    metrics: Dict[str, float] = {}

    if pred_mask is not None and target_mask is not None:
        metrics["iou"] = compute_iou(pred_mask, target_mask)
        metrics["dice"] = compute_dice(pred_mask, target_mask)
        metrics["f1"] = compute_f1(pred_mask, target_mask)
        precision, recall = compute_precision_recall(pred_mask, target_mask)
        metrics["precision"] = precision
        metrics["recall"] = recall
        metrics["relaxed_iou_3px"] = relaxed_iou(pred_mask, target_mask, tolerance=3)
        metrics["relaxed_iou_5px"] = relaxed_iou(pred_mask, target_mask, tolerance=5)

    if G_pred is not None:
        metrics["connectivity_ratio"] = connectivity_ratio(G_pred)
        metrics["lcc_ratio"] = largest_connected_component_ratio(G_pred)

    if G_pred is not None and G_gt is not None:
        metrics["avg_path_length_error"] = average_path_length_error(G_pred, G_gt)
        metrics["road_length_completeness"] = road_length_completeness(G_pred, G_gt)
        metrics["graph_similarity"] = graph_similarity(G_pred, G_gt)

    return metrics


def export_metrics(
    metrics: Dict[str, float],
    output_path: Path,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["metric", "value"])
        for key, value in metrics.items():
            writer.writerow([key, f"{value:.6f}"])
    logger.info("Exported %d metrics to %s", len(metrics), output_path)
