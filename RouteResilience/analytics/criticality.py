from __future__ import annotations

import json
import logging
from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import networkx as nx
import numpy as np

from RouteResilience.analytics.network import (
    compute_betweenness_centrality,
    network_efficiency,
)

logger = logging.getLogger("RouteResilience")


def _compute_travel_distance_increase(
    G: nx.Graph,
    removed_node: Any,
) -> float:
    H = G.copy()
    H.remove_node(removed_node)
    largest_cc_orig = max(nx.connected_components(G), key=len)
    if removed_node not in largest_cc_orig:
        return 0.0

    if not nx.is_connected(H.subgraph(largest_cc_orig - {removed_node}).copy()):
        return 1.0

    original_dist = _average_shortest_path(G, largest_cc_orig)
    new_lcc = max(nx.connected_components(H), key=len) if nx.number_connected_components(H) > 0 else set()
    if len(new_lcc) < 2:
        return 1.0
    new_dist = _average_shortest_path(H, new_lcc)
    if original_dist <= 0:
        return 0.0
    return min((new_dist - original_dist) / original_dist, 1.0)


def _average_shortest_path(G: nx.Graph, nodes) -> float:
    subgraph = G.subgraph(nodes).copy()
    if subgraph.number_of_nodes() < 2:
        return 0.0
    lengths = []
    for u in list(subgraph.nodes())[:50]:
        try:
            paths = nx.single_source_dijkstra_path_length(subgraph, u, weight="weight")
            lengths.extend([d for v, d in paths.items() if u != v and d > 0])
        except nx.NetworkXError:
            continue
    return float(np.mean(lengths)) if lengths else 0.0


def compute_criticality_score(
    G: nx.Graph,
    betweenness: Dict[Any, float],
    alpha: float = 0.5,
    beta: float = 0.3,
    gamma: float = 0.2,
) -> Dict[Any, float]:
    base_efficiency = network_efficiency(G)
    criticality: Dict[Any, float] = {}

    largest_cc = set(max(nx.connected_components(G), key=len))
    n = min(len(largest_cc), 500)

    sampled_nodes = list(largest_cc)[:n]
    node_efficiency_loss: Dict[Any, float] = {}
    node_travel_increase: Dict[Any, float] = {}

    for node in sampled_nodes:
        H = G.copy()
        H.remove_node(node)
        eff_loss = base_efficiency - network_efficiency(H)
        node_efficiency_loss[node] = max(eff_loss, 0.0)
        node_travel_increase[node] = _compute_travel_distance_increase(G, node)

    beta_max = max(node_efficiency_loss.values()) if node_efficiency_loss else 1.0
    gamma_max = max(node_travel_increase.values()) if node_travel_increase else 1.0

    for node in G.nodes():
        b = betweenness.get(node, 0.0)
        e = node_efficiency_loss.get(node, 0.0) / max(beta_max, 1e-8)
        t = node_travel_increase.get(node, 0.0) / max(gamma_max, 1e-8)
        criticality[node] = alpha * b + beta * e + gamma * t

    return criticality


def generate_criticality_map(
    G: nx.Graph,
    criticality: Dict[Any, float],
    output_path: Path,
    top_k: int = 100,
) -> None:
    sorted_nodes = sorted(criticality.items(), key=lambda x: x[1], reverse=True)

    features = []
    for node_id, score in sorted_nodes[:top_k]:
        data = G.nodes[node_id]
        coord = data.get("pixel_coord", (0, 0))
        lon = data.get("longitude", float(coord[1]))
        lat = data.get("latitude", float(coord[0]))

        features.append({
            "type": "Feature",
            "geometry": {"type": "Point", "coordinates": [lon, lat]},
            "properties": {
                "node_id": node_id,
                "criticality_score": round(score, 6),
                "degree": data.get("degree", 0),
                "betweenness": round(criticality.get(node_id, 0), 6),
            },
        })

    geojson = {"type": "FeatureCollection", "features": features}
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(geojson, f, indent=2)
    logger.info("Criticality map saved to %s (%d nodes)", output_path, len(features))
