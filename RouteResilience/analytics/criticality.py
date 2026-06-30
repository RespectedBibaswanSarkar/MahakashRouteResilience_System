from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import networkx as nx
import numpy as np

from RouteResilience.analytics.network import (
    compute_betweenness_centrality,
    network_efficiency,
)

logger = logging.getLogger("RouteResilience")

# §7: betweenness / edge-betweenness is the PRIMARY criticality proxy (one pass).
# Node-ablation (recomputing efficiency after removal) is O(N^2) per node -> O(N^3)
# over all nodes and will hang on a city graph. We therefore:
#   1. rank all nodes by weighted betweenness (cheap, scalable),
#   2. run true ablation ONLY on the top-K candidates to measure real impact.


def _average_shortest_path(G: nx.Graph, nodes, weight: str = "travel_time_s") -> float:
    subgraph = G.subgraph(nodes).copy()
    if subgraph.number_of_nodes() < 2:
        return 0.0
    lengths = []
    for u in list(subgraph.nodes())[:50]:
        try:
            paths = nx.single_source_dijkstra_path_length(subgraph, u, weight=weight)
            lengths.extend([d for v, d in paths.items() if u != v and d > 0])
        except nx.NetworkXError:
            continue
    return float(np.mean(lengths)) if lengths else 0.0


def _efficiency_loss_on_removal(G: nx.Graph, node: Any, base_eff: float,
                                weight: str = "travel_time_s") -> float:
    H = G.copy()
    H.remove_node(node)
    return max(base_eff - network_efficiency(H, weight=weight), 0.0)


def compute_criticality_score(
    G: nx.Graph,
    betweenness: Dict[Any, float],
    alpha: float = 0.5,
    beta: float = 0.3,
    gamma: float = 0.2,
    ablate_top_k: int = 20,
    weight: str = "travel_time_s",
) -> Dict[Any, float]:
    """Scalable criticality: betweenness for all nodes, real ablation only on top-K.

    Score = alpha*betweenness + beta*efficiency_loss + gamma*travel_increase,
    where efficiency_loss/travel_increase are measured only for the top-K
    betweenness nodes (others get 0 on those terms) to stay tractable.
    """
    if G.number_of_nodes() == 0:
        return {}

    # Primary signal for every node.
    criticality: Dict[Any, float] = {n: alpha * betweenness.get(n, 0.0) for n in G.nodes()}

    # Candidate set: top-K by betweenness (where ablation impact concentrates).
    top_nodes = sorted(betweenness, key=betweenness.get, reverse=True)[:ablate_top_k]
    if not top_nodes:
        return criticality

    base_eff = network_efficiency(G, weight=weight)
    largest_cc = set(max(nx.connected_components(G), key=len))
    base_dist = _average_shortest_path(G, largest_cc, weight=weight)

    eff_loss: Dict[Any, float] = {}
    travel_inc: Dict[Any, float] = {}
    for node in top_nodes:
        eff_loss[node] = _efficiency_loss_on_removal(G, node, base_eff, weight=weight)
        H = G.copy()
        H.remove_node(node)
        if H.number_of_nodes() >= 2 and nx.number_connected_components(H) > 0:
            new_lcc = max(nx.connected_components(H), key=len)
            new_dist = _average_shortest_path(H, new_lcc, weight=weight)
            travel_inc[node] = min((new_dist - base_dist) / base_dist, 1.0) if base_dist > 0 else 0.0
        else:
            travel_inc[node] = 1.0

    eff_max = max(eff_loss.values()) if eff_loss else 1.0
    tr_max = max(travel_inc.values()) if travel_inc else 1.0

    for node in top_nodes:
        e = eff_loss.get(node, 0.0) / max(eff_max, 1e-8)
        t = travel_inc.get(node, 0.0) / max(tr_max, 1e-8)
        criticality[node] = alpha * betweenness.get(node, 0.0) + beta * e + gamma * t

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
                "is_gatekeeper": True,
            },
        })
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump({"type": "FeatureCollection", "features": features}, f, indent=2)
    logger.info("Criticality map saved to %s (%d nodes)", output_path, len(features))