from __future__ import annotations

import csv
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import networkx as nx
import numpy as np

logger = logging.getLogger("RouteResilience")


def compute_betweenness_centrality(
    G: nx.Graph,
    normalized: bool = True,
    k: Optional[int] = None,
) -> Dict[Any, float]:
    if k is not None and k < G.number_of_nodes():
        return nx.betweenness_centrality(G, normalized=normalized, k=k)
    return nx.betweenness_centrality(G, normalized=normalized)


def compute_closeness_centrality(G: nx.Graph) -> Dict[Any, float]:
    largest_cc = max(nx.connected_components(G), key=len)
    subgraph = G.subgraph(largest_cc).copy()
    return nx.closeness_centrality(subgraph)


def compute_eigenvector_centrality(
    G: nx.Graph,
    max_iter: int = 1000,
    tol: float = 1e-6,
) -> Dict[Any, float]:
    largest_cc = max(nx.connected_components(G), key=len)
    subgraph = G.subgraph(largest_cc).copy()
    try:
        return nx.eigenvector_centrality(subgraph, max_iter=max_iter, tol=tol)
    except nx.PowerIterationFailedConvergence:
        logger.warning("Eigenvector centrality did not converge; using zero vector")
        return {n: 0.0 for n in subgraph}


def compute_pagerank(
    G: nx.Graph,
    alpha: float = 0.85,
) -> Dict[Any, float]:
    return nx.pagerank(G, alpha=alpha)


def compute_connected_components(G: nx.Graph) -> List[List[Any]]:
    return [list(cc) for cc in nx.connected_components(G)]


def graph_density(G: nx.Graph) -> float:
    return nx.density(G)


def average_degree(G: nx.Graph) -> float:
    degrees = [d for _, d in G.degree()]
    return float(np.mean(degrees)) if degrees else 0.0


def average_path_length(G: nx.Graph) -> float:
    largest_cc = max(nx.connected_components(G), key=len)
    subgraph = G.subgraph(largest_cc).copy()
    if subgraph.number_of_nodes() < 2:
        return 0.0
    try:
        return nx.average_shortest_path_length(subgraph, weight="weight")
    except nx.NetworkXError:
        return 0.0


def network_diameter(G: nx.Graph) -> float:
    largest_cc = max(nx.connected_components(G), key=len)
    subgraph = G.subgraph(largest_cc).copy()
    if subgraph.number_of_nodes() < 2:
        return 0.0
    try:
        return nx.diameter(subgraph, weight="weight")
    except nx.NetworkXError:
        return 0.0


def network_efficiency(G: nx.Graph) -> float:
    largest_cc = max(nx.connected_components(G), key=len)
    subgraph = G.subgraph(largest_cc).copy()
    n = subgraph.number_of_nodes()
    if n < 2:
        return 0.0

    efficiency_sum = 0.0
    count = 0
    for u in subgraph:
        lengths = nx.single_source_dijkstra_path_length(subgraph, u, weight="weight")
        for v, d in lengths.items():
            if u != v and d > 0:
                efficiency_sum += 1.0 / d
                count += 1

    norm = n * (n - 1)
    return float(efficiency_sum / norm) if norm > 0 else 0.0


def compute_all_centralities(
    G: nx.Graph,
    k: Optional[int] = None,
) -> Dict[str, Dict[Any, float]]:
    return {
        "betweenness": compute_betweenness_centrality(G, k=k),
        "closeness": compute_closeness_centrality(G),
        "eigenvector": compute_eigenvector_centrality(G),
        "pagerank": compute_pagerank(G),
    }


def rank_gatekeeper_nodes(
    centralities: Dict[str, Dict[Any, float]],
    top_n: int = 100,
) -> List[Tuple[Any, float]]:
    betweenness = centralities.get("betweenness", {})
    nodes = list(betweenness.keys())
    scores = {
        n: betweenness.get(n, 0.0)
        + centralities.get("closeness", {}).get(n, 0.0) * 0.3
        + centralities.get("eigenvector", {}).get(n, 0.0) * 0.2
        for n in nodes
    }
    sorted_nodes = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    return sorted_nodes[:top_n]


def export_critical_nodes(
    ranked_nodes: List[Tuple[Any, float]],
    G: nx.Graph,
    output_path: Path,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["rank", "node_id", "score", "degree", "pixel_coord", "longitude", "latitude"])
        for rank, (node_id, score) in enumerate(ranked_nodes, 1):
            data = G.nodes[node_id]
            coord = data.get("pixel_coord", (0, 0))
            lon = data.get("longitude", float(coord[1]))
            lat = data.get("latitude", float(coord[0]))
            writer.writerow([rank, node_id, f"{score:.6f}", data.get("degree", 0), str(coord), f"{lon:.6f}", f"{lat:.6f}"])
    logger.info("Exported %d critical nodes to %s", len(ranked_nodes), output_path)
