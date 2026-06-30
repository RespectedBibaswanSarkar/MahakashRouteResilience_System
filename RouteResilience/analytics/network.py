from __future__ import annotations

import csv
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import networkx as nx
import numpy as np

logger = logging.getLogger("RouteResilience")

# §2: default routing weight is travel time. All distance-based analytics use it.
DEFAULT_WEIGHT = "travel_time_s"


def compute_betweenness_centrality(G, normalized=True, k=None, weight=DEFAULT_WEIGHT):
    if k is not None and k < G.number_of_nodes():
        return nx.betweenness_centrality(G, normalized=normalized, k=k, weight=weight)
    return nx.betweenness_centrality(G, normalized=normalized, weight=weight)


def compute_edge_betweenness(G, normalized=True, weight=DEFAULT_WEIGHT):
    return nx.edge_betweenness_centrality(G, normalized=normalized, weight=weight)


def compute_closeness_centrality(G, weight=DEFAULT_WEIGHT):
    largest_cc = max(nx.connected_components(G), key=len)
    subgraph = G.subgraph(largest_cc).copy()
    return nx.closeness_centrality(subgraph, distance=weight)


def compute_eigenvector_centrality(G, max_iter=1000, tol=1e-6):
    largest_cc = max(nx.connected_components(G), key=len)
    subgraph = G.subgraph(largest_cc).copy()
    try:
        return nx.eigenvector_centrality(subgraph, max_iter=max_iter, tol=tol)
    except nx.PowerIterationFailedConvergence:
        logger.warning("Eigenvector centrality did not converge; using zero vector")
        return {n: 0.0 for n in subgraph}


def compute_pagerank(G, alpha=0.85):
    return nx.pagerank(G, alpha=alpha)


def compute_connected_components(G):
    return [list(cc) for cc in nx.connected_components(G)]


def graph_density(G):
    return nx.density(G)


def average_degree(G):
    degrees = [d for _, d in G.degree()]
    return float(np.mean(degrees)) if degrees else 0.0


def average_path_length(G, weight=DEFAULT_WEIGHT):
    largest_cc = max(nx.connected_components(G), key=len)
    subgraph = G.subgraph(largest_cc).copy()
    if subgraph.number_of_nodes() < 2:
        return 0.0
    try:
        return nx.average_shortest_path_length(subgraph, weight=weight)
    except nx.NetworkXError:
        return 0.0


def network_diameter(G, weight=DEFAULT_WEIGHT):
    largest_cc = max(nx.connected_components(G), key=len)
    subgraph = G.subgraph(largest_cc).copy()
    if subgraph.number_of_nodes() < 2:
        return 0.0
    try:
        return nx.diameter(subgraph, weight=weight)
    except nx.NetworkXError:
        return 0.0


def network_efficiency(G, weight=DEFAULT_WEIGHT):
    largest_cc = max(nx.connected_components(G), key=len)
    subgraph = G.subgraph(largest_cc).copy()
    n = subgraph.number_of_nodes()
    if n < 2:
        return 0.0
    efficiency_sum = 0.0
    count = 0
    for u in subgraph:
        lengths = nx.single_source_dijkstra_path_length(subgraph, u, weight=weight)
        for v, d in lengths.items():
            if u != v and d > 0:
                efficiency_sum += 1.0 / d
                count += 1
    norm = n * (n - 1)
    return float(efficiency_sum / norm) if norm > 0 else 0.0


def compute_all_centralities(G, k=None, weight=DEFAULT_WEIGHT):
    return {
        "betweenness": compute_betweenness_centrality(G, k=k, weight=weight),
        "edge_betweenness": compute_edge_betweenness(G, weight=weight),
        "closeness": compute_closeness_centrality(G, weight=weight),
        "eigenvector": compute_eigenvector_centrality(G),
        "pagerank": compute_pagerank(G),
    }


def rank_gatekeeper_nodes(centralities, top_n=100):
    betweenness = centralities.get("betweenness", {})
    nodes = list(betweenness.keys())
    scores = {
        n: betweenness.get(n, 0.0)
        + centralities.get("closeness", {}).get(n, 0.0) * 0.3
        + centralities.get("eigenvector", {}).get(n, 0.0) * 0.2
        for n in nodes
    }
    return sorted(scores.items(), key=lambda x: x[1], reverse=True)[:top_n]


def export_critical_nodes(ranked_nodes, G, output_path):
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["rank", "node_id", "score", "degree", "longitude", "latitude"])
        for rank, (node_id, score) in enumerate(ranked_nodes, 1):
            data = G.nodes[node_id]
            coord = data.get("pixel_coord", (0, 0))
            lon = data.get("longitude", float(coord[1]))
            lat = data.get("latitude", float(coord[0]))
            writer.writerow([rank, node_id, f"{score:.6f}", data.get("degree", 0),
                             f"{lon:.6f}", f"{lat:.6f}"])
    logger.info("Exported %d critical nodes to %s", len(ranked_nodes), output_path)