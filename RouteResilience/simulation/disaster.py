from __future__ import annotations

import csv
import json
import logging
import math
import random
from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import networkx as nx
import numpy as np
from shapely.geometry import Point, Polygon

from RouteResilience.analytics.network import (
    average_path_length,
    compute_connected_components,
    network_diameter,
    network_efficiency,
)

logger = logging.getLogger("RouteResilience")


def disable_node(G: nx.Graph, node: Any) -> nx.Graph:
    H = G.copy()
    if node in H:
        H.remove_node(node)
    return H


def disable_edge(G: nx.Graph, u: Any, v: Any) -> nx.Graph:
    H = G.copy()
    if H.has_edge(u, v):
        H.remove_edge(u, v)
    return H


def disable_polygon_region(
    G: nx.Graph,
    polygon: Polygon,
    disable_nodes: bool = True,
    disable_edges: bool = True,
) -> nx.Graph:
    H = G.copy()
    if disable_nodes:
        to_remove = []
        for n, data in H.nodes(data=True):
            coord = data.get("pixel_coord", (0, 0))
            pt = Point(coord[1], coord[0])
            if polygon.contains(pt):
                to_remove.append(n)
        for n in to_remove:
            H.remove_node(n)

    if disable_edges:
        to_remove = []
        for u, v, data in H.edges(data=True):
            pixel_path = data.get("pixel_path", [])
            for py, px in pixel_path:
                pt = Point(px, py)
                if polygon.contains(pt):
                    to_remove.append((u, v))
                    break
        for u, v in to_remove:
            if H.has_edge(u, v):
                H.remove_edge(u, v)

    return H


def simulate_flood(
    G: nx.Graph,
    flood_center: Tuple[float, float],
    flood_radius: float,
    probability: float = 0.8,
) -> nx.Graph:
    H = G.copy()
    cx, cy = flood_center
    rng = random.Random(42)

    to_remove = []
    for n, data in H.nodes(data=True):
        coord = data.get("pixel_coord", (0, 0))
        dist = math.sqrt((coord[1] - cx) ** 2 + (coord[0] - cy) ** 2)
        if dist <= flood_radius and rng.random() < probability:
            to_remove.append(n)
    for n in to_remove:
        H.remove_node(n)

    return H


def simulate_bridge_collapse(
    G: nx.Graph,
    num_bridges: int = 5,
    degree_threshold: int = 3,
    seed: int = 42,
) -> nx.Graph:
    H = G.copy()
    rng = random.Random(seed)

    candidates = [
        (u, v) for u, v in H.edges()
        if H.degree(u) >= degree_threshold or H.degree(v) >= degree_threshold
    ]
    if not candidates:
        candidates = list(H.edges())

    rng.shuffle(candidates)
    selected = candidates[:min(num_bridges, len(candidates))]

    for u, v in selected:
        if H.has_edge(u, v):
            H.remove_edge(u, v)

    return H


def simulate_accident(
    G: nx.Graph,
    num_accidents: int = 3,
    seed: int = 42,
) -> nx.Graph:
    H = G.copy()
    rng = random.Random(seed)

    betweenness = nx.betweenness_centrality(H)
    candidates = sorted(betweenness.items(), key=lambda x: x[1], reverse=True)
    candidates = [n for n, _ in candidates if H.degree(n) > 1]

    selected = candidates[:min(num_accidents, len(candidates))]
    for n in selected:
        H.remove_node(n)

    return H


def simulate_road_closure(
    G: nx.Graph,
    closure_region: Polygon,
    closure_probability: float = 0.7,
    seed: int = 42,
) -> nx.Graph:
    H = G.copy()
    rng = random.Random(seed)

    to_remove = []
    for u, v, data in H.edges(data=True):
        pixel_path = data.get("pixel_path", [])
        for py, px in pixel_path:
            pt = Point(px, py)
            if closure_region.contains(pt) and rng.random() < closure_probability:
                to_remove.append((u, v))
                break

    for u, v in to_remove:
        if H.has_edge(u, v):
            H.remove_edge(u, v)

    return H


def compute_resilience_index(
    original_G: nx.Graph,
    disrupted_G: nx.Graph,
) -> Dict[str, float]:
    orig_cc = list(nx.connected_components(original_G))
    disrupted_cc = list(nx.connected_components(disrupted_G))

    orig_lcc_size = max(len(c) for c in orig_cc) if orig_cc else 0
    disrupted_lcc_size = max(len(c) for c in disrupted_cc) if disrupted_cc else 0

    orig_efficiency = network_efficiency(original_G)
    disrupted_efficiency = network_efficiency(disrupted_G)

    orig_avg_path = _safe_avg_path_length(original_G)
    disrupted_avg_path = _safe_avg_path_length(disrupted_G)

    connectivity_ratio = disrupted_lcc_size / max(orig_lcc_size, 1)
    efficiency_retained = disrupted_efficiency / max(orig_efficiency, 1e-8)
    path_length_ratio = min(orig_avg_path / max(disrupted_avg_path, 1e-8), 2.0) if disrupted_avg_path > 0 else 0.0

    if orig_lcc_size == 0:
        resilience = 0.0
    elif disrupted_lcc_size == 0:
        resilience = 0.0
    else:
        resilience = min(
            0.4 * connectivity_ratio
            + 0.3 * efficiency_retained
            + 0.3 * path_length_ratio,
            1.0,
        )

    return {
        "resilience_index": round(resilience, 4),
        "connectivity_ratio": round(connectivity_ratio, 4),
        "efficiency_retained": round(efficiency_retained, 4),
        "path_length_ratio": round(path_length_ratio, 4),
        "original_components": len(orig_cc),
        "disrupted_components": len(disrupted_cc),
        "original_lcc_size": orig_lcc_size,
        "disrupted_lcc_size": disrupted_lcc_size,
        "original_efficiency": round(orig_efficiency, 6),
        "disrupted_efficiency": round(disrupted_efficiency, 6),
    }


def _safe_avg_path_length(G: nx.Graph) -> float:
    try:
        return average_path_length(G)
    except Exception:
        return 0.0


def run_simulation(
    G: nx.Graph,
    simulation_type: str,
    output_dir: Path,
    return_graph: bool = False,
    **kwargs,
):
    output_dir.mkdir(parents=True, exist_ok=True)

    simulator_map = {
        "flood": lambda: simulate_flood(G, kwargs.get("center", (0, 0)), kwargs.get("radius", 100)),
        "bridge_collapse": lambda: simulate_bridge_collapse(G, kwargs.get("num_bridges", 5)),
        "accident": lambda: simulate_accident(G, kwargs.get("num_accidents", 3)),
        "road_closure": lambda: simulate_road_closure(G, kwargs.get("polygon", Polygon()), kwargs.get("probability", 0.7)),
    }

    simulator = simulator_map.get(simulation_type)
    if simulator is None:
        raise ValueError(f"Unknown simulation type: {simulation_type}")

    disrupted_G = simulator()
    resilience = compute_resilience_index(G, disrupted_G)

    n_orig = G.number_of_nodes()
    m_orig = G.number_of_edges()
    n_disc = disrupted_G.number_of_nodes()
    m_disc = disrupted_G.number_of_edges()

    travel_delay = (resilience["original_efficiency"] - resilience["disrupted_efficiency"]) / max(resilience["original_efficiency"], 1e-8)

    result = {
        "simulation_type": simulation_type,
        "parameters": kwargs,
        "nodes_before": n_orig,
        "nodes_after": n_disc,
        "edges_before": m_orig,
        "edges_after": m_disc,
        "nodes_removed": n_orig - n_disc,
        "edges_removed": m_orig - m_disc,
        "travel_delay": round(travel_delay, 4),
        **resilience,
    }

    results_path = output_dir / "simulation_results.json"
    if results_path.exists():
        with open(results_path) as f:
            all_results = json.load(f)
    else:
        all_results = []
    all_results.append(result)
    with open(results_path, "w") as f:
        json.dump(all_results, f, indent=2)

    travel_delay_path = output_dir / "travel_delay.csv"
    file_exists = travel_delay_path.exists()
    with open(travel_delay_path, "a", newline="") as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(["simulation", "travel_delay", "resilience", "efficiency_retained"])
        writer.writerow([simulation_type, result["travel_delay"], result["resilience_index"], result["efficiency_retained"]])

    logger.info("Simulation '%s' complete. Resilience: %.4f", simulation_type, resilience["resilience_index"])
    if return_graph:
        return result, disrupted_G
    return result
