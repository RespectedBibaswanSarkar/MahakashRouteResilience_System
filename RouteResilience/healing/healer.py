from __future__ import annotations

import logging
import math
from typing import Any, Dict, List, Optional, Set, Tuple

import networkx as nx
import numpy as np
from scipy.spatial import KDTree
from shapely.geometry import LineString, Point

logger = logging.getLogger("RouteResilience")


def find_endpoints(G: nx.Graph) -> List[Tuple[int, Tuple[int, int]]]:
    endpoints = []
    for node, data in G.nodes(data=True):
        if G.degree(node) == 1:
            coord = data.get("pixel_coord", (0, 0))
            endpoints.append((node, (int(coord[0]), int(coord[1]))))
    return endpoints


def kdtree_endpoint_search(
    endpoints: List[Tuple[int, Tuple[int, int]]],
    distance_threshold: float = 100.0,
) -> List[Tuple[Tuple[int, int], float]]:
    if len(endpoints) < 2:
        return []

    coords = np.array([(y, x) for _, (y, x) in endpoints])
    ids = [eid for eid, _ in endpoints]

    tree = KDTree(coords)
    candidates: List[Tuple[Tuple[int, int], float]] = []
    processed: Set[Tuple[int, int]] = set()

    for i, (eid_i, (yi, xi)) in enumerate(endpoints):
        distances, indices = tree.query(coords[i], k=min(10, len(endpoints)))
        for j, dist in zip(indices, distances):
            if i == j:
                continue
            eid_j = ids[j]
            pair = (eid_i, eid_j) if eid_i < eid_j else (eid_j, eid_i)
            if pair in processed:
                continue
            if dist <= distance_threshold:
                candidates.append(((eid_i, eid_j), dist))
                processed.add(pair)

    return candidates


def compute_edge_cost(
    u: int,
    v: int,
    u_coord: Tuple[int, int],
    v_coord: Tuple[int, int],
    G: nx.Graph,
    alpha: float = 1.0,
    beta: float = 2.0,
    gamma: float = 3.0,
) -> Tuple[float, float, float, float]:
    yu, xu = u_coord
    yv, xv = v_coord

    distance = math.sqrt((yu - yv) ** 2 + (xu - xv) ** 2) + 1e-8

    u_orient = 0.0
    v_orient = 0.0
    u_edges = list(G.edges(u, data=True))
    v_edges = list(G.edges(v, data=True))
    if u_edges:
        u_orient = u_edges[0][2].get("orientation", 0.0)
    if v_edges:
        v_orient = v_edges[0][2].get("orientation", 0.0)

    connection_angle = math.atan2(yv - yu, xv - xu)
    angular_diff = abs(connection_angle - u_orient)
    angular_diff = min(angular_diff, 2 * math.pi - angular_diff)
    angular_cost = angular_diff / math.pi

    total_angle_change = abs(angular_diff)
    if v_orient != 0.0:
        end_angular_diff = abs(connection_angle - v_orient + math.pi)
        end_angular_diff = min(end_angular_diff, 2 * math.pi - end_angular_diff)
        total_angle_change += end_angular_diff
    curvature = total_angle_change / (distance + 1e-8)

    cost = alpha * distance + beta * angular_cost + gamma * curvature

    return cost, distance, angular_cost, curvature


def angular_consistency(
    u: int,
    v: int,
    u_coord: Tuple[int, int],
    v_coord: Tuple[int, int],
    G: nx.Graph,
    angle_threshold: float = 0.5,
) -> bool:
    _, _, angular_cost, _ = compute_edge_cost(u, v, u_coord, v_coord, G, alpha=0, beta=1, gamma=0)
    return angular_cost <= angle_threshold


def obstacle_checking(
    u_coord: Tuple[int, int],
    v_coord: Tuple[int, int],
    obstacle_mask: Optional[np.ndarray] = None,
    num_samples: int = 20,
) -> bool:
    if obstacle_mask is None:
        return True

    yu, xu = u_coord
    yv, xv = v_coord
    h, w = obstacle_mask.shape[:2]

    for t in np.linspace(0, 1, num_samples):
        y = int(yu + t * (yv - yu))
        x = int(xu + t * (xv - xu))
        if 0 <= y < h and 0 <= x < w:
            if obstacle_mask[y, x] > 0:
                return False
    return True


def candidate_edge_generation(
    endpoints: List[Tuple[int, Tuple[int, int]]],
    G: nx.Graph,
    distance_threshold: float = 100.0,
    angle_threshold: float = 0.5,
    obstacle_mask: Optional[np.ndarray] = None,
    alpha: float = 1.0,
    beta: float = 2.0,
    gamma: float = 3.0,
) -> List[Tuple[int, int, float]]:
    candidates = kdtree_endpoint_search(endpoints, distance_threshold)
    valid_edges: List[Tuple[int, int, float]] = []

    for (u, v), dist in candidates:
        u_coord = G.nodes[u].get("pixel_coord", (0, 0))
        v_coord = G.nodes[v].get("pixel_coord", (0, 0))

        if not obstacle_checking(u_coord, v_coord, obstacle_mask):
            continue
        if not angular_consistency(u, v, u_coord, v_coord, G, angle_threshold):
            continue

        cost, distance, angular_cost, curvature = compute_edge_cost(
            u, v, u_coord, v_coord, G, alpha, beta, gamma
        )
        valid_edges.append((u, v, cost))

    return valid_edges


class DisjointSetUnion:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))
        self.rank = [0] * n

    def find(self, x: int) -> int:
        if self.parent[x] != x:
            self.parent[x] = self.find(self.parent[x])
        return self.parent[x]

    def union(self, x: int, y: int) -> None:
        rx, ry = self.find(x), self.find(y)
        if rx == ry:
            return
        if self.rank[rx] < self.rank[ry]:
            self.parent[rx] = ry
        elif self.rank[rx] > self.rank[ry]:
            self.parent[ry] = rx
        else:
            self.parent[ry] = rx
            self.rank[rx] += 1


def heal_graph_kruskal(
    G: nx.Graph,
    candidate_edges: List[Tuple[int, int, float]],
) -> nx.Graph:
    H = G.copy()
    sorted_edges = sorted(candidate_edges, key=lambda e: e[2])

    nodes = list(H.nodes())
    node_to_idx = {n: i for i, n in enumerate(nodes)}
    dsu = DisjointSetUnion(len(nodes))

    for u, v in H.edges():
        if u in node_to_idx and v in node_to_idx:
            dsu.union(node_to_idx[u], node_to_idx[v])

    for u, v, cost in sorted_edges:
        if u not in H or v not in H:
            continue
        if u not in node_to_idx or v not in node_to_idx:
            continue
        if dsu.find(node_to_idx[u]) != dsu.find(node_to_idx[v]):
            pixel_path = [
                H.nodes[u].get("pixel_coord", (0, 0)),
                H.nodes[v].get("pixel_coord", (0, 0)),
            ]
            H.add_edge(
                u, v,
                length=cost,
                pixel_path=pixel_path,
                orientation=math.atan2(
                    H.nodes[v].get("pixel_coord", (0, 1))[0] - H.nodes[u].get("pixel_coord", (0, 0))[0],
                    H.nodes[v].get("pixel_coord", (0, 1))[1] - H.nodes[u].get("pixel_coord", (0, 0))[1],
                ),
                curvature=0.0,
                road_width=1.0,
                weight=cost,
                healed=True,
                provenance="inferred",  # §2 contract: healed edges are inferred, not observed
                confidence=0.5,
            )
            dsu.union(node_to_idx[u], node_to_idx[v])

    return H


def heal_graph_prim(
    G: nx.Graph,
    candidate_edges: List[Tuple[int, int, float]],
) -> nx.Graph:
    H = G.copy()
    nodes = list(H.nodes())
    if not nodes:
        return H

    node_set = set(nodes)
    all_candidates = {(u, v): cost for u, v, cost in candidate_edges if u in node_set and v in node_set}

    existing_edges = set()
    for u, v in H.edges():
        existing_edges.add((u, v))
        existing_edges.add((v, u))

    visited = {nodes[0]}
    unvisited = set(nodes[1:])

    while unvisited:
        best_edge: Optional[Tuple[int, int, float]] = None
        for u in visited:
            for v in unvisited:
                pair = (u, v) if (u, v) in all_candidates else (v, u) if (v, u) in all_candidates else None
                if pair is not None and pair in all_candidates:
                    cost = all_candidates[pair]
                    if best_edge is None or cost < best_edge[2]:
                        best_edge = (pair[0], pair[1], cost)

        if best_edge is None:
            break

        u, v, cost = best_edge
        pixel_path = [
            H.nodes[u].get("pixel_coord", (0, 0)),
            H.nodes[v].get("pixel_coord", (0, 0)),
        ]
        H.add_edge(
            u, v,
            length=cost,
            pixel_path=pixel_path,
            orientation=math.atan2(
                H.nodes[v].get("pixel_coord", (0, 1))[0] - H.nodes[u].get("pixel_coord", (0, 0))[0],
                H.nodes[v].get("pixel_coord", (0, 1))[1] - H.nodes[u].get("pixel_coord", (0, 0))[1],
            ),
            curvature=0.0,
            road_width=1.0,
            weight=cost,
            healed=True,
            provenance="inferred",  # §2 contract: healed edges are inferred, not observed
            confidence=0.5,
        )
        visited.add(v)
        unvisited.discard(v)

    return H


def heal_graph(
    G: nx.Graph,
    obstacle_mask: Optional[np.ndarray] = None,
    distance_threshold: float = 100.0,
    angle_threshold: float = 0.5,
    alpha: float = 1.0,
    beta: float = 2.0,
    gamma: float = 3.0,
    algorithm: str = "kruskal",
) -> nx.Graph:
    endpoints = find_endpoints(G)
    if len(endpoints) < 2:
        logger.info("Less than 2 endpoints found, no healing needed")
        return G.copy()

    logger.info("Found %d endpoints for healing", len(endpoints))

    candidates = candidate_edge_generation(
        endpoints, G,
        distance_threshold=distance_threshold,
        angle_threshold=angle_threshold,
        obstacle_mask=obstacle_mask,
        alpha=alpha, beta=beta, gamma=gamma,
    )

    if not candidates:
        logger.info("No valid candidate edges found for healing")
        return G.copy()

    logger.info("Generated %d candidate healing edges", len(candidates))

    if algorithm == "prim":
        H = heal_graph_prim(G, candidates)
    else:
        H = heal_graph_kruskal(G, candidates)

    num_new_edges = sum(1 for _, _, d in H.edges(data=True) if d.get("healed", False))
    logger.info("Healing added %d new edges (algorithm: %s)", num_new_edges, algorithm)

    return H