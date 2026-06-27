from __future__ import annotations

import json
import logging
import pickle
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import networkx as nx
import numpy as np
from shapely.geometry import LineString, Point
from skan import Skeleton, summarize

logger = logging.getLogger("RouteResilience")


def _compute_road_width(
    skeleton: np.ndarray,
    distance_map: np.ndarray,
    path_coords: np.ndarray,
) -> float:
    widths = []
    for y, x in path_coords:
        if 0 <= y < distance_map.shape[0] and 0 <= x < distance_map.shape[1]:
            widths.append(distance_map[y, x] * 2.0)
    return float(np.mean(widths)) if widths else 1.0


def skeleton_to_graph(
    skeleton: np.ndarray,
    distance_map: Optional[np.ndarray] = None,
    spacing: float = 1.0,
) -> nx.Graph:
    skel_obj = Skeleton(skeleton)
    branch_data = summarize(skel_obj)

    G = nx.Graph()
    node_map: Dict[Tuple[int, int], int] = {}
    node_id_counter = 0

    for row in branch_data.itertuples():
        skel_id = int(getattr(row, "skeleton-id", getattr(row, "skeleton_id", row[0])))
        coords = skel_obj.path_coordinates(skel_id)
        if len(coords) < 2:
            continue

        start_pt = (int(coords[0, 0]), int(coords[0, 1]))
        end_pt = (int(coords[-1, 0]), int(coords[-1, 1]))

        for pt in (start_pt, end_pt):
            if pt not in node_map:
                node_map[pt] = node_id_counter
                node_id_counter += 1

        start_id = node_map[start_pt]
        end_id = node_map[end_pt]

        polyline = [(int(y), int(x)) for y, x in coords]
        pixel_path = coords.astype(np.float64)
        diffs = np.diff(pixel_path, axis=0)
        length = float(np.sum(np.sqrt((diffs ** 2).sum(axis=1)))) * spacing
        angles = np.arctan2(diffs[:, 0], diffs[:, 1])
        mean_orientation = float(np.mean(angles)) if len(angles) > 0 else 0.0

        curvature = 0.0
        if len(angles) > 1:
            angle_diffs = np.diff(angles)
            angle_diffs = (angle_diffs + np.pi) % (2 * np.pi) - np.pi
            curvature = float(np.sum(np.abs(angle_diffs))) / max(length, 1e-8)

        road_width = 1.0
        if distance_map is not None:
            road_width = _compute_road_width(skeleton, distance_map, coords.astype(int))

        edge_data: Dict[str, Any] = {
            "length": length,
            "pixel_path": polyline,
            "orientation": mean_orientation,
            "curvature": curvature,
            "road_width": road_width,
            "weight": 1.0 / max(road_width, 0.1) * length,
        }

        G.add_node(start_id, pixel_coord=start_pt, degree=0)
        G.add_node(end_id, pixel_coord=end_pt, degree=0)
        G.add_edge(start_id, end_id, **edge_data)

    for node_id in G.nodes:
        G.nodes[node_id]["degree"] = G.degree(node_id)

    cc = list(nx.connected_components(G))
    for comp_id, component in enumerate(cc):
        for node_id in component:
            G.nodes[node_id]["connected_component"] = comp_id

    return G


def extract_road_graph(
    mask: np.ndarray,
    skeleton: np.ndarray,
    distance_map: Optional[np.ndarray] = None,
    spacing: float = 1.0,
    transform: Optional[Any] = None,
    crs: Optional[Any] = None,
) -> nx.Graph:
    G = skeleton_to_graph(skeleton, distance_map, spacing)

    if transform is not None and crs is not None:
        from rasterio.transform import xy
        for node_id, data in G.nodes(data=True):
            y, x = data.get("pixel_coord", (0, 0))
            lon, lat = xy(transform, y, x)
            G.nodes[node_id]["longitude"] = float(lon)
            G.nodes[node_id]["latitude"] = float(lat)
    else:
        for node_id in G.nodes:
            y, x = G.nodes[node_id].get("pixel_coord", (0, 0))
            G.nodes[node_id]["longitude"] = float(x)
            G.nodes[node_id]["latitude"] = float(y)

    return G


def save_graph(
    G: nx.Graph,
    output_stem: Path,
    include_geojson: bool = True,
) -> List[Path]:
    output_stem.parent.mkdir(parents=True, exist_ok=True)
    saved: List[Path] = []

    gpickle_path = output_stem.with_suffix(".gpickle")
    with open(gpickle_path, "wb") as f:
        pickle.dump(G, f)
    saved.append(gpickle_path)
    logger.info("Saved graph to %s", gpickle_path)

    graphml_path = output_stem.with_suffix(".graphml")
    G_graphml = _graph_for_graphml(G)
    nx.write_graphml(G_graphml, str(graphml_path))
    saved.append(graphml_path)
    logger.info("Saved GraphML to %s", graphml_path)

    if include_geojson:
        geojson_path = output_stem.with_suffix(".geojson")
        _write_geojson(G, geojson_path)
        saved.append(geojson_path)

    return saved


def _graph_for_graphml(G: nx.Graph) -> nx.Graph:
    H = nx.Graph()
    for n, data in G.nodes(data=True):
        clean = {}
        for k, v in data.items():
            if isinstance(v, (tuple, list)):
                clean[k] = str(v)
            elif isinstance(v, dict):
                clean[k] = str(v)
            elif v is None:
                clean[k] = ""
            else:
                clean[k] = v
        H.add_node(n, **clean)

    for u, v, data in G.edges(data=True):
        clean = {}
        for k, v in data.items():
            if isinstance(v, (tuple, list)):
                clean[k] = str(v)
            elif isinstance(v, dict):
                clean[k] = str(v)
            elif v is None:
                clean[k] = ""
            else:
                clean[k] = v
        H.add_edge(u, v, **clean)

    return H


def _write_geojson(G: nx.Graph, output_path: Path) -> None:
    features = []
    for u, v, data in G.edges(data=True):
        polyline = data.get("pixel_path", [])
        coords = [[(float(p[1]), float(p[0])) for p in polyline]]
        geom = {"type": "LineString", "coordinates": coords[0]}
        props = {
            "source": u,
            "target": v,
            "length": data.get("length", 0.0),
            "orientation": data.get("orientation", 0.0),
            "road_width": data.get("road_width", 1.0),
            "curvature": data.get("curvature", 0.0),
        }
        features.append({"type": "Feature", "geometry": geom, "properties": props})

    for n, data in G.nodes(data=True):
        coord = data.get("pixel_coord", (0, 0))
        geom = {"type": "Point", "coordinates": [float(coord[1]), float(coord[0])]}
        props = {
            "node_id": n,
            "degree": data.get("degree", 0),
            "connected_component": data.get("connected_component", 0),
        }
        features.append({"type": "Feature", "geometry": geom, "properties": props})

    geojson = {"type": "FeatureCollection", "features": features}
    with open(output_path, "w") as f:
        json.dump(geojson, f, indent=2)


def load_graph(path: Path) -> nx.Graph:
    ext = path.suffix.lower()
    if ext == ".gpickle":
        with open(path, "rb") as f:
            return pickle.load(f)
    elif ext == ".graphml":
        return nx.read_graphml(str(path))
    else:
        raise ValueError(f"Unsupported graph format: {ext}")
