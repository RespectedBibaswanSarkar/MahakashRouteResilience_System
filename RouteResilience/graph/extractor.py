from __future__ import annotations

import json
import logging
import math
import pickle
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import networkx as nx
import numpy as np
from shapely.geometry import LineString, Point
from skan import Skeleton, summarize

logger = logging.getLogger("RouteResilience")

DEFAULT_SPEED_KMPH: Dict[str, float] = {
    "motorway": 80.0, "trunk": 60.0, "primary": 50.0, "secondary": 40.0,
    "tertiary": 30.0, "residential": 25.0, "unknown": 30.0,
}
_PIXEL_SIZE_M_DEFAULT = 5.0


def _speed_for(road_class: str) -> float:
    return DEFAULT_SPEED_KMPH.get(road_class, DEFAULT_SPEED_KMPH["unknown"])


def _travel_time_s(length_m: float, road_class: str) -> float:
    speed_mps = _speed_for(road_class) * 1000.0 / 3600.0
    return length_m / speed_mps if speed_mps > 0 else length_m


def _compute_road_width(skeleton, distance_map, path_coords) -> float:
    widths = []
    for y, x in path_coords:
        if 0 <= y < distance_map.shape[0] and 0 <= x < distance_map.shape[1]:
            widths.append(distance_map[y, x] * 2.0)
    return float(np.mean(widths)) if widths else 1.0


def skeleton_to_graph(skeleton, distance_map=None, spacing=1.0,
                      pixel_size_m=_PIXEL_SIZE_M_DEFAULT) -> nx.Graph:
    skel_obj = Skeleton(skeleton)
    try:
        branch_data = summarize(skel_obj, separator="_")
    except TypeError:
        branch_data = summarize(skel_obj)

    G = nx.Graph()
    node_map: Dict[Tuple[int, int], int] = {}
    node_id_counter = 0

    for row in branch_data.itertuples():
        skel_id = int(getattr(row, "skeleton_id", row[0]))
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
        length_px = float(np.sum(np.sqrt((diffs ** 2).sum(axis=1)))) * spacing
        length_m = length_px * pixel_size_m
        angles = np.arctan2(diffs[:, 0], diffs[:, 1])
        mean_orientation = float(np.mean(angles)) if len(angles) > 0 else 0.0

        curvature = 0.0
        if len(angles) > 1:
            angle_diffs = np.diff(angles)
            angle_diffs = (angle_diffs + np.pi) % (2 * np.pi) - np.pi
            curvature = float(np.sum(np.abs(angle_diffs))) / max(length_px, 1e-8)

        road_width = 1.0
        if distance_map is not None:
            road_width = _compute_road_width(skeleton, distance_map, coords.astype(int))

        road_class = "unknown"
        tt = _travel_time_s(length_m, road_class)

        edge_data: Dict[str, Any] = {
            "length": length_px,
            "length_m": length_m,
            "pixel_path": polyline,
            "orientation": mean_orientation,
            "curvature": curvature,
            "road_width": road_width,
            "road_class": road_class,
            "speed_kmph": _speed_for(road_class),
            "travel_time_s": tt,
            "weight": tt,
            "provenance": "observed",
            "confidence": 1.0,
        }
        G.add_node(start_id, pixel_coord=start_pt, degree=0)
        G.add_node(end_id, pixel_coord=end_pt, degree=0)
        G.add_edge(start_id, end_id, **edge_data)

    for node_id in G.nodes:
        G.nodes[node_id]["degree"] = G.degree(node_id)
    for comp_id, component in enumerate(nx.connected_components(G)):
        for node_id in component:
            G.nodes[node_id]["connected_component"] = comp_id
    return G


def _as_affine(transform):
    if transform is None:
        return None
    if hasattr(transform, "a"):
        return transform
    from affine import Affine
    return Affine(*tuple(transform)[:6])


def extract_road_graph(mask, skeleton, distance_map=None, spacing=1.0,
                       transform=None, crs=None) -> nx.Graph:
    pixel_size_m = _PIXEL_SIZE_M_DEFAULT
    aff = _as_affine(transform) if transform is not None else None
    if aff is not None:
        pixel_size_m = float(abs(aff.a)) or _PIXEL_SIZE_M_DEFAULT

    G = skeleton_to_graph(skeleton, distance_map, spacing, pixel_size_m=pixel_size_m)

    if aff is not None and crs is not None:
        from rasterio.transform import xy as raster_xy
        from pyproj import Transformer
        to_wgs84 = Transformer.from_crs(str(crs), "EPSG:4326", always_xy=True)
        for node_id, data in G.nodes(data=True):
            y, x = data.get("pixel_coord", (0, 0))
            easting, northing = raster_xy(aff, y, x)
            lon, lat = to_wgs84.transform(easting, northing)
            data["longitude"] = float(lon)
            data["latitude"] = float(lat)
            data["utm_x"] = float(easting)
            data["utm_y"] = float(northing)
        for u, v, d in G.edges(data=True):
            ux, uy = G.nodes[u]["utm_x"], G.nodes[u]["utm_y"]
            vx, vy = G.nodes[v]["utm_x"], G.nodes[v]["utm_y"]
            straight_m = math.hypot(ux - vx, uy - vy)
            d["length_m"] = max(d.get("length_m", 0.0), straight_m)
            d["travel_time_s"] = _travel_time_s(d["length_m"], d.get("road_class", "unknown"))
            d["weight"] = d["travel_time_s"]
        G.graph["crs"] = str(crs)
        G.graph["georeferenced"] = True
    else:
        for node_id in G.nodes:
            y, x = G.nodes[node_id].get("pixel_coord", (0, 0))
            G.nodes[node_id]["longitude"] = float(x)
            G.nodes[node_id]["latitude"] = float(y)
        G.graph["georeferenced"] = False
    return G


def save_graph(G, output_stem, include_geojson=True) -> List[Path]:
    output_stem.parent.mkdir(parents=True, exist_ok=True)
    saved: List[Path] = []
    gpickle_path = output_stem.with_suffix(".gpickle")
    with open(gpickle_path, "wb") as f:
        pickle.dump(G, f)
    saved.append(gpickle_path)
    logger.info("Saved graph to %s", gpickle_path)
    graphml_path = output_stem.with_suffix(".graphml")
    nx.write_graphml(_graph_for_graphml(G), str(graphml_path))
    saved.append(graphml_path)
    logger.info("Saved GraphML to %s", graphml_path)
    if include_geojson:
        geojson_path = output_stem.with_suffix(".geojson")
        _write_geojson(G, geojson_path)
        saved.append(geojson_path)
    return saved


def _graph_for_graphml(G) -> nx.Graph:
    H = nx.Graph()
    for n, data in G.nodes(data=True):
        clean = {k: (str(v) if isinstance(v, (tuple, list, dict)) else ("" if v is None else v))
                 for k, v in data.items()}
        H.add_node(n, **clean)
    for u, v, data in G.edges(data=True):
        clean = {k: (str(val) if isinstance(val, (tuple, list, dict)) else ("" if val is None else val))
                 for k, val in data.items()}
        H.add_edge(u, v, **clean)
    return H


def _write_geojson(G, output_path) -> None:
    georeferenced = G.graph.get("georeferenced", False)

    def node_lonlat(data):
        if georeferenced and "longitude" in data and "latitude" in data:
            return float(data["longitude"]), float(data["latitude"])
        coord = data.get("pixel_coord", (0, 0))
        return float(coord[1]), float(coord[0])

    features = []
    for u, v, data in G.edges(data=True):
        if georeferenced:
            lon_u, lat_u = node_lonlat(G.nodes[u])
            lon_v, lat_v = node_lonlat(G.nodes[v])
            line_coords = [[lon_u, lat_u], [lon_v, lat_v]]
        else:
            polyline = data.get("pixel_path", [])
            line_coords = [[float(p[1]), float(p[0])] for p in polyline]
        features.append({
            "type": "Feature",
            "geometry": {"type": "LineString", "coordinates": line_coords},
            "properties": {
                "source": u, "target": v,
                "length_m": round(data.get("length_m", 0.0), 2),
                "travel_time_s": round(data.get("travel_time_s", 0.0), 2),
                "road_class": data.get("road_class", "unknown"),
                "orientation": data.get("orientation", 0.0),
                "road_width": data.get("road_width", 1.0),
                "curvature": data.get("curvature", 0.0),
                "provenance": data.get("provenance", "observed"),
            },
        })
    for n, data in G.nodes(data=True):
        lon, lat = node_lonlat(data)
        features.append({
            "type": "Feature",
            "geometry": {"type": "Point", "coordinates": [lon, lat]},
            "properties": {
                "node_id": n, "degree": data.get("degree", 0),
                "connected_component": data.get("connected_component", 0),
            },
        })
    with open(output_path, "w") as f:
        json.dump({"type": "FeatureCollection", "features": features}, f, indent=2)


def load_graph(path) -> nx.Graph:
    ext = path.suffix.lower()
    if ext == ".gpickle":
        with open(path, "rb") as f:
            return pickle.load(f)
    elif ext == ".graphml":
        return nx.read_graphml(str(path))
    else:
        raise ValueError(f"Unsupported graph format: {ext}")