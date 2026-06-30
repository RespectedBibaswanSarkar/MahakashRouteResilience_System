from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import networkx as nx
import numpy as np

from RouteResilience.config import DatasetConfig
from RouteResilience.postprocessing.cleaner import clean_mask
from RouteResilience.graph.skeleton import skeletonize_image, compute_medial_axis
from RouteResilience.graph.extractor import extract_road_graph, save_graph, load_graph
from RouteResilience.healing.healer import heal_graph
from RouteResilience.analytics.network import (
    compute_all_centralities,
    rank_gatekeeper_nodes,
    export_critical_nodes,
    compute_connected_components,
    graph_density,
    average_degree,
    network_diameter,
    network_efficiency,
)
from RouteResilience.analytics.criticality import (
    compute_criticality_score,
    generate_criticality_map,
)
from RouteResilience.simulation.disaster import (
    simulate_flood,
    simulate_bridge_collapse,
    simulate_accident,
    simulate_road_closure,
    compute_resilience_index,
    run_simulation,
)
from RouteResilience.visualization.plots import generate_all_visualizations
from RouteResilience.evaluation.metrics import compute_all_metrics, export_metrics

logger = logging.getLogger("RouteResilience")


class RouteResiliencePipeline:
    def __init__(
        self,
        config: Optional[DatasetConfig] = None,
        outputs_root: Path = Path("outputs"),
        device: str = "cpu",
    ) -> None:
        self.config = config or DatasetConfig()
        self.outputs_root = Path(outputs_root)
        self.device = device

        self._create_output_dirs()

        self.image: Optional[np.ndarray] = None
        self.ground_truth: Optional[np.ndarray] = None
        self.predicted_mask: Optional[np.ndarray] = None
        self.clean_mask_arr: Optional[np.ndarray] = None
        self.skeleton: Optional[np.ndarray] = None
        self.distance_map: Optional[np.ndarray] = None
        self.G: Optional[nx.Graph] = None
        self.G_healed: Optional[nx.Graph] = None
        self.centralities: Optional[Dict[str, Dict[Any, float]]] = None
        self.criticality: Optional[Dict[Any, float]] = None
        self.ranked_nodes: Optional[List[Tuple[Any, float]]] = None
        self.simulation_results: List[Dict[str, Any]] = []
        self.metrics: Dict[str, float] = {}
        self.graph_metrics: Dict[str, float] = {}

    def _create_output_dirs(self) -> None:
        dirs = [
            "predictions",
            "masks",
            "skeleton",
            "graphs",
            "healed_graphs",
            "analytics",
            "simulations",
            "visualizations",
            "qgis",
            "reports",
        ]
        for d in dirs:
            (self.outputs_root / d).mkdir(parents=True, exist_ok=True)

    def run_postprocessing(
        self,
        predicted_mask: np.ndarray,
        min_component_area: int = 50,
    ) -> np.ndarray:
        self.predicted_mask = predicted_mask
        self.clean_mask_arr = clean_mask(
            predicted_mask,
            min_component_area=min_component_area,
            opening_kernel=3,
            closing_kernel=3,
            smooth_kernel=5,
        )
        np.save(self.outputs_root / "masks" / "clean_mask.npy", self.clean_mask_arr)
        logger.info("Postprocessing complete. Clean mask shape: %s", self.clean_mask_arr.shape)
        return self.clean_mask_arr

    def run_skeletonization(
        self,
        mask: Optional[np.ndarray] = None,
        method: str = "skeletonize",
    ) -> np.ndarray:
        input_mask = mask if mask is not None else self.clean_mask_arr
        if input_mask is None:
            raise ValueError("No mask provided for skeletonization")

        if method == "medial_axis":
            self.skeleton, self.distance_map = compute_medial_axis(input_mask, return_distance=True)
        else:
            self.skeleton = skeletonize_image(input_mask, method=method)
            _, self.distance_map = compute_medial_axis(input_mask, return_distance=True)

        from RouteResilience.graph.skeleton import save_skeleton
        save_skeleton(self.skeleton, self.outputs_root / "skeleton" / "skeleton.png")
        np.save(self.outputs_root / "skeleton" / "skeleton.npy", self.skeleton)
        logger.info("Skeletonization complete. Skeleton shape: %s", self.skeleton.shape)
        return self.skeleton

    def run_graph_extraction(
        self,
        skeleton: Optional[np.ndarray] = None,
        transform=None,
        crs=None,
    ) -> nx.Graph:
        input_skel = skeleton if skeleton is not None else self.skeleton
        if input_skel is None:
            raise ValueError("No skeleton provided for graph extraction")

        self.G = extract_road_graph(
            np.zeros_like(input_skel),
            input_skel,
            distance_map=self.distance_map,
            spacing=1.0,
            transform=transform,
            crs=crs,
        )

        graph_stem = self.outputs_root / "graphs" / "road_graph"
        saved = save_graph(self.G, graph_stem)
        logger.info("Graph extraction complete. Nodes: %d, Edges: %d",
                     self.G.number_of_nodes(), self.G.number_of_edges())
        return self.G

    def run_graph_healing(
        self,
        G: Optional[nx.Graph] = None,
        distance_threshold: float = 100.0,
        angle_threshold: float = 0.5,
        alpha: float = 1.0,
        beta: float = 2.0,
        gamma: float = 3.0,
        algorithm: str = "kruskal",
    ) -> nx.Graph:
        input_G = G if G is not None else self.G
        if input_G is None:
            raise ValueError("No graph provided for healing")

        obstacle_mask = self.clean_mask_arr if self.clean_mask_arr is not None else None

        self.G_healed = heal_graph(
            input_G,
            obstacle_mask=obstacle_mask,
            distance_threshold=distance_threshold,
            angle_threshold=angle_threshold,
            alpha=alpha,
            beta=beta,
            gamma=gamma,
            algorithm=algorithm,
        )

        graph_stem = self.outputs_root / "healed_graphs" / "healed_graph"
        save_graph(self.G_healed, graph_stem)
        logger.info("Graph healing complete. Nodes: %d, Edges: %d",
                     self.G_healed.number_of_nodes(), self.G_healed.number_of_edges())
        return self.G_healed

    def run_network_analysis(
        self,
        G: Optional[nx.Graph] = None,
    ) -> Dict[str, Dict[Any, float]]:
        input_G = G if G is not None else (self.G_healed or self.G)
        if input_G is None:
            raise ValueError("No graph for network analysis")

        self.centralities = compute_all_centralities(input_G)
        self.ranked_nodes = rank_gatekeeper_nodes(self.centralities, top_n=100)

        export_critical_nodes(
            self.ranked_nodes,
            input_G,
            self.outputs_root / "analytics" / "critical_nodes.csv",
        )

        self.graph_metrics = {
            "density": graph_density(input_G),
            "avg_degree": average_degree(input_G),
            "diameter": network_diameter(input_G),
            "efficiency": network_efficiency(input_G),
            "components": len(compute_connected_components(input_G)),
        }

        logger.info("Network analysis complete. Top gatekeeper: %s", self.ranked_nodes[0] if self.ranked_nodes else "N/A")
        return self.centralities

    def run_criticality_analysis(
        self,
        G: Optional[nx.Graph] = None,
    ) -> Dict[Any, float]:
        input_G = G if G is not None else (self.G_healed or self.G)
        if input_G is None or self.centralities is None:
            raise ValueError("Graph and centralities required for criticality analysis")

        self.criticality = compute_criticality_score(
            input_G,
            self.centralities["betweenness"],
        )

        generate_criticality_map(
            input_G,
            self.criticality,
            self.outputs_root / "analytics" / "criticality_map.geojson",
            top_k=100,
        )

        logger.info("Criticality analysis complete. Max score: %.6f",
                     max(self.criticality.values()) if self.criticality else 0)
        return self.criticality

    def run_disaster_simulation(
        self,
        G: Optional[nx.Graph] = None,
        simulation_types: Optional[List[str]] = None,
    ) -> List[Dict[str, Any]]:
        input_G = G if G is not None else (self.G_healed or self.G)
        if input_G is None:
            raise ValueError("No graph for disaster simulation")

        if simulation_types is None:
            simulation_types = ["flood", "bridge_collapse", "accident"]

        sim_dir = self.outputs_root / "simulations"
        self.simulation_results = []

        for sim_type in simulation_types:
            if sim_type == "flood":
                center = (input_G.number_of_nodes() // 2, input_G.number_of_nodes() // 2)
                result, disc = run_simulation(input_G, "flood", sim_dir, return_graph=True, center=center, radius=50)
            elif sim_type == "bridge_collapse":
                result, disc = run_simulation(input_G, "bridge_collapse", sim_dir, return_graph=True, num_bridges=5)
            elif sim_type == "accident":
                result, disc = run_simulation(input_G, "accident", sim_dir, return_graph=True, num_accidents=3)
            elif sim_type == "road_closure":
                from shapely.geometry import Polygon as SPolygon
                poly = SPolygon([(0, 0), (100, 0), (100, 100), (0, 100)])
                result, disc = run_simulation(input_G, "road_closure", sim_dir, return_graph=True, polygon=poly, probability=0.7)
            else:
                logger.warning("Unknown simulation type: %s", sim_type)
                continue
            self.simulation_results.append(result)
            self._last_disrupted_graph = disc

        logger.info("Disaster simulation complete. %d scenarios run.", len(self.simulation_results))
        return self.simulation_results

    def run_visualization(
        self,
        G_disrupted: Optional[nx.Graph] = None,
    ) -> Dict[str, Path]:
        viz_dir = self.outputs_root / "visualizations"

        disrupted = G_disrupted or getattr(self, "_last_disrupted_graph", None)

        images = generate_all_visualizations(
            image=self.image,
            ground_truth=self.ground_truth,
            predicted_mask=self.predicted_mask,
            clean_mask_arr=self.clean_mask_arr,
            skeleton=self.skeleton,
            G=self.G,
            G_healed=self.G_healed,
            betweenness=self.centralities.get("betweenness") if self.centralities else None,
            criticality=self.criticality,
            simulation_results=self.simulation_results,
            G_disrupted=disrupted,
            output_dir=viz_dir,
        )

        logger.info("Generated %d visualizations", len(images))
        return images

    def run_evaluation(
        self,
        target_mask: Optional[np.ndarray] = None,
        G_gt: Optional[nx.Graph] = None,
    ) -> Dict[str, float]:
        self.metrics = compute_all_metrics(
            pred_mask=self.clean_mask_arr,
            target_mask=target_mask,
            G_pred=self.G_healed or self.G,
            G_gt=G_gt,
        )

        export_metrics(self.metrics, self.outputs_root / "reports" / "metrics.csv")

        logger.info("Evaluation complete. IoU: %.4f, Dice: %.4f",
                     self.metrics.get("iou", 0), self.metrics.get("dice", 0))
        return self.metrics

    def run_full_pipeline(
        self,
        image: Optional[np.ndarray] = None,
        predicted_mask: Optional[np.ndarray] = None,
        ground_truth: Optional[np.ndarray] = None,
        target_mask: Optional[np.ndarray] = None,
        transform=None,
        crs=None,
        G_gt: Optional[nx.Graph] = None,
        healing_params: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        self.image = image
        self.ground_truth = ground_truth

        if predicted_mask is not None:
            self.run_postprocessing(predicted_mask)
            self.run_skeletonization()
            self.run_graph_extraction(transform=transform, crs=crs)

            hp = healing_params or {}
            self.run_graph_healing(**hp)

            self.run_network_analysis()
            self.run_criticality_analysis()
            self.run_disaster_simulation()
            self.run_visualization()
            self.run_evaluation(target_mask=target_mask, G_gt=G_gt)

        return {
            "metrics": self.metrics,
            "graph_metrics": self.graph_metrics,
            "num_nodes": self.G_healed.number_of_nodes() if self.G_healed else 0,
            "num_edges": self.G_healed.number_of_edges() if self.G_healed else 0,
            "num_simulations": len(self.simulation_results),
            "visualizations": list((self.outputs_root / "visualizations").glob("*")),
        }

    def export_qgis(self) -> Dict[str, Path]:
        qgis_dir = self.outputs_root / "qgis"
        qgis_dir.mkdir(parents=True, exist_ok=True)
        exported: Dict[str, Path] = {}

        graph_paths = list((self.outputs_root / "graphs").glob("*"))
        healed_paths = list((self.outputs_root / "healed_graphs").glob("*"))
        analytics_paths = list((self.outputs_root / "analytics").glob("*"))

        import shutil

        for f in graph_paths + healed_paths + analytics_paths:
            dest = qgis_dir / f.name
            shutil.copy2(str(f), str(dest))
            exported[f.name] = dest

        logger.info("Exported %d files to QGIS directory", len(exported))
        return exported
