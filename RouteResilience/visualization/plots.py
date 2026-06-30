from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D
import networkx as nx
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

logger = logging.getLogger("RouteResilience")

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.labelsize": 11,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.1,
})


def _ensure_dir(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def _add_colorbar(fig, ax, im, label: str = "") -> None:
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label(label, fontsize=10)
    return cbar


def plot_false_color_composite(
    image: np.ndarray,
    output_path: Path,
    title: str = "False Colour Composite",
) -> Path:
    fig, ax = plt.subplots(1, 1, figsize=(10, 10))
    if image.ndim == 3 and image.shape[0] in (3, 4):
        image = np.transpose(image, (1, 2, 0))
    img_display = np.clip(image, 0, 1) if image.max() > 0 else image
    ax.imshow(img_display)
    ax.set_title(title, fontweight="bold")
    ax.axis("off")
    _ensure_dir(output_path)
    fig.savefig(output_path, dpi=300)
    plt.close(fig)
    logger.debug("Saved FCC: %s", output_path)
    return output_path


def plot_mask_comparison(
    ground_truth: Optional[np.ndarray],
    predicted: Optional[np.ndarray],
    clean: Optional[np.ndarray],
    output_path: Path,
    title: str = "Mask Comparison",
) -> Path:
    n_cols = sum(1 for m in [ground_truth, predicted, clean] if m is not None)
    if n_cols == 0:
        return output_path

    fig, axes = plt.subplots(1, n_cols, figsize=(5 * n_cols, 5))
    if n_cols == 1:
        axes = [axes]

    col_idx = 0
    titles = ["Ground Truth", "Predicted", "Clean"]
    masks = [ground_truth, predicted, clean]

    for i, (mask, label) in enumerate(zip(masks, titles)):
        if mask is None:
            continue
        axes[col_idx].imshow(mask.squeeze(), cmap="gray", vmin=0, vmax=1)
        axes[col_idx].set_title(label, fontweight="bold")
        axes[col_idx].axis("off")
        col_idx += 1

    fig.suptitle(title, fontweight="bold", fontsize=14)
    _ensure_dir(output_path)
    fig.savefig(output_path, dpi=300)
    plt.close(fig)
    return output_path


def plot_skeleton(
    skeleton: np.ndarray,
    output_path: Path,
    title: str = "Road Skeleton",
) -> Path:
    fig, ax = plt.subplots(1, 1, figsize=(10, 10))
    ax.imshow(skeleton, cmap="binary", vmin=0, vmax=1)
    ax.set_title(title, fontweight="bold")
    ax.axis("off")
    _ensure_dir(output_path)
    fig.savefig(output_path, dpi=300)
    plt.close(fig)
    return output_path


def plot_road_graph(
    G: nx.Graph,
    output_path: Path,
    title: str = "Road Graph",
    node_color: str = "#e74c3c",
    edge_color: str = "#2c3e50",
    node_size: int = 15,
) -> Path:
    fig, ax = plt.subplots(1, 1, figsize=(12, 12))
    pos = {n: (d.get("longitude", d.get("pixel_coord", (0, 0))[1]),
               -d.get("latitude", d.get("pixel_coord", (0, 0))[0]))
           for n, d in G.nodes(data=True)}
    nx.draw_networkx_edges(G, pos, ax=ax, edge_color=edge_color, alpha=0.7, width=0.8)
    nx.draw_networkx_nodes(G, pos, ax=ax, node_color=node_color, node_size=node_size, alpha=0.8)
    ax.set_title(title, fontweight="bold")
    ax.axis("equal")
    ax.axis("off")
    _ensure_dir(output_path)
    fig.savefig(output_path, dpi=300)
    plt.close(fig)
    return output_path


def plot_healed_graph(
    G_original: nx.Graph,
    G_healed: nx.Graph,
    output_path: Path,
    title: str = "Graph Healing Result",
) -> Path:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(20, 10))

    for ax, G, lbl in [(ax1, G_original, "Before Healing"), (ax2, G_healed, "After Healing")]:
        pos = {n: (d.get("longitude", d.get("pixel_coord", (0, 0))[1]),
                   -d.get("latitude", d.get("pixel_coord", (0, 0))[0]))
               for n, d in G.nodes(data=True)}
        nx.draw_networkx_edges(G, pos, ax=ax, edge_color="#2c3e50", alpha=0.6, width=0.8)
        nx.draw_networkx_nodes(G, pos, ax=ax, node_color="#e74c3c", node_size=10, alpha=0.7)
        ax.set_title(lbl, fontweight="bold")
        ax.axis("equal")
        ax.axis("off")

    fig.suptitle(title, fontweight="bold", fontsize=14)
    _ensure_dir(output_path)
    fig.savefig(output_path, dpi=300)
    plt.close(fig)
    return output_path


def plot_connected_components(
    G: nx.Graph,
    output_path: Path,
    title: str = "Connected Components",
) -> Path:
    fig, ax = plt.subplots(1, 1, figsize=(12, 12))
    components = list(nx.connected_components(G))
    colors = plt.cm.tab20(np.linspace(0, 1, min(len(components), 20)))

    pos = {n: (d.get("longitude", d.get("pixel_coord", (0, 0))[1]),
               -d.get("latitude", d.get("pixel_coord", (0, 0))[0]))
           for n, d in G.nodes(data=True)}

    for i, comp in enumerate(components[:20]):
        color = colors[i % 20]
        subgraph = G.subgraph(comp)
        nx.draw_networkx_edges(subgraph, pos, ax=ax, edge_color=[color], alpha=0.5, width=0.8)
        nx.draw_networkx_nodes(subgraph, pos, ax=ax, node_color=[color], node_size=10)

    ax.set_title(title, fontweight="bold")
    ax.axis("equal")
    ax.axis("off")

    legend_elements = [
        mpatches.Patch(color=colors[i], label=f"CC {i+1} ({len(comp)} nodes)")
        for i, comp in enumerate(components[:10])
    ]
    ax.legend(handles=legend_elements, loc="upper right", fontsize=6)

    _ensure_dir(output_path)
    fig.savefig(output_path, dpi=300)
    plt.close(fig)
    return output_path


def plot_betweenness_heatmap(
    G: nx.Graph,
    betweenness: Dict[Any, float],
    output_path: Path,
    title: str = "Betweenness Centrality Heatmap",
) -> Path:
    fig, ax = plt.subplots(1, 1, figsize=(12, 12))

    pos = {n: (d.get("longitude", d.get("pixel_coord", (0, 0))[1]),
               -d.get("latitude", d.get("pixel_coord", (0, 0))[0]))
           for n, d in G.nodes(data=True)}

    node_list = list(G.nodes())
    values = np.array([betweenness.get(n, 0) for n in node_list])
    if values.max() > 0:
        values = values / values.max()

    nx.draw_networkx_edges(G, pos, ax=ax, edge_color="#cccccc", alpha=0.4, width=0.5)
    scatter = nx.draw_networkx_nodes(
        G, pos, ax=ax,
        node_color=values,
        node_size=[max(5, 30 * v) for v in values],
        cmap="hot",
        alpha=0.8,
    )
    _add_colorbar(fig, ax, scatter, label="Normalized Betweenness")

    ax.set_title(title, fontweight="bold")
    ax.axis("equal")
    ax.axis("off")

    _ensure_dir(output_path)
    fig.savefig(output_path, dpi=300)
    plt.close(fig)
    return output_path


def plot_critical_nodes(
    G: nx.Graph,
    criticality: Dict[Any, float],
    output_path: Path,
    title: str = "Critical Gatekeeper Nodes",
    top_k: int = 50,
) -> Path:
    fig, ax = plt.subplots(1, 1, figsize=(12, 12))

    pos = {n: (d.get("longitude", d.get("pixel_coord", (0, 0))[1]),
               -d.get("latitude", d.get("pixel_coord", (0, 0))[0]))
           for n, d in G.nodes(data=True)}

    nx.draw_networkx_edges(G, pos, ax=ax, edge_color="#cccccc", alpha=0.3, width=0.5)

    sorted_nodes = sorted(criticality.items(), key=lambda x: x[1], reverse=True)
    top_nodes = set(n for n, _ in sorted_nodes[:top_k])

    regular_nodes = [n for n in G.nodes() if n not in top_nodes]
    if regular_nodes:
        nx.draw_networkx_nodes(G, pos, ax=ax, nodelist=regular_nodes,
                               node_color="#95a5a6", node_size=5, alpha=0.4)

    scores = [criticality[n] for n in top_nodes]
    scatter = nx.draw_networkx_nodes(
        G, pos, ax=ax,
        nodelist=list(top_nodes),
        node_color=scores,
        node_size=[max(20, 80 * criticality[n] / max(scores)) if scores else 20 for n in top_nodes],
        cmap="inferno",
        alpha=0.9,
    )
    _add_colorbar(fig, ax, scatter, label="Criticality Score")

    ax.set_title(title, fontweight="bold")
    ax.axis("equal")
    ax.axis("off")

    _ensure_dir(output_path)
    fig.savefig(output_path, dpi=300)
    plt.close(fig)
    return output_path


def plot_disaster_simulation(
    G_original: nx.Graph,
    G_disrupted: nx.Graph,
    output_path: Path,
    title: str = "Disaster Simulation",
    simulation_name: str = "Disaster",
) -> Path:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(20, 10))

    pos = {n: (d.get("longitude", d.get("pixel_coord", (0, 0))[1]),
               -d.get("latitude", d.get("pixel_coord", (0, 0))[0]))
           for n, d in G_original.nodes(data=True)}

    nx.draw_networkx_edges(G_original, pos, ax=ax1, edge_color="#27ae60", alpha=0.6, width=0.8)
    nx.draw_networkx_nodes(G_original, pos, ax=ax1, node_color="#2ecc71", node_size=8, alpha=0.7)
    ax1.set_title(f"Original Network", fontweight="bold")
    ax1.axis("equal")
    ax1.axis("off")

    remaining_nodes = set(G_disrupted.nodes())
    removed_nodes = set(G_original.nodes()) - remaining_nodes

    nx.draw_networkx_edges(G_disrupted, pos, ax=ax2, edge_color="#e74c3c", alpha=0.5, width=0.8)
    nx.draw_networkx_nodes(G_disrupted, pos, ax=ax2, nodelist=list(remaining_nodes),
                           node_color="#e74c3c", node_size=8, alpha=0.7)
    if removed_nodes:
        nx.draw_networkx_nodes(G_original, pos, ax=ax2, nodelist=list(removed_nodes),
                               node_color="#7f8c8d", node_size=20, alpha=0.3,
                               label="Failed")

    ax2.set_title(f"After {simulation_name}", fontweight="bold")
    ax2.axis("equal")
    ax2.axis("off")

    fig.suptitle(title, fontweight="bold", fontsize=14)
    _ensure_dir(output_path)
    fig.savefig(output_path, dpi=300)
    plt.close(fig)
    return output_path


def plot_route_comparison(
    G: nx.Graph,
    paths: List[Tuple[List[Any], str]],
    output_path: Path,
    title: str = "Route Comparison",
) -> Path:
    fig, ax = plt.subplots(1, 1, figsize=(12, 12))

    pos = {n: (d.get("longitude", d.get("pixel_coord", (0, 0))[1]),
               -d.get("latitude", d.get("pixel_coord", (0, 0))[0]))
           for n, d in G.nodes(data=True)}

    nx.draw_networkx_edges(G, pos, ax=ax, edge_color="#ecf0f1", alpha=0.3, width=0.5)
    nx.draw_networkx_nodes(G, pos, ax=ax, node_color="#bdc3c7", node_size=5, alpha=0.4)

    colors = ["#3498db", "#e74c3c", "#2ecc71", "#f39c12", "#9b59b6"]
    for i, (path, label) in enumerate(paths):
        if len(path) < 2:
            continue
        edge_list = [(path[j], path[j + 1]) for j in range(len(path) - 1)]
        color = colors[i % len(colors)]
        nx.draw_networkx_edges(
            G, pos, ax=ax,
            edgelist=[e for e in edge_list if G.has_edge(*e)],
            edge_color=color, width=2.0, alpha=0.9, label=label,
        )

    ax.set_title(title, fontweight="bold")
    ax.legend(fontsize=8)
    ax.axis("equal")
    ax.axis("off")

    _ensure_dir(output_path)
    fig.savefig(output_path, dpi=300)
    plt.close(fig)
    return output_path


def plot_connectivity_before_after(
    G_before: nx.Graph,
    G_after: nx.Graph,
    output_path: Path,
    title: str = "Connectivity: Before vs After Healing",
) -> Path:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(20, 10))

    pos = {n: (d.get("longitude", d.get("pixel_coord", (0, 0))[1]),
               -d.get("latitude", d.get("pixel_coord", (0, 0))[0]))
           for n, d in G_before.nodes(data=True)}

    components_before = list(nx.connected_components(G_before))
    colors = plt.cm.Set1(np.linspace(0, 1, max(len(components_before), 1)))
    for i, comp in enumerate(components_before):
        sg = G_before.subgraph(comp)
        c = colors[i % len(colors)]
        nx.draw_networkx_edges(sg, pos, ax=ax1, edge_color=[c], alpha=0.5, width=0.7)
        nx.draw_networkx_nodes(sg, pos, ax=ax1, node_color=[c], node_size=8)
    ax1.set_title(f"Before ({len(components_before)} components)", fontweight="bold")
    ax1.axis("equal")
    ax1.axis("off")

    components_after = list(nx.connected_components(G_after))
    for i, comp in enumerate(components_after):
        sg = G_after.subgraph(comp)
        c = colors[i % len(colors)]
        nx.draw_networkx_edges(sg, pos, ax=ax2, edge_color=[c], alpha=0.5, width=0.7)
        nx.draw_networkx_nodes(sg, pos, ax=ax2, node_color=[c], node_size=8)
    ax2.set_title(f"After ({len(components_after)} components)", fontweight="bold")
    ax2.axis("equal")
    ax2.axis("off")

    fig.suptitle(title, fontweight="bold", fontsize=14)
    _ensure_dir(output_path)
    fig.savefig(output_path, dpi=300)
    plt.close(fig)
    return output_path


def plot_resilience(
    simulation_results: List[Dict[str, Any]],
    output_path: Path,
    title: str = "Network Resilience Analysis",
) -> Path:
    if not simulation_results:
        logger.warning("No simulation results to plot")
        return output_path

    fig, axes = plt.subplots(2, 2, figsize=(14, 12))

    sim_names = [r.get("simulation_type", f"Sim {i+1}") for i, r in enumerate(simulation_results)]
    resilience = [r.get("resilience_index", 0) for r in simulation_results]
    efficiency = [r.get("efficiency_retained", 0) for r in simulation_results]
    connectivity = [r.get("connectivity_ratio", 0) for r in simulation_results]

    x = np.arange(len(sim_names))
    width = 0.25

    ax = axes[0, 0]
    bars1 = ax.bar(x - width, resilience, width, label="Resilience", color="#3498db")
    bars2 = ax.bar(x, efficiency, width, label="Efficiency Retained", color="#2ecc71")
    bars3 = ax.bar(x + width, connectivity, width, label="Connectivity", color="#e74c3c")
    ax.set_ylabel("Score")
    ax.set_title("Resilience Metrics by Scenario", fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(sim_names, rotation=30, ha="right")
    ax.legend(fontsize=8)
    ax.set_ylim(0, 1.1)

    ax = axes[0, 1]
    components_before = [r.get("original_components", 0) for r in simulation_results]
    components_after = [r.get("disrupted_components", 0) for r in simulation_results]
    ax.bar(x - width / 2, components_before, width, label="Before", color="#3498db")
    ax.bar(x + width / 2, components_after, width, label="After", color="#e74c3c")
    ax.set_ylabel("Connected Components")
    ax.set_title("Component Count", fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(sim_names, rotation=30, ha="right")
    ax.legend(fontsize=8)

    ax = axes[1, 0]
    lcc_before = [r.get("original_lcc_size", 0) for r in simulation_results]
    lcc_after = [r.get("disrupted_lcc_size", 0) for r in simulation_results]
    ax.bar(x - width / 2, lcc_before, width, label="Before", color="#3498db")
    ax.bar(x + width / 2, lcc_after, width, label="After", color="#e74c3c")
    ax.set_ylabel("LCC Size (nodes)")
    ax.set_title("Largest Connected Component", fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(sim_names, rotation=30, ha="right")
    ax.legend(fontsize=8)

    ax = axes[1, 1]
    travel_delays = [r.get("travel_delay", 0) for r in simulation_results]
    ax.plot(sim_names, travel_delays, "o-", color="#f39c12", linewidth=2, markersize=8)
    ax.set_ylabel("Travel Delay")
    ax.set_title("Travel Delay Increase", fontweight="bold")
    ax.set_xticks(range(len(sim_names)))
    ax.set_xticklabels(sim_names, rotation=30, ha="right")
    ax.grid(True, alpha=0.3)

    fig.suptitle(title, fontweight="bold", fontsize=16)
    _ensure_dir(output_path)
    fig.savefig(output_path, dpi=300)
    plt.close(fig)
    return output_path


def generate_all_visualizations(
    image: Optional[np.ndarray] = None,
    ground_truth: Optional[np.ndarray] = None,
    predicted_mask: Optional[np.ndarray] = None,
    clean_mask_arr: Optional[np.ndarray] = None,
    skeleton: Optional[np.ndarray] = None,
    G: Optional[nx.Graph] = None,
    G_healed: Optional[nx.Graph] = None,
    betweenness: Optional[Dict[Any, float]] = None,
    criticality: Optional[Dict[Any, float]] = None,
    simulation_results: Optional[List[Dict[str, Any]]] = None,
    G_disrupted: Optional[nx.Graph] = None,
    output_dir: Path = Path("outputs/visualizations"),
) -> Dict[str, Path]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    generated: Dict[str, Path] = {}

    if image is not None:
        generated["fcc"] = plot_false_color_composite(image, output_dir / "01_fcc.png")

    if any(m is not None for m in [ground_truth, predicted_mask, clean_mask_arr]):
        generated["masks"] = plot_mask_comparison(
            ground_truth, predicted_mask, clean_mask_arr,
            output_dir / "02_mask_comparison.png",
        )

    if skeleton is not None:
        generated["skeleton"] = plot_skeleton(skeleton, output_dir / "03_skeleton.png")

    if G is not None:
        generated["graph"] = plot_road_graph(G, output_dir / "04_road_graph.png")
        generated["components"] = plot_connected_components(G, output_dir / "05_connected_components.png")

    if G is not None and G_healed is not None:
        generated["healed"] = plot_healed_graph(G, G_healed, output_dir / "06_healed_graph.png")
        generated["connectivity"] = plot_connectivity_before_after(G, G_healed, output_dir / "07_connectivity_before_after.png")

    if betweenness is not None and G is not None:
        generated["betweenness"] = plot_betweenness_heatmap(G, betweenness, output_dir / "08_betweenness_heatmap.png")

    if criticality is not None and G is not None:
        generated["critical"] = plot_critical_nodes(G, criticality, output_dir / "09_critical_nodes.png")

    if G is not None and G_disrupted is not None:
        generated["disaster"] = plot_disaster_simulation(G, G_disrupted, output_dir / "10_disaster_simulation.png")

    if simulation_results:
        generated["resilience"] = plot_resilience(simulation_results, output_dir / "11_resilience_plot.png")

    logger.info("Generated %d visualizations in %s", len(generated), output_dir)
    return generated
