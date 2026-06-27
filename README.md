# 🛰️ Mahakash RouteResilience System

> **ISRO Bharatiya Antariksh Hackathon** — Urban Network Resilience Platform  
> *High Fidelity Routable Road Topology from LISS-4 Satellite Imagery*

---

## 📋 Table of Contents

- [Overview](#overview)
- [System Architecture](#system-architecture)
- [Pipeline Workflow](#pipeline-workflow)
- [Mathematical Foundations](#mathematical-foundations)
  - [1. False Colour Composite](#1-false-colour-composite)
  - [2. Semantic Segmentation](#2-semantic-segmentation)
  - [3. Post-Processing (Morphological Operations)](#3-post-processing-morphological-operations)
  - [4. Skeletonization](#4-skeletonization)
  - [5. Graph Extraction](#5-graph-extraction)
  - [6. Graph Healing](#6-graph-healing)
  - [7. Network Centrality Analysis](#7-network-centrality-analysis)
  - [8. Criticality Score](#8-criticality-score)
  - [9. Disaster Simulation & Resilience Index](#9-disaster-simulation--resilience-index)
  - [10. Evaluation Metrics](#10-evaluation-metrics)
- [Repository Structure](#repository-structure)
- [Installation](#installation)
- [Usage](#usage)
- [Outputs](#outputs)
- [Dashboard](#dashboard)
- [Deliverables](#deliverables)
- [License](#license)

---

## Overview

Mahakash RouteResilience System transforms **ISRO LISS-4 satellite imagery** into a complete **urban network resilience analysis platform**. Starting from raw multi-spectral bands, the pipeline performs:

1. **False Colour Composite (FCC)** generation
2. **Semantic Segmentation** of road networks
3. **Post-Processing** for mask refinement
4. **Skeletonization** to extract road centerlines
5. **Graph Extraction** converting pixels to NetworkX graphs
6. **Graph Healing** reconnecting broken road segments
7. **Network Analysis** identifying bottlenecks and gatekeeper nodes
8. **Disaster Simulation** testing network resilience under failures
9. **Interactive Dashboard** for visualization and GIS export

---

## System Architecture

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                          LISS-4 Satellite Imagery                           │
│                    (BAND2, BAND3, BAND4 — 5.8m resolution)                   │
└─────────────────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                        Dataset Discovery & Loading                          │
│                    Scene validation, tile generation, caching                │
└─────────────────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                         False Colour Composite                              │
│                         R=BAND4, G=BAND3, B=BAND2                           │
└─────────────────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                     Deep Learning Segmentation Model                         │
│                          (U-Net / DeepLabV3+)                                │
└─────────────────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                         Post-Processing                                     │
│  Opening → Closing → Noise Removal → CC Filter → Hole Fill → Edge Smooth    │
└─────────────────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                          Skeletonization                                     │
│             skeletonize() / medial_axis() → road centerlines                 │
└─────────────────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                          Graph Extraction (Skan + NetworkX)                  │
│        Nodes: intersections & endpoints | Edges: road segments               │
└─────────────────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                            Graph Healing                                     │
│    KDTree Endpoint Search → Candidate Edge Generation → MST (Kruskal/Prim)   │
└─────────────────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                          Network Analysis                                    │
│  Betweenness | Closeness | Eigenvector | PageRank | Gatekeeper Ranking       │
└─────────────────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                        Criticality Score                                     │
│   0.5×Betweenness + 0.3×EfficiencyLoss + 0.2×TravelDistanceIncrease          │
└─────────────────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                         Disaster Simulation                                  │
│     Flood | Bridge Collapse | Accident | Road Closure → Resilience Index     │
└─────────────────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                     Visualization & Dashboard                                │
│      Matplotlib | Folium | Streamlit | GeoJSON | Shapefile Export            │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## Pipeline Workflow

```
                    ┌───────────────┐
                    │  LISS-4 Data  │
                    └───────┬───────┘
                            │
                    ┌───────▼───────┐
                    │   Discovery   │
                    └───────┬───────┘
                            │
              ┌─────────────┼─────────────┐
              │             │             │
        ┌─────▼────┐ ┌─────▼────┐ ┌─────▼────┐
        │ Tiling   │ │ Masking  │ │ Caching  │
        └─────┬────┘ └─────┬────┘ └─────┬────┘
              │             │             │
              └─────────────┼─────────────┘
                            │
                    ┌───────▼───────┐
                    │   Dataset     │
                    └───────┬───────┘
                            │
                    ┌───────▼───────┐
                    │  Segmentation │
                    └───────┬───────┘
                            │
                    ┌───────▼───────┐
                    │ Postprocess   │
                    └───────┬───────┘
                            │
                    ┌───────▼───────┐
                    │ Skeletonize   │
                    └───────┬───────┘
                            │
                    ┌───────▼───────┐
                    │ Graph Extract │
                    └───────┬───────┘
                            │
                    ┌───────▼───────┐
                    │ Graph Heal    │
                    └───────┬───────┘
                            │
              ┌─────────────┼─────────────┐
              │             │             │
        ┌─────▼────┐ ┌─────▼────┐ ┌─────▼────┐
        │ Centrality│ Criticality│ Simulation │
        └─────┬────┘ └─────┬────┘ └─────┬────┘
              │             │             │
              └─────────────┼─────────────┘
                            │
                    ┌───────▼───────┐
                    │ Visualization │
                    └───────┬───────┘
                            │
                    ┌───────▼───────┐
                    │   Dashboard   │
                    └───────────────┘
```

---

## Mathematical Foundations

### 1. False Colour Composite

The FCC combines three spectral bands to create a false-color representation:

$$\text{FCC}(x,y) = \begin{bmatrix} R(x,y) \\ G(x,y) \\ B(x,y) \end{bmatrix} = \begin{bmatrix} \text{BAND4}(x,y) \\ \text{BAND3}(x,y) \\ \text{BAND2}(x,y) \end{bmatrix}$$

Normalization is applied per tile:

$$I_{\text{norm}}(x,y) = \frac{I(x,y) - I_{\min}}{I_{\max} - I_{\min}}$$

Optionally, CLAHE (Contrast Limited Adaptive Histogram Equalization) is applied:

$$I_{\text{CLAHE}}(x,y) = \text{CLAHE}(I_{\text{norm}}(x,y), \text{clipLimit}=2.0, \text{gridSize}=(8,8))$$

### 2. Semantic Segmentation

Road segmentation is formulated as a pixel-wise binary classification problem. For each pixel $p$ with intensity $I(p)$:

$$P(y_p = 1 \mid I(p); \theta) = \sigma(f_\theta(I(p)))$$

where $f_\theta$ is a deep neural network (U-Net / DeepLabV3+) and $\sigma$ is the sigmoid function.

The model is trained to minimize the **Dice Loss** combined with **Binary Cross-Entropy**:

$$\mathcal{L} = \alpha \cdot \mathcal{L}_{\text{Dice}} + (1-\alpha) \cdot \mathcal{L}_{\text{BCE}}$$

$$\mathcal{L}_{\text{Dice}} = 1 - \frac{2 \sum_{i} p_i g_i + \epsilon}{\sum_{i} p_i + \sum_{i} g_i + \epsilon}$$

$$\mathcal{L}_{\text{BCE}} = -\frac{1}{N} \sum_{i} \left[ g_i \log(p_i) + (1-g_i) \log(1-p_i) \right]$$

where $p_i$ is the predicted probability, $g_i$ is the ground truth label, and $\epsilon$ is a smoothing factor.

### 3. Post-Processing (Morphological Operations)

#### Morphological Opening
Removes small noise and separates weakly connected objects:

$$A \circ B = (A \ominus B) \oplus B$$

where $\ominus$ is erosion and $\oplus$ is dilation with structuring element $B$.

#### Morphological Closing
Fills small holes and gaps:

$$A \bullet B = (A \oplus B) \ominus B$$

#### Connected Component Filtering
Removes components with area below threshold $\tau$:

$$\text{Filtered} = \bigcup_{i: \text{area}(C_i) \geq \tau} C_i$$

where $C_i$ is the $i$-th connected component.

#### Hole Filling
Binary hole filling using morphological reconstruction:

$$H = \text{imfill}(A)$$

### 4. Skeletonization

#### Standard Skeletonization
Uses the Zhang-Suen thinning algorithm:

$$S = \text{skeletonize}(M)$$

iteratively removing boundary pixels while preserving connectivity.

#### Medial Axis Transform
Computes the set of points with at least two closest points on the boundary:

$$\text{MAT}(M) = \left\{ p \in M \mid \exists q_1, q_2 \in \partial M, q_1 \neq q_2 : d(p, q_1) = d(p, q_2) = \min_{b \in \partial M} d(p, b) \right\}$$

The distance map $D(p)$ stores the distance from each skeleton point to the nearest boundary:

$$D(p) = \min_{b \in \partial M} \|p - b\|_2$$

Road width is estimated as $w(p) = 2 \cdot D(p)$.

### 5. Graph Extraction

The skeleton $S$ is converted to a graph $G = (V, E)$ using Skan's branch analysis.

Each node $v \in V$ contains:

$$\text{coord}(v) = (y, x) \in \mathbb{Z}^2$$

$$\text{degree}(v) = \deg(v)$$

$$\text{component}(v) = \text{connected component ID}$$

Each edge $e = (u, v) \in E$ contains:

$$\text{length}(e) = \sum_{k=1}^{n-1} \sqrt{(y_{k+1} - y_k)^2 + (x_{k+1} - x_k)^2}$$

$$\text{orientation}(e) = \frac{1}{n-1} \sum_{k=1}^{n-1} \arctan\left(\frac{y_{k+1} - y_k}{x_{k+1} - x_k}\right)$$

$$\text{curvature}(e) = \frac{\sum_{k=2}^{n-1} |\theta_k - \theta_{k-1}|}{\text{length}(e)}$$

$$\text{width}(e) = \frac{1}{n} \sum_{k=1}^{n} w(p_k)$$

$$\text{weight}(e) = \frac{\text{length}(e)}{\text{width}(e)}$$

where $p_k$ are the pixel coordinates along the edge path and $\theta_k$ is the angle at point $p_k$.

### 6. Graph Healing

#### Endpoint Detection
Nodes with degree 1 are identified as endpoints requiring connection:

$$\text{Endpoints} = \{ v \in V \mid \deg(v) = 1 \}$$

#### KDTree Candidate Search
For each endpoint $e_i$, the $k$ nearest endpoints are found using KDTree:

$$\mathcal{N}(e_i) = \{ e_j \mid d(e_i, e_j) < \tau_d, j \neq i \}$$

where $\tau_d$ is the distance threshold.

#### Edge Cost Function
The cost of connecting endpoints $u$ and $v$ is:

$$\text{Cost}(u, v) = \alpha \cdot d(u, v) + \beta \cdot A(u, v) + \gamma \cdot \kappa(u, v)$$

- **Distance term**: $d(u, v) = \| \text{coord}(u) - \text{coord}(v) \|_2$
- **Angular term**: $A(u, v) = \frac{|\theta_{uv} - \theta_u| + |\theta_{uv} - \theta_v + \pi|}{2\pi}$
- **Curvature term**: $\kappa(u, v) = \frac{A(u, v)}{d(u, v)}$

Default coefficients: $\alpha = 1.0$, $\beta = 2.0$, $\gamma = 3.0$

#### Obstacle Checking
A candidate edge is valid only if no obstacle pixels lie along the line segment:

$$\text{Valid}(u, v) \iff \forall t \in [0, 1], M(\text{lerp}(\text{coord}(u), \text{coord}(v), t)) = 0$$

#### Minimum Spanning Tree (Kruskal's Algorithm)
Sorts all candidate edges by cost and adds them greedily if they connect different components:

$$\text{Healed} = \text{MST}(G \cup C)$$

The Disjoint Set Union (DSU) data structure tracks components with **union by rank** and **path compression**:

$$ \text{Find}(x) = \begin{cases} x & \text{if } \text{parent}[x] = x \\ \text{Find}(\text{parent}[x]) & \text{otherwise} \end{cases} $$

$$ \text{Union}(x, y) = \begin{cases} \text{parent}[r_x] = r_y & \text{if } \text{rank}[r_x] < \text{rank}[r_y] \\ \text{parent}[r_y] = r_x & \text{if } \text{rank}[r_x] > \text{rank}[r_y] \\ \text{parent}[r_y] = r_x,\ \text{rank}[r_x]++ & \text{otherwise} \end{cases} $$

where $r_x = \text{Find}(x)$ and $r_y = \text{Find}(y)$.

### 7. Network Centrality Analysis

#### Betweenness Centrality
Measures the fraction of shortest paths passing through a node:

$$C_B(v) = \sum_{s \neq v \neq t \in V} \frac{\sigma_{st}(v)}{\sigma_{st}}$$

where $\sigma_{st}$ is the total number of shortest paths from $s$ to $t$, and $\sigma_{st}(v)$ is the number passing through $v$.

#### Closeness Centrality
Measures the inverse of average shortest path distance:

$$C_C(v) = \frac{n-1}{\sum_{u \neq v} d(v, u)}$$

#### Eigenvector Centrality
A node's importance is proportional to the sum of its neighbors' centralities:

$$C_E(v) = \frac{1}{\lambda} \sum_{u \in \mathcal{N}(v)} C_E(u)$$

where $\lambda$ is the largest eigenvalue of the adjacency matrix $A$:

$$A \cdot \mathbf{x} = \lambda \mathbf{x}$$

#### PageRank
Computes importance using the random surfer model:

$$\text{PR}(v) = \frac{1-d}{N} + d \sum_{u \in \mathcal{N}(v)} \frac{\text{PR}(u)}{\deg(u)}$$

where $d = 0.85$ is the damping factor.

### 8. Criticality Score

The combined criticality score for each node integrates three metrics:

$$\boxed{\text{Criticality}(v) = 0.5 \cdot \hat{C}_B(v) + 0.3 \cdot \hat{E}_{\text{loss}}(v) + 0.2 \cdot \hat{T}_{\text{inc}}(v)}$$

- **Normalized Betweenness**: $\hat{C}_B(v) = \frac{C_B(v)}{\max_{u} C_B(u)}$
- **Efficiency Loss**: $\hat{E}_{\text{loss}}(v) = \frac{E(G) - E(G \setminus \{v\})}{\max_{u} (E(G) - E(G \setminus \{u\}))}$
- **Travel Distance Increase**: $\hat{T}_{\text{inc}}(v) = \frac{\text{APL}(G \setminus \{v\}) - \text{APL}(G)}{\max_{u} (\text{APL}(G \setminus \{u\}) - \text{APL}(G))}$

where $E(G)$ is the network efficiency and $\text{APL}(G)$ is the average path length.

Network efficiency is defined as:

$$E(G) = \frac{1}{n(n-1)} \sum_{u \neq v} \frac{1}{d(u, v)}$$

### 9. Disaster Simulation & Resilience Index

#### Simulation Types

| Type | Description | Method |
|------|-------------|--------|
| **Flood** | Nodes within a circular region fail with probability $p$ | $P(\text{fail} \mid d < r) = p$ |
| **Bridge Collapse** | High-degree edges are removed | Remove $k$ edges with $\max(\deg(u), \deg(v)) \geq \tau$ |
| **Accident** | High-betweenness nodes fail | Remove $k$ nodes with highest $C_B(v)$ and $\deg(v) > 1$ |
| **Road Closure** | Edges in a polygon region fail with probability $p$ | $P(\text{fail} \mid \text{edge} \cap \text{polygon} \neq \emptyset) = p$ |

#### Resilience Index

After each simulation, the Resilience Index is computed:

$$\boxed{R = 0.4 \cdot R_{\text{conn}} + 0.3 \cdot R_{\text{eff}} + 0.3 \cdot R_{\text{path}}}$$

- **Connectivity Ratio**: $R_{\text{conn}} = \frac{|\text{LCC}_{\text{disrupted}}|}{|\text{LCC}_{\text{original}}|}$
- **Efficiency Retained**: $R_{\text{eff}} = \frac{E(G_{\text{disrupted}})}{E(G_{\text{original}})}$
- **Path Length Ratio**: $R_{\text{path}} = \min\left(\frac{\text{APL}(G_{\text{original}})}{\text{APL}(G_{\text{disrupted}})}, 2.0\right)$

where LCC is the Largest Connected Component.

$R \in [0, 1]$ with $R = 1$ indicating perfect resilience and $R = 0$ indicating complete network failure.

### 10. Evaluation Metrics

#### IoU (Intersection over Union)

$$\text{IoU} = \frac{|A \cap B|}{|A \cup B|} = \frac{TP}{TP + FP + FN}$$

#### Dice Coefficient

$$\text{Dice} = \frac{2|A \cap B|}{|A| + |B|} = \frac{2 \cdot TP}{2 \cdot TP + FP + FN}$$

#### Precision & Recall

$$\text{Precision} = \frac{TP}{TP + FP}, \quad \text{Recall} = \frac{TP}{TP + FN}$$

#### Relaxed IoU
Allows a tolerance of $t$ pixels:

$$\text{IoU}_t = \frac{|A \cap (B \oplus D_t)|}{|A \cup B|}$$

where $D_t$ is a disk of radius $t$ and $\oplus$ is morphological dilation.

#### Graph Similarity

$$\text{Sim}(G_1, G_2) = 0.5 \cdot \frac{\min(|V_1|, |V_2|)}{\max(|V_1|, |V_2|)} + 0.5 \cdot \frac{\min(|E_1|, |E_2|)}{\max(|E_1|, |E_2|)}$$

---

## Repository Structure

```
RouteResilience/
├── __init__.py              # Package exports (76 functions)
├── config.py                # Dataset configuration
├── dataset.py               # ISRO LISS-4 dataset loader
├── discovery.py             # Scene discovery from directory structure
├── masking.py               # Mask loading (GeoJSON, Shapefile, Raster)
├── tiling.py                # Tile generation from bands
├── transforms.py            # Image normalization & augmentation
├── utils.py                 # Logging & summary utilities
├── validation.py            # Scene validation checks
├── cache.py                 # Caching system (MD5-keyed)
│
├── postprocessing/          # Mask refinement
│   ├── __init__.py
│   └── cleaner.py           # Opening, Closing, CC filter, Hole fill, Smooth
│
├── graph/                   # Skeleton & graph extraction
│   ├── __init__.py
│   ├── skeleton.py          # skeletonize(), medial_axis()
│   └── extractor.py         # Skan → NetworkX graph, GeoJSON export
│
├── healing/                 # Graph healing
│   ├── __init__.py
│   └── healer.py            # KDTree, DSU, Kruskal/Prim MST, edge cost
│
├── analytics/               # Network analysis
│   ├── __init__.py
│   ├── network.py           # Centrality metrics, gatekeeper ranking
│   └── criticality.py       # Criticality Score, GeoJSON map export
│
├── simulation/              # Disaster simulation
│   ├── __init__.py
│   └── disaster.py          # Flood, Bridge Collapse, Accident, Resilience Index
│
├── visualization/           # Publication-quality plots
│   ├── __init__.py
│   └── plots.py             # 15 visualization types (300 DPI)
│
├── evaluation/              # Performance metrics
│   ├── __init__.py
│   └── metrics.py           # IoU, Dice, graph similarity, relaxed IoU
│
├── dashboard/               # Streamlit dashboard
│   ├── __init__.py
│   └── app.py               # Interactive dashboard with 10 tabs
│
└── pipeline.py              # RouteResiliencePipeline orchestrator

run_pipeline.py              # Example end-to-end execution script
```

---

## Installation

### Prerequisites

- Python 3.11+
- PyTorch (for deep learning segmentation)
- GDAL (for GeoTIFF I/O)

### Setup

```bash
# Clone the repository
git clone https://github.com/RespectedBibaswanSarkar/MahakashRouteResilience_System.git
cd MahakashRouteResilience_System

# Create virtual environment (recommended)
python -m venv venv
source venv/bin/activate   # Linux/Mac
# or
venv\Scripts\activate      # Windows

# Install dependencies
pip install -r requirements.txt
```

### Required Dependencies

```
torch>=2.0.0
rasterio>=1.3.0
numpy>=1.24.0
opencv-python>=4.8.0
scikit-image>=0.22.0
networkx>=3.1
scikit-learn>=1.3.0
scipy>=1.11.0
shapely>=2.0.0
geopandas>=0.14.0
matplotlib>=3.7.0
folium>=0.15.0
streamlit>=1.28.0
skan>=0.12.0
pandas>=2.0.0
```

---

## Usage

### 1. Full Pipeline Execution

```bash
python run_pipeline.py
```

This executes: Post-processing → Skeletonization → Graph Extraction → Graph Healing → Network Analysis → Criticality Analysis → Disaster Simulation → Visualization → Evaluation.

### 2. Programmatic Usage

```python
from RouteResilience import RouteResiliencePipeline
from RouteResilience.config import DatasetConfig
import numpy as np

# Initialize pipeline
pipeline = RouteResiliencePipeline(
    outputs_root=Path("outputs"),
    device="cpu",
)

# Load your predicted mask (from deep learning model)
predicted_mask = np.load("path/to/prediction.npy")

# Run full pipeline
pipeline.run_postprocessing(predicted_mask)
pipeline.run_skeletonization(method="skeletonize")
pipeline.run_graph_extraction()
pipeline.run_graph_healing(distance_threshold=100.0)
pipeline.run_network_analysis()
pipeline.run_criticality_analysis()
pipeline.run_disaster_simulation()
pipeline.run_visualization()
pipeline.run_evaluation(target_mask=ground_truth)

# Export for GIS
pipeline.export_qgis()
```

### 3. Launch Dashboard

```bash
streamlit run RouteResilience/dashboard/app.py
```

Then open **http://localhost:8501** in your browser.

---

## Outputs

After running the pipeline, the following directory structure is created:

```
outputs/
├── predictions/            # Raw model predictions
├── masks/                  # clean_mask.npy
├── skeleton/               # skeleton.png, skeleton.npy
├── graphs/                 # road_graph.{gpickle,graphml,geojson}
├── healed_graphs/          # healed_graph.{gpickle,graphml,geojson}
├── analytics/              # critical_nodes.csv, criticality_map.geojson
├── simulations/            # simulation_results.json, travel_delay.csv
├── visualizations/         # 11 publication-quality figures (300 DPI)
│   ├── 01_fcc.png
│   ├── 02_mask_comparison.png
│   ├── 03_skeleton.png
│   ├── 04_road_graph.png
│   ├── 05_connected_components.png
│   ├── 06_healed_graph.png
│   ├── 07_connectivity_before_after.png
│   ├── 08_betweenness_heatmap.png
│   ├── 09_critical_nodes.png
│   ├── 10_disaster_simulation.png
│   └── 11_resilience_plot.png
├── qgis/                   # QGIS-ready GeoJSON, GraphML, GPickle
└── reports/                # metrics.csv
```

---

## Dashboard

The Streamlit dashboard provides 10 interactive tabs:

| Tab | Content |
|-----|---------|
| 🛰️ **Satellite Image** | False Colour Composite viewer |
| 🛣️ **Road Segmentation** | GT vs Predicted vs Clean mask comparison |
| 🦴 **Skeleton** | Road centerlines visualization |
| 📊 **Road Graph** | NetworkX graph + connected components |
| 🔗 **Healed Graph** | Before/after healing comparison |
| 🔥 **Criticality Heatmap** | Betweenness centrality heatmap |
| 🚪 **Gatekeeper Nodes** | Top 100 ranked critical intersections |
| 🌊 **Disaster Simulation** | 3 scenarios with resilience metrics |
| 📈 **Metrics** | IoU, Dice, Precision, Recall, F1 |
| 📥 **Downloads** | GIS-ready GeoJSON, GraphML, Shapefile |

---

## Deliverables

| # | Deliverable | Status |
|---|-------------|--------|
| ✔ | High Fidelity Routable Road Topology | ✅ |
| ✔ | Quantitative Criticality Map | ✅ |
| ✔ | Gatekeeper Node Ranking (CSV + Interactive Map) | ✅ |
| ✔ | Disaster Simulation (Node/Edge/Polygon failures) | ✅ |
| ✔ | Resilience Index (Network robustness score) | ✅ |
| ✔ | Interactive Dashboard (Streamlit + Leaflet) | ✅ |
| ✔ | GIS Outputs (GeoJSON, GraphML, Shapefile, GeoPackage) | ✅ |
| ✔ | Publication Figures (PNG, SVG, PDF — 300 DPI) | ✅ |

---

## Mathematical Notation Reference

| Symbol | Meaning |
|--------|---------|
| $\oplus$ | Morphological dilation |
| $\ominus$ | Morphological erosion |
| $\circ$ | Morphological opening |
| $\bullet$ | Morphological closing |
| $d(u, v)$ | Euclidean distance between $u$ and $v$ |
| $\sigma_{st}$ | Number of shortest paths from $s$ to $t$ |
| $\text{APL}(G)$ | Average path length of graph $G$ |
| $E(G)$ | Network efficiency of graph $G$ |
| $\text{LCC}(G)$ | Largest connected component of graph $G$ |
| $G \setminus \{v\}$ | Graph $G$ with node $v$ removed |
| $C_B(v)$ | Betweenness centrality of node $v$ |
| $C_C(v)$ | Closeness centrality of node $v$ |
| $C_E(v)$ | Eigenvector centrality of node $v$ |
| $\text{PR}(v)$ | PageRank of node $v$ |

---

## License

This project is developed for the **ISRO Bharatiya Antariksh Hackathon**.

© 2025 Bibaswan Sarkar. All Rights Reserved.
