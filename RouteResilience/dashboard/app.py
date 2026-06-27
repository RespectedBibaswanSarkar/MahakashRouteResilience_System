from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger("RouteResilience")

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


def run_dashboard(
    outputs_dir: Optional[Path] = None,
    debug: bool = False,
) -> None:
    if outputs_dir is None:
        outputs_dir = _PROJECT_ROOT / "outputs"
    try:
        import streamlit as st
    except ImportError:
        logger.error("streamlit is required. Install: pip install streamlit")
        return

    st.set_page_config(
        page_title="RouteResilience - ISRO Hackathon",
        page_icon="🗺️",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    st.markdown("""
        <style>
        .main-header { text-align: center; padding: 1rem; background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); color: white; border-radius: 10px; }
        .metric-card { background: #f8f9fa; padding: 1rem; border-radius: 8px; box-shadow: 0 2px 4px rgba(0,0,0,0.1); }
        </style>
    """, unsafe_allow_html=True)

    st.markdown('<div class="main-header"><h1>🛰️ RouteResilience</h1><p>ISRO Bharatiya Antariksh Hackathon - Urban Network Resilience Platform</p></div>', unsafe_allow_html=True)

    viz_dir = outputs_dir / "visualizations"
    graphs_dir = outputs_dir / "graphs"
    healed_dir = outputs_dir / "healed_graphs"
    analytics_dir = outputs_dir / "analytics"
    simulations_dir = outputs_dir / "simulations"
    qgis_dir = outputs_dir / "qgis"
    reports_dir = outputs_dir / "reports"

    viz_dir.mkdir(parents=True, exist_ok=True)
    graphs_dir.mkdir(parents=True, exist_ok=True)
    healed_dir.mkdir(parents=True, exist_ok=True)
    analytics_dir.mkdir(parents=True, exist_ok=True)
    simulations_dir.mkdir(parents=True, exist_ok=True)
    qgis_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    with st.sidebar:
        st.markdown("## Navigation")
        page = st.radio(
            "Go to",
            [
                "Satellite Image",
                "Road Segmentation",
                "Skeleton",
                "Road Graph",
                "Healed Graph",
                "Criticality Heatmap",
                "Gatekeeper Nodes",
                "Disaster Simulation",
                "Metrics",
                "Downloads",
            ],
        )

        st.markdown("---")
        st.markdown("### Pipeline Status")
        status_items = [
            ("Dataset", "✅" if list(outputs_dir.glob("*/tiles/*.npy")) else "⏳"),
            ("Training", "✅" if (reports_dir / "report.pdf").exists() else "⏳"),
            ("Inference", "✅" if list((outputs_dir / "predictions").glob("*")) else "⏳"),
            ("Graph", "✅" if list(graphs_dir.glob("*.gpickle")) else "⏳"),
            ("Healing", "✅" if list(healed_dir.glob("*.gpickle")) else "⏳"),
            ("Analytics", "✅" if list(analytics_dir.glob("*.csv")) else "⏳"),
            ("Simulation", "✅" if list(simulations_dir.glob("*.json")) else "⏳"),
        ]
        for label, status in status_items:
            st.markdown(f"{status} **{label}**")

    if page == "Satellite Image":
        _show_satellite_tab(viz_dir)
    elif page == "Road Segmentation":
        _show_segmentation_tab(viz_dir)
    elif page == "Skeleton":
        _show_skeleton_tab(viz_dir)
    elif page == "Road Graph":
        _show_graph_tab(viz_dir)
    elif page == "Healed Graph":
        _show_healed_tab(viz_dir)
    elif page == "Criticality Heatmap":
        _show_criticality_tab(viz_dir)
    elif page == "Gatekeeper Nodes":
        _show_gatekeeper_tab(analytics_dir)
    elif page == "Disaster Simulation":
        _show_simulation_tab(simulations_dir, viz_dir)
    elif page == "Metrics":
        _show_metrics_tab(outputs_dir)
    elif page == "Downloads":
        _show_downloads_tab(outputs_dir, qgis_dir)

    st.markdown("---")
    st.markdown("*RouteResilience — ISRO Bharatiya Antariksh Hackathon 2025*")


def _image_or_placeholder(path: Path, caption: str, width: Optional[int] = None):
    import streamlit as st
    if path.exists():
        st.image(str(path), caption=caption, use_container_width=True if width is None else width)
    else:
        st.info(f"⚠️ {caption} not yet generated. Run the pipeline first.")


def _show_satellite_tab(viz_dir: Path) -> None:
    import streamlit as st
    st.markdown("## 🛰️ Satellite Imagery")
    st.markdown("False Colour Composite (FCC) generated from LISS-4 bands (R: BAND4, G: BAND3, B: BAND2).")
    _image_or_placeholder(viz_dir / "01_fcc.png", "False Colour Composite")

    st.markdown("### Scene Information")
    dataset_root = _PROJECT_ROOT / "dataset_ISRO_LISS 4"
    scene_dirs = list(dataset_root.glob("*")) if dataset_root.exists() else []
    if scene_dirs:
        for sd in scene_dirs:
            if sd.is_dir() and not sd.name.startswith("."):
                st.markdown(f"- **{sd.name}**")


def _show_segmentation_tab(viz_dir: Path) -> None:
    import streamlit as st
    st.markdown("## 🛣️ Road Segmentation")
    st.markdown("Ground truth masks, model predictions, and post-processed clean masks.")
    _image_or_placeholder(viz_dir / "02_mask_comparison.png", "Mask Comparison (GT vs Predicted vs Clean)")


def _show_skeleton_tab(viz_dir: Path) -> None:
    import streamlit as st
    st.markdown("## 🦴 Road Skeletonization")
    st.markdown("Thinned road centerlines extracted from segmentation masks.")
    _image_or_placeholder(viz_dir / "03_skeleton.png", "Road Skeleton")


def _show_graph_tab(viz_dir: Path) -> None:
    import streamlit as st
    st.markdown("## 📊 Road Graph")
    st.markdown("NetworkX graph extracted from skeleton using Skan. Nodes = intersections, Edges = road segments.")
    col1, col2 = st.columns(2)
    with col1:
        _image_or_placeholder(viz_dir / "04_road_graph.png", "Road Graph")
    with col2:
        _image_or_placeholder(viz_dir / "05_connected_components.png", "Connected Components")


def _show_healed_tab(viz_dir: Path) -> None:
    import streamlit as st
    st.markdown("## 🔗 Graph Healing")
    st.markdown("Disconnected road segments reconnected via KDTree + MST (Kruskal/Prim).")
    col1, col2 = st.columns(2)
    with col1:
        _image_or_placeholder(viz_dir / "06_healed_graph.png", "Graph Healing Result")
    with col2:
        _image_or_placeholder(viz_dir / "07_connectivity_before_after.png", "Connectivity: Before vs After")


def _show_criticality_tab(viz_dir: Path) -> None:
    import streamlit as st
    st.markdown("## 🔥 Criticality Heatmap")
    st.markdown("Betweenness centrality and criticality score heatmap — high values indicate gatekeeper intersections.")
    col1, col2 = st.columns(2)
    with col1:
        _image_or_placeholder(viz_dir / "08_betweenness_heatmap.png", "Betweenness Heatmap")
    with col2:
        _image_or_placeholder(viz_dir / "09_critical_nodes.png", "Critical Gatekeeper Nodes")


def _show_gatekeeper_tab(analytics_dir: Path) -> None:
    import streamlit as st
    import pandas as pd

    st.markdown("## 🚪 Gatekeeper Node Ranking")
    st.markdown("Top 100 most critical intersections in the road network.")

    csv_path = analytics_dir / "critical_nodes.csv"
    if csv_path.exists():
        df = pd.read_csv(str(csv_path))
        st.dataframe(df, use_container_width=True)

        st.markdown("### Top 10 Gatekeeper Nodes")
        st.dataframe(df.head(10), use_container_width=True)
    else:
        st.info("⚠️ critical_nodes.csv not found. Run analytics pipeline first.")


def _show_simulation_tab(simulations_dir: Path, viz_dir: Path) -> None:
    import streamlit as st
    import pandas as pd
    import json

    st.markdown("## 🌊 Disaster Simulation")
    st.markdown("Simulate node/edge failures and observe network resilience.")

    results_path = simulations_dir / "simulation_results.json"
    travel_delay_path = simulations_dir / "travel_delay.csv"

    if results_path.exists():
        with open(results_path) as f:
            results = json.load(f)

        df = pd.DataFrame(results)
        st.dataframe(df, use_container_width=True)

        _image_or_placeholder(viz_dir / "10_disaster_simulation.png", "Disaster Simulation Visualization")
        _image_or_placeholder(viz_dir / "11_resilience_plot.png", "Resilience Analysis Plot")

        st.markdown("### Resilience Index Summary")
        for r in results:
            st.markdown(f"- **{r.get('simulation_type', 'Unknown')}**: "
                        f"Resilience = {r.get('resilience_index', 0):.4f}, "
                        f"Efficiency = {r.get('efficiency_retained', 0):.4f}")
    else:
        st.info("⚠️ No simulation results found. Run simulation pipeline first.")

    if travel_delay_path.exists():
        st.markdown("### Travel Delay")
        df_delay = pd.read_csv(str(travel_delay_path))
        st.dataframe(df_delay, use_container_width=True)


def _show_metrics_tab(outputs_dir: Path) -> None:
    import streamlit as st
    import pandas as pd

    st.markdown("## 📈 Performance Metrics")
    st.markdown("Model evaluation and graph quality metrics.")

    metrics_path = outputs_dir / "reports" / "metrics.csv"
    if metrics_path.exists():
        df = pd.read_csv(str(metrics_path))
        st.dataframe(df, use_container_width=True)

        st.markdown("### Metrics Summary")
        avg_row = df["value"].mean() if "value" in df.columns else None
        if avg_row is not None:
            st.metric("Average Metric Value", f"{avg_row:.4f}")
    else:
        st.info("⚠️ metrics.csv not found. Run evaluation pipeline first.")


def _show_downloads_tab(outputs_dir: Path, qgis_dir: Path) -> None:
    import streamlit as st
    import zipfile
    import io

    st.markdown("## 📥 Downloads")
    st.markdown("Export all GIS-ready outputs for use in QGIS, ArcGIS, or other GIS platforms.")

    qgis_files = list(qgis_dir.glob("*")) if qgis_dir.exists() else []
    all_files = qgis_files + list(outputs_dir.glob("analytics/*.csv")) + list(outputs_dir.glob("analytics/*.geojson"))
    if all_files:
        st.markdown("### QGIS-ready Files")
        for f in sorted(all_files, key=lambda p: p.name):
            with open(f, "rb") as fh:
                st.download_button(
                    label=f"📄 {f.name} ({(f.stat().st_size / 1024):.1f} KB)",
                    data=fh,
                    file_name=f.name,
                    mime="application/octet-stream",
                )

    st.markdown("### Export All as ZIP")
    if all_files:
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
            for f in all_files:
                zf.write(str(f), arcname=f.name)
        buf.seek(0)
        st.download_button(
            label="⬇️ Download All GIS Files (ZIP)",
            data=buf,
            file_name="routuresilience_gis_export.zip",
            mime="application/zip",
        )


if __name__ == "__main__":
    run_dashboard()
