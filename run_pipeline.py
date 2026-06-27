from __future__ import annotations

import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from RouteResilience import RouteResiliencePipeline
from RouteResilience.utils import setup_logging

setup_logging(logging.INFO)
logger = logging.getLogger("RouteResilience")


def main() -> None:
    pipeline = RouteResiliencePipeline(
        outputs_root=Path("outputs"),
        device="cpu",
    )

    logger.info("=" * 60)
    logger.info("RouteResilience Pipeline")
    logger.info("ISRO Bharatiya Antariksh Hackathon")
    logger.info("=" * 60)

    dummy_mask = np.zeros((512, 512), dtype=np.uint8)
    dummy_mask[100:400, 100:400] = 1
    dummy_mask[150:350, 150:350] = 0
    dummy_image = np.random.rand(3, 512, 512).astype(np.float32)

    pipeline.image = dummy_image
    pipeline.ground_truth = dummy_mask.copy()

    logger.info("\n[1/8] Postprocessing...")
    pipeline.run_postprocessing(dummy_mask)

    logger.info("\n[2/8] Skeletonization...")
    pipeline.run_skeletonization(method="skeletonize")

    logger.info("\n[3/8] Graph Extraction...")
    pipeline.run_graph_extraction()

    logger.info("\n[4/8] Graph Healing...")
    pipeline.run_graph_healing(
        distance_threshold=100.0,
        angle_threshold=0.5,
        algorithm="kruskal",
    )

    logger.info("\n[5/8] Network Analysis...")
    pipeline.run_network_analysis()

    logger.info("\n[6/8] Criticality Analysis...")
    pipeline.run_criticality_analysis()

    logger.info("\n[7/8] Disaster Simulation...")
    pipeline.run_disaster_simulation(
        simulation_types=["flood", "bridge_collapse", "accident"],
    )

    logger.info("\n[8/8] Visualization & Evaluation...")
    pipeline.run_visualization()
    pipeline.run_evaluation(target_mask=dummy_mask)

    pipeline.export_qgis()

    logger.info("\n" + "=" * 60)
    logger.info("Pipeline Complete!")
    logger.info("Outputs: %s", pipeline.outputs_root.absolute())
    logger.info("=" * 60)

    if pipeline.metrics:
        logger.info("Metrics:")
        for k, v in pipeline.metrics.items():
            logger.info("  %s: %.4f", k, v)


if __name__ == "__main__":
    import numpy as np
    main()
