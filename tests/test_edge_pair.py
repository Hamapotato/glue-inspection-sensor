"""自研理论轨迹卡尺与边缘对算法测试。"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from algo.config import load_config  # noqa: E402
from algo.edge_pair import inspect_route_mask  # noqa: E402
from algo.route_dataset import (  # noqa: E402
    SCENARIOS,
    generate_route_local_dataset,
)
from algo.route_model import RouteTemplate, build_route_calipers  # noqa: E402
from algo.route_pipeline import RouteInspector  # noqa: E402
from algo.route_visualize import (  # noqa: E402
    draw_route_inspection,
    draw_route_quality_map,
)
from algo.segmentation import MaskSegmenter  # noqa: E402


def make_config() -> dict:
    cfg = load_config()
    cfg["rpn_locator"]["enabled"] = False
    dataset = cfg["route_local_dataset"]
    dataset["image_size"] = [192, 256]
    dataset["global_image_size"] = [360, 640]
    dataset["counts"] = {name: 1 for name in SCENARIOS}
    dataset["route"].update(
        {
            "point_count": 201,
            "margin_ratio": 0.05,
            "amplitude_ratio": 0.16,
            "base_width_px": 14.0,
            "min_width_px": 4.0,
        }
    )
    dataset["camera"].update(
        {
            "max_along_px": 3.0,
            "max_cross_px": 3.0,
            "max_angle_deg": 0.8,
        }
    )
    dataset["defects"].update(
        {
            "interval_span_s": [0.12, 0.12],
            "center_jitter_s": [0.0, 0.0],
            "break_margin_px": 1.0,
            "wide_scale": [1.40, 1.40],
            "narrow_scale": [0.60, 0.60],
            "bend_amplitude_px": [16.0, 16.0],
        }
    )
    dataset["preview"]["tile_size"] = [160, 240]

    inspection = cfg["route_inspection"]
    inspection["geometry"]["step_px"] = 10.0
    inspection["pose"].update(
        {
            "max_translation_px": 60.0,
            "max_rotation_deg": 2.5,
            "robust_cutoff_px": 4.0,
            "inlier_threshold_px": 5.0,
            "min_pair_distance_px": 20.0,
            "min_samples": 8,
        }
    )
    inspection["decide"]["min_defect_samples"] = 3
    return cfg


class TestRouteEdgePairInspection(unittest.TestCase):
    def test_calipers_are_generated_from_theoretical_route(self):
        cfg = make_config()
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir) / "dataset"
            generate_route_local_dataset(root, cfg, seed=42)
            route = RouteTemplate.from_json(root / "route.json")
            label_path = next((root / "labels").glob("*_normal_*.json"))
            label = json.loads(label_path.read_text(encoding="utf-8"))
            mask = cv2.imread(
                str(root / label["mask"]),
                cv2.IMREAD_GRAYSCALE,
            )
            transform = np.asarray(
                label["nominal_camera_transform"],
                dtype=np.float64,
            )
            calipers = build_route_calipers(
                route,
                transform,
                mask.shape,
                cfg["route_inspection"],
                length_factor=cfg["route_inspection"]["geometry"][
                    "caliper_length_factor"
                ],
            )
            self.assertGreater(len(calipers), 10)
            self.assertTrue(
                all(
                    caliper.ideal_width_px > 0
                    and caliper.length_px >= 3.0 * caliper.ideal_width_px
                    for caliper in calipers
                )
            )

    def test_dataset_scenarios_are_classified(self):
        cfg = make_config()
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir) / "dataset"
            generate_route_local_dataset(root, cfg, seed=42)
            route = RouteTemplate.from_json(root / "route.json")
            results: dict[str, dict] = {}
            for label_path in sorted((root / "labels").glob("*.json")):
                label = json.loads(label_path.read_text(encoding="utf-8"))
                mask = cv2.imread(
                    str(root / label["mask"]),
                    cv2.IMREAD_GRAYSCALE,
                )
                result = inspect_route_mask(
                    mask,
                    route,
                    np.asarray(
                        label["nominal_camera_transform"],
                        dtype=np.float64,
                    ),
                    cfg["route_inspection"],
                )
                results[label["scenario"]] = result.as_dict()
                self.assertTrue(result.pose.valid, result.pose.reason)
                self.assertIsNone(result.absolute_route_deviation_px)
                self.assertTrue(
                    any(
                        "绝对总体路线偏差未测量" in item
                        for item in result.degradations
                    )
                )

            self.assertEqual(results["normal"]["verdict_code"], "OK")
            self.assertEqual(results["normal"]["defects"], [])
            self.assertEqual(results["break"]["verdict_code"], "BROKEN")
            self.assertEqual(results["wide"]["verdict_code"], "TOO_WIDE")
            self.assertEqual(results["narrow"]["verdict_code"], "TOO_NARROW")
            self.assertEqual(results["bend"]["verdict_code"], "BENT")
            self.assertGreater(
                results["wide"]["statistics"]["max_width_ratio"],
                results["normal"]["statistics"]["max_width_ratio"],
            )
            self.assertLess(
                results["narrow"]["statistics"]["min_width_ratio"],
                results["normal"]["statistics"]["min_width_ratio"],
            )
            self.assertGreater(
                results["bend"]["statistics"]["max_abs_position_offset_px"],
                results["normal"]["statistics"]["max_abs_position_offset_px"],
            )

    def test_empty_mask_fails_closed(self):
        cfg = make_config()
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir) / "dataset"
            generate_route_local_dataset(root, cfg, seed=42)
            route = RouteTemplate.from_json(root / "route.json")
            label_path = next((root / "labels").glob("*_normal_*.json"))
            label = json.loads(label_path.read_text(encoding="utf-8"))
            mask = np.zeros((192, 256), dtype=np.uint8)
            result = inspect_route_mask(
                mask,
                route,
                np.asarray(
                    label["nominal_camera_transform"],
                    dtype=np.float64,
                ),
                cfg["route_inspection"],
            )
            self.assertEqual(result.status, "INVALID_LOCATION")
            self.assertEqual(result.verdict_code, "INVALID_LOCATION")

    def test_pipeline_accepts_injected_segmenter_mask_and_draws_overlay(self):
        cfg = make_config()
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir) / "dataset"
            generate_route_local_dataset(root, cfg, seed=42)
            route = RouteTemplate.from_json(root / "route.json")
            label_path = next((root / "labels").glob("*_normal_*.json"))
            label = json.loads(label_path.read_text(encoding="utf-8"))
            image = cv2.imread(
                str(root / label["image"]),
                cv2.IMREAD_GRAYSCALE,
            )
            mask = cv2.imread(
                str(root / label["mask"]),
                cv2.IMREAD_GRAYSCALE,
            )
            inspector = RouteInspector(
                route,
                cfg,
                MaskSegmenter(mask, source="dataset_truth_mask"),
            )
            output = inspector.run(
                image,
                np.asarray(
                    label["nominal_camera_transform"],
                    dtype=np.float64,
                ),
            )
            self.assertEqual(output.inspection.verdict_code, "OK")
            self.assertEqual(
                output.segmentation["source"],
                "dataset_truth_mask",
            )
            overlay = draw_route_inspection(
                output.mask,
                output.inspection,
            )
            self.assertEqual(overlay.shape, (image.shape[0], image.shape[1], 3))
            foreground = output.mask > 0
            white_foreground = np.all(overlay[foreground] == 255, axis=1)
            black_background = np.all(overlay[~foreground] == 0, axis=1)
            self.assertGreater(
                np.count_nonzero(white_foreground),
                0.50 * np.count_nonzero(foreground),
            )
            self.assertGreater(
                np.count_nonzero(black_background),
                0.85 * np.count_nonzero(~foreground),
            )
            reference = cv2.imread(
                str(root / "global" / "route_reference.png"),
                cv2.IMREAD_GRAYSCALE,
            )
            route_map = draw_route_quality_map(
                route,
                reference,
                output.inspection,
                s_view_center=label["s_view_center"],
            )
            self.assertEqual(
                route_map.shape,
                (reference.shape[0], reference.shape[1], 3),
            )
            self.assertFalse(np.array_equal(route_map, reference))


if __name__ == "__main__":
    unittest.main()
