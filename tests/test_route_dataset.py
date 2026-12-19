"""总体胶路局部拍摄合成数据集测试。"""

from __future__ import annotations

import csv
import hashlib
import json
import re
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from algo.config import load_config  # noqa: E402
from algo.route_dataset import (  # noqa: E402
    SCENARIOS,
    generate_route_local_dataset,
)


def make_config() -> dict:
    cfg = load_config()
    settings = cfg["route_local_dataset"]
    settings["image_size"] = [192, 256]
    settings["global_image_size"] = [360, 640]
    settings["counts"] = {name: 1 for name in SCENARIOS}
    settings["route"].update(
        {
            "point_count": 201,
            "margin_ratio": 0.05,
            "amplitude_ratio": 0.16,
            "base_width_px": 14.0,
            "min_width_px": 4.0,
        }
    )
    settings["camera"].update(
        {
            "max_along_px": 4.0,
            "max_cross_px": 4.0,
            "max_angle_deg": 1.5,
        }
    )
    settings["defects"].update(
        {
            "interval_span_s": [0.12, 0.12],
            "center_jitter_s": [0.0, 0.0],
            "break_margin_px": 1.0,
            "wide_scale": [1.40, 1.40],
            "narrow_scale": [0.60, 0.60],
            "bend_amplitude_px": [10.0, 10.0],
        }
    )
    settings["preview"]["tile_size"] = [160, 240]
    return cfg


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class TestRouteLocalDataset(unittest.TestCase):
    def test_artifacts_manifest_and_standardized_names(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir) / "dataset"
            summary = generate_route_local_dataset(root, make_config(), seed=42)

            self.assertEqual(summary.sample_count, 5)
            self.assertEqual(
                summary.scenario_counts,
                {name: 1 for name in SCENARIOS},
            )
            for relative in (
                "dataset.json",
                "route.json",
                "manifest.csv",
                "preview_overview.png",
                "global/route_reference.png",
                "global/route_reference_mask.png",
                "global/route_overlay.png",
            ):
                self.assertTrue((root / relative).is_file(), relative)

            with open(root / "manifest.csv", newline="", encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(len(rows), 5)
            pattern = re.compile(
                r"^grl_\d{4}_route-a_s\d{3}p\d{4}_[a-z]+_\d{3}$"
            )
            self.assertEqual(
                [row["expected_result"] for row in rows],
                ["OK", "BROKEN", "TOO_WIDE", "TOO_NARROW", "BENT"],
            )
            for row in rows:
                self.assertRegex(row["image_id"], pattern)
                self.assertTrue((root / row["image"]).is_file())
                self.assertTrue((root / row["mask"]).is_file())
                self.assertEqual(row["source"], "synthetic")
                self.assertEqual(row["acceptance_eligible"], "0")
                self.assertEqual(row["model_validation_status"], "not_run")

    def test_masks_and_scenario_metadata(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir) / "dataset"
            generate_route_local_dataset(root, make_config(), seed=42)
            labels: dict[str, dict] = {}
            for label_path in sorted((root / "labels").glob("*.json")):
                label = json.loads(label_path.read_text(encoding="utf-8"))
                labels[label["scenario"]] = label
                image = cv2.imread(
                    str(root / label["image"]),
                    cv2.IMREAD_GRAYSCALE,
                )
                mask = cv2.imread(
                    str(root / label["mask"]),
                    cv2.IMREAD_GRAYSCALE,
                )
                self.assertIsNotNone(image)
                self.assertIsNotNone(mask)
                self.assertEqual(image.shape, mask.shape)
                self.assertTrue(set(np.unique(mask)).issubset({0, 255}))
                self.assertFalse(label["acceptance_eligible"])
                self.assertEqual(
                    label["model_validation_status"],
                    "not_run",
                )

            self.assertEqual(labels["normal"]["defects"], [])
            self.assertEqual(labels["normal"]["expected_result"], "OK")
            self.assertGreaterEqual(labels["break"]["component_count"], 2)
            self.assertGreater(
                labels["wide"]["actual_max_width_px"],
                labels["normal"]["nominal_width_px"],
            )
            self.assertLess(
                labels["narrow"]["actual_min_width_px"],
                labels["normal"]["nominal_width_px"],
            )
            self.assertAlmostEqual(
                abs(labels["bend"]["defects"][0]["amplitude_px"]),
                10.0,
                places=6,
            )
            for scenario in SCENARIOS:
                visible = labels[scenario]["visible_s_range"]
                self.assertLess(visible[0], visible[1])
                self.assertGreaterEqual(labels[scenario]["s_gun"], 0.0)
                self.assertLessEqual(labels[scenario]["s_gun"], 1.0)

    def test_deterministic_for_same_seed(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            first = Path(temp_dir) / "first"
            second = Path(temp_dir) / "second"
            cfg = make_config()
            generate_route_local_dataset(first, cfg, seed=77)
            generate_route_local_dataset(second, cfg, seed=77)
            for relative in ("frames", "masks/glue", "labels", "global"):
                left_files = sorted((first / relative).glob("*"))
                right_files = sorted((second / relative).glob("*"))
                self.assertEqual(len(left_files), len(right_files))
                for left, right in zip(left_files, right_files):
                    self.assertEqual(left.name, right.name)
                    self.assertEqual(digest(left), digest(right))

    def test_nonempty_output_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir) / "dataset"
            root.mkdir()
            (root / "keep.txt").write_text("user data", encoding="utf-8")
            with self.assertRaises(FileExistsError):
                generate_route_local_dataset(root, make_config())


if __name__ == "__main__":
    unittest.main()
