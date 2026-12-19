"""三套总体胶路及三档合成样本集编排测试。"""

from __future__ import annotations

import csv
import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from algo.config import load_config  # noqa: E402
from algo.route_sample_sets import generate_route_sample_sets  # noqa: E402


def make_small_config() -> dict:
    """压缩图像和样本数，仅验证目录、元数据和模板一致性。"""

    config = load_config()
    section = config["route_sample_sets"]
    section["dataset_overrides"].update(
        {
            "image_size": [144, 208],
            "global_image_size": [300, 520],
        }
    )
    section["dataset_overrides"]["route"].update(
        {
            "point_count": 151,
            "base_width_px": 12.0,
            "min_width_px": 4.0,
        }
    )
    section["dataset_overrides"]["camera"].update(
        {
            "max_along_px": 3.0,
            "max_cross_px": 3.0,
            "max_angle_deg": 1.0,
        }
    )
    section["dataset_overrides"]["defects"] = {}
    section["dataset_overrides"]["defects"].update(
        {
            "interval_span_s": [0.12, 0.12],
            "center_jitter_s": [0.0, 0.0],
            "break_margin_px": 1.0,
            "wide_scale": [1.4, 1.4],
            "narrow_scale": [0.6, 0.6],
            "bend_amplitude_px": [10.0, 10.0],
            "bend_interval_span_s": [0.12, 0.12],
        }
    )
    section["dataset_overrides"]["preview"] = {
        "tile_size": [96, 144],
    }
    section["tiers"]["clean"]["scenario_sequence"] = ["normal", "normal"]
    section["tiers"]["occasional"]["scenario_sequence"] = ["normal", "bend"]
    section["tiers"]["severe"]["scenario_sequence"] = ["wide", "narrow"]
    return config


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class TestRouteSampleSets(unittest.TestCase):
    def test_generates_three_templates_and_three_tiers(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir) / "sample-sets"
            summary = generate_route_sample_sets(
                root,
                make_small_config(),
                seed=71,
            )

            self.assertEqual(len(summary.sets), 3)
            self.assertEqual(summary.sample_count, 18)
            self.assertTrue((root / "summary.json").is_file())
            self.assertTrue((root / "README.md").is_file())
            self.assertEqual(
                len({item.route_id for item in summary.sets}),
                3,
            )
            self.assertEqual(
                len({item.template_sha256 for item in summary.sets}),
                3,
            )

            for sample_set in summary.sets:
                self.assertTrue(sample_set.template_path.is_file())
                self.assertEqual(
                    [tier.tier for tier in sample_set.tiers],
                    ["clean", "occasional", "severe"],
                )
                self.assertEqual(
                    [
                        tier.defect_sample_count
                        for tier in sample_set.tiers
                    ],
                    [0, 1, 2],
                )
                route_hashes = {
                    digest(tier.output_dir / "route.json")
                    for tier in sample_set.tiers
                }
                reference_hashes = {
                    digest(
                        tier.output_dir
                        / "global"
                        / "route_reference.png"
                    )
                    for tier in sample_set.tiers
                }
                self.assertEqual(len(route_hashes), 1)
                self.assertEqual(len(reference_hashes), 1)

                for tier in sample_set.tiers:
                    labels = [
                        json.loads(path.read_text(encoding="utf-8"))
                        for path in sorted(
                            (tier.output_dir / "labels").glob("*.json")
                        )
                    ]
                    self.assertEqual(len(labels), 2)
                    self.assertTrue(
                        all(
                            label["sample_set_id"]
                            == sample_set.sample_set_id
                            for label in labels
                        )
                    )
                    self.assertTrue(
                        all(label["tier"] == tier.tier for label in labels)
                    )
                    self.assertTrue(
                        all(
                            not label["acceptance_eligible"]
                            and label["source"] == "synthetic"
                            for label in labels
                        )
                    )
                    self.assertGreater(tier.s_view_min, 0.06)
                    self.assertLess(tier.s_view_max, 0.94)

            with (root / "manifest.csv").open(
                newline="",
                encoding="utf-8",
            ) as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(len(rows), 18)
            self.assertTrue(
                all((root / row["image"]).is_file() for row in rows)
            )
            self.assertTrue(
                all((root / row["mask"]).is_file() for row in rows)
            )
            self.assertTrue(
                all(row["source"] == "synthetic" for row in rows)
            )
            self.assertTrue(
                all(row["acceptance_eligible"] == "0" for row in rows)
            )

    def test_rejects_nonempty_output(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir) / "sample-sets"
            root.mkdir()
            (root / "keep.txt").write_text("user data", encoding="utf-8")
            with self.assertRaises(FileExistsError):
                generate_route_sample_sets(root, make_small_config())


if __name__ == "__main__":
    unittest.main()
