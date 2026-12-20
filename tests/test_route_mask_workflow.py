"""总体胶路掩膜样本、数据划分和滑窗推理测试。"""

from __future__ import annotations

import csv
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from algo.bf2_mask import RouteMaskTiledOnnxSegmenter
from algo.config import load_config
from algo.route_mask_dataset import generate_route_mask_training_dataset
from algo.route_mask_training import (
    RouteMaskRecord,
    prepare_route_mask_splits,
)


class _ConstantMaskSession:
    def get_inputs(self) -> list[SimpleNamespace]:
        return [SimpleNamespace(name="image", shape=[1, 1, 2, 2])]

    def get_outputs(self) -> list[SimpleNamespace]:
        return [SimpleNamespace(name="mask_probability")]

    def run(
        self,
        output_names: list[str],
        input_feed: dict[str, np.ndarray],
    ) -> list[np.ndarray]:
        self.assertEqual(output_names, ["mask_probability"])
        self.assertEqual(input_feed["image"].shape, (1, 1, 2, 2))
        return [np.full((1, 1, 2, 2), 0.8, dtype=np.float32)]

    @staticmethod
    def assertEqual(actual: object, expected: object) -> None:
        if actual != expected:
            raise AssertionError(f"{actual!r} != {expected!r}")


class TestRouteMaskWorkflow(unittest.TestCase):
    def test_generates_aggregate_manifest_and_frames(self) -> None:
        config = load_config()
        section = config["route_local_dataset"]
        section.update(
            {
                "image_size": [144, 208],
                "global_image_size": [300, 520],
            }
        )
        section["route"].update(
            {
                "point_count": 151,
                "base_width_px": 12.0,
                "min_width_px": 4.0,
            }
        )
        section["defects"].update(
            {
                "interval_span_s": [0.12, 0.12],
                "center_jitter_s": [0.0, 0.0],
                "break_margin_px": 1.0,
                "wide_scale": [1.4, 1.4],
                "narrow_scale": [0.6, 0.6],
                "bend_amplitude_px": [8.0, 8.0],
                "bend_interval_span_s": [0.12, 0.12],
            }
        )
        section["preview"] = {"tile_size": [96, 144]}
        config["route_mask_training"] = {
            "version": "route-mask-test",
            "seed": 91,
            "scenario_cycle": ["normal", "wide"],
            "routes": [
                {"route_id": "route-mask-01", "sample_count": 2},
                {"route_id": "route-mask-02", "sample_count": 2},
            ],
        }

        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir) / "dataset"
            summary = generate_route_mask_training_dataset(root, config)

            self.assertEqual(summary.sample_count, 4)
            with (root / "manifest.csv").open(
                encoding="utf-8",
                newline="",
            ) as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(len(rows), 4)
            self.assertTrue(all((root / row["image"]).is_file() for row in rows))
            self.assertTrue(all((root / row["mask"]).is_file() for row in rows))
            self.assertTrue(all(row["source"] == "synthetic" for row in rows))
            metadata = json.loads(
                (root / "summary.json").read_text(encoding="utf-8")
            )
            self.assertFalse(metadata["acceptance_eligible"])

    def test_split_is_80_20_and_validation_comes_from_train_pool(self) -> None:
        records = [
            RouteMaskRecord(
                image_id=f"sample-{index:02d}",
                route_id=f"route-{index % 2}",
                scenario="normal" if index % 2 == 0 else "break",
                image_path=Path("unused.png"),
                mask_path=Path("unused-mask.png"),
            )
            for index in range(20)
        ]
        config = load_config()
        config["split"] = {
            "train_ratio": 0.8,
            "val_ratio_from_train_pool": 0.1,
            "seed": 77,
            "group_key": "route-scenario",
        }
        split = prepare_route_mask_splits(records, config)

        fit_ids = {item.image_id for item in split["fit"]}
        val_ids = {item.image_id for item in split["validation"]}
        test_ids = {item.image_id for item in split["test"]}
        self.assertEqual(len(split["train_pool"]), 16)
        self.assertEqual(len(split["test"]), 4)
        self.assertEqual(len(split["validation"]), 2)
        self.assertEqual(len(split["fit"]), 14)
        self.assertFalse(fit_ids & val_ids)
        self.assertFalse((fit_ids | val_ids) & test_ids)
        self.assertEqual(fit_ids | val_ids | test_ids, {
            item.image_id for item in records
        })

    def test_tiled_segmenter_covers_and_averages_full_frame(self) -> None:
        segmenter = RouteMaskTiledOnnxSegmenter(
            Path(__file__),
            input_size=2,
            stride=1,
            threshold=0.5,
            session=_ConstantMaskSession(),
        )
        image = np.arange(16, dtype=np.uint8).reshape(4, 4)
        result = segmenter.infer(image)

        self.assertEqual(result.crop_count, 9)
        self.assertEqual(result.segmentation.source, "route_mask_unet_tiled512_onnx")
        self.assertTrue(np.all(result.segmentation.mask == 255))
        self.assertAlmostEqual(
            float(result.segmentation.score_map.mean()),
            0.8,
            places=5,
        )


if __name__ == "__main__":
    unittest.main()
