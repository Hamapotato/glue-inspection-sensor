"""BF2 胶条掩膜 ONNX 适配器单元测试。"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from algo.bf2_mask import Bf2MaskOnnxSegmenter
from algo.rpn import RpnBox, RpnLocatorResult


class _FakeLocator:
    def __init__(self, boxes: tuple[RpnBox, ...]) -> None:
        self.boxes = boxes

    def locate(self, image: np.ndarray) -> RpnLocatorResult:
        return RpnLocatorResult(
            boxes=self.boxes,
            input_size=11,
            elapsed_ms=1.25,
        )


class _FakeSession:
    def __init__(self, probability: np.ndarray) -> None:
        self.probability = probability
        self.feeds: list[np.ndarray] = []

    def get_inputs(self) -> list[object]:
        return [SimpleNamespace(name="image", shape=[1, 1, 4, 4])]

    def get_outputs(self) -> list[object]:
        return [SimpleNamespace(name="mask_probability", shape=[1, 1, 4, 4])]

    def run(
        self,
        output_names: list[str],
        input_feed: dict[str, np.ndarray],
    ) -> list[np.ndarray]:
        if output_names != ["mask_probability"]:
            raise AssertionError(f"输出名错误：{output_names}")
        self.feeds.append(input_feed["image"].copy())
        return [self.probability.copy()]


class TestBf2MaskOnnxSegmenter(unittest.TestCase):
    def test_rpn_roi_is_run_through_mask_model_and_restored(self) -> None:
        probability = np.full((1, 1, 4, 4), 0.1, dtype=np.float32)
        probability[:, :, :, :2] = 0.9
        session = _FakeSession(probability)
        locator = _FakeLocator(
            (
                RpnBox(
                    x1=20.0,
                    y1=16.0,
                    x2=28.0,
                    y2=24.0,
                    score=0.95,
                ),
            )
        )
        with tempfile.TemporaryDirectory() as temp_dir:
            model_path = Path(temp_dir) / "mask.onnx"
            model_path.write_bytes(b"model")
            segmenter = Bf2MaskOnnxSegmenter(
                model_path,
                locator=locator,
                input_size=4,
                threshold=0.65,
                expand_ratio=0.0,
                min_side=32,
                session=session,
            )
            image = np.full((64, 48), 120, dtype=np.uint8)
            result = segmenter.infer(image)

        self.assertEqual(len(session.feeds), 1)
        self.assertEqual(session.feeds[0].shape, (1, 1, 4, 4))
        self.assertGreaterEqual(float(session.feeds[0].min()), 0.0)
        self.assertLessEqual(float(session.feeds[0].max()), 1.0)
        self.assertEqual(result.crop_count, 1)
        self.assertEqual(result.segmentation.mask.shape, image.shape)
        self.assertEqual(
            result.segmentation.source,
            "bf2_mask_unet_roi512_onnx",
        )
        self.assertGreater(result.foreground_pixels, 0)
        self.assertIsNotNone(result.segmentation.score_map)
        self.assertAlmostEqual(
            float(result.segmentation.score_map[20, 10]),
            0.9,
            places=5,
        )
        self.assertEqual(int(result.segmentation.mask[20, 10]), 255)

    def test_no_roi_fails_closed_without_running_mask_model(self) -> None:
        session = _FakeSession(np.ones((1, 1, 4, 4), dtype=np.float32))
        with tempfile.TemporaryDirectory() as temp_dir:
            model_path = Path(temp_dir) / "mask.onnx"
            model_path.write_bytes(b"model")
            segmenter = Bf2MaskOnnxSegmenter(
                model_path,
                locator=_FakeLocator(()),
                input_size=4,
                threshold=0.65,
                expand_ratio=0.25,
                min_side=32,
                session=session,
            )
            result = segmenter.infer(
                np.zeros((64, 48), dtype=np.uint8)
            )

        self.assertEqual(len(session.feeds), 0)
        self.assertEqual(result.crop_count, 0)
        self.assertEqual(result.foreground_pixels, 0)
        self.assertEqual(
            result.segmentation.source,
            "bf2_mask_unet_roi512_no_roi",
        )
        self.assertFalse(np.any(result.segmentation.mask))


if __name__ == "__main__":
    unittest.main()
