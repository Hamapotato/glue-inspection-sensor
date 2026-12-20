"""RPN 胶条 RoI 定位器测试。"""

from __future__ import annotations

import importlib.util
import tempfile
import unittest
from pathlib import Path

import numpy as np

from algo.rpn import (
    OnnxRpnLocator,
    RpnModelUnavailableError,
    decode_rpn_predictions,
    make_anchors,
)


class TestRpnLocator(unittest.TestCase):
    def test_anchor_order_matches_training_grid(self) -> None:
        anchors = make_anchors(
            2,
            2,
            16,
            [[20.0, 10.0], [8.0, 4.0]],
        )

        self.assertEqual(anchors.shape, (8, 4))
        np.testing.assert_allclose(
            anchors[0],
            [-2.0, 3.0, 18.0, 13.0],
        )
        np.testing.assert_allclose(
            anchors[1],
            [4.0, 6.0, 12.0, 10.0],
        )
        np.testing.assert_allclose(
            anchors[2, [0, 2]],
            [14.0, 34.0],
        )
        np.testing.assert_allclose(
            anchors[4, [1, 3]],
            [19.0, 29.0],
        )

    def test_decode_sigmoid_regression_and_ciou_nms(self) -> None:
        anchors = np.asarray(
            [
                [0.0, 0.0, 100.0, 50.0],
                [1.0, 0.0, 101.0, 50.0],
            ],
            dtype=np.float32,
        )
        boxes, scores = decode_rpn_predictions(
            np.asarray([0.0, 4.0], dtype=np.float32),
            np.zeros((2, 4), dtype=np.float32),
            anchors,
            input_size=320,
            score_threshold=0.5,
            min_size=8.0,
            pre_nms_top_k=100,
            max_rois=1,
            nms_type="ciou",
            nms_threshold=0.5,
        )

        self.assertEqual(boxes.shape, (1, 4))
        np.testing.assert_allclose(boxes[0], [1.0, 0.0, 101.0, 50.0])
        self.assertAlmostEqual(float(scores[0]), 0.98201379, places=6)

    def test_rknn_file_is_rejected_by_windows_onnx_locator(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            model_path = Path(temp_dir) / "rpn-fp16.rknn"
            model_path.write_bytes(b"rknn")
            with self.assertRaisesRegex(
                RpnModelUnavailableError,
                "只加载 ONNX",
            ):
                OnnxRpnLocator(
                    model_path,
                    input_size=320,
                    stride=16,
                    anchors_wh=[[20.0, 10.0]] * 9,
                    score_threshold=0.5,
                    pre_nms_top_k=3000,
                    max_rois=1,
                    min_size=8.0,
                    nms_type="ciou",
                    nms_threshold=0.5,
                )

    def test_raw_camera_frame_decoder_honours_stride(self) -> None:
        script_path = (
            Path(__file__).resolve().parents[1]
            / "scripts"
            / "inspect_rpn_frame.py"
        )
        spec = importlib.util.spec_from_file_location(
            "inspect_rpn_frame_test_module",
            script_path,
        )
        self.assertIsNotNone(spec)
        self.assertIsNotNone(spec.loader)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)

        raw = bytes(
            [
                10,
                20,
                99,
                30,
                40,
                88,
            ]
        )
        display, gray = module._decode_memory_image(
            raw,
            width=2,
            height=2,
            stride=3,
            pixel_format="mono8",
        )
        np.testing.assert_array_equal(gray, [[10, 20], [30, 40]])
        np.testing.assert_array_equal(display.shape, (2, 2, 3))


if __name__ == "__main__":
    unittest.main()
