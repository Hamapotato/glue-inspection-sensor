"""后台参数定义、默认值和配置合并测试。"""

from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path

from algo.backend_settings import (  # noqa: E402
    GROUP_DEFINITIONS,
    SCHEMA_VERSION,
    apply_settings_document,
    build_settings_schema,
)
from algo.config import REPO_ROOT, load_config  # noqa: E402


class TestBackendSettings(unittest.TestCase):
    def test_schema_defaults_come_from_default_config(self) -> None:
        cfg = load_config()
        schema = build_settings_schema(cfg)

        self.assertEqual(schema["schema_version"], SCHEMA_VERSION)
        self.assertEqual(
            schema["pose_correction"]["default_value"],
            cfg["route_inspection"]["pose"]["enabled"],
        )
        configured_model_path = Path(cfg["segmentation"]["model_path"])
        self.assertFalse(configured_model_path.is_absolute())
        self.assertEqual(
            configured_model_path.name,
            "glue_bg_seg_bf2f491_real_v2_v001_Nvidia.bin",
        )
        self.assertEqual(
            Path(schema["model_path"]["default_value"]).resolve(),
            (REPO_ROOT / configured_model_path).resolve(),
        )
        schema_parameters = {
            parameter["key"]: parameter
            for group in schema["groups"]
            for parameter in group["parameters"]
        }
        self.assertEqual(
            len(schema_parameters),
            sum(len(group.parameters) for group in GROUP_DEFINITIONS),
        )
        self.assertEqual(
            schema_parameters[
                "route_inspection.geometry.caliper_length_factor"
            ]["default_value"],
            cfg["route_inspection"]["geometry"]["caliper_length_factor"],
        )
        self.assertEqual(
            schema_parameters[
                "route_inspection.decide.width_high_ratio"
            ]["default_value"],
            cfg["route_inspection"]["decide"]["width_high_ratio"],
        )

    def test_document_overrides_model_path_and_detection_parameters(self) -> None:
        cfg = load_config()
        with tempfile.TemporaryDirectory() as temp_dir:
            model_path = Path(temp_dir) / "glue-segmenter.onnx"
            model_path.write_bytes(b"test-model")
            updated = apply_settings_document(
                cfg,
                {
                    "schema_version": SCHEMA_VERSION,
                    "model_path": str(model_path),
                    "pose_correction_enabled": False,
                    "values": {
                        "route_inspection.geometry.caliper_length_factor": 4.1,
                        "route_inspection.decide.width_low_ratio": 0.70,
                        "route_inspection.decide.width_high_ratio": 1.30,
                        "route_inspection.decide.position_alarm_width_factor": 0.60,
                    },
                },
            )

        self.assertEqual(
            Path(updated["segmentation"]["model_path"]).resolve(),
            model_path.resolve(),
        )
        self.assertFalse(updated["route_inspection"]["pose"]["enabled"])
        self.assertEqual(
            updated["route_inspection"]["geometry"]["caliper_length_factor"],
            4.1,
        )
        self.assertEqual(
            updated["route_inspection"]["decide"]["width_low_ratio"],
            0.70,
        )
        self.assertEqual(
            updated["route_inspection"]["decide"]["width_high_ratio"],
            1.30,
        )
        self.assertEqual(
            updated["route_inspection"]["decide"][
                "position_alarm_width_factor"
            ],
            0.60,
        )

    def test_invalid_values_are_rejected(self) -> None:
        cfg = load_config()
        with self.assertRaisesRegex(ValueError, "超出允许范围"):
            apply_settings_document(
                cfg,
                {
                    "values": {
                        "route_inspection.geometry.step_px": 0.0,
                    }
                },
            )
        with self.assertRaisesRegex(ValueError, "有限数值"):
            apply_settings_document(
                cfg,
                {
                    "values": {
                        "route_inspection.geometry.step_px": math.nan,
                    }
                },
            )

    def test_missing_model_file_is_rejected(self) -> None:
        cfg = load_config()
        with self.assertRaisesRegex(FileNotFoundError, "模型文件不存在"):
            apply_settings_document(
                cfg,
                {
                    "model_path": str(
                        Path(tempfile.gettempdir())
                        / "missing-glue-model.onnx"
                    )
                },
            )

    def test_empty_model_path_keeps_default(self) -> None:
        cfg = load_config()
        configured_default = cfg["segmentation"]["model_path"]
        for raw_model_path in (None, "", "   "):
            updated = apply_settings_document(
                cfg,
                {"model_path": raw_model_path},
            )
            self.assertEqual(
                updated["segmentation"]["model_path"],
                configured_default,
            )


if __name__ == "__main__":
    unittest.main()
