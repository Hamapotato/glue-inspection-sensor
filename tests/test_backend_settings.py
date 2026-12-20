"""后台参数定义、默认值和配置合并测试。"""

from __future__ import annotations

import json
import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from algo.backend_settings import (  # noqa: E402
    GROUP_DEFINITIONS,
    SCHEMA_VERSION,
    apply_settings_document,
    build_settings_schema,
    load_bf2_mask_settings_file,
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
            "mask.onnx",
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
        self.assertEqual(
            schema_parameters["rpn_locator.score_threshold"][
                "default_value"
            ],
            cfg["rpn_locator"]["score_threshold"],
        )
        self.assertEqual(
            schema_parameters["rpn_locator.max_rois"]["default_value"],
            cfg["rpn_locator"]["max_rois"],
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
        with self.assertRaisesRegex(ValueError, "必须是整数"):
            apply_settings_document(
                cfg,
                {
                    "values": {
                        "rpn_locator.max_rois": 1.5,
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

    def test_legacy_rpn_model_path_is_ignored_for_bf2_mask_mode(self) -> None:
        cfg = load_config()
        with tempfile.TemporaryDirectory() as temp_dir:
            settings = Path(temp_dir) / "backend-settings.json"
            settings.write_text(
                json.dumps(
                    {
                        "schema_version": SCHEMA_VERSION,
                        "model_path": (
                            r"D:\old\outputs\models\rpn"
                            r"\bf2_f491_rpn\onnx\rpn.onnx"
                        ),
                        "pose_correction_enabled": False,
                        "values": {},
                    }
                ),
                encoding="utf-8",
            )
            updated = load_bf2_mask_settings_file(settings, cfg)

        self.assertEqual(
            updated["segmentation"]["model_path"],
            cfg["segmentation"]["model_path"],
        )
        self.assertFalse(updated["route_inspection"]["pose"]["enabled"])

    def test_schema_cli_is_ascii_safe_for_windows_redirection(self) -> None:
        completed = subprocess.run(
            [
                sys.executable,
                str(REPO_ROOT / "scripts" / "backend_settings.py"),
                "--schema",
            ],
            cwd=REPO_ROOT,
            check=False,
            capture_output=True,
        )

        self.assertEqual(
            completed.returncode,
            0,
            completed.stderr.decode("utf-8", errors="replace"),
        )
        # 普通 Windows 控制台可能是 GBK；schema 输出必须能被 ASCII 完整解码。
        ascii_text = completed.stdout.decode("ascii")
        schema = json.loads(ascii_text)
        self.assertEqual(
            schema["model_path"]["label"],
            "BF2 胶条像素分割模型（ONNX）文件路径",
        )
        self.assertTrue(
            schema["model_path"]["default_value"].endswith(
                r"\onnx\mask.onnx"
            )
        )


if __name__ == "__main__":
    unittest.main()
