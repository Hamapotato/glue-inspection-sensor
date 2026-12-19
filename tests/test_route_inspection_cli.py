"""控制端单张检测入口测试。"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from algo.route_dataset import generate_route_local_dataset  # noqa: E402
from tests.test_edge_pair import make_config  # noqa: E402


class TestRouteInspectionCli(unittest.TestCase):
    def test_bend_sample_returns_controls_overlay_and_route_map(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            dataset = Path(temp_dir) / "dataset"
            output = Path(temp_dir) / "inspection-output"
            cfg = make_config()
            config_path = Path(temp_dir) / "test-config.yaml"
            config_path.write_text(
                yaml.safe_dump(dict(cfg), allow_unicode=True, sort_keys=False),
                encoding="utf-8",
            )
            generate_route_local_dataset(dataset, cfg, seed=42)
            image = next((dataset / "frames").glob("*_bend_*.png"))

            completed = subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "scripts" / "inspect_route_frame.py"),
                    "--image",
                    str(image),
                    "--out",
                    str(output),
                    "--config",
                    str(config_path),
                ],
                cwd=ROOT,
                check=False,
                capture_output=True,
                text=True,
                encoding="utf-8",
            )
            self.assertEqual(
                completed.returncode,
                0,
                completed.stderr or completed.stdout,
            )
            result_path = output / "result.json"
            payload = json.loads(result_path.read_text(encoding="utf-8"))
            self.assertEqual(payload["verdict"], "NG")
            self.assertEqual(payload["verdict_code"], "BENT")
            self.assertEqual(payload["defect_types"], [2])
            self.assertTrue((output / "overlay.png").is_file())
            self.assertTrue((output / "route_map.png").is_file())
            self.assertEqual(
                payload["segmentation_source"],
                "dataset_truth_mask",
            )
            self.assertFalse(payload["acceptance_eligible"])
            self.assertEqual(
                payload["template_route_id"],
                payload["route_id"],
            )

    def test_explicit_template_is_validated_against_sample_route(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            dataset = root / "dataset"
            cfg = make_config()
            config_path = root / "test-config.yaml"
            config_path.write_text(
                yaml.safe_dump(dict(cfg), allow_unicode=True, sort_keys=False),
                encoding="utf-8",
            )
            generate_route_local_dataset(dataset, cfg, seed=43)
            image = next((dataset / "frames").glob("*_normal_*.png"))
            template = dataset / "global" / "route_reference.png"
            output = root / "inspection-output"

            completed = subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "scripts" / "inspect_route_frame.py"),
                    "--image",
                    str(image),
                    "--template",
                    str(template),
                    "--out",
                    str(output),
                    "--config",
                    str(config_path),
                ],
                cwd=ROOT,
                check=False,
                capture_output=True,
                text=True,
                encoding="utf-8",
            )
            self.assertEqual(
                completed.returncode,
                0,
                completed.stderr or completed.stdout,
            )
            payload = json.loads(
                (output / "result.json").read_text(encoding="utf-8")
            )
            self.assertEqual(
                Path(payload["template_path"]).resolve(),
                template.resolve(),
            )

            wrong_template = root / "wrong-template"
            wrong_template.mkdir()
            shutil.copy2(
                template,
                wrong_template / "route_reference.png",
            )
            wrong_route = json.loads(
                (dataset / "route.json").read_text(encoding="utf-8")
            )
            wrong_route["route_id"] = "different-route"
            (wrong_template / "route.json").write_text(
                json.dumps(wrong_route, ensure_ascii=False),
                encoding="utf-8",
            )
            rejected = subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "scripts" / "inspect_route_frame.py"),
                    "--image",
                    str(image),
                    "--template",
                    str(wrong_template / "route_reference.png"),
                    "--out",
                    str(root / "wrong-output"),
                    "--config",
                    str(config_path),
                ],
                cwd=ROOT,
                check=False,
                capture_output=True,
                text=True,
                encoding="utf-8",
                env={
                    **os.environ,
                    "PYTHONIOENCODING": "utf-8",
                },
            )
            self.assertNotEqual(rejected.returncode, 0)
            self.assertIn(
                "总体模板与样本路线不匹配",
                rejected.stderr + rejected.stdout,
            )


if __name__ == "__main__":
    unittest.main()
