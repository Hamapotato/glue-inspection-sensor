"""海康采集桥触发配置测试；不打开真实相机。"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.camera_mvs_bridge import _configure_trigger  # noqa: E402


class FakeCamera:
    """记录 SDK 枚举/数值调用，用于核对触发配置顺序。"""

    def __init__(self) -> None:
        self.calls: list[tuple[str, str, object]] = []

    def MV_CC_SetEnumValue(self, key: str, value: int) -> int:
        self.calls.append(("enum", key, value))
        return 0

    def MV_CC_SetEnumValueByString(self, key: str, value: str) -> int:
        self.calls.append(("enum_string", key, value))
        return 0

    def MV_CC_SetBoolValue(self, key: str, value: bool) -> int:
        self.calls.append(("bool", key, value))
        return 0

    def MV_CC_SetIntValue(self, key: str, value: int) -> int:
        self.calls.append(("int", key, value))
        return 0

    def MV_CC_SetFloatValue(self, key: str, value: float) -> int:
        self.calls.append(("float", key, value))
        return 0


class TestCameraMvsBridge(unittest.TestCase):
    def test_software_once_uses_software_trigger(self) -> None:
        camera = FakeCamera()
        _configure_trigger(camera, "software-once", "RisingEdge")
        values = {(kind, key, value) for kind, key, value in camera.calls}
        self.assertIn(
            ("enum_string", "TriggerSource", "Software"),
            values,
        )
        self.assertIn(("enum", "TriggerMode", 1), values)
        self.assertIn(
            ("int", "AcquisitionBurstFrameCount", 1),
            values,
        )
        self.assertNotIn(
            "TriggerSoftware",
            {key for _, key, _ in camera.calls},
        )

    def test_external_mode_uses_line2_and_selected_edge(self) -> None:
        camera = FakeCamera()
        _configure_trigger(camera, "external", "FallingEdge")
        values = {(kind, key, value) for kind, key, value in camera.calls}
        self.assertIn(
            ("enum_string", "LineSelector", "Line2"),
            values,
        )
        self.assertIn(
            ("enum_string", "LineMode", "Input"),
            values,
        )
        self.assertIn(
            ("enum_string", "TriggerSource", "Line2"),
            values,
        )
        self.assertIn(
            ("enum_string", "TriggerActivation", "FallingEdge"),
            values,
        )
        self.assertIn(
            ("bool", "TriggerCacheEnable", False),
            values,
        )
        self.assertNotIn(
            ("enum_string", "TriggerSource", "Software"),
            values,
        )

    def test_continuous_mode_only_disables_trigger(self) -> None:
        camera = FakeCamera()
        _configure_trigger(camera, "continuous", "RisingEdge")
        self.assertEqual(camera.calls, [("enum", "TriggerMode", 0)])


if __name__ == "__main__":
    unittest.main()
