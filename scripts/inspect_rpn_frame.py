"""对相机内存帧执行 RPN 胶条 RoI 定位。

像素从标准输入传入，不先把相机帧写入磁盘。当前 BF2-F491 模型只输出胶条
候选框，不输出像素掩膜，因此本入口只返回 ``UNKNOWN / RPN_ROI_ONLY``，用于
在前端验证模型定位结果，不能伪装成完整 OK/NG 缺陷判定。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from algo.backend_settings import (  # noqa: E402
    load_settings_file,
    resolve_model_path,
)
from algo.config import load_config  # noqa: E402
from algo.route_model import RouteTemplate  # noqa: E402
from algo.route_visualize import (  # noqa: E402
    draw_rpn_rois,
    draw_rpn_route_map,
)
from algo.rpn import locator_from_config  # noqa: E402


def _decode_memory_image(
    raw: bytes,
    *,
    width: int,
    height: int,
    stride: int,
    pixel_format: str,
) -> tuple[np.ndarray, np.ndarray]:
    """把 Mono8/RGB24 原始内存帧解码为显示图与灰度图。"""

    if width <= 0 or height <= 0:
        raise ValueError("相机帧宽高必须大于 0")
    bytes_per_pixel = 1 if pixel_format == "mono8" else 3
    minimum_stride = width * bytes_per_pixel
    if stride < minimum_stride:
        raise ValueError(
            f"相机帧 stride={stride} 小于最小行字节数 {minimum_stride}"
        )
    expected_size = stride * height
    if len(raw) != expected_size:
        raise ValueError(
            f"相机帧字节数不匹配：收到 {len(raw)}，应为 {expected_size}"
        )
    rows = np.frombuffer(raw, dtype=np.uint8).reshape(height, stride)
    active = rows[:, :minimum_stride].copy()
    if pixel_format == "mono8":
        gray = active.reshape(height, width)
        display = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        return display, gray
    rgb = active.reshape(height, width, 3)
    display = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    gray = cv2.cvtColor(display, cv2.COLOR_BGR2GRAY)
    return display, gray


def _find_template_route(template_path: Path) -> Path:
    for candidate in template_path.parents:
        route_path = candidate / "route.json"
        if route_path.is_file():
            return route_path
    raise FileNotFoundError(
        f"所选模板图片附近没有 route.json，无法生成总体胶路图：{template_path}"
    )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="对标准输入传入的相机内存帧执行 RPN 胶条 RoI 定位"
    )
    parser.add_argument("--out", required=True)
    parser.add_argument("--width", required=True, type=int)
    parser.add_argument("--height", required=True, type=int)
    parser.add_argument("--stride", required=True, type=int)
    parser.add_argument(
        "--pixel-format",
        required=True,
        choices=("mono8", "rgb24"),
    )
    parser.add_argument(
        "--template",
        default=None,
        help="可选总体模板图片；存在 route.json 时同时生成总体胶路图",
    )
    parser.add_argument("--config", default=None)
    parser.add_argument("--settings-json", default=None)
    args = parser.parse_args()

    output_root = Path(args.out).resolve()
    if output_root.exists() and any(output_root.iterdir()):
        raise FileExistsError(f"单帧输出目录非空：{output_root}")
    output_root.mkdir(parents=True, exist_ok=True)

    display, gray = _decode_memory_image(
        sys.stdin.buffer.read(),
        width=args.width,
        height=args.height,
        stride=args.stride,
        pixel_format=args.pixel_format,
    )
    config = load_config(args.config)
    if args.settings_json:
        config = load_settings_file(args.settings_json, config)
    locator = locator_from_config(config)
    if locator is None:
        raise ValueError(
            "RPN 胶条定位器已关闭；相机内存帧必须启用 RPN 定位后运行"
        )
    rpn_result = locator.locate(gray)

    status_lines = (
        "RPN_ROI_ONLY / UNKNOWN",
        f"RPN RoI={len(rpn_result.boxes)}  "
        f"locate={rpn_result.elapsed_ms:.2f} ms",
        "ROI is not a pixel mask; OK/NG defect decision is disabled",
    )
    overlay = draw_rpn_rois(
        display,
        rpn_result,
        status_lines=status_lines,
    )
    overlay_path = output_root / "overlay.png"
    if not cv2.imwrite(str(overlay_path), overlay):
        raise OSError(f"无法写入 RPN 定位叠加图：{overlay_path}")

    route_map_path: Path | None = None
    template_path: Path | None = None
    route_id: str | None = None
    if args.template:
        template_path = Path(args.template).resolve()
        if not template_path.is_file():
            raise FileNotFoundError(f"总体模板图片不存在：{template_path}")
        reference = cv2.imread(
            str(template_path),
            cv2.IMREAD_GRAYSCALE,
        )
        if reference is None:
            raise OSError(f"无法解码总体模板图片：{template_path}")
        route_path = _find_template_route(template_path)
        route = RouteTemplate.from_json(route_path)
        route_id = route.route_id
        route_map = draw_rpn_route_map(
            route,
            reference,
            rpn_result,
        )
        route_map_path = output_root / "route_map.png"
        if not cv2.imwrite(str(route_map_path), route_map):
            raise OSError(f"无法写入总体胶路图：{route_map_path}")

    raw_model_path = config.get("segmentation.model_path")
    model_path = (
        str(resolve_model_path(str(raw_model_path)))
        if raw_model_path is not None and str(raw_model_path).strip()
        else None
    )
    top = rpn_result.boxes[0] if rpn_result.boxes else None
    if top is None:
        verdict_code = "NO_ROI"
        message = "RPN 未定位到胶条 RoI；当前链路不能生成 OK/NG 判定"
        diagnostics = "RPN ONNX 已加载 · 未定位到胶条 RoI"
    else:
        verdict_code = "RPN_ROI_ONLY"
        message = (
            "RPN 已定位胶条 RoI；缺少像素级分割掩膜，"
            "当前不生成 OK/NG 缺陷判定"
        )
        diagnostics = (
            f"RPN ONNX 已加载 · 最高置信度 {top.score:.3f}"
            f" · locate {rpn_result.elapsed_ms:.2f} ms"
        )

    payload = {
        "source": "camera_memory",
        "acceptance_eligible": False,
        "model_validation_status": "rpn_locator_only",
        "model_path": model_path,
        "model_role": "glue_strip_roi_locator",
        "model_loading_status": "rpn_onnx_loaded",
        "rpn_locator": {
            "enabled": True,
            "status": "completed",
            "model_path": model_path,
            **rpn_result.as_dict(),
        },
        "segmentation_source": "not_available",
        "segmentation_role": "pixel_mask_required_for_ok_ng_decision",
        "verdict": "UNKNOWN",
        "verdict_code": verdict_code,
        "message": message,
        "flaw_count": 0,
        "defect_types": [],
        "diagnostics": diagnostics,
        "overlay": overlay_path.name,
        "route_map": route_map_path.name if route_map_path else None,
        "template_path": str(template_path) if template_path else None,
        "route_id": route_id,
        "degradations": [
            "RPN 只输出胶条 RoI 定位框，不输出像素级胶条掩膜",
            "当前相机内存帧没有可用于边缘对量测的分割掩膜，禁止输出 OK/NG",
        ],
        "settings_json": (
            str(Path(args.settings_json).resolve())
            if args.settings_json
            else None
        ),
        "timings_ms": {
            "rpn_locate": round(rpn_result.elapsed_ms, 3),
            "total": round(rpn_result.elapsed_ms, 3),
        },
    }
    result_path = output_root / "result.json"
    result_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"INSPECTION_RESULT={result_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
