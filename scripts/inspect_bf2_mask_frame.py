"""BF2-F491 胶条像素掩膜单帧识别入口。

支持磁盘图片和相机标准输入内存帧。链路运行 RPN RoI 定位及
``bf2_f491_mask_unet_roi512_random80_seed20261220/onnx/mask.onnx``，
只输出像素识别结果，不加载总体模板、不匹配百分比位置、不输出缺陷 OK/NG。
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
    load_bf2_mask_settings_file,
    resolve_model_path,
)
from algo.bf2_mask import mask_segmenter_from_config  # noqa: E402
from algo.config import load_config  # noqa: E402
from algo.route_visualize import draw_bf2_mask_inference  # noqa: E402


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


def _configured_model_path(
    config: object,
    dotted_key: str,
) -> str | None:
    """解析配置文件中的模型路径，保留未配置时的 None。"""

    raw = config.get(dotted_key)  # type: ignore[attr-defined]
    if raw is None or not str(raw).strip():
        return None
    return str(resolve_model_path(str(raw).strip()))


def main() -> int:
    parser = argparse.ArgumentParser(
        description="对 BF2 单张图片或相机内存帧执行胶条像素掩膜识别"
    )
    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument("--image", help="磁盘图片路径")
    input_group.add_argument(
        "--memory-stdin",
        action="store_true",
        help="从标准输入读取 Mono8/RGB24 原始内存帧",
    )
    parser.add_argument("--out", required=True)
    parser.add_argument("--width", type=int)
    parser.add_argument("--height", type=int)
    parser.add_argument("--stride", type=int)
    parser.add_argument("--pixel-format", choices=("mono8", "rgb24"))
    parser.add_argument("--config", default=None)
    parser.add_argument("--settings-json", default=None)
    parser.add_argument(
        "--model-path",
        default=None,
        help="直接覆盖 segmentation.model_path，用于独立模型冒烟",
    )
    args = parser.parse_args()

    output_root = Path(args.out).resolve()
    if output_root.exists() and any(output_root.iterdir()):
        raise FileExistsError(f"单帧输出目录非空：{output_root}")
    output_root.mkdir(parents=True, exist_ok=True)

    if args.memory_stdin:
        if None in (
            args.width,
            args.height,
            args.stride,
            args.pixel_format,
        ):
            parser.error(
                "--memory-stdin 必须同时提供 --width --height --stride "
                "--pixel-format"
            )
        display, gray = _decode_memory_image(
            sys.stdin.buffer.read(),
            width=args.width,
            height=args.height,
            stride=args.stride,
            pixel_format=args.pixel_format,
        )
        input_source = "camera_memory"
        input_image: str | None = None
    else:
        image_path = Path(args.image).resolve()
        if not image_path.is_file():
            raise FileNotFoundError(f"输入图像不存在：{image_path}")
        gray = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            raise OSError(f"无法解码输入图像：{image_path}")
        display = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        input_source = "disk_image"
        input_image = str(image_path)

    config = load_config(args.config)
    if args.settings_json:
        config = load_bf2_mask_settings_file(args.settings_json, config)
    if args.model_path:
        config["segmentation"]["model_path"] = str(
            Path(args.model_path).resolve()
        )
    segmenter = mask_segmenter_from_config(config)
    inference = segmenter.infer(gray)
    segmentation = inference.segmentation
    rpn_result = inference.rpn_result
    tiled_model = segmenter.inference_mode == "sliding_window"

    verdict_code = (
        "MASK_SEGMENTATION_ONLY"
        if inference.crop_count > 0
        else "NO_ROI"
    )
    if tiled_model:
        message = (
            "总体胶路像素掩膜识别完成；当前仅测试识别能力，"
            "不加载模板、不判断缺陷 OK/NG"
        )
    elif inference.crop_count > 0:
        message = (
            "BF2 胶条像素掩膜识别完成；当前仅测试识别能力，"
            "不加载模板、不判断缺陷 OK/NG"
        )
    else:
        message = (
            "RPN 未定位到胶条 RoI，BF2 掩膜模型没有可裁剪区域；"
            "当前不生成 OK/NG"
        )
    if tiled_model:
        diagnostics = (
            "总体胶路 mask ONNX 整图滑窗已加载"
            + f" · tiles {inference.crop_count} 个"
            + f" · 掩膜区域 {inference.foreground_pixels} px"
            + f" ({inference.foreground_ratio:.3%})"
            + f" · 总耗时 {inference.elapsed_ms:.2f} ms"
        )
        status_lines = (
            f"SEGMENTATION ONLY / {verdict_code}",
            (
                f"tiled mask={inference.crop_count}  "
                f"threshold={segmentation.threshold:.2f}"
            ),
            (
                f"glue={inference.foreground_pixels} px  "
                f"ratio={inference.foreground_ratio:.3%}"
            ),
            f"mask total={inference.elapsed_ms:.2f} ms  no template / no OK-NG",
        )
    else:
        diagnostics = (
            "BF2 mask ONNX + RPN 已加载"
            + f" · RoI {len(rpn_result.boxes)} 个"
            + f" · 掩膜区域 {inference.foreground_pixels} px"
            + f" ({inference.foreground_ratio:.3%})"
            + f" · 总耗时 {inference.elapsed_ms:.2f} ms"
        )
        status_lines = (
            f"SEGMENTATION ONLY / {verdict_code}",
            (
                f"RPN RoI={len(rpn_result.boxes)}  "
                f"mask crops={inference.crop_count}  "
                f"threshold={segmentation.threshold:.2f}"
            ),
            (
                f"glue={inference.foreground_pixels} px  "
                f"ratio={inference.foreground_ratio:.3%}"
            ),
            f"mask total={inference.elapsed_ms:.2f} ms  no template / no OK-NG",
        )
    overlay = draw_bf2_mask_inference(
        display,
        segmentation.mask,
        rpn_result,
        status_lines=status_lines,
    )
    binary_mask = np.where(
        segmentation.mask > 0,
        255,
        0,
    ).astype(np.uint8)
    mask_bgr = cv2.cvtColor(binary_mask, cv2.COLOR_GRAY2BGR)

    overlay_path = output_root / "overlay.png"
    mask_path = output_root / "mask.png"
    if not cv2.imwrite(str(overlay_path), overlay):
        raise OSError(f"无法写入 BF2 识别叠加图：{overlay_path}")
    if not cv2.imwrite(str(mask_path), mask_bgr):
        raise OSError(f"无法写入 BF2 二值掩膜：{mask_path}")

    payload = {
        "source": input_source,
        "input_image": input_image,
        "acceptance_eligible": False,
        "model_validation_status": "mask_asset_loaded_inference_only",
        "model_path": str(segmenter.model_path),
        "rpn_model_path": (
            None
            if tiled_model
            else _configured_model_path(
                config,
                "rpn_locator.model_path",
            )
        ),
        "model_role": "glue_strip_pixel_segmenter",
        "model_loading_status": (
            "route_mask_onnx_loaded"
            if tiled_model
            else "bf2_mask_onnx_loaded"
        ),
        "mask_inference_mode": segmenter.inference_mode,
        "segmentation_source": segmentation.source,
        "segmentation_role": "pixel_mask_recognition_only",
        "segmentation_threshold": segmentation.threshold,
        "foreground_pixels": inference.foreground_pixels,
        "foreground_ratio": round(inference.foreground_ratio, 8),
        "rpn_locator": (
            {
                "enabled": False,
                "status": "not_used_tiled_inference",
                "model_path": None,
                **rpn_result.as_dict(),
            }
            if tiled_model
            else {
                "enabled": True,
                "status": "completed",
                "model_path": _configured_model_path(
                    config,
                    "rpn_locator.model_path",
                ),
                **rpn_result.as_dict(),
            }
        ),
        "verdict": "UNKNOWN",
        "verdict_code": verdict_code,
        "message": message,
        "flaw_count": 0,
        "defect_types": [],
        "diagnostics": diagnostics,
        "overlay": overlay_path.name,
        "auxiliary_image": mask_path.name,
        "route_map": None,
        "template_path": None,
        "route_id": None,
        "degradations": [
            (
                "当前模式执行自生成胶路样本的整图滑窗胶条像素识别，不加载总体模板"
                if tiled_model
                else "当前模式执行 BF2 胶条像素识别，不加载总体模板"
            ),
            "未进行百分比选段、模板轨迹匹配、缺陷判定或真实标定",
            "UNKNOWN 表示识别过程完成但本模式不产生 OK/NG",
        ],
        "settings_json": (
            str(Path(args.settings_json).resolve())
            if args.settings_json
            else None
        ),
        "timings_ms": {
            "rpn_locate": round(rpn_result.elapsed_ms, 3),
            "mask_pipeline_total": inference.elapsed_ms,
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
