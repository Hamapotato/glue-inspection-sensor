"""用分割模型输出掩膜执行单张总体胶路检测。

脚本加载配置中的 ONNX 胶条像素分割模型，把模型概率输出按阈值二值化，再把
该掩膜送入理论卡尺和边缘对检测。生成数据集中的 ``masks/glue`` 标注真值不再
参与检测；``labels`` 只提供理论胶路到当前画面的名义变换和路线位置元数据。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from algo.backend_settings import load_settings_file  # noqa: E402
from algo.bf2_mask import mask_segmenter_from_config  # noqa: E402
from algo.config import load_config  # noqa: E402
from algo.route_model import RouteTemplate  # noqa: E402
from algo.route_pipeline import RouteInspector  # noqa: E402
from algo.route_visualize import (  # noqa: E402
    draw_route_inspection,
    draw_route_quality_map,
)


DEFECT_TYPE_CODES = {
    "width": 1,
    "position": 2,
    "bend": 2,
    "step": 3,
    "break": 4,
    "bubble": 5,
}


def _find_dataset_root(
    image_path: Path,
    explicit_root: str | None,
) -> Path:
    """定位含 route.json 和 labels 的生成数据集根目录。"""

    if explicit_root:
        root = Path(explicit_root).resolve()
        if (root / "route.json").is_file():
            return root
        raise FileNotFoundError(f"指定数据集缺少 route.json：{root}")

    for candidate in image_path.resolve().parents:
        if (
            (candidate / "route.json").is_file()
            and (candidate / "labels").is_dir()
        ):
            return candidate
    raise FileNotFoundError(
        "未找到生成数据集根目录；当前后端需要 route.json 和 labels。"
        "像素掩膜由配置的 ONNX 分割模型实时生成，不读取标注掩膜"
    )


def _find_template_route(template_path: Path) -> Path:
    """从所选模板图片或其上级目录定位配套 route.json。"""

    for candidate in template_path.parents:
        route_path = candidate / "route.json"
        if route_path.is_file():
            return route_path
    raise FileNotFoundError(
        f"所选模板图片附近没有 route.json，无法校验路线：{template_path}"
    )


def _validate_template_extent(
    reference: np.ndarray,
    route: RouteTemplate,
    template_path: Path,
) -> None:
    """拒绝与路线工件坐标尺寸明显不匹配的模板图片。"""

    height, width = reference.shape[:2]
    x_min, x_max = float(np.min(route.x)), float(np.max(route.x))
    y_min, y_max = float(np.min(route.y)), float(np.max(route.y))
    if (
        x_min < 0.0
        or y_min < 0.0
        or x_max > width
        or y_max > height
    ):
        raise ValueError(
            "所选模板图片尺寸与路线坐标不一致："
            f"route=({x_min:.1f},{y_min:.1f})–({x_max:.1f},{y_max:.1f})，"
            f"image={width}x{height}，文件={template_path}"
        )


def _verdict_for_status(status: str) -> str:
    """把系统状态和质量状态分开映射到前端判定。"""

    if status == "OK":
        return "OK"
    if status.startswith("INVALID_"):
        return "UNKNOWN"
    return "NG"


def _unique_defect_codes(result: Any) -> list[int]:
    """把算法缺陷类别转为查看器的 VM 兼容类型编码。"""

    codes: list[int] = []
    for defect in result.inspection.defects:
        code = DEFECT_TYPE_CODES.get(str(defect.get("type", "")))
        if code is not None and code not in codes:
            codes.append(code)
    return codes


def main() -> int:
    parser = argparse.ArgumentParser(
        description="对单张局部拍摄图执行自研总体胶路边缘对检测"
    )
    parser.add_argument("--image", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--dataset", default=None)
    parser.add_argument(
        "--template",
        default=None,
        help="总体模板图片；其目录或上级目录必须含配套 route.json",
    )
    parser.add_argument("--config", default=None)
    parser.add_argument(
        "--settings-json",
        default=None,
        help="WPF 后台参数页保存的 JSON；合并到默认配置后执行检测",
    )
    args = parser.parse_args()

    image_path = Path(args.image).resolve()
    output_root = Path(args.out).resolve()
    if not image_path.is_file():
        raise FileNotFoundError(f"输入图像不存在：{image_path}")
    if output_root.exists() and any(output_root.iterdir()):
        raise FileExistsError(f"单帧输出目录非空：{output_root}")
    output_root.mkdir(parents=True, exist_ok=True)

    dataset_root = _find_dataset_root(image_path, args.dataset)
    image_id = image_path.stem
    label_path = dataset_root / "labels" / f"{image_id}.json"
    route_path = dataset_root / "route.json"
    reference_path = (
        Path(args.template).resolve()
        if args.template
        else dataset_root / "global" / "route_reference.png"
    )
    for required in (label_path, route_path, reference_path):
        if not required.is_file():
            raise FileNotFoundError(f"生成数据集缺少配套文件：{required}")

    image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    reference = cv2.imread(str(reference_path), cv2.IMREAD_GRAYSCALE)
    if image is None or reference is None:
        raise OSError(f"无法解码输入图像或配套文件：{image_id}")

    label = json.loads(label_path.read_text(encoding="utf-8"))
    config = load_config(args.config)
    if args.settings_json:
        config = load_settings_file(args.settings_json, config)
    route = RouteTemplate.from_json(route_path)
    template_route_path = (
        _find_template_route(reference_path)
        if args.template
        else route_path
    )
    template_route_data = json.loads(
        template_route_path.read_text(encoding="utf-8")
    )
    template_route_id = str(template_route_data.get("route_id", ""))
    if template_route_id != route.route_id:
        raise ValueError(
            "总体模板与样本路线不匹配："
            f"template.route_id={template_route_id!r}，"
            f"sample.route_id={route.route_id!r}"
        )
    if str(label.get("route_id", "")) != route.route_id:
        raise ValueError(
            "样本标签与 route.json 不匹配："
            f"label.route_id={label.get('route_id')!r}，"
            f"route.route_id={route.route_id!r}"
        )
    _validate_template_extent(reference, route, reference_path)
    segmenter = mask_segmenter_from_config(config)
    inspector = RouteInspector(
        route,
        config,
        segmenter,
    )
    output = inspector.run(
        image,
        np.asarray(label["nominal_camera_transform"], dtype=np.float64),
    )
    overlay = draw_route_inspection(
        output.mask,
        output.inspection,
    )
    route_map = draw_route_quality_map(
        route,
        reference,
        output.inspection,
        s_view_center=float(
            label.get("s_view_center", label.get("s_gun", 0.0))
        ),
    )

    overlay_path = output_root / "overlay.png"
    route_map_path = output_root / "route_map.png"
    if not cv2.imwrite(str(overlay_path), overlay):
        raise OSError(f"无法写入检测叠加图：{overlay_path}")
    if not cv2.imwrite(str(route_map_path), route_map):
        raise OSError(f"无法写入总体胶路图：{route_map_path}")

    defect_types = _unique_defect_codes(output)
    verdict_code = output.inspection.verdict_code
    verdict = _verdict_for_status(output.inspection.status)
    degradations = list(output.degradations)
    model_path = str(
        getattr(
            segmenter,
            "model_path",
            config.get("segmentation.model_path", ""),
        )
    )
    segmentation_source = str(output.segmentation["source"])
    model_threshold = float(
        getattr(
            segmenter,
            "threshold",
            output.segmentation["threshold"],
        )
    )
    inference_mode = str(
        getattr(segmenter, "inference_mode", "external")
    )
    diagnostics = (
        "ONNX 掩膜模型已加载"
        + f" · 推理模式={inference_mode}"
        + f" · 模型阈值={model_threshold:.3f}"
        + f" · 像素掩膜={segmentation_source}"
    )
    model_loading_status = (
        "route_mask_onnx_loaded"
        if inference_mode == "sliding_window"
        else "mask_onnx_loaded"
    )
    result_payload = {
        "image_id": image_id,
        "input_image": str(image_path),
        "dataset_root": str(dataset_root),
        "route_id": route.route_id,
        "template_path": str(reference_path),
        "template_route_id": template_route_id,
        "source": "synthetic",
        "acceptance_eligible": False,
        "model_validation_status": "synthetic_mask_model_inference",
        "model_path": model_path,
        "model_role": "glue_strip_pixel_segmenter",
        "model_loading_status": model_loading_status,
        "model_inference_mode": inference_mode,
        "model_binary_threshold": model_threshold,
        "diagnostics": diagnostics,
        "segmentation_source": segmentation_source,
        "segmentation_role": "precise_pixel_mask_required_for_route_inspection",
        "mask_generation": "model_probability_threshold",
        "route_placement_source": "labels.nominal_camera_transform",
        "verdict": verdict,
        "verdict_code": verdict_code,
        "message": output.inspection.message,
        "flaw_count": len(output.inspection.defects),
        "defect_types": defect_types,
        "overlay": overlay_path.name,
        "route_map": route_map_path.name,
        "s_gun": float(label.get("s_gun", 0.0)),
        "s_view_center": float(label.get("s_view_center", 0.0)),
        "scenario": label.get("scenario"),
        "expected_result": label.get("expected_result"),
        "degradations": degradations,
        "settings_json": (
            str(Path(args.settings_json).resolve())
            if args.settings_json
            else None
        ),
        "route_inspection_settings": config["route_inspection"],
        "timings_ms": output.timings_ms,
        "inspection": output.inspection.as_dict(),
    }
    result_path = output_root / "result.json"
    result_path.write_text(
        json.dumps(result_payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"INSPECTION_RESULT={result_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
