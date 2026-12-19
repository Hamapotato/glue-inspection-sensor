"""单张输入图像的自研总体胶路检测入口。

当前适配生成数据集的 ``frames`` 图像和同 ID 真值掩膜；相机或通用分割模型
应在后续通过 ``GlueSegmenter`` 接口接入，不能用不存在的兼容结果替代。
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

from algo.config import load_config  # noqa: E402
from algo.route_model import RouteTemplate  # noqa: E402
from algo.route_pipeline import RouteInspector  # noqa: E402
from algo.route_visualize import (  # noqa: E402
    draw_route_inspection,
    draw_route_quality_map,
)
from algo.segmentation import MaskSegmenter  # noqa: E402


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
    """定位含 route.json、labels 和 masks/glue 的生成数据集根目录。"""

    if explicit_root:
        root = Path(explicit_root).resolve()
        if (root / "route.json").is_file():
            return root
        raise FileNotFoundError(f"指定数据集缺少 route.json：{root}")

    for candidate in image_path.resolve().parents:
        if (
            (candidate / "route.json").is_file()
            and (candidate / "masks" / "glue").is_dir()
        ):
            return candidate
    raise FileNotFoundError(
        "未找到生成数据集根目录；当前后端需要 route.json、labels 和 "
        "masks/glue 才能使用真值分割掩膜完成单帧检测"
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
    parser.add_argument("--config", default=None)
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
    mask_path = dataset_root / "masks" / "glue" / f"{image_id}.png"
    label_path = dataset_root / "labels" / f"{image_id}.json"
    route_path = dataset_root / "route.json"
    reference_path = dataset_root / "global" / "route_reference.png"
    for required in (mask_path, label_path, route_path, reference_path):
        if not required.is_file():
            raise FileNotFoundError(f"生成数据集缺少配套文件：{required}")

    image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    reference = cv2.imread(str(reference_path), cv2.IMREAD_GRAYSCALE)
    if image is None or mask is None or reference is None:
        raise OSError(f"无法解码输入图像或配套文件：{image_id}")

    label = json.loads(label_path.read_text(encoding="utf-8"))
    config = load_config(args.config)
    route = RouteTemplate.from_json(route_path)
    inspector = RouteInspector(
        route,
        config,
        MaskSegmenter(mask, source="dataset_truth_mask"),
    )
    output = inspector.run(
        image,
        np.asarray(label["nominal_camera_transform"], dtype=np.float64),
    )
    overlay = draw_route_inspection(
        image,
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
    result_payload = {
        "image_id": image_id,
        "input_image": str(image_path),
        "dataset_root": str(dataset_root),
        "route_id": route.route_id,
        "source": "synthetic",
        "acceptance_eligible": False,
        "model_validation_status": "not_run",
        "segmentation_source": output.segmentation["source"],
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
        "degradations": output.degradations,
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
