"""使用真值分割掩膜评测自研理论轨迹边缘对流水线。

该脚本验证的是边缘对和判定逻辑，不验证分割模型；所有结果均为合成非验收结果。
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from algo.config import load_config  # noqa: E402
from algo.route_model import RouteTemplate  # noqa: E402
from algo.route_pipeline import RouteInspector  # noqa: E402
from algo.route_visualize import draw_route_inspection  # noqa: E402
from algo.segmentation import MaskSegmenter  # noqa: E402


def _primary_code(row: dict[str, str]) -> str:
    """把期望结果转换成与自研流水线一致的代码。"""

    result = row["expected_result"]
    return {
        "OK": "OK",
        "BROKEN": "BROKEN",
        "TOO_WIDE": "TOO_WIDE",
        "TOO_NARROW": "TOO_NARROW",
        "BENT": "BENT",
    }[result]


def main() -> int:
    parser = argparse.ArgumentParser(
        description="用真值掩膜评测自研理论轨迹边缘对流水线"
    )
    parser.add_argument(
        "--dataset",
        default="outputs/synthetic/glue-route-local-v1",
    )
    parser.add_argument(
        "--out",
        default="outputs/route-inspection/glue-route-local-v1-eval",
    )
    parser.add_argument(
        "--config",
        default=None,
    )
    args = parser.parse_args()

    dataset_root = Path(args.dataset)
    output_root = Path(args.out)
    if output_root.exists() and any(output_root.iterdir()):
        raise FileExistsError(f"评测输出目录非空：{output_root}")
    (output_root / "overlays").mkdir(parents=True, exist_ok=True)

    config = load_config(args.config)
    route = RouteTemplate.from_json(dataset_root / "route.json")
    with open(
        dataset_root / "manifest.csv",
        newline="",
        encoding="utf-8",
    ) as handle:
        rows = list(csv.DictReader(handle))

    results: list[dict[str, Any]] = []
    scenario_summary: dict[str, dict[str, Any]] = {}
    for row in rows:
        image_path = dataset_root / row["image"]
        mask_path = dataset_root / row["mask"]
        label_path = (
            dataset_root
            / "labels"
            / f"{row['image_id']}.json"
        )
        image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        if image is None or mask is None:
            raise OSError(f"无法读取样本：{row['image_id']}")
        label = json.loads(label_path.read_text(encoding="utf-8"))
        inspector = RouteInspector(
            route,
            config,
            MaskSegmenter(mask, source="dataset_truth_mask"),
        )
        output = inspector.run(
            image,
            np.asarray(
                label["nominal_camera_transform"],
                dtype=float,
            ),
        )
        expected_code = _primary_code(row)
        predicted_code = output.inspection.verdict_code
        correct = predicted_code == expected_code
        overlay = draw_route_inspection(
            image,
            output.mask,
            output.inspection,
        )
        overlay_path = output_root / "overlays" / f"{row['image_id']}.png"
        if not cv2.imwrite(str(overlay_path), overlay):
            raise OSError(f"无法写入评测叠加图：{overlay_path}")
        result_data = output.as_dict()
        result_data.update(
            {
                "image_id": row["image_id"],
                "scenario": row["scenario"],
                "expected_code": expected_code,
                "predicted_code": predicted_code,
                "correct": correct,
                "overlay": str(
                    overlay_path.relative_to(output_root)
                ).replace("\\", "/"),
                "source": "synthetic",
                "acceptance_eligible": False,
            }
        )
        results.append(result_data)

        scenario = row["scenario"]
        bucket = scenario_summary.setdefault(
            scenario,
            {
                "sample_count": 0,
                "correct_count": 0,
                "predicted_codes": Counter(),
                "pose_valid_count": 0,
                "valid_ratio_sum": 0.0,
            },
        )
        bucket["sample_count"] += 1
        bucket["correct_count"] += int(correct)
        bucket["predicted_codes"][predicted_code] += 1
        bucket["pose_valid_count"] += int(output.inspection.pose.valid)
        bucket["valid_ratio_sum"] += float(
            output.inspection.statistics.get("valid_ratio", 0.0)
        )

    serializable_summary: dict[str, Any] = {}
    for scenario, bucket in scenario_summary.items():
        samples = int(bucket["sample_count"])
        serializable_summary[scenario] = {
            "sample_count": samples,
            "correct_count": int(bucket["correct_count"]),
            "predicted_codes": dict(bucket["predicted_codes"]),
            "pose_valid_count": int(bucket["pose_valid_count"]),
            "mean_valid_ratio": (
                float(bucket["valid_ratio_sum"]) / samples
                if samples
                else 0.0
            ),
        }

    overall_correct = sum(int(item["correct"]) for item in results)
    summary = {
        "dataset": str(dataset_root),
        "source": "synthetic",
        "acceptance_eligible": False,
        "warning": (
            "本报告使用真值分割掩膜，只验证卡尺、边缘对、位姿和判定逻辑；"
            "不是分割模型指标或真实验收结果。"
        ),
        "sample_count": len(results),
        "exact_match_count": overall_correct,
        "exact_match_ratio": (
            overall_correct / len(results) if results else 0.0
        ),
        "scenario_summary": serializable_summary,
    }
    (output_root / "results.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (output_root / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"评测输出：{output_root}")
    print(f"样本数：{len(results)}")
    print(f"主判定匹配：{overall_correct}/{len(results)}")
    for scenario, item in serializable_summary.items():
        print(
            f"{scenario}: "
            f"{item['correct_count']}/{item['sample_count']} "
            f"{item['predicted_codes']}"
        )
    print("警告：使用真值掩膜的合成评测，acceptance_eligible=false。")
    return 0 if overall_correct == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
