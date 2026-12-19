"""总体胶路边缘对检测结果可视化。"""

from __future__ import annotations

import cv2
import numpy as np

from .edge_pair import RouteInspectionResult


def draw_route_inspection(
    image: np.ndarray,
    mask: np.ndarray,
    result: RouteInspectionResult,
) -> np.ndarray:
    """绘制掩膜、理论卡尺、左右边缘、中心点、有效状态和缺陷分区。"""

    canvas = (
        cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        if image.ndim == 2
        else image.copy()
    )
    binary = np.asarray(mask) > 0
    overlay = canvas.copy()
    overlay[binary] = (
        0.45 * overlay[binary] + 0.55 * np.array([0, 220, 0])
    ).astype(np.uint8)
    canvas = overlay

    abnormal_indices = {
        index
        for defect in result.defects
        for index in range(
            int(defect["start_index"]),
            int(defect["end_index"]) + 1,
        )
    }
    for sample in result.samples:
        center = np.asarray(sample.center, dtype=np.float64)
        normal = np.asarray(sample.normal, dtype=np.float64)
        caliper = next(
            item for item in result.calipers if item.index == sample.index
        )
        half = caliper.length_px / 2.0
        start = center - normal * half
        end = center + normal * half
        if not sample.valid:
            color = (0, 0, 255)
        elif sample.index in abnormal_indices:
            color = (255, 0, 255)
        else:
            color = (255, 160, 0)
        cv2.line(
            canvas,
            tuple(np.round(start).astype(int)),
            tuple(np.round(end).astype(int)),
            color,
            1,
            cv2.LINE_AA,
        )
        if sample.left is not None:
            cv2.circle(
                canvas,
                tuple(np.round(sample.left).astype(int)),
                2,
                (255, 255, 0),
                -1,
                cv2.LINE_AA,
            )
        if sample.right is not None:
            cv2.circle(
                canvas,
                tuple(np.round(sample.right).astype(int)),
                2,
                (255, 255, 0),
                -1,
                cv2.LINE_AA,
            )
        if sample.midpoint is not None:
            cv2.circle(
                canvas,
                tuple(np.round(sample.midpoint).astype(int)),
                1,
                (0, 0, 255),
                -1,
                cv2.LINE_AA,
            )

    color = (0, 200, 0) if result.status == "OK" else (0, 0, 255)
    statistics = result.statistics
    lines = [
        f"{result.status} / {result.verdict_code}",
        (
            f"valid={statistics.get('valid_count', 0)}/"
            f"{statistics.get('sample_count', 0)}  "
            f"pose={result.pose.inlier_ratio:.2f}"
        ),
        (
            f"width_ratio=[{statistics.get('min_width_ratio', 0.0):.2f}, "
            f"{statistics.get('max_width_ratio', 0.0):.2f}]  "
            f"offset={statistics.get('max_abs_position_offset_px', 0.0):.1f}px"
        ),
    ]
    for row, text in enumerate(lines):
        y = 22 + row * 22
        cv2.putText(
            canvas,
            text,
            (8, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 0, 0),
            3,
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            text,
            (8, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            1,
            cv2.LINE_AA,
        )
    return canvas
