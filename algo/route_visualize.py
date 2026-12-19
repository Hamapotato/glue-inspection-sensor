"""总体胶路边缘对检测结果可视化。"""

from __future__ import annotations

import cv2
import numpy as np

from .edge_pair import RouteInspectionResult
from .route_model import RouteTemplate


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


def _route_points_in_range(
    route: RouteTemplate,
    s_start: float,
    s_end: float,
) -> np.ndarray:
    """返回指定弧长范围内的总体路线点列。"""

    lower = float(np.clip(min(s_start, s_end), 0.0, 1.0))
    upper = float(np.clip(max(s_start, s_end), 0.0, 1.0))
    selected = (route.s >= lower) & (route.s <= upper)
    points = route.centers()[selected]
    if len(points) >= 2:
        return points
    s_values = np.unique(
        np.concatenate(
            [
                np.asarray([lower, upper], dtype=np.float64),
                route.s[selected],
            ]
        )
    )
    x_values = np.interp(s_values, route.s, route.x)
    y_values = np.interp(s_values, route.s, route.y)
    return np.column_stack([x_values, y_values])


def draw_route_quality_map(
    route: RouteTemplate,
    reference_image: np.ndarray,
    result: RouteInspectionResult,
    *,
    s_view_center: float | None = None,
) -> np.ndarray:
    """在工件总体参考图上标出理论路线、当前拍摄段和缺陷区间。"""

    canvas = (
        cv2.cvtColor(reference_image, cv2.COLOR_GRAY2BGR)
        if reference_image.ndim == 2
        else reference_image.copy()
    )
    standard = np.round(route.centers()).astype(np.int32).reshape(-1, 1, 2)
    cv2.polylines(
        canvas,
        [standard],
        False,
        (86, 112, 132),
        5,
        cv2.LINE_AA,
    )

    if result.calipers:
        s_values = [caliper.s for caliper in result.calipers]
        view_start = min(s_values)
        view_end = max(s_values)
        view_points = _route_points_in_range(route, view_start, view_end)
        if len(view_points) >= 2:
            current_color = (
                (70, 205, 55)
                if result.status == "OK"
                else (0, 180, 255)
            )
            cv2.polylines(
                canvas,
                [np.round(view_points).astype(np.int32).reshape(-1, 1, 2)],
                False,
                current_color,
                14,
                cv2.LINE_AA,
            )
    else:
        view_start = None
        view_end = None

    for defect in result.defects:
        defect_start = float(defect["s_start"])
        defect_end = float(defect["s_end"])
        defect_points = _route_points_in_range(route, defect_start, defect_end)
        if len(defect_points) < 2:
            continue
        cv2.polylines(
            canvas,
            [np.round(defect_points).astype(np.int32).reshape(-1, 1, 2)],
            False,
            (30, 40, 255),
            18,
            cv2.LINE_AA,
        )
        center_index = min(
            len(defect_points) // 2,
            len(defect_points) - 1,
        )
        label_point = np.round(defect_points[center_index]).astype(int)
        cv2.putText(
            canvas,
            str(defect.get("code", "DEFECT")),
            (int(label_point[0] + 10), int(label_point[1] - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75,
            (30, 40, 255),
            2,
            cv2.LINE_AA,
        )

    if s_view_center is not None:
        center = _route_points_in_range(
            route,
            s_view_center,
            s_view_center,
        )[0]
        cv2.drawMarker(
            canvas,
            tuple(np.round(center).astype(int)),
            (255, 220, 30),
            cv2.MARKER_CROSS,
            24,
            3,
            cv2.LINE_AA,
        )

    lines = [
        f"{route.route_id}  {result.status} / {result.verdict_code}",
    ]
    if view_start is not None and view_end is not None:
        lines.append(f"current view s=[{view_start:.3f}, {view_end:.3f}]")
    if s_view_center is not None:
        lines.append(f"s_view_center={s_view_center:.3f}")
    lines.append("blue=standard  green/orange=current  red=defect")
    panel_height = 16 + len(lines) * 30
    cv2.rectangle(
        canvas,
        (12, 12),
        (640, panel_height),
        (18, 24, 31),
        -1,
    )
    for row, text in enumerate(lines):
        cv2.putText(
            canvas,
            text,
            (24, 38 + row * 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.72,
            (235, 240, 245),
            2,
            cv2.LINE_AA,
        )
    return canvas
