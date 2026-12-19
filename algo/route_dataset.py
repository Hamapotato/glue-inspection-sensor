"""生成总体标准胶路和局部拍摄合成数据集。

该数据集服务于脱离 VisionMaster 的理论轨迹卡尺与边缘对量测：

1. 在工件坐标中定义一条完整、正常的总体理论胶路；
2. 按弧长百分比选择局部视野并模拟相机位姿变化；
3. 在同一理论上生成正常、断胶、过宽、过窄和局部弯曲样本；
4. 同时输出图像、真值掩膜、路线、相机变换、缺陷区间和规范命名。

所有数据均为合成数据，只能用于算法开发与流程冒烟，不能作为真实产线验收指标。
"""

from __future__ import annotations

import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import cv2
import numpy as np

from .synthetic_dataset import _draw_scene

TASK = "route_local_edge_pair_validation"
SCENARIOS: tuple[str, ...] = ("normal", "break", "wide", "narrow", "bend")
EXPECTED_RESULTS: dict[str, str] = {
    "normal": "OK",
    "break": "BROKEN",
    "wide": "TOO_WIDE",
    "narrow": "TOO_NARROW",
    "bend": "BENT",
}


@dataclass(frozen=True)
class RouteGeometry:
    """总体理论胶路在工件坐标系中的等弧长采样结果。"""

    s: np.ndarray
    x: np.ndarray
    y: np.ndarray
    tangent_x: np.ndarray
    tangent_y: np.ndarray
    normal_x: np.ndarray
    normal_y: np.ndarray
    width: np.ndarray
    length_px: float


@dataclass(frozen=True)
class LocalCamera:
    """一次局部拍摄的名义位姿和实际位姿。"""

    s_view_center: float
    s_gun: float
    nominal_transform: np.ndarray
    actual_transform: np.ndarray
    along_delta_px: float
    cross_delta_px: float
    angle_delta_deg: float


@dataclass(frozen=True)
class RouteLocalDatasetSummary:
    """一次总体胶路局部拍摄数据集的生成结果。"""

    output_dir: Path
    seed: int
    sample_count: int
    scenario_counts: dict[str, int]
    route_id: str
    global_reference: str


def _uniform(
    rng: np.random.Generator,
    bounds: list[float] | tuple[float, float],
) -> float:
    """从配置区间采样一个浮点数。"""

    if len(bounds) != 2:
        raise ValueError(f"区间配置必须包含两个值：{bounds}")
    low, high = float(bounds[0]), float(bounds[1])
    if high < low:
        raise ValueError(f"区间上限小于下限：{bounds}")
    return float(rng.uniform(low, high))


def _odd_kernel(value: int) -> int:
    """把模糊核大小规范为不小于 1 的奇数。"""

    value = max(1, int(value))
    return value if value % 2 == 1 else value + 1


def _unit_vectors(
    x: np.ndarray,
    y: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """由有序点列计算单位切线和右法向。"""

    tangent_x = np.gradient(x)
    tangent_y = np.gradient(y)
    norm = np.hypot(tangent_x, tangent_y)
    norm[norm <= 1e-12] = 1.0
    tangent_x = tangent_x / norm
    tangent_y = tangent_y / norm
    return tangent_x, tangent_y, -tangent_y, tangent_x


def _resample_uniform_arc_length(
    x: np.ndarray,
    y: np.ndarray,
    point_count: int,
) -> tuple[np.ndarray, np.ndarray, float]:
    """将折线按总弧长等间隔重采样。"""

    if point_count < 3:
        raise ValueError("route.point_count 必须至少为 3")
    segment_lengths = np.hypot(np.diff(x), np.diff(y))
    cumulative = np.concatenate([[0.0], np.cumsum(segment_lengths)])
    total = float(cumulative[-1])
    if total <= 1e-9:
        raise ValueError("总体胶路长度必须大于零")
    targets = np.linspace(0.0, total, point_count)
    return (
        np.interp(targets, cumulative, x),
        np.interp(targets, cumulative, y),
        total,
    )


def _build_route(
    global_height: int,
    global_width: int,
    settings: Mapping[str, Any],
) -> RouteGeometry:
    """构建一条完整、连续且无缺陷的总体标准胶路。"""

    route_cfg = settings["route"]
    point_count = int(route_cfg["point_count"])
    raw_count = max(point_count * 3, 301)
    ts = np.linspace(-1.0, 1.0, raw_count)

    margin = global_width * float(route_cfg["margin_ratio"])
    usable_width = global_width - 2.0 * margin
    x = margin + usable_width * (ts + 1.0) / 2.0
    amplitude = global_height * float(route_cfg["amplitude_ratio"])
    y = global_height * float(route_cfg["center_y_ratio"])
    y = (
        y
        + amplitude
        * np.sin(
            math.pi * float(route_cfg["wave_count"]) * ts
            + float(route_cfg["phase_rad"])
        )
        + global_height * float(route_cfg["drift_ratio"]) * ts
    )

    x, y, length_px = _resample_uniform_arc_length(x, y, point_count)
    tangent_x, tangent_y, normal_x, normal_y = _unit_vectors(x, y)
    s = np.linspace(0.0, 1.0, point_count)
    base_width = float(route_cfg["base_width_px"])
    width_variation = float(route_cfg["width_variation"])
    width_phase = float(route_cfg.get("width_phase_rad", 0.0))
    width = base_width * (
        1.0
        + width_variation
        * np.sin(2.0 * math.pi * s + width_phase)
    )
    width = np.maximum(width, float(route_cfg["min_width_px"]))
    return RouteGeometry(
        s=s,
        x=x,
        y=y,
        tangent_x=tangent_x,
        tangent_y=tangent_y,
        normal_x=normal_x,
        normal_y=normal_y,
        width=width,
        length_px=length_px,
    )


def _interpolate_route(
    route: RouteGeometry,
    s_value: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """在指定弧长百分比处插值路线中心、切线、法向和宽度。"""

    s = float(np.clip(s_value, 0.0, 1.0))
    center = np.array(
        [
            np.interp(s, route.s, route.x),
            np.interp(s, route.s, route.y),
        ],
        dtype=np.float64,
    )
    tangent = np.array(
        [
            np.interp(s, route.s, route.tangent_x),
            np.interp(s, route.s, route.tangent_y),
        ],
        dtype=np.float64,
    )
    tangent /= max(float(np.linalg.norm(tangent)), 1e-12)
    normal = np.array([-tangent[1], tangent[0]], dtype=np.float64)
    width = float(np.interp(s, route.s, route.width))
    return center, tangent, normal, width


def _rotation(angle_rad: float) -> np.ndarray:
    """返回二维旋转矩阵。"""

    cos_value = math.cos(angle_rad)
    sin_value = math.sin(angle_rad)
    return np.array(
        [
            [cos_value, -sin_value],
            [sin_value, cos_value],
        ],
        dtype=np.float64,
    )


def _world_to_local_transform(
    world_center: np.ndarray,
    camera_angle_rad: float,
    image_height: int,
    image_width: int,
) -> np.ndarray:
    """构建把工件坐标映射到局部图像坐标的 2x3 仿射矩阵。"""

    rotation = _rotation(-camera_angle_rad)
    image_center = np.array(
        [image_width / 2.0, image_height / 2.0],
        dtype=np.float64,
    )
    translation = image_center - rotation @ world_center
    return np.column_stack([rotation, translation])


def _make_camera(
    rng: np.random.Generator,
    route: RouteGeometry,
    s_view_center: float,
    local_height: int,
    local_width: int,
    settings: Mapping[str, Any],
) -> LocalCamera:
    """在名义路径跟随位姿上叠加受限相机平移和旋转。"""

    camera_cfg = settings["camera"]
    center, tangent, normal, _ = _interpolate_route(route, s_view_center)
    nominal_angle = math.atan2(float(tangent[1]), float(tangent[0]))
    nominal_transform = _world_to_local_transform(
        center,
        nominal_angle,
        local_height,
        local_width,
    )

    along_delta = _uniform(
        rng,
        [-float(camera_cfg["max_along_px"]), float(camera_cfg["max_along_px"])],
    )
    cross_delta = _uniform(
        rng,
        [-float(camera_cfg["max_cross_px"]), float(camera_cfg["max_cross_px"])],
    )
    angle_delta_deg = _uniform(
        rng,
        [-float(camera_cfg["max_angle_deg"]), float(camera_cfg["max_angle_deg"])],
    )
    actual_center = (
        center
        + tangent * along_delta
        + normal * cross_delta
    )
    actual_angle = nominal_angle + math.radians(angle_delta_deg)
    actual_transform = _world_to_local_transform(
        actual_center,
        actual_angle,
        local_height,
        local_width,
    )
    s_gun = float(
        np.clip(
            s_view_center + float(camera_cfg["gun_camera_arc_offset_s"]),
            0.0,
            1.0,
        )
    )
    return LocalCamera(
        s_view_center=float(s_view_center),
        s_gun=s_gun,
        nominal_transform=nominal_transform,
        actual_transform=actual_transform,
        along_delta_px=along_delta,
        cross_delta_px=cross_delta,
        angle_delta_deg=angle_delta_deg,
    )


def _transform_points(points: np.ndarray, transform: np.ndarray) -> np.ndarray:
    """用 2x3 仿射矩阵变换 Nx2 点列。"""

    return points @ transform[:, :2].T + transform[:, 2]


def _transform_vectors(vectors: np.ndarray, transform: np.ndarray) -> np.ndarray:
    """只应用仿射矩阵的线性部分变换 Nx2 向量。"""

    return vectors @ transform[:, :2].T


def _route_points(route: RouteGeometry) -> np.ndarray:
    """返回路线中心点 Nx2 数组。"""

    return np.column_stack([route.x, route.y])


def _route_normals(route: RouteGeometry) -> np.ndarray:
    """返回路线法向 Nx2 数组。"""

    return np.column_stack([route.normal_x, route.normal_y])


def _interval_weight(
    s: np.ndarray,
    s_start: float,
    s_end: float,
    taper_ratio: float,
) -> np.ndarray:
    """生成中间为 1、两端平滑衰减的缺陷区间权重。"""

    span = max(s_end - s_start, 1e-12)
    u = np.clip((s - s_start) / span, 0.0, 1.0)
    taper = min(max(float(taper_ratio), 1e-6), 0.49)
    weight = np.ones_like(u, dtype=np.float64)
    left = u < taper
    right = u > 1.0 - taper
    weight[left] = np.sin(0.5 * math.pi * u[left] / taper) ** 2
    weight[right] = (
        np.sin(0.5 * math.pi * (1.0 - u[right]) / taper) ** 2
    )
    weight[(s < s_start) | (s > s_end)] = 0.0
    return weight


def _bump_weight(
    s: np.ndarray,
    s_start: float,
    s_end: float,
) -> np.ndarray:
    """生成单个平滑凸起权重，用于局部轨迹弯曲。"""

    span = max(s_end - s_start, 1e-12)
    u = np.clip((s - s_start) / span, 0.0, 1.0)
    weight = np.sin(math.pi * u) ** 2
    weight[(s < s_start) | (s > s_end)] = 0.0
    return weight


def _defect_interval(
    rng: np.random.Generator,
    s_view_center: float,
    settings: Mapping[str, Any],
    *,
    span_config_key: str = "interval_span_s",
) -> tuple[float, float]:
    """在视野中心附近生成缺陷的总体弧长区间。"""

    defect_cfg = settings["defects"]
    span_bounds = defect_cfg.get(
        span_config_key,
        defect_cfg["interval_span_s"],
    )
    span = _uniform(rng, span_bounds)
    center = s_view_center + _uniform(rng, defect_cfg["center_jitter_s"])
    start = max(0.02, center - span / 2.0)
    end = min(0.98, center + span / 2.0)
    return float(start), float(end)


def _replace_width(
    route: RouteGeometry,
    width: np.ndarray,
) -> RouteGeometry:
    """用新的宽度数组复制路线几何。"""

    return RouteGeometry(
        s=route.s,
        x=route.x,
        y=route.y,
        tangent_x=route.tangent_x,
        tangent_y=route.tangent_y,
        normal_x=route.normal_x,
        normal_y=route.normal_y,
        width=width,
        length_px=route.length_px,
    )


def _bend_route(
    route: RouteGeometry,
    s_start: float,
    s_end: float,
    amplitude_px: float,
) -> RouteGeometry:
    """沿标准法向施加局部平滑弯曲并重新计算弯曲后的切线和法向。"""

    _, _, fixed_normal, _ = _interpolate_route(
        route,
        (s_start + s_end) / 2.0,
    )
    weight = _bump_weight(route.s, s_start, s_end)
    x = route.x + fixed_normal[0] * amplitude_px * weight
    y = route.y + fixed_normal[1] * amplitude_px * weight
    tangent_x, tangent_y, normal_x, normal_y = _unit_vectors(x, y)
    return RouteGeometry(
        s=route.s,
        x=x,
        y=y,
        tangent_x=tangent_x,
        tangent_y=tangent_y,
        normal_x=normal_x,
        normal_y=normal_y,
        width=route.width.copy(),
        length_px=route.length_px,
    )


def _render_route_mask(
    route: RouteGeometry,
    transform: np.ndarray,
    image_height: int,
    image_width: int,
    *,
    break_interval: tuple[float, float] | None = None,
    break_margin_px: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """渲染局部胶条掩膜，并可切除一个真实断口。返回掩膜和局部中心线。"""

    centers = _transform_points(_route_points(route), transform)
    normals = _transform_vectors(_route_normals(route), transform)
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
    half_width = route.width[:, None] / 2.0
    left = centers + normals * half_width
    right = centers - normals * half_width
    polygon = np.concatenate([left, right[::-1]], axis=0)

    mask = np.zeros((image_height, image_width), dtype=np.uint8)
    cv2.fillPoly(mask, [np.round(polygon).astype(np.int32)], 255)
    if break_interval is not None:
        start, end = break_interval
        indices = np.flatnonzero(
            (route.s >= start) & (route.s <= end)
        )
        if len(indices) < 2:
            raise RuntimeError("断胶区间内路线点不足，无法生成断口")
        cut_half_width = route.width[indices, None] / 2.0 + break_margin_px
        cut_left = centers[indices] + normals[indices] * cut_half_width
        cut_right = centers[indices] - normals[indices] * cut_half_width
        cut_polygon = np.concatenate([cut_left, cut_right[::-1]], axis=0)
        cut_mask = np.zeros_like(mask)
        cv2.fillPoly(
            cut_mask,
            [np.round(cut_polygon).astype(np.int32)],
            255,
        )
        mask[cut_mask > 0] = 0
    return mask, centers


def _render_image(
    rng: np.random.Generator,
    mask: np.ndarray,
    settings: Mapping[str, Any],
) -> np.ndarray:
    """在现有合成胶条灰度域中渲染一帧局部图像。"""

    height, width = mask.shape
    image = _draw_scene(rng, height, width, settings["scene"])
    appearance = settings["glue_appearance"]
    glue_value = _uniform(rng, appearance["value_range"])
    texture = rng.normal(
        0.0,
        float(appearance["texture_sigma"]),
        size=(height, width),
    )
    strip = mask > 0
    image[strip] = glue_value + texture[strip]

    rendering = settings["camera_rendering"]
    blur_kernel = _odd_kernel(int(_uniform(rng, rendering["blur_kernel"])))
    if blur_kernel > 1:
        image = cv2.GaussianBlur(
            image,
            (blur_kernel, blur_kernel),
            sigmaX=0,
        )
    image += rng.normal(
        0.0,
        float(rendering["noise_sigma"]),
        size=(height, width),
    ).astype(np.float32)
    return np.clip(image, 0, 255).astype(np.uint8)


def _bbox(mask: np.ndarray) -> list[int] | None:
    """返回掩膜外接框 (x1, y1, x2, y2)。"""

    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return None
    return [
        int(xs.min()),
        int(ys.min()),
        int(xs.max() + 1),
        int(ys.max() + 1),
    ]


def _component_count(mask: np.ndarray, min_area_px: int) -> int:
    """统计达到最小面积的连通域数量。"""

    count, _, stats, _ = cv2.connectedComponentsWithStats(
        (mask > 0).astype(np.uint8),
        connectivity=8,
    )
    if count <= 1:
        return 0
    areas = stats[1:, cv2.CC_STAT_AREA]
    return int((areas >= min_area_px).sum())


def _polyline_points(
    points: np.ndarray,
    image_width: int,
    image_height: int,
    margin: int = 100,
) -> np.ndarray:
    """把连续落在画面附近的点整理为可绘制折线。"""

    inside = (
        (points[:, 0] >= -margin)
        & (points[:, 0] <= image_width + margin)
        & (points[:, 1] >= -margin)
        & (points[:, 1] <= image_height + margin)
    )
    selected = points[inside]
    return np.round(selected).astype(np.int32)


def _draw_polyline_chain(
    canvas: np.ndarray,
    points: np.ndarray,
    color: tuple[int, int, int],
    thickness: int,
) -> None:
    """绘制可能被画面边界分成多段的中心线。"""

    if len(points) < 2:
        return
    cv2.polylines(
        canvas,
        [points.reshape(-1, 1, 2)],
        isClosed=False,
        color=color,
        thickness=thickness,
        lineType=cv2.LINE_AA,
    )


def _write_overlay(
    image: np.ndarray,
    mask: np.ndarray,
    predicted_centers: np.ndarray,
    actual_centers: np.ndarray,
    path: Path,
) -> None:
    """绘制掩膜、名义预测中心和实际缺陷后中心线。"""

    canvas = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    contours, _ = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )
    cv2.drawContours(canvas, contours, -1, (0, 220, 0), 1, cv2.LINE_AA)
    height, width = mask.shape
    predicted = _polyline_points(predicted_centers, width, height)
    actual = _polyline_points(actual_centers, width, height)
    _draw_polyline_chain(canvas, predicted, (255, 160, 0), 2)
    _draw_polyline_chain(canvas, actual, (0, 0, 255), 1)
    cv2.putText(
        canvas,
        "blue: nominal route, red: current route, green: mask",
        (10, height - 12),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        "blue: nominal route, red: current route, green: mask",
        (10, height - 12),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        (0, 0, 0),
        1,
        cv2.LINE_AA,
    )
    if not cv2.imwrite(str(path), canvas):
        raise OSError(f"无法写入叠加图：{path}")


def _write_global_reference(
    root: Path,
    route: RouteGeometry,
    settings: Mapping[str, Any],
    seed: int,
) -> str:
    """生成总体胶路参考图、掩膜和路线叠加图。"""

    global_height, global_width = (
        int(value) for value in settings["global_image_size"]
    )
    identity = np.array(
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        dtype=np.float64,
    )
    mask, centers = _render_route_mask(
        route,
        identity,
        global_height,
        global_width,
    )
    rng = np.random.default_rng(seed ^ 0x7A11C0DE)
    image = _render_image(rng, mask, settings)
    image_path = root / "global" / "route_reference.png"
    mask_path = root / "global" / "route_reference_mask.png"
    overlay_path = root / "global" / "route_overlay.png"
    if not cv2.imwrite(str(image_path), image):
        raise OSError(f"无法写入总体参考图：{image_path}")
    if not cv2.imwrite(str(mask_path), mask):
        raise OSError(f"无法写入总体参考掩膜：{mask_path}")
    _write_overlay(
        image,
        mask,
        centers,
        centers,
        overlay_path,
    )
    return "global/route_reference.png"


def _apply_scenario(
    rng: np.random.Generator,
    base_route: RouteGeometry,
    s_view_center: float,
    scenario: str,
    settings: Mapping[str, Any],
) -> tuple[
    RouteGeometry,
    tuple[float, float] | None,
    list[dict[str, Any]],
]:
    """对理论路线副本应用一个场景并返回实际几何与缺陷记录。"""

    defect_cfg = settings["defects"]
    if scenario == "normal":
        return base_route, None, []

    s_start, s_end = _defect_interval(
        rng,
        s_view_center,
        settings,
        span_config_key=(
            "bend_interval_span_s"
            if scenario == "bend"
            else "interval_span_s"
        ),
    )
    if scenario in {"wide", "narrow"}:
        taper_ratio = float(defect_cfg["taper_ratio"])
        scale_key = "wide_scale" if scenario == "wide" else "narrow_scale"
        scale = _uniform(rng, defect_cfg[scale_key])
        weight = _interval_weight(
            base_route.s,
            s_start,
            s_end,
            taper_ratio,
        )
        width = base_route.width * (1.0 + (scale - 1.0) * weight)
        width = np.maximum(width, 1.0)
        record = {
            "type": "width",
            "direction": scenario,
            "s_start": round(s_start, 6),
            "s_end": round(s_end, 6),
            "scale": round(scale, 6),
            "min_width_px": round(float(np.min(width)), 6),
            "max_width_px": round(float(np.max(width)), 6),
        }
        return _replace_width(base_route, width), None, [record]

    if scenario == "break":
        record = {
            "type": "break",
            "s_start": round(s_start, 6),
            "s_end": round(s_end, 6),
            "span_s": round(s_end - s_start, 6),
        }
        return base_route, (s_start, s_end), [record]

    if scenario == "bend":
        amplitude = _uniform(rng, defect_cfg["bend_amplitude_px"])
        direction = -1.0 if float(rng.uniform()) < 0.5 else 1.0
        signed_amplitude = direction * amplitude
        bent = _bend_route(
            base_route,
            s_start,
            s_end,
            signed_amplitude,
        )
        record = {
            "type": "bend",
            "s_start": round(s_start, 6),
            "s_end": round(s_end, 6),
            "amplitude_px": round(signed_amplitude, 6),
            "direction": "normal_positive" if direction > 0 else "normal_negative",
        }
        return bent, None, [record]

    raise ValueError(f"未知场景：{scenario}")


def _visible_route_range(
    route: RouteGeometry,
    transform: np.ndarray,
    image_height: int,
    image_width: int,
    margin_px: float,
) -> tuple[float, float]:
    """返回路线中心点落在局部画面内时的 s 范围。"""

    centers = _transform_points(_route_points(route), transform)
    visible = (
        (centers[:, 0] >= margin_px)
        & (centers[:, 0] < image_width - margin_px)
        & (centers[:, 1] >= margin_px)
        & (centers[:, 1] < image_height - margin_px)
    )
    indices = np.flatnonzero(visible)
    if len(indices) < 2:
        raise RuntimeError("局部画面没有包含足够的理论胶路")
    return float(route.s[indices[0]]), float(route.s[indices[-1]])


def _frame_token(s_value: float) -> str:
    """把弧长百分比编码为无小数点的稳定文件名片段。"""

    return "s" + f"{s_value:.4f}".zfill(8).replace(".", "p")


def _frame_id(
    global_index: int,
    route_id: str,
    s_view_center: float,
    scenario: str,
    variant_index: int,
) -> str:
    """按统一规范生成图像 ID。"""

    return (
        f"grl_{global_index:04d}_{route_id}_{_frame_token(s_view_center)}_"
        f"{scenario}_{variant_index:03d}"
    )


def _write_preview(
    root: Path,
    selected: dict[str, Path],
    tile_height: int,
    tile_width: int,
) -> None:
    """生成五类场景的缩略总览图。"""

    tiles: list[np.ndarray] = []
    for scenario in SCENARIOS:
        path = selected.get(scenario)
        if path is None:
            continue
        image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if image is None:
            continue
        resized = cv2.resize(image, (tile_width, tile_height))
        tile = cv2.cvtColor(resized, cv2.COLOR_GRAY2BGR)
        cv2.rectangle(tile, (0, 0), (tile_width - 1, 30), (0, 0, 0), -1)
        cv2.putText(
            tile,
            f"{scenario} | {path.name}",
            (8, 21),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
        tiles.append(tile)
    if not tiles:
        return
    while len(tiles) % 2:
        tiles.append(np.zeros_like(tiles[0]))
    rows = [np.hstack(tiles[index : index + 2]) for index in range(0, len(tiles), 2)]
    overview = np.vstack(rows)
    if not cv2.imwrite(str(root / "preview_overview.png"), overview):
        raise OSError("无法写入 preview_overview.png")


def _validate_settings(settings: Mapping[str, Any]) -> None:
    """检查生成配置的基础合法性。"""

    image_height, image_width = (
        int(value) for value in settings["image_size"]
    )
    global_height, global_width = (
        int(value) for value in settings["global_image_size"]
    )
    if min(image_height, image_width, global_height, global_width) <= 0:
        raise ValueError("图像尺寸必须全部大于零")
    sequence = settings.get("scenario_sequence")
    if sequence is not None:
        if not sequence:
            raise ValueError("scenario_sequence 不能为空")
        unknown = sorted(set(sequence) - set(SCENARIOS))
        if unknown:
            raise ValueError(f"scenario_sequence 包含未知场景：{unknown}")
    else:
        counts = settings["counts"]
        for scenario in SCENARIOS:
            if int(counts.get(scenario, 0)) <= 0:
                raise ValueError(f"counts.{scenario} 必须大于零")


def generate_route_local_dataset(
    output_dir: str | Path,
    config: Mapping[str, Any],
    *,
    seed: int | None = None,
) -> RouteLocalDatasetSummary:
    """生成总体胶路及局部拍摄数据集。"""

    settings = config.get("route_local_dataset") if isinstance(config, dict) else None
    if not isinstance(settings, Mapping):
        raise ValueError("配置缺少 route_local_dataset 段")
    _validate_settings(settings)

    actual_seed = int(seed if seed is not None else settings["seed"])
    route_id = str(settings["route_id"])
    local_height, local_width = (
        int(value) for value in settings["image_size"]
    )
    global_height, global_width = (
        int(value) for value in settings["global_image_size"]
    )
    configured_sequence = settings.get("scenario_sequence")
    if configured_sequence is not None:
        sample_plan: list[tuple[str, int]] = []
        occurrences = {scenario: 0 for scenario in SCENARIOS}
        counts = {scenario: 0 for scenario in SCENARIOS}
        for scenario_value in configured_sequence:
            scenario = str(scenario_value)
            sample_plan.append((scenario, occurrences[scenario]))
            occurrences[scenario] += 1
            counts[scenario] += 1
        total_samples = len(sample_plan)
    else:
        counts = {
            scenario: int(settings["counts"][scenario])
            for scenario in SCENARIOS
        }
        sample_plan = [
            (scenario, variant_index)
            for scenario in SCENARIOS
            for variant_index in range(counts[scenario])
        ]
        total_samples = len(sample_plan)

    root = Path(output_dir)
    if root.exists() and any(root.iterdir()):
        raise FileExistsError(f"输出目录非空，请使用新版本目录：{root}")
    for relative in (
        "global",
        "frames",
        "masks/glue",
        "overlays",
        "labels",
    ):
        (root / relative).mkdir(parents=True, exist_ok=True)

    base_route = _build_route(global_height, global_width, settings)
    global_reference = _write_global_reference(
        root,
        base_route,
        settings,
        actual_seed,
    )

    route_data = {
        "route_id": route_id,
        "coordinate_system": "workpiece_plane_px",
        "arc_length_parameter": "s in [0, 1]",
        "length_px": round(base_route.length_px, 6),
        "point_count": len(base_route.s),
        "s": [round(float(value), 8) for value in base_route.s],
        "x": [round(float(value), 4) for value in base_route.x],
        "y": [round(float(value), 4) for value in base_route.y],
        "tangent_x": [round(float(value), 8) for value in base_route.tangent_x],
        "tangent_y": [round(float(value), 8) for value in base_route.tangent_y],
        "normal_x": [round(float(value), 8) for value in base_route.normal_x],
        "normal_y": [round(float(value), 8) for value in base_route.normal_y],
        "width_px": [round(float(value), 6) for value in base_route.width],
    }
    (root / "route.json").write_text(
        json.dumps(route_data, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    camera_cfg = settings["camera"]
    s_min = float(camera_cfg["s_min"])
    s_max = float(camera_cfg["s_max"])
    if not (0.0 <= s_min < s_max <= 1.0):
        raise ValueError("camera.s_min/s_max 必须满足 0 <= min < max <= 1")

    rows: list[dict[str, Any]] = []
    scenario_counts = {scenario: 0 for scenario in SCENARIOS}
    scenario_first_image: dict[str, Path] = {}
    global_index = 0

    sample_set_id = settings.get("sample_set_id")
    tier = settings.get("tier")
    for scenario, variant_index in sample_plan:
        sample_seed = actual_seed + global_index * 10_007 + 1_000_003
        rng = np.random.default_rng(sample_seed)
        fraction = (
            (global_index + 1.0) / (total_samples + 1.0)
            if configured_sequence is not None
            else (variant_index + 1.0) / (counts[scenario] + 1.0)
        )
        s_view_center = s_min + fraction * (s_max - s_min)
        camera = _make_camera(
            rng,
            base_route,
            s_view_center,
            local_height,
            local_width,
            settings,
        )
        actual_route, break_interval, defects = _apply_scenario(
            rng,
            base_route,
            s_view_center,
            scenario,
            settings,
        )

        mask, actual_local_centers = _render_route_mask(
            actual_route,
            camera.actual_transform,
            local_height,
            local_width,
            break_interval=break_interval,
            break_margin_px=float(settings["defects"]["break_margin_px"]),
        )
        glue_pixels = int((mask > 0).sum())
        if glue_pixels <= 0:
            raise RuntimeError(
                f"{scenario}/{variant_index} 生成的局部胶条为空"
            )

        predicted_local_centers = _transform_points(
            _route_points(base_route),
            camera.nominal_transform,
        )
        actual_base_local_centers = _transform_points(
            _route_points(base_route),
            camera.actual_transform,
        )
        visible_start, visible_end = _visible_route_range(
            base_route,
            camera.actual_transform,
            local_height,
            local_width,
            margin_px=12.0,
        )
        for defect in defects:
            if "s_start" in defect and "s_end" in defect:
                overlap = min(visible_end, float(defect["s_end"])) - max(
                    visible_start,
                    float(defect["s_start"]),
                )
                if overlap <= 0.0:
                    raise RuntimeError("缺陷区间没有落入局部可见范围")

        image = _render_image(rng, mask, settings)
        image_id = _frame_id(
            global_index,
            route_id,
            s_view_center,
            scenario,
            variant_index,
        )
        image_path = root / "frames" / f"{image_id}.png"
        mask_path = root / "masks" / "glue" / f"{image_id}.png"
        overlay_path = root / "overlays" / f"{image_id}.png"
        label_path = root / "labels" / f"{image_id}.json"
        if not cv2.imwrite(str(image_path), image):
            raise OSError(f"无法写入局部图像：{image_path}")
        if not cv2.imwrite(str(mask_path), mask):
            raise OSError(f"无法写入局部掩膜：{mask_path}")
        _write_overlay(
            image,
            mask,
            predicted_local_centers,
            actual_local_centers,
            overlay_path,
        )

        component_count = _component_count(
            mask,
            min_area_px=int(settings["route"]["min_width_px"]),
        )
        expected_result = EXPECTED_RESULTS[scenario]
        defect_types = [str(item["type"]) for item in defects]
        label_data = {
                "image_id": image_id,
                "image": f"frames/{image_id}.png",
                "mask": f"masks/glue/{image_id}.png",
                "overlay": f"overlays/{image_id}.png",
                "route_id": route_id,
                "frame_id": image_id,
                "s_gun": round(camera.s_gun, 8),
                "s_view_center": round(camera.s_view_center, 8),
                "visible_s_range": [
                    round(visible_start, 8),
                    round(visible_end, 8),
                ],
                "nominal_camera_transform": [
                    [round(float(value), 8) for value in row]
                    for row in camera.nominal_transform
                ],
                "actual_camera_transform": [
                    [round(float(value), 8) for value in row]
                    for row in camera.actual_transform
                ],
                "camera_delta": {
                    "along_px": round(camera.along_delta_px, 6),
                    "cross_px": round(camera.cross_delta_px, 6),
                    "angle_deg": round(camera.angle_delta_deg, 6),
                },
                "scenario": scenario,
                "expected_result": expected_result,
                "expected_defect_types": defect_types,
                "defects": defects,
                "source": "synthetic",
                "task": TASK,
                "pixel_format": "Mono8",
                "image_size": {
                    "height": local_height,
                    "width": local_width,
                },
                "mask_bbox": _bbox(mask),
                "mask_area_px": glue_pixels,
                "component_count": component_count,
                "nominal_width_px": round(float(np.median(base_route.width)), 6),
                "actual_min_width_px": round(float(np.min(actual_route.width)), 6),
                "actual_max_width_px": round(float(np.max(actual_route.width)), 6),
                "generator_seed": actual_seed,
                "sample_seed": sample_seed,
                "sample_set_id": sample_set_id,
                "tier": tier,
                "acceptance_eligible": False,
                "model_validation_status": "not_run",
                "warning": (
                    "合成数据仅用于自研理论轨迹卡尺与边缘对算法开发，"
                    "不能替代真实相机和真实缺陷验收。"
                ),
        }
        label_path.write_text(
            json.dumps(label_data, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        rows.append(
            {
                "image_id": image_id,
                "image": label_data["image"],
                "mask": label_data["mask"],
                "route_id": route_id,
                "sample_set_id": sample_set_id,
                "tier": tier,
                "s_gun": f"{camera.s_gun:.8f}",
                "s_view_center": f"{camera.s_view_center:.8f}",
                "scenario": scenario,
                "expected_result": expected_result,
                "defect_types": ";".join(defect_types),
                "component_count": component_count,
                "glue_pixels": glue_pixels,
                "generator_seed": actual_seed,
                "sample_seed": sample_seed,
                "source": "synthetic",
                "acceptance_eligible": 0,
                "model_validation_status": "not_run",
            }
        )
        scenario_counts[scenario] += 1
        scenario_first_image.setdefault(scenario, image_path)
        global_index += 1

    if global_index != total_samples:
        raise RuntimeError(
            f"实际生成 {global_index} 张，与配置总数 {total_samples} 不一致"
        )

    with open(root / "manifest.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    dataset_meta = {
        "dataset_version": settings["version"],
        "task": TASK,
        "source": "synthetic",
        "acceptance_eligible": False,
        "warning": "仅用于自研理论轨迹和边缘对算法开发；不得作为真实指标验收数据。",
        "seed": actual_seed,
        "route_id": route_id,
        "sample_set_id": sample_set_id,
        "tier": tier,
        "route_length_px": round(base_route.length_px, 6),
        "sample_count": total_samples,
        "scenario_counts": scenario_counts,
        "scenario_sequence": (
            list(configured_sequence)
            if configured_sequence is not None
            else None
        ),
        "pixel_format": "Mono8",
        "image_size": {
            "height": local_height,
            "width": local_width,
        },
        "global_image_size": {
            "height": global_height,
            "width": global_width,
        },
        "global_reference": global_reference,
        "segmentation_contract": {
            "input": "Mono8 PNG",
            "classes": {"background": 0, "glue": 255},
            "truth_mask_directory": "masks/glue",
        },
        "model_validation_status": "not_run",
        "model_validation_note": (
            "图像沿用现有合成胶条灰度域并提供真值掩膜；"
            "现有 VM 模型尚未脱离 VM 运行，不能声明识别率已通过。"
        ),
        "generation_config": dict(settings),
    }
    (root / "dataset.json").write_text(
        json.dumps(dataset_meta, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    preview_cfg = settings["preview"]
    preview_height, preview_width = (
        int(value) for value in preview_cfg["tile_size"]
    )
    _write_preview(
        root,
        scenario_first_image,
        preview_height,
        preview_width,
    )

    readme = f"""# 总体胶路局部拍摄数据

- 版本：`{settings["version"]}`
- 路线：`{route_id}`
- 局部图像尺寸：`{local_width} x {local_height}`
- 总体参考图尺寸：`{global_width} x {global_height}`
- 样本数：`{total_samples}`
- 场景数量：`{scenario_counts}`

## 结构

- `global/`：完整总体标准胶路参考图、真值掩膜和叠加图；
- `frames/`：按弧长百分比生成的局部 Mono8 拍摄图；
- `masks/glue/`：与局部图同名的 `background/glue` 真值掩膜；
- `overlays/`：名义预测路线、当前路线和掩膜轮廓；
- `labels/`：路线百分比、相机变换、缺陷区间和期望结果；
- `route.json`：工件坐标中的完整标准胶路；
- `manifest.csv`：全部样本索引。

## 命名

```text
grl_{{序号4位}}_{{route_id}}_s{{百分比}}_{{scenario}}_{{场景序号3位}}
```

百分比使用四位小数，小数点写为 `p`，例如 `s000p2500`。

## 使用边界

本数据集来源为 `synthetic`，`acceptance_eligible=false`。算法阶段可以直接使用
`masks/glue/` 真值掩膜，不需要先重新训练分割模型；这只能验证边缘对和缺陷
逻辑，不能证明真实相机分割或产线指标。
"""
    (root / "README.md").write_text(readme, encoding="utf-8")

    return RouteLocalDatasetSummary(
        output_dir=root,
        seed=actual_seed,
        sample_count=global_index,
        scenario_counts=scenario_counts,
        route_id=route_id,
        global_reference=global_reference,
    )
