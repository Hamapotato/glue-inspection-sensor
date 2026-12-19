"""总体理论胶路、标准卡尺和二维刚体变换。

理论卡尺始终由标准胶路生成，不能用当前帧胶条骨架反向定义。
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np


@dataclass(frozen=True)
class RigidTransform2D:
    """局部二维刚体变换 ``dst = R(src) + t``。"""

    angle_rad: float = 0.0
    tx: float = 0.0
    ty: float = 0.0

    def matrix(self) -> np.ndarray:
        """返回 2x3 仿射矩阵。"""

        cos_value = math.cos(self.angle_rad)
        sin_value = math.sin(self.angle_rad)
        return np.array(
            [
                [cos_value, -sin_value, self.tx],
                [sin_value, cos_value, self.ty],
            ],
            dtype=np.float64,
        )

    def apply_points(self, points: np.ndarray) -> np.ndarray:
        """变换 Nx2 点列。"""

        array = np.asarray(points, dtype=np.float64)
        matrix = self.matrix()
        return array @ matrix[:, :2].T + matrix[:, 2]

    def apply_vectors(self, vectors: np.ndarray) -> np.ndarray:
        """只旋转 Nx2 向量。"""

        array = np.asarray(vectors, dtype=np.float64)
        return array @ self.matrix()[:, :2].T

    def as_list(self) -> list[list[float]]:
        """返回可写入 JSON 的二维数组。"""

        return [
            [round(float(value), 8) for value in row]
            for row in self.matrix()
        ]


@dataclass(frozen=True)
class RouteTemplate:
    """从 route.json 加载的总体标准胶路。"""

    route_id: str
    s: np.ndarray
    x: np.ndarray
    y: np.ndarray
    tangent_x: np.ndarray
    tangent_y: np.ndarray
    normal_x: np.ndarray
    normal_y: np.ndarray
    width_px: np.ndarray
    length_px: float

    @classmethod
    def from_json(cls, path: str | Path) -> "RouteTemplate":
        """加载标准胶路 JSON。"""

        data = json.loads(Path(path).read_text(encoding="utf-8"))
        arrays = {
            key: np.asarray(data[key], dtype=np.float64)
            for key in (
                "s",
                "x",
                "y",
                "tangent_x",
                "tangent_y",
                "normal_x",
                "normal_y",
                "width_px",
            )
        }
        sizes = {len(value) for value in arrays.values()}
        if len(sizes) != 1 or next(iter(sizes)) < 2:
            raise ValueError("route.json 中路线数组长度必须一致且至少为 2")
        return cls(
            route_id=str(data["route_id"]),
            length_px=float(data["length_px"]),
            **arrays,
        )

    def centers(self) -> np.ndarray:
        """返回工件坐标中的路线中心点。"""

        return np.column_stack([self.x, self.y])

    def tangents(self) -> np.ndarray:
        """返回工件坐标中的单位切线。"""

        return np.column_stack([self.tangent_x, self.tangent_y])

    def normals(self) -> np.ndarray:
        """返回工件坐标中的单位法向。"""

        return np.column_stack([self.normal_x, self.normal_y])


@dataclass(frozen=True)
class CaliperSpec:
    """一个沿理论胶路法向布置的标准卡尺。"""

    index: int
    s: float
    center: tuple[float, float]
    tangent: tuple[float, float]
    normal: tuple[float, float]
    ideal_width_px: float
    length_px: float


def transform_points(points: np.ndarray, transform: np.ndarray) -> np.ndarray:
    """使用 2x3 仿射矩阵变换 Nx2 点列。"""

    array = np.asarray(points, dtype=np.float64)
    matrix = np.asarray(transform, dtype=np.float64)
    if matrix.shape != (2, 3):
        raise ValueError(f"仿射矩阵必须是 2x3，实际为 {matrix.shape}")
    return array @ matrix[:, :2].T + matrix[:, 2]


def transform_vectors(vectors: np.ndarray, transform: np.ndarray) -> np.ndarray:
    """使用 2x3 仿射矩阵的线性部分变换 Nx2 向量。"""

    array = np.asarray(vectors, dtype=np.float64)
    matrix = np.asarray(transform, dtype=np.float64)
    if matrix.shape != (2, 3):
        raise ValueError(f"仿射矩阵必须是 2x3，实际为 {matrix.shape}")
    result = array @ matrix[:, :2].T
    norm = np.linalg.norm(result, axis=1, keepdims=True)
    norm[norm <= 1e-12] = 1.0
    return result / norm


def _longest_true_run(mask: np.ndarray) -> tuple[int, int] | None:
    """返回布尔数组中最长连续 True 的闭区间索引。"""

    best: tuple[int, int] | None = None
    index = 0
    while index < len(mask):
        if not mask[index]:
            index += 1
            continue
        end = index
        while end + 1 < len(mask) and mask[end + 1]:
            end += 1
        if best is None or end - index > best[1] - best[0]:
            best = (index, end)
        index = end + 1
    return best


def _interpolate_local_route(
    route: RouteTemplate,
    transform: np.ndarray,
    s_values: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """在局部坐标系内插值中心、切线、法向和标准宽度。"""

    centers_world = route.centers()
    tangents_world = route.tangents()
    normals_world = route.normals()
    centers_local = transform_points(centers_world, transform)
    tangents_local = transform_vectors(tangents_world, transform)
    normals_local = transform_vectors(normals_world, transform)

    def _interp_columns(values: np.ndarray) -> np.ndarray:
        return np.column_stack(
            [
                np.interp(s_values, route.s, values[:, axis])
                for axis in range(2)
            ]
        )

    centers = _interp_columns(centers_local)
    tangents = _interp_columns(tangents_local)
    normals = _interp_columns(normals_local)
    tangent_norm = np.linalg.norm(tangents, axis=1, keepdims=True)
    tangent_norm[tangent_norm <= 1e-12] = 1.0
    tangents /= tangent_norm
    normal_norm = np.linalg.norm(normals, axis=1, keepdims=True)
    normal_norm[normal_norm <= 1e-12] = 1.0
    normals /= normal_norm
    widths = np.interp(s_values, route.s, route.width_px)
    return centers, tangents, normals, widths


def build_route_calipers(
    route: RouteTemplate,
    nominal_transform: np.ndarray,
    image_shape: tuple[int, int],
    settings: Mapping[str, Any],
    *,
    length_factor: float,
) -> list[CaliperSpec]:
    """沿名义投影后的标准胶路等距生成理论卡尺。"""

    image_height, image_width = int(image_shape[0]), int(image_shape[1])
    geometry_cfg = settings["geometry"]
    margin = float(geometry_cfg["image_edge_margin_px"])
    local_centers = transform_points(route.centers(), nominal_transform)
    visible = (
        (local_centers[:, 0] >= margin)
        & (local_centers[:, 0] < image_width - margin)
        & (local_centers[:, 1] >= margin)
        & (local_centers[:, 1] < image_height - margin)
    )
    run = _longest_true_run(visible)
    if run is None:
        return []
    start_index, end_index = run
    s_start = float(route.s[start_index])
    s_end = float(route.s[end_index])
    local_arc_length = max(
        0.0,
        route.length_px * (s_end - s_start),
    )
    step_px = float(geometry_cfg["step_px"])
    sample_count = max(2, int(math.floor(local_arc_length / step_px)) + 1)
    s_values = np.linspace(s_start, s_end, sample_count)
    centers, tangents, normals, widths = _interpolate_local_route(
        route,
        nominal_transform,
        s_values,
    )
    calipers: list[CaliperSpec] = []
    for index, s_value in enumerate(s_values):
        ideal_width = float(widths[index])
        calipers.append(
            CaliperSpec(
                index=index,
                s=float(s_value),
                center=(
                    float(centers[index, 0]),
                    float(centers[index, 1]),
                ),
                tangent=(
                    float(tangents[index, 0]),
                    float(tangents[index, 1]),
                ),
                normal=(
                    float(normals[index, 0]),
                    float(normals[index, 1]),
                ),
                ideal_width_px=ideal_width,
                length_px=ideal_width * float(length_factor),
            )
        )
    return calipers


def transform_calipers(
    calipers: list[CaliperSpec],
    transform: RigidTransform2D,
    *,
    length_factor: float,
) -> list[CaliperSpec]:
    """用受限刚体变换移动整组理论卡尺。"""

    result: list[CaliperSpec] = []
    for caliper in calipers:
        center = transform.apply_points(
            np.asarray(caliper.center, dtype=np.float64)[None, :]
        )[0]
        tangent = transform.apply_vectors(
            np.asarray(caliper.tangent, dtype=np.float64)[None, :]
        )[0]
        normal = transform.apply_vectors(
            np.asarray(caliper.normal, dtype=np.float64)[None, :]
        )[0]
        result.append(
            CaliperSpec(
                index=caliper.index,
                s=caliper.s,
                center=(float(center[0]), float(center[1])),
                tangent=(float(tangent[0]), float(tangent[1])),
                normal=(float(normal[0]), float(normal[1])),
                ideal_width_px=caliper.ideal_width_px,
                length_px=caliper.ideal_width_px * float(length_factor),
            )
        )
    return result
