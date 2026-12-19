"""理论轨迹卡尺、边缘对搜索、受限位姿修正和缺陷判定。

本模块实现脱离 VisionMaster 的“边缘对模型缺陷检测”核心逻辑：

1. 沿标准胶路生成理论卡尺；
2. 在分割掩膜法向剖面上寻找左右边缘对；
3. 用受限二维刚体变换修正整体相机位姿；
4. 把逐卡尺宽度、位置和缺失状态与标准模型比较；
5. 输出断胶、过宽、过窄、局部偏离和阶梯候选证据。
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np

from .route_model import (
    CaliperSpec,
    RigidTransform2D,
    RouteTemplate,
    build_route_calipers,
    transform_calipers,
)

@dataclass(frozen=True)
class EdgePairSample:
    """单个理论卡尺的边缘对量测结果。"""

    index: int
    s: float
    center: tuple[float, float]
    normal: tuple[float, float]
    ideal_width_px: float
    left: tuple[float, float] | None
    right: tuple[float, float] | None
    midpoint: tuple[float, float] | None
    width_px: float | None
    width_ratio: float | None
    signed_offset_px: float | None
    edge_strength: float
    status: str

    @property
    def valid(self) -> bool:
        """是否找到完整且宽度在候选范围内的边缘对。"""

        return self.status == "OK"

    def as_dict(self) -> dict[str, Any]:
        """转换为可写入 JSON 的字典。"""

        return {
            "index": self.index,
            "s": self.s,
            "center": list(self.center),
            "normal": list(self.normal),
            "ideal_width_px": self.ideal_width_px,
            "left": None if self.left is None else list(self.left),
            "right": None if self.right is None else list(self.right),
            "midpoint": None if self.midpoint is None else list(self.midpoint),
            "width_px": self.width_px,
            "width_ratio": self.width_ratio,
            "signed_offset_px": self.signed_offset_px,
            "edge_strength": self.edge_strength,
            "status": self.status,
        }


@dataclass(frozen=True)
class PoseEstimate:
    """受限二维刚体配准结果。"""

    valid: bool
    transform: RigidTransform2D
    inlier_ratio: float
    robust_residual_px: float
    sample_count: int
    reason: str
    basis: str = "glue_mask_constrained_registration"

    def as_dict(self) -> dict[str, Any]:
        """转换为可写入 JSON 的字典。"""

        return {
            "valid": self.valid,
            "transform": self.transform.as_list(),
            "angle_deg": math.degrees(self.transform.angle_rad),
            "translation_px": [self.transform.tx, self.transform.ty],
            "inlier_ratio": self.inlier_ratio,
            "robust_residual_px": self.robust_residual_px,
            "sample_count": self.sample_count,
            "reason": self.reason,
            "basis": self.basis,
        }


@dataclass(frozen=True)
class RouteInspectionResult:
    """单帧理论轨迹边缘对检测结果。"""

    status: str
    verdict_code: str
    message: str
    pose: PoseEstimate
    calipers: list[CaliperSpec]
    samples: list[EdgePairSample]
    defects: list[dict[str, Any]]
    statistics: dict[str, Any]
    degradations: list[str]
    absolute_route_deviation_px: float | None = None

    def as_dict(self) -> dict[str, Any]:
        """转换为可写入 JSON 的字典。"""

        return {
            "status": self.status,
            "verdict_code": self.verdict_code,
            "message": self.message,
            "pose": self.pose.as_dict(),
            "caliper_count": len(self.calipers),
            "samples": [sample.as_dict() for sample in self.samples],
            "defects": self.defects,
            "statistics": self.statistics,
            "degradations": self.degradations,
            "local_shape_residual_px": self.statistics.get(
                "max_abs_position_offset_px",
                0.0,
            ),
            "absolute_route_deviation_px": self.absolute_route_deviation_px,
        }


@dataclass(frozen=True)
class _Candidate:
    """一个剖面候选前景段的左右边缘。"""

    start_distance: float
    end_distance: float
    strength: float

    @property
    def width(self) -> float:
        return self.end_distance - self.start_distance

    @property
    def midpoint_distance(self) -> float:
        return (self.start_distance + self.end_distance) / 2.0


def _sample_mask_bilinear(
    mask_float: np.ndarray,
    coordinates: np.ndarray,
) -> np.ndarray:
    """在二值/浮点掩膜上做双线性采样，越界位置返回 0。"""

    points = np.asarray(coordinates, dtype=np.float64)
    original_shape = points.shape[:-1]
    flat = points.reshape(-1, 2)
    height, width = mask_float.shape
    x = flat[:, 0]
    y = flat[:, 1]
    valid = (
        (x >= 0.0)
        & (x <= width - 1.0)
        & (y >= 0.0)
        & (y <= height - 1.0)
    )
    x_safe = np.clip(x, 0.0, max(width - 1.0, 0.0))
    y_safe = np.clip(y, 0.0, max(height - 1.0, 0.0))
    x0 = np.floor(x_safe).astype(np.int64)
    y0 = np.floor(y_safe).astype(np.int64)
    x1 = np.minimum(x0 + 1, width - 1)
    y1 = np.minimum(y0 + 1, height - 1)
    dx = x_safe - x0
    dy = y_safe - y0
    values = (
        mask_float[y0, x0] * (1.0 - dx) * (1.0 - dy)
        + mask_float[y0, x1] * dx * (1.0 - dy)
        + mask_float[y1, x0] * (1.0 - dx) * dy
        + mask_float[y1, x1] * dx * dy
    )
    values[~valid] = 0.0
    return values.reshape(original_shape)


def _prepare_mask_float(mask: np.ndarray) -> np.ndarray:
    """一次性把掩膜转换为 ``[0, 1]`` float32，避免每个卡尺重复复制整图。"""

    array = np.asarray(mask)
    if array.ndim != 2:
        raise ValueError("边缘对搜索只接受二维分割掩膜")
    if array.dtype == np.uint8:
        return array.astype(np.float32) / np.float32(255.0)
    result = array.astype(np.float32, copy=False)
    maximum = float(np.max(result, initial=0.0))
    if maximum > 1.0:
        result = result / np.float32(maximum)
    return result


def _refine_crossing(
    distance_a: float,
    value_a: float,
    distance_b: float,
    value_b: float,
    foreground_threshold: float,
) -> float:
    """在采样点间线性插值掩膜阈值穿越位置。"""

    denominator = value_b - value_a
    if abs(denominator) <= 1e-12:
        return 0.5 * (distance_a + distance_b)
    fraction = (foreground_threshold - value_a) / denominator
    fraction = float(np.clip(fraction, 0.0, 1.0))
    return distance_a + fraction * (distance_b - distance_a)


def _foreground_candidates(
    values: np.ndarray,
    distances: np.ndarray,
    ideal_width_px: float,
    settings: Mapping[str, Any],
) -> list[_Candidate]:
    """从一条法向剖面中提取所有完整前景段。"""

    geometry_cfg = settings["geometry"]
    min_width = ideal_width_px * float(geometry_cfg["min_pair_ratio"])
    max_width = ideal_width_px * float(geometry_cfg["max_pair_ratio"])
    foreground_threshold = float(geometry_cfg["mask_foreground_threshold"])
    foreground = values >= foreground_threshold
    candidates: list[_Candidate] = []
    entry: tuple[float, float] | None = None
    strength = 0.0
    for index in range(1, len(values)):
        previous_inside = bool(foreground[index - 1])
        current_inside = bool(foreground[index])
        if not previous_inside and current_inside:
            entry_distance = _refine_crossing(
                float(distances[index - 1]),
                float(values[index - 1]),
                float(distances[index]),
                float(values[index]),
                foreground_threshold,
            )
            entry = (entry_distance, float(values[index]))
            strength = abs(float(values[index] - values[index - 1]))
        elif previous_inside and not current_inside and entry is not None:
            exit_distance = _refine_crossing(
                float(distances[index]),
                float(values[index]),
                float(distances[index - 1]),
                float(values[index - 1]),
                foreground_threshold,
            )
            current_strength = abs(
                float(values[index - 1] - values[index])
            )
            candidate = _Candidate(
                start_distance=entry[0],
                end_distance=exit_distance,
                strength=max(strength, current_strength),
            )
            if min_width <= candidate.width <= max_width:
                candidates.append(candidate)
            entry = None
            strength = 0.0
    return candidates


def _candidate_cost(
    candidate: _Candidate,
    search_half_px: float,
    ideal_width_px: float,
    settings: Mapping[str, Any],
    previous_midpoint_distance: float | None,
) -> float:
    """计算候选边缘对的定位、宽度和连续性代价。"""

    measure_cfg = settings["measure"]
    base_cost = (
        float(measure_cfg["midpoint_cost_weight"])
        * abs(candidate.midpoint_distance)
        / max(search_half_px, 1e-6)
        + float(measure_cfg["width_cost_weight"])
        * abs(candidate.width - ideal_width_px)
        / max(ideal_width_px, 1e-6)
        - float(measure_cfg["strength_cost_weight"]) * candidate.strength
    )
    if previous_midpoint_distance is not None:
        base_cost += (
            float(measure_cfg["continuity_weight"])
            * abs(candidate.midpoint_distance - previous_midpoint_distance)
            / max(search_half_px, 1e-6)
        )
    return float(base_cost)


def measure_edge_pairs(
    mask: np.ndarray,
    calipers: list[CaliperSpec],
    settings: Mapping[str, Any],
) -> list[EdgePairSample]:
    """在每个理论卡尺上搜索左右边缘对。"""

    geometry_cfg = settings["geometry"]
    ray_step = float(geometry_cfg["ray_step_px"])
    mask_float = _prepare_mask_float(mask)
    samples: list[EdgePairSample] = []
    previous_midpoint_distance: float | None = None
    for caliper in calipers:
        search_half = max(caliper.length_px / 2.0, ray_step)
        distances = np.arange(
            -search_half,
            search_half + ray_step * 0.5,
            ray_step,
            dtype=np.float64,
        )
        center = np.asarray(caliper.center, dtype=np.float64)
        normal = np.asarray(caliper.normal, dtype=np.float64)
        coordinates = center[None, :] + distances[:, None] * normal[None, :]
        values = _sample_mask_bilinear(mask_float, coordinates)
        candidates = _foreground_candidates(
            values,
            distances,
            caliper.ideal_width_px,
            settings,
        )
        if not candidates:
            previous_midpoint_distance = None
            samples.append(
                EdgePairSample(
                    index=caliper.index,
                    s=caliper.s,
                    center=caliper.center,
                    normal=caliper.normal,
                    ideal_width_px=caliper.ideal_width_px,
                    left=None,
                    right=None,
                    midpoint=None,
                    width_px=None,
                    width_ratio=None,
                    signed_offset_px=None,
                    edge_strength=0.0,
                    status="MISSING_EDGE_PAIR",
                )
            )
            continue

        best = min(
            candidates,
            key=lambda candidate: _candidate_cost(
                candidate,
                search_half,
                caliper.ideal_width_px,
                settings,
                previous_midpoint_distance,
            ),
        )
        left_point = center + normal * best.start_distance
        right_point = center + normal * best.end_distance
        midpoint_distance = best.midpoint_distance
        midpoint = center + normal * midpoint_distance
        previous_midpoint_distance = midpoint_distance
        samples.append(
            EdgePairSample(
                index=caliper.index,
                s=caliper.s,
                center=caliper.center,
                normal=caliper.normal,
                ideal_width_px=caliper.ideal_width_px,
                left=(float(left_point[0]), float(left_point[1])),
                right=(float(right_point[0]), float(right_point[1])),
                midpoint=(float(midpoint[0]), float(midpoint[1])),
                width_px=float(best.width),
                width_ratio=float(best.width / caliper.ideal_width_px),
                signed_offset_px=float(midpoint_distance),
                edge_strength=float(best.strength),
                status="OK",
            )
        )
    return samples


def _fit_rigid_transform(
    source: np.ndarray,
    target: np.ndarray,
    weights: np.ndarray | None = None,
) -> RigidTransform2D:
    """用加权二维 Kabsch 最小二乘拟合刚体变换。"""

    src = np.asarray(source, dtype=np.float64)
    dst = np.asarray(target, dtype=np.float64)
    if weights is None:
        weight = np.ones(len(src), dtype=np.float64)
    else:
        weight = np.asarray(weights, dtype=np.float64)
    total = float(weight.sum())
    if total <= 1e-12:
        return RigidTransform2D()
    src_center = (src * weight[:, None]).sum(axis=0) / total
    dst_center = (dst * weight[:, None]).sum(axis=0) / total
    centered_src = src - src_center
    centered_dst = dst - dst_center
    cosine_term = float(
        np.sum(
            weight
            * (
                centered_src[:, 0] * centered_dst[:, 0]
                + centered_src[:, 1] * centered_dst[:, 1]
            )
        )
    )
    sine_term = float(
        np.sum(
            weight
            * (
                centered_src[:, 0] * centered_dst[:, 1]
                - centered_src[:, 1] * centered_dst[:, 0]
            )
        )
    )
    angle = math.atan2(sine_term, cosine_term)
    cos_value = math.cos(angle)
    sin_value = math.sin(angle)
    rotation = np.array(
        [[cos_value, -sin_value], [sin_value, cos_value]],
        dtype=np.float64,
    )
    translation = dst_center - rotation @ src_center
    return RigidTransform2D(
        angle_rad=float(angle),
        tx=float(translation[0]),
        ty=float(translation[1]),
    )


def _transform_residuals(
    transform: RigidTransform2D,
    source: np.ndarray,
    target: np.ndarray,
) -> np.ndarray:
    """返回刚体变换逐点残差范数。"""

    transformed = transform.apply_points(source)
    return np.linalg.norm(transformed - target, axis=1)


def _transform_within_limits(
    transform: RigidTransform2D,
    settings: Mapping[str, Any],
) -> bool:
    """检查刚体变换是否超过机械允许范围。"""

    pose_cfg = settings["pose"]
    max_angle = math.radians(float(pose_cfg["max_rotation_deg"]))
    max_translation = float(pose_cfg["max_translation_px"])
    translation_norm = math.hypot(transform.tx, transform.ty)
    return (
        abs(transform.angle_rad) <= max_angle
        and translation_norm <= max_translation
    )


def _pair_hypothesis(
    source_a: np.ndarray,
    source_b: np.ndarray,
    target_a: np.ndarray,
    target_b: np.ndarray,
) -> RigidTransform2D | None:
    """由两组对应点构造刚体变换假设。"""

    source_vector = source_b - source_a
    target_vector = target_b - target_a
    source_length = float(np.linalg.norm(source_vector))
    target_length = float(np.linalg.norm(target_vector))
    if source_length <= 1e-9 or target_length <= 1e-9:
        return None
    if abs(source_length - target_length) > max(1.0, source_length * 0.08):
        return None
    angle = math.atan2(
        float(target_vector[1]),
        float(target_vector[0]),
    ) - math.atan2(
        float(source_vector[1]),
        float(source_vector[0]),
    )
    cos_value = math.cos(angle)
    sin_value = math.sin(angle)
    rotation = np.array(
        [[cos_value, -sin_value], [sin_value, cos_value]],
        dtype=np.float64,
    )
    source_center = (source_a + source_b) / 2.0
    target_center = (target_a + target_b) / 2.0
    translation = target_center - rotation @ source_center
    return RigidTransform2D(
        angle_rad=float(angle),
        tx=float(translation[0]),
        ty=float(translation[1]),
    )


def _refine_pose_irls(
    transform: RigidTransform2D,
    source: np.ndarray,
    target: np.ndarray,
    settings: Mapping[str, Any],
) -> RigidTransform2D | None:
    """从初始刚体变换出发，用 Cauchy 权重迭代抑制局部缺陷离群点。"""

    pose_cfg = settings["pose"]
    cutoff = max(float(pose_cfg["robust_cutoff_px"]), 1e-6)
    refined = transform
    for _ in range(int(pose_cfg["iterations"])):
        residuals = _transform_residuals(refined, source, target)
        weights = 1.0 / (1.0 + (residuals / cutoff) ** 2)
        refined = _fit_rigid_transform(source, target, weights)
        if not _transform_within_limits(refined, settings):
            return None
    return refined


def _finalize_pose(
    transform: RigidTransform2D,
    source: np.ndarray,
    target: np.ndarray,
    settings: Mapping[str, Any],
) -> PoseEstimate:
    """把候选刚体变换转换为带内点率与残差说明的结果。"""

    pose_cfg = settings["pose"]
    residuals = _transform_residuals(transform, source, target)
    inliers = residuals <= float(pose_cfg["inlier_threshold_px"])
    inlier_ratio = float(inliers.mean())
    robust_residual = float(np.median(residuals))
    if inlier_ratio < float(pose_cfg["min_inlier_ratio"]):
        return PoseEstimate(
            valid=False,
            transform=transform,
            inlier_ratio=inlier_ratio,
            robust_residual_px=robust_residual,
            sample_count=len(source),
            reason="POSE_INLIER_RATIO_LOW",
        )
    return PoseEstimate(
        valid=True,
        transform=transform,
        inlier_ratio=inlier_ratio,
        robust_residual_px=robust_residual,
        sample_count=len(source),
        reason="OK",
    )


def estimate_constrained_rigid_pose(
    source_points: np.ndarray,
    target_points: np.ndarray,
    settings: Mapping[str, Any],
) -> PoseEstimate:
    """在机械范围内稳健估计二维刚体位姿，剔除局部弯曲和断胶离群点。"""

    src = np.asarray(source_points, dtype=np.float64)
    dst = np.asarray(target_points, dtype=np.float64)
    pose_cfg = settings["pose"]
    minimum_samples = int(pose_cfg["min_samples"])
    if len(src) < minimum_samples or src.shape != dst.shape:
        return PoseEstimate(
            valid=False,
            transform=RigidTransform2D(),
            inlier_ratio=0.0,
            robust_residual_px=float("inf"),
            sample_count=len(src),
            reason="INSUFFICIENT_POSE_SAMPLES",
        )

    inlier_threshold = float(pose_cfg["inlier_threshold_px"])
    minimum_pair_distance = float(pose_cfg["min_pair_distance_px"])
    initial = _fit_rigid_transform(src, dst)
    if _transform_within_limits(initial, settings):
        refined = _refine_pose_irls(initial, src, dst, settings)
        if refined is not None:
            fast_result = _finalize_pose(refined, src, dst, settings)
            if fast_result.valid:
                return fast_result

    hypotheses = max(1, int(pose_cfg["max_pair_hypotheses"]))
    rng = np.random.default_rng(len(src) * 1009 + minimum_samples)
    best_transform: RigidTransform2D | None = None
    best_truncated_score = -1.0
    for _ in range(hypotheses * 4):
        left = int(rng.integers(0, len(src) - 1))
        right = int(rng.integers(left + 1, len(src)))
        pair_distance = float(np.linalg.norm(src[right] - src[left]))
        if pair_distance < minimum_pair_distance:
            continue
        hypothesis = _pair_hypothesis(
            src[left],
            src[right],
            dst[left],
            dst[right],
        )
        if hypothesis is None or not _transform_within_limits(
            hypothesis,
            settings,
        ):
            continue
        residuals = _transform_residuals(hypothesis, src, dst)
        inliers = residuals <= inlier_threshold
        if not np.any(inliers):
            continue
        truncated_score = float(
            np.sum(
                np.maximum(
                    0.0,
                    inlier_threshold - residuals,
                )
            )
        )
        if truncated_score > best_truncated_score:
            best_truncated_score = truncated_score
            best_transform = _fit_rigid_transform(
                src[inliers],
                dst[inliers],
            )

    if best_transform is None:
        return PoseEstimate(
            valid=False,
            transform=RigidTransform2D(),
            inlier_ratio=0.0,
            robust_residual_px=float("inf"),
            sample_count=len(src),
            reason="POSE_OUT_OF_RANGE",
        )

    refined = _refine_pose_irls(best_transform, src, dst, settings)
    if refined is None:
        return PoseEstimate(
            valid=False,
            transform=RigidTransform2D(),
            inlier_ratio=0.0,
            robust_residual_px=float("inf"),
            sample_count=len(src),
            reason="POSE_OUT_OF_RANGE",
        )
    return _finalize_pose(refined, src, dst, settings)


def _boolean_runs(values: list[bool]) -> list[tuple[int, int]]:
    """返回布尔列表中的连续 True 闭区间。"""

    runs: list[tuple[int, int]] = []
    index = 0
    while index < len(values):
        if not values[index]:
            index += 1
            continue
        end = index
        while end + 1 < len(values) and values[end + 1]:
            end += 1
        runs.append((index, end))
        index = end + 1
    return runs


def _defect_record(
    defects: list[dict[str, Any]],
    samples: list[EdgePairSample],
    run: tuple[int, int],
    *,
    defect_type: str,
    code: str,
    **details: Any,
) -> None:
    """追加一个连续区间的缺陷记录。"""

    start, end = run
    defects.append(
        {
            "type": defect_type,
            "code": code,
            "start_index": start,
            "end_index": end,
            "sample_count": end - start + 1,
            "s_start": round(samples[start].s, 8),
            "s_end": round(samples[end].s, 8),
            **details,
        }
    )


def _classify_defects(
    samples: list[EdgePairSample],
    settings: Mapping[str, Any],
) -> list[dict[str, Any]]:
    """把逐卡尺结果汇总为连续缺陷区间。"""

    decide_cfg = settings["decide"]
    minimum_run = int(decide_cfg["min_defect_samples"])
    width_low = float(decide_cfg["width_low_ratio"])
    width_high = float(decide_cfg["width_high_ratio"])
    position_factor = float(decide_cfg["position_alarm_width_factor"])
    step_factor = float(decide_cfg["step_alarm_width_factor"])
    minimum_step_run = int(decide_cfg["min_step_transitions"])
    defects: list[dict[str, Any]] = []

    break_flags = [not sample.valid for sample in samples]
    for run in _boolean_runs(break_flags):
        if run[1] - run[0] + 1 < minimum_run:
            continue
        _defect_record(
            defects,
            samples,
            run,
            defect_type="break",
            code="BROKEN",
        )

    narrow_flags = [
        sample.valid
        and sample.width_ratio is not None
        and sample.width_ratio < width_low
        for sample in samples
    ]
    for run in _boolean_runs(narrow_flags):
        if run[1] - run[0] + 1 < minimum_run:
            continue
        ratios = [
            float(sample.width_ratio)
            for sample in samples[run[0] : run[1] + 1]
            if sample.width_ratio is not None
        ]
        _defect_record(
            defects,
            samples,
            run,
            defect_type="width",
            code="TOO_NARROW",
            min_width_ratio=min(ratios),
            mean_width_ratio=float(np.mean(ratios)),
        )

    wide_flags = [
        sample.valid
        and sample.width_ratio is not None
        and sample.width_ratio > width_high
        for sample in samples
    ]
    for run in _boolean_runs(wide_flags):
        if run[1] - run[0] + 1 < minimum_run:
            continue
        ratios = [
            float(sample.width_ratio)
            for sample in samples[run[0] : run[1] + 1]
            if sample.width_ratio is not None
        ]
        _defect_record(
            defects,
            samples,
            run,
            defect_type="width",
            code="TOO_WIDE",
            max_width_ratio=max(ratios),
            mean_width_ratio=float(np.mean(ratios)),
        )

    position_flags = [
        sample.valid
        and sample.signed_offset_px is not None
        and abs(sample.signed_offset_px)
        > sample.ideal_width_px * position_factor
        for sample in samples
    ]
    for run in _boolean_runs(position_flags):
        if run[1] - run[0] + 1 < minimum_run:
            continue
        offsets = [
            float(sample.signed_offset_px)
            for sample in samples[run[0] : run[1] + 1]
            if sample.signed_offset_px is not None
        ]
        _defect_record(
            defects,
            samples,
            run,
            defect_type="bend",
            code="BENT",
            max_abs_offset_px=max(abs(value) for value in offsets),
            mean_signed_offset_px=float(np.mean(offsets)),
        )

    step_flags = [False] * len(samples)
    for index in range(1, len(samples)):
        previous = samples[index - 1]
        current = samples[index]
        if not previous.valid or not current.valid:
            continue
        if (
            previous.signed_offset_px is None
            or current.signed_offset_px is None
        ):
            continue
        threshold = current.ideal_width_px * step_factor
        if (
            abs(
                current.signed_offset_px
                - previous.signed_offset_px
            )
            > threshold
        ):
            step_flags[index] = True
    for run in _boolean_runs(step_flags):
        if run[1] - run[0] + 1 < minimum_step_run:
            continue
        _defect_record(
            defects,
            samples,
            run,
            defect_type="step",
            code="STEP",
        )
    return defects


def _statistics(
    samples: list[EdgePairSample],
) -> dict[str, Any]:
    """计算单帧逐卡尺统计量。"""

    valid = [sample for sample in samples if sample.valid]
    widths = [
        float(sample.width_px)
        for sample in valid
        if sample.width_px is not None
    ]
    ratios = [
        float(sample.width_ratio)
        for sample in valid
        if sample.width_ratio is not None
    ]
    offsets = [
        abs(float(sample.signed_offset_px))
        for sample in valid
        if sample.signed_offset_px is not None
    ]
    return {
        "sample_count": len(samples),
        "valid_count": len(valid),
        "valid_ratio": len(valid) / len(samples) if samples else 0.0,
        "missing_count": len(samples) - len(valid),
        "min_width_px": min(widths) if widths else 0.0,
        "max_width_px": max(widths) if widths else 0.0,
        "median_width_px": float(np.median(widths)) if widths else 0.0,
        "width_std_px": float(np.std(widths)) if widths else 0.0,
        "min_width_ratio": min(ratios) if ratios else 0.0,
        "max_width_ratio": max(ratios) if ratios else 0.0,
        "max_abs_position_offset_px": max(offsets) if offsets else 0.0,
    }


def _primary_verdict(defects: list[dict[str, Any]]) -> tuple[str, str]:
    """按单缺陷数据集的确定优先级给出主判定。"""

    priority = ("BROKEN", "BENT", "TOO_WIDE", "TOO_NARROW", "STEP")
    codes = {str(defect["code"]) for defect in defects}
    for code in priority:
        if code in codes:
            return "NG", code
    return "OK", "OK"


def inspect_route_mask(
    mask: np.ndarray,
    route: RouteTemplate,
    nominal_transform: np.ndarray,
    settings: Mapping[str, Any],
) -> RouteInspectionResult:
    """在分割掩膜上执行理论轨迹卡尺、位姿修正和边缘对判定。"""

    array = np.asarray(mask)
    if array.ndim != 2:
        raise ValueError("inspect_route_mask 只接受二维胶条掩膜")
    geometry_cfg = settings["geometry"]
    coarse_calipers = build_route_calipers(
        route,
        nominal_transform,
        array.shape,
        settings,
        length_factor=float(geometry_cfg["coarse_length_factor"]),
    )
    if len(coarse_calipers) < 2:
        pose = PoseEstimate(
            valid=False,
            transform=RigidTransform2D(),
            inlier_ratio=0.0,
            robust_residual_px=float("inf"),
            sample_count=len(coarse_calipers),
            reason="NO_THEORETICAL_CALIPERS",
        )
        return RouteInspectionResult(
            status="INVALID_MEASUREMENT",
            verdict_code="INVALID_MEASUREMENT",
            message="理论胶路在图像内没有足够的可用卡尺",
            pose=pose,
            calipers=coarse_calipers,
            samples=[],
            defects=[],
            statistics={},
            degradations=[],
        )

    coarse_samples = measure_edge_pairs(
        array,
        coarse_calipers,
        settings,
    )
    valid_pairs = [
        (coarse_calipers[index].center, sample.midpoint)
        for index, sample in enumerate(coarse_samples)
        if sample.valid and sample.midpoint is not None
    ]
    if bool(settings["pose"]["enabled"]):
        source = np.asarray(
            [item[0] for item in valid_pairs],
            dtype=np.float64,
        )
        target = np.asarray(
            [item[1] for item in valid_pairs],
            dtype=np.float64,
        )
        pose = estimate_constrained_rigid_pose(source, target, settings)
        if not pose.valid:
            return RouteInspectionResult(
                status="INVALID_LOCATION",
                verdict_code="INVALID_LOCATION",
                message=f"受限位姿修正失败：{pose.reason}",
                pose=pose,
                calipers=coarse_calipers,
                samples=coarse_samples,
                defects=[],
                statistics=_statistics(coarse_samples),
                degradations=[],
            )
    else:
        pose = PoseEstimate(
            valid=True,
            transform=RigidTransform2D(),
            inlier_ratio=1.0,
            robust_residual_px=0.0,
            sample_count=len(valid_pairs),
            reason="POSE_DISABLED",
            basis="nominal_projection_only",
        )

    fine_calipers = transform_calipers(
        coarse_calipers,
        pose.transform,
        length_factor=float(geometry_cfg["caliper_length_factor"]),
    )
    samples = measure_edge_pairs(array, fine_calipers, settings)
    statistics = _statistics(samples)
    decide_cfg = settings["decide"]
    if float(statistics["valid_ratio"]) < float(
        decide_cfg["min_valid_ratio"]
    ):
        return RouteInspectionResult(
            status="INVALID_MEASUREMENT",
            verdict_code="INVALID_MEASUREMENT",
            message="有效边缘对比例过低，不能形成可靠质量判定",
            pose=pose,
            calipers=fine_calipers,
            samples=samples,
            defects=[],
            statistics=statistics,
            degradations=[],
        )

    defects = _classify_defects(samples, settings)
    status, verdict_code = _primary_verdict(defects)
    message = "合格" if status == "OK" else f"检出缺陷：{verdict_code}"
    degradations: list[str] = []
    if pose.basis == "glue_mask_constrained_registration":
        degradations.append(
            "没有独立机器人位姿或非胶条基准：仅输出受约束配准后的局部形状残差，"
            "绝对总体路线偏差未测量"
        )
    return RouteInspectionResult(
        status=status,
        verdict_code=verdict_code,
        message=message,
        pose=pose,
        calipers=fine_calipers,
        samples=samples,
        defects=defects,
        statistics=statistics,
        degradations=degradations,
        absolute_route_deviation_px=None,
    )
