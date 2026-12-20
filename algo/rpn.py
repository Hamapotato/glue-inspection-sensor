"""BF2-F491 RPN 胶条 RoI 定位器。

该模块只负责从图像中定位胶条候选框，不输出像素级胶条掩膜。网络输入、
anchor 顺序、边界框解码和 CIoU-NMS 与 ``feat/host-app`` 的训练部署实现
保持一致；接口与结果边界见 ``docs/algo/rpn-locator-integration.md``。
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Protocol, Sequence

import cv2
import numpy as np

from .config import Config


class RpnModelUnavailableError(RuntimeError):
    """RPN 模型、运行库或配置不可用。"""


@dataclass(frozen=True)
class RpnBox:
    """原图像素坐标中的胶条候选 RoI，坐标原点位于左上角。"""

    x1: float
    y1: float
    x2: float
    y2: float
    score: float

    def as_dict(self) -> dict[str, float]:
        return {
            "x1": self.x1,
            "y1": self.y1,
            "x2": self.x2,
            "y2": self.y2,
            "width": self.x2 - self.x1,
            "height": self.y2 - self.y1,
            "score": self.score,
        }


@dataclass(frozen=True)
class RpnLocatorResult:
    """一次 RPN 定位的候选框和运行信息。"""

    boxes: tuple[RpnBox, ...]
    input_size: int
    elapsed_ms: float
    backend: str = "onnxruntime-cpu"

    def as_dict(self) -> dict[str, Any]:
        return {
            "roi_count": len(self.boxes),
            "rois": [box.as_dict() for box in self.boxes],
            "top_roi": self.boxes[0].as_dict() if self.boxes else None,
            "input_size": [self.input_size, self.input_size],
            "backend": self.backend,
            "timings_ms": self.elapsed_ms,
        }


class RpnLocator(Protocol):
    """供单帧检测入口和测试替换的 RPN 定位器接口。"""

    def locate(self, image: np.ndarray) -> RpnLocatorResult:
        """返回按置信度降序排列的胶条 RoI。"""


def _sigmoid(values: np.ndarray) -> np.ndarray:
    clipped = np.clip(np.asarray(values, dtype=np.float64), -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-clipped))


def make_anchors(
    feature_height: int,
    feature_width: int,
    stride: int,
    anchors_wh: Sequence[Sequence[float]],
) -> np.ndarray:
    """按 ``(y, x, anchor)`` 顺序铺设 anchor，与训练代码一致。"""

    if feature_height <= 0 or feature_width <= 0 or stride <= 0:
        raise ValueError("RPN 特征图尺寸和 stride 必须大于 0")
    wh = np.asarray(anchors_wh, dtype=np.float32)
    if wh.ndim != 2 or wh.shape[1] != 2 or not np.all(wh > 0.0):
        raise ValueError("RPN anchors_wh 必须是正数组成的 (N, 2) 数组")
    ys = (np.arange(feature_height, dtype=np.float32) + 0.5) * stride
    xs = (np.arange(feature_width, dtype=np.float32) + 0.5) * stride
    grid_y, grid_x = np.meshgrid(ys, xs, indexing="ij")
    center_x = grid_x.reshape(-1, 1)
    center_y = grid_y.reshape(-1, 1)
    anchor_w = wh[:, 0].reshape(1, -1)
    anchor_h = wh[:, 1].reshape(1, -1)
    boxes = np.stack(
        [
            center_x - anchor_w / 2.0,
            center_y - anchor_h / 2.0,
            center_x + anchor_w / 2.0,
            center_y + anchor_h / 2.0,
        ],
        axis=-1,
    )
    return boxes.reshape(-1, 4).astype(np.float32)


def decode_anchor_boxes(
    anchors: np.ndarray,
    deltas: np.ndarray,
) -> np.ndarray:
    """把 RPN 回归量解码为 ``(x1, y1, x2, y2)``。"""

    anchor_array = np.asarray(anchors, dtype=np.float32).reshape(-1, 4)
    delta_array = np.asarray(deltas, dtype=np.float32).reshape(-1, 4)
    if len(anchor_array) != len(delta_array):
        raise ValueError("RPN anchor 与回归输出数量不一致")
    anchor_w = np.maximum(anchor_array[:, 2] - anchor_array[:, 0], 1e-7)
    anchor_h = np.maximum(anchor_array[:, 3] - anchor_array[:, 1], 1e-7)
    center_x = (anchor_array[:, 0] + anchor_array[:, 2]) / 2.0
    center_y = (anchor_array[:, 1] + anchor_array[:, 3]) / 2.0
    decoded_center_x = delta_array[:, 0] * anchor_w + center_x
    decoded_center_y = delta_array[:, 1] * anchor_h + center_y
    width = np.exp(np.clip(delta_array[:, 2], -10.0, 10.0)) * anchor_w
    height = np.exp(np.clip(delta_array[:, 3], -10.0, 10.0)) * anchor_h
    return np.stack(
        [
            decoded_center_x - width / 2.0,
            decoded_center_y - height / 2.0,
            decoded_center_x + width / 2.0,
            decoded_center_y + height / 2.0,
        ],
        axis=1,
    ).astype(np.float32)


def _intersection(box: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    x1 = np.maximum(box[0], boxes[:, 0])
    y1 = np.maximum(box[1], boxes[:, 1])
    x2 = np.minimum(box[2], boxes[:, 2])
    y2 = np.minimum(box[3], boxes[:, 3])
    return np.clip(x2 - x1, 0.0, None) * np.clip(y2 - y1, 0.0, None)


def _box_iou(box: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    intersection = _intersection(np.asarray(box, dtype=np.float64), boxes)
    box_area = max(0.0, float(box[2] - box[0])) * max(
        0.0,
        float(box[3] - box[1]),
    )
    box_areas = np.clip(boxes[:, 2] - boxes[:, 0], 0.0, None) * np.clip(
        boxes[:, 3] - boxes[:, 1],
        0.0,
        None,
    )
    union = box_area + box_areas - intersection
    return np.where(
        union > 0.0,
        intersection / np.maximum(union, 1e-12),
        0.0,
    )


def _box_ciou(box: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    """计算候选框与基准框的 CIoU，用于复现训练链路的 CIoU-NMS。"""

    reference = np.asarray(box, dtype=np.float64).reshape(4)
    candidates = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    iou = _box_iou(reference, candidates)

    enclosing_w = np.maximum(reference[2], candidates[:, 2]) - np.minimum(
        reference[0],
        candidates[:, 0],
    )
    enclosing_h = np.maximum(reference[3], candidates[:, 3]) - np.minimum(
        reference[1],
        candidates[:, 1],
    )
    diagonal_squared = np.clip(enclosing_w, 0.0, None) ** 2 + np.clip(
        enclosing_h,
        0.0,
        None,
    ) ** 2
    reference_center = np.asarray(
        [(reference[0] + reference[2]) / 2.0, (reference[1] + reference[3]) / 2.0]
    )
    candidate_centers = np.column_stack(
        [
            (candidates[:, 0] + candidates[:, 2]) / 2.0,
            (candidates[:, 1] + candidates[:, 3]) / 2.0,
        ]
    )
    center_distance = np.sum(
        (reference_center[None, :] - candidate_centers) ** 2,
        axis=1,
    )
    diou = iou - np.where(
        diagonal_squared > 0.0,
        center_distance / np.maximum(diagonal_squared, 1e-12),
        0.0,
    )

    reference_w = max(float(reference[2] - reference[0]), 1e-12)
    reference_h = max(float(reference[3] - reference[1]), 1e-12)
    candidate_w = np.clip(candidates[:, 2] - candidates[:, 0], 1e-12, None)
    candidate_h = np.clip(candidates[:, 3] - candidates[:, 1], 1e-12, None)
    aspect_difference = (4.0 / math.pi**2) * (
        np.arctan(reference_w / reference_h)
        - np.arctan(candidate_w / candidate_h)
    ) ** 2
    denominator = (1.0 - iou) + aspect_difference
    weight = np.where(
        denominator > 0.0,
        aspect_difference / np.maximum(denominator, 1e-12),
        0.0,
    )
    return diou - weight * aspect_difference


def _non_maximum_suppression(
    boxes: np.ndarray,
    scores: np.ndarray,
    threshold: float,
    max_keep: int,
    nms_type: str,
) -> np.ndarray:
    if len(boxes) == 0:
        return np.empty((0,), dtype=np.int64)
    order = np.argsort(-scores, kind="stable")
    kept: list[int] = []
    while order.size:
        index = int(order[0])
        kept.append(index)
        if len(kept) >= max_keep or order.size == 1:
            break
        remaining = order[1:]
        similarity = (
            _box_ciou(boxes[index], boxes[remaining])
            if nms_type == "ciou"
            else _box_iou(boxes[index], boxes[remaining])
        )
        order = remaining[similarity <= threshold]
    return np.asarray(kept, dtype=np.int64)


def decode_rpn_predictions(
    cls_logits: np.ndarray,
    reg_deltas: np.ndarray,
    anchors: np.ndarray,
    *,
    input_size: int,
    score_threshold: float,
    min_size: float,
    pre_nms_top_k: int,
    max_rois: int,
    nms_type: str,
    nms_threshold: float,
) -> tuple[np.ndarray, np.ndarray]:
    """把 ONNX 原始输出筛选、解码并执行 NMS。"""

    logits = np.asarray(cls_logits, dtype=np.float32).reshape(-1)
    regression = np.asarray(reg_deltas, dtype=np.float32).reshape(-1, 4)
    if logits.size != len(anchors) or regression.shape[0] != len(anchors):
        raise ValueError(
            "RPN 输出 anchor 数不匹配："
            f"anchor={len(anchors)}，cls={logits.size}，reg={regression.shape[0]}"
        )
    scores = _sigmoid(logits)
    boxes = decode_anchor_boxes(anchors, regression)
    boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]], 0.0, float(input_size))
    boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]], 0.0, float(input_size))
    keep = (
        (boxes[:, 2] - boxes[:, 0] >= min_size)
        & (boxes[:, 3] - boxes[:, 1] >= min_size)
        & (scores >= score_threshold)
    )
    boxes = boxes[keep]
    scores = scores[keep]
    if not len(boxes):
        return np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.float64)
    if len(boxes) > pre_nms_top_k:
        order = np.argsort(-scores, kind="stable")[:pre_nms_top_k]
        boxes = boxes[order]
        scores = scores[order]
    kept = _non_maximum_suppression(
        boxes,
        scores,
        nms_threshold,
        max_rois,
        nms_type,
    )
    return boxes[kept], scores[kept].astype(np.float64)


def _letterbox(
    image: np.ndarray,
    size: int,
    fill_value: int,
) -> tuple[np.ndarray, float, tuple[int, int]]:
    height, width = image.shape[:2]
    if height <= 0 or width <= 0:
        raise ValueError("RPN 输入图像尺寸必须大于 0")
    scale = min(size / width, size / height)
    resized_width = max(1, int(round(width * scale)))
    resized_height = max(1, int(round(height * scale)))
    resized = cv2.resize(
        image,
        (resized_width, resized_height),
        interpolation=cv2.INTER_LINEAR,
    )
    canvas = np.full((size, size), fill_value, dtype=np.uint8)
    offset_x = (size - resized_width) // 2
    offset_y = (size - resized_height) // 2
    canvas[
        offset_y : offset_y + resized_height,
        offset_x : offset_x + resized_width,
    ] = resized
    return canvas, scale, (offset_x, offset_y)


def _unletterbox_boxes(
    boxes: np.ndarray,
    scale: float,
    padding: tuple[int, int],
) -> np.ndarray:
    restored = np.asarray(boxes, dtype=np.float64).reshape(-1, 4).copy()
    restored[:, [0, 2]] = (
        restored[:, [0, 2]] - padding[0]
    ) / max(scale, 1e-9)
    restored[:, [1, 3]] = (
        restored[:, [1, 3]] - padding[1]
    ) / max(scale, 1e-9)
    return restored


class OnnxRpnLocator:
    """使用 ONNX Runtime CPU 执行 BF2-F491 RPN 胶条 RoI 定位。"""

    def __init__(
        self,
        model_path: str | Path,
        *,
        input_size: int,
        stride: int,
        anchors_wh: Sequence[Sequence[float]],
        score_threshold: float,
        pre_nms_top_k: int,
        max_rois: int,
        min_size: float,
        nms_type: str,
        nms_threshold: float,
        letterbox_fill: int = 114,
    ):
        self.model_path = Path(model_path).expanduser().resolve()
        if not self.model_path.is_file():
            raise RpnModelUnavailableError(
                f"RPN 模型文件不存在：{self.model_path}"
            )
        if self.model_path.suffix.lower() != ".onnx":
            raise RpnModelUnavailableError(
                "Windows 识别前端只加载 ONNX RPN 模型；"
                f"当前文件为 {self.model_path.name!r}。"
                "RKNN 模型只能在安装 librknnrt 的 RK3588 板端运行，"
                "请在后台模型路径中选择对应的 rpn.onnx。"
            )
        if input_size <= 0 or input_size % stride != 0:
            raise ValueError("RPN input_size 必须能被 stride 整除")
        if not 0.0 <= score_threshold <= 1.0:
            raise ValueError("RPN score_threshold 必须在 [0, 1] 内")
        if not 0.0 <= nms_threshold <= 1.0:
            raise ValueError("RPN nms_threshold 必须在 [0, 1] 内")
        if pre_nms_top_k <= 0 or max_rois <= 0:
            raise ValueError("RPN pre_nms_top_k 和 max_rois 必须大于 0")
        if min_size <= 0.0:
            raise ValueError("RPN min_size 必须大于 0")
        if nms_type not in {"ciou", "iou"}:
            raise ValueError("RPN nms_type 只支持 ciou 或 iou")
        if not 0 <= letterbox_fill <= 255:
            raise ValueError("RPN letterbox_fill 必须在 [0, 255] 内")

        self.input_size = input_size
        self.stride = stride
        self.score_threshold = score_threshold
        self.pre_nms_top_k = pre_nms_top_k
        self.max_rois = max_rois
        self.min_size = min_size
        self.nms_type = nms_type
        self.nms_threshold = nms_threshold
        self.letterbox_fill = letterbox_fill
        feature_size = input_size // stride
        self.anchors = make_anchors(
            feature_size,
            feature_size,
            stride,
            anchors_wh,
        )
        if len(self.anchors) != feature_size * feature_size * len(anchors_wh):
            raise AssertionError("RPN anchor 数量与特征图尺寸不一致")

        try:
            import onnxruntime as ort
        except Exception as exc:  # pragma: no cover - 环境相关
            raise RpnModelUnavailableError(
                f"onnxruntime 不可用：{exc}"
            ) from exc
        try:
            self._session = ort.InferenceSession(
                str(self.model_path),
                providers=["CPUExecutionProvider"],
            )
        except Exception as exc:
            raise RpnModelUnavailableError(
                f"无法加载 RPN ONNX 模型 {self.model_path}：{exc}"
            ) from exc
        inputs = self._session.get_inputs()
        outputs = self._session.get_outputs()
        if not inputs or not outputs:
            raise RpnModelUnavailableError("RPN ONNX 模型缺少输入或输出")
        self.input_name = inputs[0].name
        self.output_names = [item.name for item in outputs]
        if "cls" not in self.output_names or "reg" not in self.output_names:
            raise RpnModelUnavailableError(
                "RPN ONNX 输出名必须包含 cls 和 reg，实际为 "
                f"{self.output_names}"
            )
        input_shape = list(inputs[0].shape)
        if len(input_shape) != 4 or (
            input_shape[1] not in (1, "1")
            or input_shape[2] not in (input_size, "input_size")
            or input_shape[3] not in (input_size, "input_size")
        ):
            raise RpnModelUnavailableError(
                "RPN ONNX 输入应为 [batch,1,"
                f"{input_size},{input_size}]，实际为 {input_shape}"
            )

    def locate(self, image: np.ndarray) -> RpnLocatorResult:
        started = time.perf_counter()
        gray = (
            image
            if image.ndim == 2
            else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        )
        canvas, scale, padding = _letterbox(
            gray,
            self.input_size,
            self.letterbox_fill,
        )
        tensor = canvas.astype(np.float32)[None, None] / 255.0
        raw_outputs = self._session.run(None, {self.input_name: tensor})
        by_name = {
            name: np.asarray(value)
            for name, value in zip(self.output_names, raw_outputs)
        }
        boxes, scores = decode_rpn_predictions(
            by_name["cls"],
            by_name["reg"],
            self.anchors,
            input_size=self.input_size,
            score_threshold=self.score_threshold,
            min_size=self.min_size,
            pre_nms_top_k=self.pre_nms_top_k,
            max_rois=self.max_rois,
            nms_type=self.nms_type,
            nms_threshold=self.nms_threshold,
        )
        restored = _unletterbox_boxes(boxes, scale, padding)
        height, width = gray.shape[:2]
        result_boxes: list[RpnBox] = []
        for coordinates, score in zip(restored, scores):
            x1 = float(np.clip(coordinates[0], 0.0, width))
            y1 = float(np.clip(coordinates[1], 0.0, height))
            x2 = float(np.clip(coordinates[2], 0.0, width))
            y2 = float(np.clip(coordinates[3], 0.0, height))
            if x2 - x1 < 4.0 or y2 - y1 < 4.0:
                continue
            result_boxes.append(
                RpnBox(
                    x1=x1,
                    y1=y1,
                    x2=x2,
                    y2=y2,
                    score=float(score),
                )
            )
            if len(result_boxes) >= self.max_rois:
                break
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        return RpnLocatorResult(
            boxes=tuple(result_boxes),
            input_size=self.input_size,
            elapsed_ms=round(elapsed_ms, 3),
        )


def locator_from_config(
    cfg: Config,
) -> OnnxRpnLocator | None:
    """按配置构造 ONNX RPN 定位器；关闭时返回 ``None``。"""

    if not bool(cfg.get("rpn_locator.enabled", False)):
        return None
    raw_model_path = cfg.get("rpn_locator.model_path")
    if raw_model_path is None or not str(raw_model_path).strip():
        # 兼容只配置旧 segmentation.model_path 的离线调用；当前生产基线
        # 使用独立的 rpn_locator.model_path，避免与掩膜模型路径混淆。
        raw_model_path = cfg.get("segmentation.model_path")
    if raw_model_path is None or not str(raw_model_path).strip():
        raise RpnModelUnavailableError("rpn_locator 已启用，但模型路径为空")
    model_path = Path(str(raw_model_path).strip()).expanduser()
    if not model_path.is_absolute():
        from .config import REPO_ROOT

        model_path = REPO_ROOT / model_path
    anchors = cfg.get("rpn_locator.anchors_wh")
    if not isinstance(anchors, Sequence) or isinstance(anchors, (str, bytes)):
        raise RpnModelUnavailableError("rpn_locator.anchors_wh 必须是二维数组")
    return OnnxRpnLocator(
        model_path,
        input_size=int(cfg.get("rpn_locator.input_size", 320)),
        stride=int(cfg.get("rpn_locator.stride", 16)),
        anchors_wh=anchors,
        score_threshold=float(
            cfg.get("rpn_locator.score_threshold", 0.5)
        ),
        pre_nms_top_k=int(cfg.get("rpn_locator.pre_nms_top_k", 3000)),
        max_rois=int(cfg.get("rpn_locator.max_rois", 1)),
        min_size=float(cfg.get("rpn_locator.min_size_px", 8.0)),
        nms_type=str(cfg.get("rpn_locator.nms_type", "ciou")),
        nms_threshold=float(
            cfg.get("rpn_locator.nms_iou_threshold", 0.5)
        ),
        letterbox_fill=int(cfg.get("rpn_locator.letterbox_fill", 114)),
    )
