"""BF2-F491 胶条 ROI 掩膜 ONNX 推理。

推理流程与 ``feat/host-app`` 训练一致：RPN 定位胶条 RoI，围绕 RoI 扩展成
正方形裁剪，缩放到 512×512 后送入 U-Net，再把概率图还原到原图并二值化。
模型只回答胶条像素在哪里，不输出模板或 OK/NG 缺陷判定。
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, Sequence

import cv2
import numpy as np

from .config import Config
from .rpn import RpnLocator, RpnLocatorResult, locator_from_config
from .segmentation import SegmentationOutput


class Bf2MaskModelUnavailableError(RuntimeError):
    """BF2 掩膜模型、ONNX Runtime 或配置不可用。"""


class OnnxSession(Protocol):
    """测试可替换的最小 ONNX Runtime 会话接口。"""

    def get_inputs(self) -> list[Any]:
        """返回模型输入元数据。"""

    def get_outputs(self) -> list[Any]:
        """返回模型输出元数据。"""

    def run(
        self,
        output_names: Sequence[str],
        input_feed: dict[str, np.ndarray],
    ) -> list[np.ndarray]:
        """执行一次推理。"""


@dataclass(frozen=True)
class CropTransform:
    """正方形 RoI 裁剪框到原图的坐标变换。"""

    x0: int
    y0: int
    side: int
    input_size: int


@dataclass(frozen=True)
class Bf2MaskInferenceResult:
    """一次 BF2 掩膜识别的模型输出和过程信息。"""

    segmentation: SegmentationOutput
    rpn_result: RpnLocatorResult
    crop_count: int
    foreground_pixels: int
    foreground_ratio: float
    elapsed_ms: float


def extract_square_crop(
    image: np.ndarray,
    box: Sequence[float],
    *,
    input_size: int,
    expand_ratio: float,
    min_side: int,
) -> tuple[np.ndarray, CropTransform]:
    """围绕一个胶条框裁剪并缩放到固定模型输入尺寸。"""

    if image.ndim != 2:
        raise ValueError("BF2 掩膜模型只接受二维灰度原图")
    if input_size <= 0 or min_side <= 0 or expand_ratio < 0.0:
        raise ValueError("裁剪尺寸参数必须为正数，expand_ratio 不能小于 0")
    if len(box) != 4:
        raise ValueError("RoI 框必须为 (x1, y1, x2, y2)")

    x1, y1, x2, y2 = (float(value) for value in box)
    box_width = max(1.0, x2 - x1)
    box_height = max(1.0, y2 - y1)
    side_float = max(
        box_width * (1.0 + expand_ratio),
        box_height * (1.0 + expand_ratio),
        float(min_side),
    )
    center_x = (x1 + x2) / 2.0
    center_y = (y1 + y2) / 2.0
    side = max(32, int(round(side_float)))
    x0 = int(round(center_x - side / 2.0))
    y0 = int(round(center_y - side / 2.0))

    crop = np.zeros((side, side), dtype=np.uint8)
    source_x0 = max(0, x0)
    source_y0 = max(0, y0)
    source_x1 = min(image.shape[1], x0 + side)
    source_y1 = min(image.shape[0], y0 + side)
    target_x0 = source_x0 - x0
    target_y0 = source_y0 - y0
    target_x1 = target_x0 + max(0, source_x1 - source_x0)
    target_y1 = target_y0 + max(0, source_y1 - source_y0)
    if source_x1 > source_x0 and source_y1 > source_y0:
        crop[target_y0:target_y1, target_x0:target_x1] = image[
            source_y0:source_y1,
            source_x0:source_x1,
        ]

    interpolation = (
        cv2.INTER_AREA if side > input_size else cv2.INTER_LINEAR
    )
    resized = cv2.resize(
        crop,
        (input_size, input_size),
        interpolation=interpolation,
    )
    return resized, CropTransform(
        x0=x0,
        y0=y0,
        side=side,
        input_size=input_size,
    )


def restore_probability_to_full(
    probability: np.ndarray,
    transform: CropTransform,
    full_shape: tuple[int, int],
) -> np.ndarray:
    """把 RoI 概率图还原到原图坐标，越界区域忽略。"""

    values = np.asarray(probability, dtype=np.float32)
    if values.shape != (transform.input_size, transform.input_size):
        raise ValueError(
            "BF2 掩膜概率图尺寸不匹配："
            f"actual={values.shape}，"
            f"expected={(transform.input_size, transform.input_size)}"
        )
    resized = cv2.resize(
        values,
        (transform.side, transform.side),
        interpolation=cv2.INTER_LINEAR,
    )
    restored = np.zeros(full_shape, dtype=np.float32)
    x0, y0 = transform.x0, transform.y0
    x1, y1 = x0 + transform.side, y0 + transform.side
    source_x0 = max(0, x0)
    source_y0 = max(0, y0)
    source_x1 = min(full_shape[1], x1)
    source_y1 = min(full_shape[0], y1)
    if source_x1 > source_x0 and source_y1 > source_y0:
        restored[source_y0:source_y1, source_x0:source_x1] = resized[
            source_y0 - y0:source_y1 - y0,
            source_x0 - x0:source_x1 - x0,
        ]
    return restored


class Bf2MaskOnnxSegmenter:
    """RPN RoI 裁剪 + BF2 胶条像素掩膜 ONNX 推理。"""

    inference_mode = "rpn_roi"

    def __init__(
        self,
        model_path: str | Path,
        *,
        locator: RpnLocator,
        input_size: int,
        threshold: float,
        expand_ratio: float,
        min_side: int,
        session: OnnxSession | None = None,
    ) -> None:
        self.model_path = Path(model_path).expanduser().resolve()
        if not self.model_path.is_file():
            raise Bf2MaskModelUnavailableError(
                f"BF2 掩膜模型文件不存在：{self.model_path}"
            )
        if self.model_path.suffix.lower() != ".onnx":
            raise Bf2MaskModelUnavailableError(
                "当前 Windows 后端只加载 ONNX 掩膜模型；"
                f"收到 {self.model_path.name!r}"
            )
        if input_size <= 0 or min_side <= 0 or expand_ratio < 0.0:
            raise ValueError("BF2 掩膜输入尺寸参数非法")
        if not 0.0 < threshold < 1.0:
            raise ValueError("BF2 掩膜阈值必须在 (0, 1) 内")

        self.locator = locator
        self.input_size = input_size
        self.threshold = threshold
        self.expand_ratio = expand_ratio
        self.min_side = min_side
        if session is None:
            try:
                import onnxruntime as ort
            except Exception as exc:  # pragma: no cover - 环境相关
                raise Bf2MaskModelUnavailableError(
                    f"onnxruntime 不可用：{exc}"
                ) from exc
            try:
                session = ort.InferenceSession(
                    str(self.model_path),
                    providers=["CPUExecutionProvider"],
                )
            except Exception as exc:
                raise Bf2MaskModelUnavailableError(
                    f"无法加载 BF2 掩膜 ONNX：{self.model_path}：{exc}"
                ) from exc
        self._session = session

        inputs = list(session.get_inputs())
        outputs = list(session.get_outputs())
        if len(inputs) != 1 or not outputs:
            raise Bf2MaskModelUnavailableError(
                "BF2 掩膜 ONNX 必须包含一个输入和至少一个输出"
            )
        self.input_name = str(inputs[0].name)
        output_names = [str(item.name) for item in outputs]
        self.output_name = (
            "mask_probability"
            if "mask_probability" in output_names
            else output_names[0]
        )
        input_shape = list(inputs[0].shape)
        if len(input_shape) != 4 or input_shape[1] not in (1, "1"):
            raise Bf2MaskModelUnavailableError(
                "BF2 掩膜 ONNX 输入应为 [1,1,"
                f"{input_size},{input_size}]，实际为 {input_shape}"
            )
        spatial = input_shape[2:]
        if any(
            value not in (input_size, "input_size", None)
            for value in spatial
        ):
            raise Bf2MaskModelUnavailableError(
                "BF2 掩膜 ONNX 输入空间尺寸与配置不一致："
                f"model={input_shape}，configured={input_size}"
            )

    def infer(self, image: np.ndarray) -> Bf2MaskInferenceResult:
        """执行 RPN 定位、RoI 掩膜推理和原图坐标还原。"""

        started = time.perf_counter()
        gray = (
            image
            if image.ndim == 2
            else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        )
        rpn_result = self.locator.locate(gray)
        full_probability = np.zeros(gray.shape[:2], dtype=np.float32)
        crop_count = 0
        for box in rpn_result.boxes:
            crop, transform = extract_square_crop(
                gray,
                (box.x1, box.y1, box.x2, box.y2),
                input_size=self.input_size,
                expand_ratio=self.expand_ratio,
                min_side=self.min_side,
            )
            tensor = np.ascontiguousarray(
                crop.astype(np.float32)[None, None] / 255.0
            )
            raw = self._session.run(
                [self.output_name],
                {self.input_name: tensor},
            )[0]
            probability = np.asarray(raw, dtype=np.float32)
            if probability.size != self.input_size * self.input_size:
                raise ValueError(
                    "BF2 掩膜 ONNX 输出元素数不匹配："
                    f"shape={probability.shape}，"
                    f"expected={self.input_size}×{self.input_size}"
                )
            probability = np.clip(
                probability.reshape(self.input_size, self.input_size),
                0.0,
                1.0,
            )
            restored = restore_probability_to_full(
                probability,
                transform,
                gray.shape[:2],
            )
            full_probability = np.maximum(full_probability, restored)
            crop_count += 1

        binary = np.where(
            full_probability >= self.threshold,
            255,
            0,
        ).astype(np.uint8)
        foreground_pixels = int(np.count_nonzero(binary))
        foreground_ratio = (
            foreground_pixels / float(binary.size) if binary.size else 0.0
        )
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        source = (
            "bf2_mask_unet_roi512_onnx"
            if crop_count > 0
            else "bf2_mask_unet_roi512_no_roi"
        )
        return Bf2MaskInferenceResult(
            segmentation=SegmentationOutput(
                mask=binary,
                source=source,
                threshold=self.threshold,
                score_map=full_probability,
            ),
            rpn_result=rpn_result,
            crop_count=crop_count,
            foreground_pixels=foreground_pixels,
            foreground_ratio=foreground_ratio,
            elapsed_ms=round(elapsed_ms, 3),
        )

    def predict(self, image: np.ndarray) -> SegmentationOutput:
        """实现 ``GlueSegmenter`` 协议的二值掩膜输出。"""

        return self.infer(image).segmentation


class RouteMaskTiledOnnxSegmenter:
    """总体胶路掩膜模型的整图滑窗推理，不依赖 RPN 定位。"""

    inference_mode = "sliding_window"

    def __init__(
        self,
        model_path: str | Path,
        *,
        input_size: int,
        stride: int,
        threshold: float,
        session: OnnxSession | None = None,
    ) -> None:
        self.model_path = Path(model_path).expanduser().resolve()
        if not self.model_path.is_file():
            raise Bf2MaskModelUnavailableError(
                f"胶条掩膜模型文件不存在：{self.model_path}"
            )
        if input_size <= 0 or stride <= 0:
            raise ValueError("滑窗尺寸和步距必须大于 0")
        if not 0.0 < threshold < 1.0:
            raise ValueError("掩膜阈值必须在 (0, 1) 内")
        self.input_size = int(input_size)
        self.stride = int(stride)
        self.threshold = float(threshold)
        if session is None:
            try:
                import onnxruntime as ort
            except Exception as exc:  # pragma: no cover - 环境相关
                raise Bf2MaskModelUnavailableError(
                    f"onnxruntime 不可用：{exc}"
                ) from exc
            try:
                session = ort.InferenceSession(
                    str(self.model_path),
                    providers=["CPUExecutionProvider"],
                )
            except Exception as exc:
                raise Bf2MaskModelUnavailableError(
                    f"无法加载胶条掩膜 ONNX：{self.model_path}：{exc}"
                ) from exc
        self._session = session
        inputs = list(session.get_inputs())
        outputs = list(session.get_outputs())
        if len(inputs) != 1 or not outputs:
            raise Bf2MaskModelUnavailableError(
                "胶条掩膜 ONNX 必须包含一个输入和至少一个输出"
            )
        self.input_name = str(inputs[0].name)
        output_names = [str(item.name) for item in outputs]
        self.output_name = (
            "mask_probability"
            if "mask_probability" in output_names
            else output_names[0]
        )
        input_shape = list(inputs[0].shape)
        if (
            len(input_shape) != 4
            or input_shape[1] not in (1, "1")
            or input_shape[2] not in (self.input_size, "input_size", None)
            or input_shape[3] not in (self.input_size, "input_size", None)
        ):
            raise Bf2MaskModelUnavailableError(
                "胶条掩膜 ONNX 输入尺寸与滑窗配置不一致："
                f"model={input_shape}，configured={self.input_size}"
            )

    def infer(self, image: np.ndarray) -> Bf2MaskInferenceResult:
        """对整张灰度图执行带重叠加权平均的滑窗推理。"""

        started = time.perf_counter()
        gray = (
            image
            if image.ndim == 2
            else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        )
        height, width = gray.shape[:2]
        if height < self.input_size or width < self.input_size:
            raise ValueError(
                f"输入图像 {width}×{height} 小于滑窗 {self.input_size}"
            )
        x_positions = self._axis_positions(width)
        y_positions = self._axis_positions(height)
        probability_sum = np.zeros((height, width), dtype=np.float32)
        weight_sum = np.zeros((height, width), dtype=np.float32)
        axis_weight = np.minimum(
            np.arange(self.input_size, dtype=np.float32) + 1.0,
            np.arange(self.input_size, 0, -1, dtype=np.float32),
        )
        tile_weight = np.outer(axis_weight, axis_weight)
        tile_count = 0
        for y0 in y_positions:
            for x0 in x_positions:
                crop = gray[
                    y0 : y0 + self.input_size,
                    x0 : x0 + self.input_size,
                ]
                tensor = np.ascontiguousarray(
                    crop.astype(np.float32)[None, None] / 255.0
                )
                raw = self._session.run(
                    [self.output_name],
                    {self.input_name: tensor},
                )[0]
                probability = np.asarray(raw, dtype=np.float32)
                if probability.size != self.input_size * self.input_size:
                    raise ValueError(
                        "胶条掩膜 ONNX 输出元素数不匹配："
                        f"shape={probability.shape}"
                    )
                probability = np.clip(
                    probability.reshape(
                        self.input_size,
                        self.input_size,
                    ),
                    0.0,
                    1.0,
                )
                probability_sum[
                    y0 : y0 + self.input_size,
                    x0 : x0 + self.input_size,
                ] += probability * tile_weight
                weight_sum[
                    y0 : y0 + self.input_size,
                    x0 : x0 + self.input_size,
                ] += tile_weight
                tile_count += 1

        full_probability = probability_sum / np.maximum(
            weight_sum,
            1e-6,
        )
        binary = np.where(
            full_probability >= self.threshold,
            255,
            0,
        ).astype(np.uint8)
        foreground_pixels = int(np.count_nonzero(binary))
        foreground_ratio = (
            foreground_pixels / float(binary.size) if binary.size else 0.0
        )
        return Bf2MaskInferenceResult(
            segmentation=SegmentationOutput(
                mask=binary,
                source="route_mask_unet_tiled512_onnx",
                threshold=self.threshold,
                score_map=full_probability,
            ),
            rpn_result=RpnLocatorResult(
                boxes=(),
                input_size=0,
                elapsed_ms=0.0,
                backend="not_used_tiled_inference",
            ),
            crop_count=tile_count,
            foreground_pixels=foreground_pixels,
            foreground_ratio=foreground_ratio,
            elapsed_ms=round(
                (time.perf_counter() - started) * 1000.0,
                3,
            ),
        )

    def predict(self, image: np.ndarray) -> SegmentationOutput:
        """实现 ``GlueSegmenter`` 协议的二值掩膜输出。"""

        return self.infer(image).segmentation

    def _axis_positions(self, length: int) -> list[int]:
        last = length - self.input_size
        positions = list(range(0, last + 1, self.stride))
        if not positions or positions[-1] != last:
            positions.append(last)
        return positions


def _load_mask_model_metadata(model_path: Path) -> dict[str, Any]:
    metadata_path = model_path.with_name("mask-model.json")
    if not metadata_path.is_file():
        return {}
    try:
        data = json.loads(metadata_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return data if isinstance(data, dict) else {}


def mask_segmenter_from_config(
    cfg: Config,
) -> Bf2MaskOnnxSegmenter | RouteMaskTiledOnnxSegmenter:
    """按当前生产配置构造 BF2 掩膜模型和配套 RPN。"""

    raw_model_path = cfg.get("segmentation.model_path")
    if raw_model_path is None or not str(raw_model_path).strip():
        raise Bf2MaskModelUnavailableError(
            "segmentation.model_path 为空，无法加载 BF2 掩膜模型"
        )
    model_path = Path(str(raw_model_path).strip()).expanduser()
    if not model_path.is_absolute():
        from .config import REPO_ROOT

        model_path = REPO_ROOT / model_path
    metadata = _load_mask_model_metadata(model_path)
    if str(metadata.get("inference_mode", "rpn_roi")) == "sliding_window":
        return RouteMaskTiledOnnxSegmenter(
            model_path,
            input_size=int(
                metadata.get(
                    "window_size",
                    cfg.get("mask_segmenter.input_size", 512),
                )
            ),
            stride=int(
                metadata.get(
                    "window_stride",
                    cfg.get("mask_segmenter.window_stride", 384),
                )
            ),
            threshold=float(
                metadata.get(
                    "recommended_threshold",
                    cfg.get("segmentation.threshold", 0.5),
                )
            ),
        )
    locator = locator_from_config(cfg)
    if locator is None:
        raise Bf2MaskModelUnavailableError(
            "BF2 掩膜模型依赖 RPN RoI 定位，但 rpn_locator.enabled=false"
        )
    return Bf2MaskOnnxSegmenter(
        model_path,
        locator=locator,
        input_size=int(cfg.get("mask_segmenter.input_size", 512)),
        threshold=float(cfg.get("segmentation.threshold", 0.65)),
        expand_ratio=float(
            cfg.get("mask_segmenter.expand_ratio", 0.25)
        ),
        min_side=int(cfg.get("mask_segmenter.min_side", 256)),
    )
