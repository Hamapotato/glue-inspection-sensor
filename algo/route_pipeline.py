"""总体胶路自研边缘对检测的单帧流水线。

分割模型通过 ``GlueSegmenter`` 注入；本模块不依赖 VisionMaster 运行时。
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from .config import Config
from .edge_pair import RouteInspectionResult, inspect_route_mask
from .route_model import RouteTemplate
from .segmentation import (
    GlueSegmenter,
    build_segmenter,
    postprocess_segmentation,
)


@dataclass(frozen=True)
class RouteFrameResult:
    """单帧总体胶路检测输出，保留掩膜供可视化和离线诊断。"""

    inspection: RouteInspectionResult
    mask: np.ndarray
    segmentation: dict[str, Any]
    timings_ms: dict[str, float]
    degradations: list[str]

    def as_dict(self) -> dict[str, Any]:
        """返回不包含大数组的 JSON 结果。"""

        return {
            "inspection": self.inspection.as_dict(),
            "segmentation": dict(self.segmentation),
            "timings_ms": dict(self.timings_ms),
            "degradations": list(self.degradations),
        }


class RouteInspector:
    """总体标准胶路 + 动态理论卡尺 + 边缘对缺陷检测器。"""

    def __init__(
        self,
        route: RouteTemplate,
        cfg: Config | Mapping[str, Any],
        segmenter: GlueSegmenter,
    ):
        self.route = route
        self.cfg = cfg if isinstance(cfg, Config) else Config(dict(cfg))
        self.segmenter = segmenter
        route_cfg = cfg.get("route_inspection")
        if not isinstance(route_cfg, Mapping):
            raise ValueError("配置缺少 route_inspection 段")
        self.route_settings = route_cfg

    @classmethod
    def from_config(
        cls,
        route_path: str | Path,
        cfg: Config | Mapping[str, Any],
        segmenter: GlueSegmenter | None = None,
    ) -> "RouteInspector":
        """从 route.json 和分割接口构建检测器。"""

        route = RouteTemplate.from_json(route_path)
        if segmenter is None:
            segmenter = build_segmenter(cfg, None)  # type: ignore[arg-type]
        return cls(route, cfg, segmenter)

    def run(
        self,
        image: np.ndarray,
        nominal_transform: np.ndarray,
    ) -> RouteFrameResult:
        """执行分割、理论卡尺量测、受限位姿修正和缺陷判定。"""

        started = time.perf_counter()
        segmentation_started = started
        model_output = self.segmenter.predict(image)
        processed = postprocess_segmentation(model_output, self.cfg)  # type: ignore[arg-type]
        segmentation_ms = (time.perf_counter() - segmentation_started) * 1000.0

        inspection_started = time.perf_counter()
        inspection = inspect_route_mask(
            processed.mask,
            self.route,
            nominal_transform,
            self.route_settings,
        )
        inspection_ms = (time.perf_counter() - inspection_started) * 1000.0
        total_ms = (time.perf_counter() - started) * 1000.0
        foreground_pixels = int(np.count_nonzero(processed.mask))
        foreground_ratio = (
            foreground_pixels / float(processed.mask.size)
            if processed.mask.size
            else 0.0
        )
        segmentation_info = {
            "source": processed.source,
            "threshold": processed.threshold,
            "fallback": processed.fallback,
            "foreground_ratio": foreground_ratio,
        }
        degradations = list(inspection.degradations)
        if processed.fallback:
            degradations.append(
                "分割模型不可用：当前使用开发阈值 fallback"
            )
        return RouteFrameResult(
            inspection=inspection,
            mask=processed.mask,
            segmentation=segmentation_info,
            timings_ms={
                "segment": round(segmentation_ms, 3),
                "route_inspection": round(inspection_ms, 3),
                "total": round(total_ms, 3),
            },
            degradations=degradations,
        )
