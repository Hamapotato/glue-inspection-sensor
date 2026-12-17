"""检测模型接口与占位实现。

本模块只定义"谁来给出 ROI / 反光框"的契约，以及在没有训练权重时仍能跑通链路的占位实现。
真正的 RPN（论文 3.1）与 YOLOv3-5FL+SPP（论文 3.3）在 P3/P4 阶段实现，任务号 B-03、B-08~B-10。

约定见 docs/algo/interfaces.md §3。
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Protocol, runtime_checkable

import cv2
import numpy as np

from .config import Config
from .measure import connected_components
from .preprocess import morph_open_close, otsu_threshold
from .types import Box, ReflectionResult


class ModelNotAvailableError(RuntimeError):
    """模型权重缺失或模型尚未实现。"""


@runtime_checkable
class RoILocator(Protocol):
    """胶条 RoI 定位（论文 3.1）。"""

    def predict(self, image: np.ndarray) -> list[Box]:
        """返回按 score 降序的候选框；无目标时返回空列表。"""
        ...


@runtime_checkable
class ReflectionDetector(Protocol):
    """反光干扰检测（论文 3.3）。"""

    def predict(self, image: np.ndarray) -> ReflectionResult:
        """返回反光区域与是否存在的结论。"""
        ...


def _letterbox(image: np.ndarray, size: int) -> tuple[np.ndarray, float, tuple[int, int]]:
    """等比缩放 + 居中填充到 size×size，返回 (图像, 缩放比, 左上填充)。"""
    h, w = image.shape[:2]
    scale = min(size / w, size / h)
    nw, nh = int(round(w * scale)), int(round(h * scale))
    resized = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((size, size), 114, dtype=np.uint8)
    px, py = (size - nw) // 2, (size - nh) // 2
    canvas[py:py + nh, px:px + nw] = resized
    return canvas, scale, (px, py)


def _unletterbox_boxes(boxes: np.ndarray, scale: float, pad: tuple[int, int]) -> np.ndarray:
    out = boxes.copy()
    out[:, [0, 2]] = (boxes[:, [0, 2]] - pad[0]) / max(scale, 1e-9)
    out[:, [1, 3]] = (boxes[:, [1, 3]] - pad[1]) / max(scale, 1e-9)
    return out


def _default_rpn_anchors_wh() -> np.ndarray:
    """与 `RPNConfig.anchor_wh()` 一致的默认 9 个先验框宽高。"""
    out = []
    for scale in (32.0, 64.0, 128.0):
        for ratio in (0.5, 1.0, 2.0):
            out.append((scale * math.sqrt(ratio), scale / math.sqrt(ratio)))
    return np.asarray(out, dtype=np.float32).reshape(-1, 2)


def _make_rpn_anchors(feat_h: int, feat_w: int, stride: int,
                      anchors_wh: np.ndarray) -> np.ndarray:
    """NumPy 版 anchor 铺设，与 `algo.net.common.make_anchors` 顺序一致。"""
    anchors_wh = np.asarray(anchors_wh, dtype=np.float32).reshape(-1, 2)
    ys = (np.arange(feat_h, dtype=np.float32) + 0.5) * stride
    xs = (np.arange(feat_w, dtype=np.float32) + 0.5) * stride
    gy, gx = np.meshgrid(ys, xs, indexing="ij")
    cx = gx.reshape(-1, 1)
    cy = gy.reshape(-1, 1)
    aw = anchors_wh[:, 0].reshape(1, -1)
    ah = anchors_wh[:, 1].reshape(1, -1)
    boxes = np.stack([cx - aw / 2, cy - ah / 2, cx + aw / 2, cy + ah / 2], axis=-1)
    return boxes.reshape(-1, 4).astype(np.float32)


def _decode_rpn_anchors(anchors: np.ndarray, deltas: np.ndarray) -> np.ndarray:
    """NumPy 版 RPN 框解码，与 `algo.net.rpn.decode_boxes` 一致。"""
    anchors = np.asarray(anchors, dtype=np.float32).reshape(-1, 4)
    deltas = np.asarray(deltas, dtype=np.float32).reshape(-1, 4)
    aw = np.maximum(anchors[:, 2] - anchors[:, 0], 1e-7)
    ah = np.maximum(anchors[:, 3] - anchors[:, 1], 1e-7)
    ax = (anchors[:, 0] + anchors[:, 2]) / 2.0
    ay = (anchors[:, 1] + anchors[:, 3]) / 2.0
    cx = deltas[:, 0] * aw + ax
    cy = deltas[:, 1] * ah + ay
    w = np.exp(np.clip(deltas[:, 2], -10.0, 10.0)) * aw
    h = np.exp(np.clip(deltas[:, 3], -10.0, 10.0)) * ah
    return np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], axis=1).astype(np.float32)


# --------------------------------------------------------------------------- #
# RoI 定位
# --------------------------------------------------------------------------- #

class HeuristicRoILocator:
    """占位实现：阈值分割后取连通域外接框。

    只用于在没有 RPN 权重时跑通链路，**不代表论文方法**；其输出参与评测时必须在
    报告中标注为"占位实现"。
    """

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.min_area = int(cfg.get("measure.min_area_px", 200))
        self.morph_ksize = int(cfg.get("preprocess.morph.ksize", 5))

    def predict(self, image: np.ndarray) -> list[Box]:
        _, mask = otsu_threshold(image)
        mask = morph_open_close(mask, self.morph_ksize)
        _, comps = connected_components(mask, connectivity=8, min_area=self.min_area)
        comps.sort(key=lambda c: -c.area)
        boxes = [
            Box(float(c.bbox[0]), float(c.bbox[1]), float(c.bbox[2]), float(c.bbox[3]), score=1.0)
            for c in comps
        ]
        return boxes


class RPNLocator:
    """RPN 定位（论文 3.1），加载 ``locate.weights`` 指向的 ``.pt`` 或 ``.onnx``。

    - 结构：4 层 stride=2 卷积（stride 16）→ 3×3 → 分类/回归双头（见 ``algo.net.rpn``）；
    - 先验框：默认 9 个，可用 ``anchors_from_kmeans`` 由训练集统计；
    - 回归损失：DIoU（论文 3.1.3）；
    - 候选筛选：CIoU-NMS，阈值 0.5（论文 3.1.4、表 3-2）。

    ``.onnx`` 走 onnxruntime（C++ 后端），``.pt`` 走 PyTorch；缺失时抛
    ``ModelNotAvailableError``，由工厂降级。
    """

    def __init__(self, cfg: Config):
        self.cfg = cfg
        weights = cfg.get("locate.weights")
        if not weights:
            raise ModelNotAvailableError("locate.weights 未配置")
        path = Path(str(weights))
        if not path.exists():
            raise ModelNotAvailableError(f"locate.weights 文件不存在：{path}")
        self.input_size = int(cfg.get("locate.input_size", 320))
        self.score_thr = float(cfg.get("locate.score_thr", 0.5))
        self.max_rois = int(cfg.get("locate.max_rois", 10))
        self.min_size = float(cfg.get("locate.min_size", 8.0))
        self.pre_nms_topk = int(cfg.get("locate.pre_nms_topk", 3000))
        self.backend = "onnx" if path.suffix.lower() == ".onnx" else "torch"
        self.session = None
        self.input_name = ""
        self.rpn_anchors = None
        self.model = None
        self.proposal_cfg = None
        self.nms_type = str(cfg.get("locate.nms.type", "ciou_nms"))
        self.nms_thr = float(cfg.get("locate.nms.thr", 0.5))
        if self.backend == "onnx":
            try:
                import onnxruntime as ort
            except Exception as exc:  # pragma: no cover - 环境相关
                raise ModelNotAvailableError(f"onnxruntime 不可用（{exc}）") from exc

            anchors = cfg.get("locate.anchors_wh")
            if anchors is None:
                sidecar = path.with_name("anchors.json")
                if sidecar.exists():
                    anchors = json.loads(sidecar.read_text(encoding="utf-8"))
            anchors_wh = (_default_rpn_anchors_wh() if anchors is None
                          else np.asarray(anchors, dtype=np.float32).reshape(-1, 2))
            if len(anchors_wh) != 9:
                raise ModelNotAvailableError(f"RPN ONNX 需要 9 个 anchor，当前为 {len(anchors_wh)}")
            feat = self.input_size // 16
            self.rpn_anchors = _make_rpn_anchors(feat, feat, 16, anchors_wh)
            self.session = ort.InferenceSession(
                str(path), providers=["CPUExecutionProvider"]
            )
            self.input_name = self.session.get_inputs()[0].name
            return

        try:
            import torch  # noqa: F401

            from .net.rpn import RPN, ProposalConfig
        except Exception as exc:  # pragma: no cover - 环境相关
            raise ModelNotAvailableError(f"torch 或 algo.net 不可用（{exc}）") from exc

        self.model = RPN.load(path)
        # 上层最多只取 max_rois 个框；提前截断 NMS 不改变前 K 个结果，但显著降低 CPU 开销。
        self.proposal_cfg = ProposalConfig(
            nms_type=self.nms_type,
            nms_thr=self.nms_thr,
            min_size=self.min_size,
            post_nms_topk=self.max_rois,
        )

    def _predict_onnx(self, canvas: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        import onnxruntime as ort  # noqa: F401

        from .geometry import ciou_nms, nms

        inp = canvas.astype(np.float32)[None, None] / 255.0
        outputs = self.session.run(None, {self.input_name: inp})
        cls = np.asarray(outputs[0], dtype=np.float32).reshape(-1)
        reg = np.asarray(outputs[1], dtype=np.float32).reshape(-1, 4)
        if cls.size != len(self.rpn_anchors):
            raise RuntimeError(f"RPN 输出 anchor 数不匹配：{cls.size} vs {len(self.rpn_anchors)}")
        scores = 1.0 / (1.0 + np.exp(-np.clip(cls.astype(np.float64), -60.0, 60.0)))
        boxes = _decode_rpn_anchors(self.rpn_anchors, reg)
        boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]], 0, self.input_size)
        boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]], 0, self.input_size)
        keep = (
            (boxes[:, 2] - boxes[:, 0] >= self.min_size)
            & (boxes[:, 3] - boxes[:, 1] >= self.min_size)
            & (scores >= self.score_thr)
        )
        boxes, scores = boxes[keep], scores[keep]
        if not len(boxes):
            return np.zeros((0, 4), np.float32), np.zeros((0,), np.float64)
        if len(boxes) > self.pre_nms_topk:
            idx = np.argsort(-scores)[: self.pre_nms_topk]
            boxes, scores = boxes[idx], scores[idx]
        if self.nms_type == "ciou_nms":
            kept = ciou_nms(boxes, scores, self.nms_thr, max_keep=self.max_rois)
        else:
            kept = nms(boxes, scores, self.nms_thr, max_keep=self.max_rois)
        return boxes[kept], scores[kept]

    def predict(self, image: np.ndarray) -> list[Box]:
        gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        canvas, scale, pad = _letterbox(gray, self.input_size)
        if self.backend == "onnx":
            boxes, scores = self._predict_onnx(canvas)
        else:
            import torch

            from .net.rpn import propose

            tensor = torch.from_numpy(canvas.astype(np.float32) / 255.0)[None, None]
            with torch.no_grad():
                cls_logits, reg, anchors, _ = self.model(tensor)
                boxes, scores = propose(
                    cls_logits[0], reg[0], anchors,
                    (self.input_size, self.input_size), self.proposal_cfg,
                )
            boxes = boxes.cpu().numpy()
            scores = scores.cpu().numpy()
        if len(boxes) == 0:
            return []
        np_boxes = _unletterbox_boxes(np.asarray(boxes, dtype=np.float64), scale, pad)
        np_scores = np.asarray(scores, dtype=np.float64)
        h, w = gray.shape[:2]
        out: list[Box] = []
        for (x1, y1, x2, y2), score in zip(np_boxes, np_scores):
            if score < self.score_thr:
                continue
            x1, x2 = float(np.clip(x1, 0, w)), float(np.clip(x2, 0, w))
            y1, y2 = float(np.clip(y1, 0, h)), float(np.clip(y2, 0, h))
            if x2 - x1 < 4 or y2 - y1 < 4:
                continue
            out.append(Box(x1, y1, x2, y2, score=float(score)))
            if len(out) >= self.max_rois:
                break
        out.sort(key=lambda b: -b.score)
        return out


# --------------------------------------------------------------------------- #
# 反光检测
# --------------------------------------------------------------------------- #

class NullReflector:
    """空实现：永远判为无反光。用于反光模型缺失时的降级。"""

    def predict(self, image: np.ndarray) -> ReflectionResult:
        return ReflectionResult(has_reflection=False, boxes=[], max_score=0.0)


class HeuristicReflector:
    """占位实现：高亮饱和区域即视为反光。

    反光在灰度图上通常表现为接近饱和的高亮块（论文 3.3 的动机），因此在没有
    YOLO 权重时可用阈值法近似。**不代表论文方法**。
    """

    def __init__(self, cfg: Config):
        self.high_value = int(cfg.get("reflect.high_value", 245))
        self.min_area = int(cfg.get("reflect.min_area_px", 30))
        self.score_thr = float(cfg.get("reflect.score_thr", 0.5))

    def predict(self, image: np.ndarray) -> ReflectionResult:
        gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        mask = (gray >= self.high_value).astype(np.uint8) * 255
        _, comps = connected_components(mask, connectivity=8, min_area=self.min_area)
        boxes = [
            Box(float(c.bbox[0]), float(c.bbox[1]), float(c.bbox[2]), float(c.bbox[3]), score=1.0)
            for c in comps
        ]
        boxes.sort(key=lambda b: -b.area)
        return ReflectionResult(has_reflection=bool(boxes), boxes=boxes, max_score=1.0 if boxes else 0.0)


class YOLO5FLDetector:
    """YOLOv3-5FL + SPP 反光检测（论文 3.3），加载 ``reflect.weights``。

    - 结构：5 个输出尺度 + SPP（见 ``algo.net.yolo``），与论文 3.3.2/3.3.3 对应；
    - 只判"是否存在反光 + 定位"，不做修复（论文 3.3.4、6.2）；
    - 推理含 NMS，阈值来自 ``reflect.score_thr`` 与配置。

    torch 与权重缺一不可，缺失时抛 ``ModelNotAvailableError``，由工厂降级。
    """

    def __init__(self, cfg: Config):
        self.cfg = cfg
        weights = cfg.get("reflect.weights")
        if not weights:
            raise ModelNotAvailableError("reflect.weights 未配置")
        path = Path(str(weights))
        if not path.exists():
            raise ModelNotAvailableError(f"reflect.weights 文件不存在：{path}")
        try:
            import torch  # noqa: F401

            from .net.yolo import YOLO5FL
        except Exception as exc:  # pragma: no cover - 环境相关
            raise ModelNotAvailableError(f"torch 或 algo.net 不可用（{exc}）") from exc

        self.model = YOLO5FL.load(path)
        self.input_size = int(cfg.get("reflect.input_size", 416))
        self.score_thr = float(cfg.get("reflect.score_thr", 0.5))
        self.max_det = int(cfg.get("reflect.max_det", 20))

    def predict(self, image: np.ndarray) -> ReflectionResult:
        import torch

        from .net.yolo import detect

        gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        canvas, scale, pad = _letterbox(gray, self.input_size)
        tensor = torch.from_numpy(canvas.astype(np.float32) / 255.0)[None, None]
        result = detect(self.model, tensor, conf_thr=self.score_thr,
                        nms_thr=float(self.cfg.get("reflect.nms_thr", 0.5)),
                        max_det=self.max_det)[0]
        boxes_np = result["boxes"].cpu().numpy().astype(np.float64)
        scores_np = result["scores"].cpu().numpy().astype(np.float64)
        h, w = gray.shape[:2]
        boxes: list[Box] = []
        for (x1, y1, x2, y2), score in zip(boxes_np, scores_np):
            x1, x2 = float(np.clip(x1, 0, w)), float(np.clip(x2, 0, w))
            y1, y2 = float(np.clip(y1, 0, h)), float(np.clip(y2, 0, h))
            if x2 - x1 < 2 or y2 - y1 < 2:
                continue
            boxes.append(Box(x1, y1, x2, y2, score=float(score)))
        boxes.sort(key=lambda b: -b.score)
        max_score = max((b.score for b in boxes), default=0.0)
        return ReflectionResult(has_reflection=bool(boxes), boxes=boxes, max_score=float(max_score))


# --------------------------------------------------------------------------- #
# 工厂
# --------------------------------------------------------------------------- #

def build_roi_locator(cfg: Config) -> tuple[RoILocator, str | None]:
    """按配置构建定位器；返回 (locator, 降级说明)。"""
    kind = str(cfg.get("locate.type", "heuristic"))
    if kind == "rpn":
        try:
            return RPNLocator(cfg), None
        except ModelNotAvailableError as exc:
            return HeuristicRoILocator(cfg), f"RPN 不可用（{exc}），降级为 heuristic"
    return HeuristicRoILocator(cfg), None


def build_reflector(cfg: Config) -> tuple[ReflectionDetector, str | None]:
    """按配置构建反光检测器；返回 (detector, 降级说明)。"""
    kind = str(cfg.get("reflect.type", "null_reflector"))
    if kind == "yolo5fl":
        try:
            return YOLO5FLDetector(cfg), None
        except ModelNotAvailableError as exc:
            return NullReflector(), f"YOLO 反光模型不可用（{exc}），降级为 null"
    if kind == "heuristic":
        return HeuristicReflector(cfg), None
    return NullReflector(), None
