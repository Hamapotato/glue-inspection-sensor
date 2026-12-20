"""总体胶路掩膜 U-Net 的数据划分、训练、滑窗验证与冻结测试。

数据严格按 80/20 划分：80% 训练池内再切固定验证集用于早停和阈值选择，
20% 测试集仅用于最终模型评估。所有结果来自合成数据，不具备产线验收资格。
"""

from __future__ import annotations

import csv
import json
import random
import time
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable, Sequence

import cv2
import numpy as np

from .config import Config


@dataclass(frozen=True)
class RouteMaskRecord:
    """一条总体胶路局部样本及真值掩膜。"""

    image_id: str
    route_id: str
    scenario: str
    image_path: Path
    mask_path: Path


@dataclass(frozen=True)
class TileTransform:
    """原图滑窗位置。"""

    y0: int
    x0: int
    size: int


def _write_json(path: str | Path, data: Any) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(data, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def load_route_mask_records(
    dataset_root: str | Path,
) -> list[RouteMaskRecord]:
    """读取训练样本集根目录 manifest。"""

    root = Path(dataset_root)
    manifest = root / "manifest.csv"
    with manifest.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    records = [
        RouteMaskRecord(
            image_id=row["image_id"],
            route_id=row["route_id"],
            scenario=row["scenario"],
            image_path=root / row["image"],
            mask_path=root / row["mask"],
        )
        for row in rows
    ]
    if not records:
        raise ValueError(f"训练样本清单为空：{manifest}")
    for record in records:
        if not record.image_path.is_file() or not record.mask_path.is_file():
            raise FileNotFoundError(
                f"样本或其真值掩膜缺失：{record.image_path}"
            )
    records.sort(key=lambda item: item.image_id)
    return records


def _largest_remainder_quotas(
    group_sizes: dict[str, int],
    total: int,
    holdout: int,
) -> dict[str, int]:
    if not 0 <= holdout <= total:
        raise ValueError("holdout 超出样本总数")
    quotas = {
        key: int(np.floor(holdout * size / total))
        for key, size in group_sizes.items()
    }
    remaining = holdout - sum(quotas.values())
    order = sorted(
        group_sizes,
        key=lambda key: (
            -(holdout * group_sizes[key] / total - quotas[key]),
            key,
        ),
    )
    for key in order[:remaining]:
        quotas[key] += 1
    return quotas


def stratified_holdout(
    records: Sequence[RouteMaskRecord],
    *,
    holdout_count: int,
    seed: int,
    group_key: str,
) -> tuple[list[RouteMaskRecord], list[RouteMaskRecord]]:
    """按路线/场景分层抽取固定数量的验证或测试帧。"""

    grouped: dict[str, list[RouteMaskRecord]] = {}
    for record in sorted(records, key=lambda item: item.image_id):
        key = (
            f"{record.route_id}/{record.scenario}"
            if group_key == "route-scenario"
            else record.route_id
        )
        grouped.setdefault(key, []).append(record)
    quotas = _largest_remainder_quotas(
        {key: len(items) for key, items in grouped.items()},
        len(records),
        holdout_count,
    )
    rng = np.random.default_rng(seed)
    selected: list[RouteMaskRecord] = []
    retained: list[RouteMaskRecord] = []
    for key in sorted(grouped):
        items = grouped[key]
        permutation = rng.permutation(len(items))
        chosen = {int(index) for index in permutation[: quotas[key]]}
        for index, record in enumerate(items):
            (selected if index in chosen else retained).append(record)
    selected.sort(key=lambda item: item.image_id)
    retained.sort(key=lambda item: item.image_id)
    if len(selected) != holdout_count:
        raise RuntimeError("分层划分数量不一致")
    return retained, selected


def prepare_route_mask_splits(
    records: Sequence[RouteMaskRecord],
    config: Config,
) -> dict[str, Any]:
    """生成 80/20 划分，并从训练池切出独立验证集。"""

    seed = int(config.get("split.seed", 20261220))
    train_ratio = float(config.get("split.train_ratio", 0.8))
    val_ratio = float(
        config.get("split.val_ratio_from_train_pool", 0.1)
    )
    test_count = int(round(len(records) * (1.0 - train_ratio)))
    train_pool, test = stratified_holdout(
        records,
        holdout_count=test_count,
        seed=seed,
        group_key=str(config.get("split.group_key", "route-scenario")),
    )
    val_count = int(round(len(train_pool) * val_ratio))
    fit, validation = stratified_holdout(
        train_pool,
        holdout_count=val_count,
        seed=seed + 1,
        group_key=str(config.get("split.group_key", "route-scenario")),
    )
    return {
        "records": list(records),
        "train_pool": train_pool,
        "fit": fit,
        "validation": validation,
        "test": test,
        "seed": seed,
    }


@lru_cache(maxsize=96)
def _load_pair(
    image_path: str,
    mask_path: str,
) -> tuple[np.ndarray, np.ndarray]:
    image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    if image is None or mask is None:
        raise FileNotFoundError(f"无法读取样本或掩膜：{image_path}")
    if image.shape != mask.shape:
        raise ValueError(f"图像与掩膜尺寸不一致：{image_path}")
    return image, mask


def _tile_origin(
    image_shape: tuple[int, int],
    mask: np.ndarray,
    tile_size: int,
    rng: np.random.Generator,
    *,
    positive: bool,
    jitter_px: int,
) -> tuple[int, int]:
    height, width = image_shape
    if height < tile_size or width < tile_size:
        raise ValueError(
            f"图像 {width}×{height} 小于训练图块 {tile_size}"
        )
    if positive:
        ys, xs = np.nonzero(mask > 0)
        if len(xs) == 0:
            raise ValueError("正样本图块请求遇到全空真值掩膜")
        selected = int(rng.integers(0, len(xs)))
        center_x = int(xs[selected]) + int(
            rng.integers(-jitter_px, jitter_px + 1)
        )
        center_y = int(ys[selected]) + int(
            rng.integers(-jitter_px, jitter_px + 1)
        )
        x0 = center_x - tile_size // 2
        y0 = center_y - tile_size // 2
    else:
        x0 = int(rng.integers(0, width - tile_size + 1))
        y0 = int(rng.integers(0, height - tile_size + 1))
    return (
        int(np.clip(x0, 0, width - tile_size)),
        int(np.clip(y0, 0, height - tile_size)),
    )


def _augment_tile(
    image: np.ndarray,
    mask: np.ndarray,
    config: Config,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    if rng.random() < float(
        config.get("crop.augmentation.horizontal_flip_prob", 0.5)
    ):
        image = np.ascontiguousarray(image[:, ::-1])
        mask = np.ascontiguousarray(mask[:, ::-1])
    if rng.random() < float(
        config.get("crop.augmentation.vertical_flip_prob", 0.5)
    ):
        image = np.ascontiguousarray(image[::-1, :])
        mask = np.ascontiguousarray(mask[::-1, :])
    max_rotate = float(
        config.get("crop.augmentation.rotate_deg", 8.0)
    )
    if max_rotate > 0:
        angle = float(rng.uniform(-max_rotate, max_rotate))
        matrix = cv2.getRotationMatrix2D(
            (image.shape[1] / 2.0, image.shape[0] / 2.0),
            angle,
            1.0,
        )
        image = cv2.warpAffine(
            image,
            matrix,
            (image.shape[1], image.shape[0]),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT_101,
        )
        mask = cv2.warpAffine(
            mask,
            matrix,
            (mask.shape[1], mask.shape[0]),
            flags=cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )

    work = image.astype(np.float32)
    contrast = 1.0 + float(
        rng.uniform(
            -float(config.get("crop.augmentation.contrast", 0.15)),
            float(config.get("crop.augmentation.contrast", 0.15)),
        )
    )
    brightness = float(
        rng.uniform(
            -float(config.get("crop.augmentation.brightness", 0.12)),
            float(config.get("crop.augmentation.brightness", 0.12)),
        )
    ) * 255.0
    mean = float(work.mean())
    work = (work - mean) * contrast + mean + brightness
    gamma_min, gamma_max = config.get(
        "crop.augmentation.gamma_range",
        [0.85, 1.18],
    )
    gamma = float(rng.uniform(float(gamma_min), float(gamma_max)))
    work = 255.0 * np.power(
        np.clip(work / 255.0, 0.0, 1.0),
        gamma,
    )
    if rng.random() < float(
        config.get("crop.augmentation.blur_prob", 0.15)
    ):
        image = cv2.GaussianBlur(
            np.clip(work, 0.0, 255.0).astype(np.uint8),
            (3, 3),
            sigmaX=0.7,
        )
    else:
        image = np.clip(work, 0.0, 255.0).astype(np.uint8)
    if rng.random() < float(
        config.get("crop.augmentation.noise_prob", 0.2)
    ):
        noise = rng.normal(
            0.0,
            float(config.get("crop.augmentation.noise_std", 0.015)) * 255.0,
            size=image.shape,
        )
        image = np.clip(
            image.astype(np.float32) + noise,
            0.0,
            255.0,
        ).astype(np.uint8)
    return image, mask


def make_training_dataset(
    records: Sequence[RouteMaskRecord],
    config: Config,
    *,
    seed: int,
    training: bool,
) -> Any:
    """延迟导入 torch，返回每图一正一随机图块的训练数据集。"""

    import torch
    from torch.utils.data import Dataset

    tile_size = int(config.get("crop.input_size", 512))
    samples_per_image = int(config.get("crop.samples_per_image", 2))

    class _RouteTileDataset(Dataset):
        def __init__(self) -> None:
            self.items = list(records)
            self.epoch = 0

        def set_epoch(self, epoch: int) -> None:
            self.epoch = int(epoch)

        def __len__(self) -> int:
            return len(self.items) * samples_per_image

        def __getitem__(self, index: int) -> dict[str, Any]:
            record_index = index // samples_per_image
            sample_kind = index % samples_per_image
            record = self.items[record_index]
            image, mask = _load_pair(
                str(record.image_path),
                str(record.mask_path),
            )
            rng = np.random.default_rng(
                seed
                + self.epoch * 100_003
                + record_index * 97
                + sample_kind
            )
            positive = training and sample_kind == 0
            x0, y0 = _tile_origin(
                image.shape[:2],
                mask,
                tile_size,
                rng,
                positive=positive,
                jitter_px=int(
                    config.get("crop.positive_jitter_px", 48)
                ),
            )
            crop_image = image[y0 : y0 + tile_size, x0 : x0 + tile_size]
            crop_mask = mask[y0 : y0 + tile_size, x0 : x0 + tile_size]
            if training:
                crop_image, crop_mask = _augment_tile(
                    crop_image,
                    crop_mask,
                    config,
                    rng,
                )
            return {
                "image": torch.from_numpy(
                    crop_image.astype(np.float32) / 255.0
                ).unsqueeze(0),
                "mask": torch.from_numpy(
                    (crop_mask > 0).astype(np.float32)
                ).unsqueeze(0),
            }

    return _RouteTileDataset()


def _axis_positions(length: int, tile: int, stride: int) -> list[int]:
    if length < tile:
        raise ValueError(f"图像边长 {length} 小于滑窗 {tile}")
    positions = list(range(0, length - tile + 1, stride))
    last = length - tile
    if not positions or positions[-1] != last:
        positions.append(last)
    return positions


def tile_positions(
    image_shape: tuple[int, int],
    *,
    tile_size: int,
    stride: int,
) -> list[TileTransform]:
    """生成覆盖整张图像且末边对齐的滑窗坐标。"""

    height, width = image_shape
    return [
        TileTransform(y0=y0, x0=x0, size=tile_size)
        for y0 in _axis_positions(height, tile_size, stride)
        for x0 in _axis_positions(width, tile_size, stride)
    ]


def _tile_weight(size: int) -> np.ndarray:
    axis = np.minimum(
        np.arange(size, dtype=np.float32) + 1.0,
        np.arange(size, 0, -1, dtype=np.float32),
    )
    return np.outer(axis, axis)


def predict_full_probability(
    model: Any,
    image: np.ndarray,
    *,
    device: Any,
    tile_size: int,
    stride: int,
) -> tuple[np.ndarray, int]:
    """滑窗执行模型并把带重叠权重的概率图还原到原图。"""

    import torch

    probability_sum = np.zeros(image.shape[:2], dtype=np.float32)
    weight_sum = np.zeros(image.shape[:2], dtype=np.float32)
    weight = _tile_weight(tile_size)
    positions = tile_positions(
        image.shape[:2],
        tile_size=tile_size,
        stride=stride,
    )
    model.eval()
    with torch.inference_mode():
        for tile in positions:
            crop = image[
                tile.y0 : tile.y0 + tile.size,
                tile.x0 : tile.x0 + tile.size,
            ]
            inputs = torch.from_numpy(
                crop.astype(np.float32) / 255.0
            )[None, None].to(device)
            probability = (
                torch.sigmoid(model(inputs))[0, 0]
                .detach()
                .cpu()
                .numpy()
            )
            probability_sum[
                tile.y0 : tile.y0 + tile.size,
                tile.x0 : tile.x0 + tile.size,
            ] += probability * weight
            weight_sum[
                tile.y0 : tile.y0 + tile.size,
                tile.x0 : tile.x0 + tile.size,
            ] += weight
    return probability_sum / np.maximum(weight_sum, 1e-6), len(positions)


def _binary_metrics(
    prediction: np.ndarray,
    target: np.ndarray,
    *,
    boundary_tolerance_px: int,
    component_min_area: int,
) -> dict[str, Any]:
    pred = np.asarray(prediction) > 0
    truth = np.asarray(target) > 0
    tp = int(np.count_nonzero(pred & truth))
    fp = int(np.count_nonzero(pred & ~truth))
    fn = int(np.count_nonzero(~pred & truth))
    dice = 1.0 if 2 * tp + fp + fn == 0 else 2 * tp / (2 * tp + fp + fn)
    iou = 1.0 if tp + fp + fn == 0 else tp / (tp + fp + fn)
    kernel = np.ones((3, 3), dtype=np.uint8)
    pred_u8 = pred.astype(np.uint8) * 255
    truth_u8 = truth.astype(np.uint8) * 255
    pred_boundary = (pred_u8 > 0) & (
        cv2.erode(pred_u8, kernel, iterations=1) == 0
    )
    truth_boundary = (truth_u8 > 0) & (
        cv2.erode(truth_u8, kernel, iterations=1) == 0
    )
    tolerance = 2 * int(boundary_tolerance_px) + 1
    band_kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (tolerance, tolerance),
    )
    if pred.any() and truth.any():
        pred_band = cv2.dilate(
            pred_boundary.astype(np.uint8),
            band_kernel,
        ) > 0
        truth_band = cv2.dilate(
            truth_boundary.astype(np.uint8),
            band_kernel,
        ) > 0
        precision = float(
            np.count_nonzero(pred_boundary & truth_band)
            / max(1, np.count_nonzero(pred_boundary))
        )
        recall = float(
            np.count_nonzero(truth_boundary & pred_band)
            / max(1, np.count_nonzero(truth_boundary))
        )
        boundary = (
            0.0
            if precision + recall == 0
            else 2.0 * precision * recall / (precision + recall)
        )
    else:
        boundary = 1.0 if not pred.any() and not truth.any() else 0.0
    _pred_components, _labels, stats, _ = cv2.connectedComponentsWithStats(
        pred.astype(np.uint8),
        8,
    )
    pred_components = int(
        np.count_nonzero(stats[1:, cv2.CC_STAT_AREA] >= component_min_area)
    )
    _truth_components, _labels, stats, _ = cv2.connectedComponentsWithStats(
        truth.astype(np.uint8),
        8,
    )
    truth_components = int(
        np.count_nonzero(stats[1:, cv2.CC_STAT_AREA] >= component_min_area)
    )
    return {
        "dice": float(dice),
        "iou": float(iou),
        "precision": float(tp / (tp + fp)) if tp + fp else 1.0,
        "recall": float(tp / (tp + fn)) if tp + fn else 1.0,
        "boundary_f1": float(boundary),
        "tp_px": tp,
        "fp_px": fp,
        "fn_px": fn,
        "predicted_component_count": pred_components,
        "target_component_count": truth_components,
    }


def aggregate_metrics(rows: Iterable[dict[str, Any]]) -> dict[str, Any]:
    items = list(rows)
    if not items:
        return {"images": 0}
    result: dict[str, Any] = {"images": len(items)}
    for key in ("dice", "iou", "precision", "recall", "boundary_f1"):
        result[key] = float(np.mean([float(row[key]) for row in items]))
    tp = sum(int(row["tp_px"]) for row in items)
    fp = sum(int(row["fp_px"]) for row in items)
    fn = sum(int(row["fn_px"]) for row in items)
    result["micro_dice"] = (
        1.0 if 2 * tp + fp + fn == 0 else 2 * tp / (2 * tp + fp + fn)
    )
    result["micro_iou"] = (
        1.0 if tp + fp + fn == 0 else tp / (tp + fp + fn)
    )
    return result


def evaluate_records(
    records: Sequence[RouteMaskRecord],
    model: Any,
    config: Config,
    device: Any,
    *,
    threshold: float,
) -> dict[str, Any]:
    """按整图滑窗评估冻结划分，返回逐图及汇总指标。"""

    tile_size = int(config.get("crop.input_size", 512))
    stride = int(config.get("inference.window_stride", 384))
    rows: list[dict[str, Any]] = []
    predictions: list[tuple[RouteMaskRecord, np.ndarray, np.ndarray]] = []
    for record in records:
        image, truth = _load_pair(
            str(record.image_path),
            str(record.mask_path),
        )
        probability, tile_count = predict_full_probability(
            model,
            image,
            device=device,
            tile_size=tile_size,
            stride=stride,
        )
        prediction = probability >= float(threshold)
        row = _binary_metrics(
            prediction,
            truth > 0,
            boundary_tolerance_px=int(
                config.get("eval.boundary_tolerance_px", 2)
            ),
            component_min_area=int(
                config.get("eval.component_min_area_px", 50)
            ),
        )
        row.update(
            {
                "image_id": record.image_id,
                "route_id": record.route_id,
                "scenario": record.scenario,
                "tile_count": tile_count,
            }
        )
        rows.append(row)
        predictions.append((record, image, prediction))
    return {
        "threshold": float(threshold),
        "aggregate": aggregate_metrics(rows),
        "images": rows,
        "_predictions": predictions,
    }


def _binary_loss(
    logits: Any,
    target: Any,
    *,
    bce_weight: float,
    dice_weight: float,
    pos_weight: float,
) -> tuple[Any, Any, Any]:
    import torch

    positive = torch.tensor(
        pos_weight,
        dtype=logits.dtype,
        device=logits.device,
    )
    bce = torch.nn.functional.binary_cross_entropy_with_logits(
        logits,
        target,
        pos_weight=positive,
    )
    probability = torch.sigmoid(logits)
    intersection = (probability * target).sum(dim=(1, 2, 3))
    denominator = probability.sum(dim=(1, 2, 3)) + target.sum(
        dim=(1, 2, 3)
    )
    dice = 1.0 - (2.0 * intersection + 1e-6) / (
        denominator + 1e-6
    )
    dice = dice.mean()
    return bce_weight * bce + dice_weight * dice, bce, dice


def _save_overlays(
    predictions: Sequence[tuple[RouteMaskRecord, np.ndarray, np.ndarray]],
    output_dir: Path,
    *,
    limit: int = 12,
) -> None:
    overlay_dir = output_dir / "test_overlays"
    overlay_dir.mkdir(parents=True, exist_ok=True)
    for record, image, prediction in predictions[:limit]:
        _image, truth = _load_pair(
            str(record.image_path),
            str(record.mask_path),
        )
        canvas = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        pred = prediction > 0
        target = truth > 0
        canvas[target & ~pred] = (0, 180, 0)
        canvas[pred & ~target] = (0, 0, 220)
        canvas[pred & target] = (0, 180, 220)
        cv2.imwrite(str(overlay_dir / f"{record.image_id}.png"), canvas)


def train_route_mask_model(
    config: Config,
    *,
    device_name: str | None = None,
    max_epochs: int | None = None,
) -> dict[str, Any]:
    """训练总体胶路分割模型，冻结验证阈值后只测试一次。"""

    import torch
    from torch.utils.data import DataLoader

    from .net.unet import MobileNetV3SmallUNet, UNetConfig, load_unet

    seed = int(config.get("train.seed", config.get("split.seed", 20261220)))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    device = torch.device(device_name or config.get("train.device", "cuda"))
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("配置要求 CUDA，但当前 PyTorch 不支持 CUDA")

    dataset_root = Path(str(config.get("paths.dataset_root")))
    output_dir = Path(str(config.get("paths.output_dir")))
    output_dir.mkdir(parents=True, exist_ok=True)
    records = load_route_mask_records(dataset_root)
    prepared = prepare_route_mask_splits(records, config)
    fit = prepared["fit"]
    validation = prepared["validation"]
    test = prepared["test"]
    split_payload = {
        "seed": int(config.get("split.seed", 20261220)),
        "dataset_images": len(records),
        "train_pool_images": len(prepared["train_pool"]),
        "fit_images": len(fit),
        "validation_images": len(validation),
        "test_images": len(test),
        "fit_image_ids": [item.image_id for item in fit],
        "validation_image_ids": [item.image_id for item in validation],
        "test_image_ids": [item.image_id for item in test],
        "policy": (
            "80/20 train-pool/test; validation is carved only from the "
            "80% train pool. Test is frozen until model and threshold "
            "selection are complete."
        ),
    }
    _write_json(output_dir / "split.json", split_payload)

    model_config = UNetConfig(
        architecture=str(
            config.get("model.architecture", "mobilenet_v3_small_unet")
        ),
        in_channels=1,
        out_channels=1,
        pretrained=bool(config.get("model.pretrained", True)),
        dropout=float(config.get("model.dropout", 0.1)),
    )
    model = MobileNetV3SmallUNet(model_config).to(device)
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    train_dataset = make_training_dataset(
        fit,
        config,
        seed=seed,
        training=True,
    )
    batch_size = int(config.get("train.batch_size", 8))
    num_workers = int(config.get("train.num_workers", 0))
    generator = torch.Generator()
    generator.manual_seed(seed)
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
        generator=generator,
    )

    encoder_parameters: list[Any] = []
    decoder_parameters: list[Any] = []
    for name, parameter in model.named_parameters():
        if name.startswith(("encoder_", "bottleneck", "drop")):
            encoder_parameters.append(parameter)
        else:
            decoder_parameters.append(parameter)
    optimizer = torch.optim.AdamW(
        [
            {
                "params": encoder_parameters,
                "lr": float(config.get("train.lr_encoder", 1e-4)),
            },
            {
                "params": decoder_parameters,
                "lr": float(config.get("train.lr_decoder", 4e-4)),
            },
        ],
        weight_decay=float(config.get("train.weight_decay", 1e-4)),
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=float(config.get("train.scheduler.factor", 0.5)),
        patience=int(config.get("train.scheduler.patience", 6)),
        min_lr=float(config.get("train.scheduler.min_lr", 1e-6)),
    )

    epochs = int(
        max_epochs
        if max_epochs is not None
        else config.get("train.epochs", 60)
    )
    use_amp = bool(config.get("train.amp", True)) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    bce_weight = float(config.get("train.loss.bce_weight", 0.5))
    dice_weight = float(config.get("train.loss.dice_weight", 0.5))
    pos_weight = float(config.get("train.loss.pos_weight", 6.0))
    grad_clip = float(config.get("train.grad_clip", 1.0))
    early_patience = int(
        config.get("train.early_stopping.patience", 12)
    )
    min_delta = float(
        config.get("train.early_stopping.min_delta", 0.001)
    )
    monitor_threshold = float(
        config.get("eval.monitor_threshold", 0.5)
    )
    history: list[dict[str, Any]] = []
    best_dice = -1.0
    best_epoch = 0
    stale = 0
    started = time.perf_counter()
    print(
        f"[route-mask] device={device} params={parameter_count / 1e6:.2f}M "
        f"fit={len(fit)} val={len(validation)} test={len(test)} "
        f"crops/epoch={len(train_dataset)}",
        flush=True,
    )

    for epoch in range(1, epochs + 1):
        model.train()
        train_dataset.set_epoch(epoch)
        optimizer.zero_grad(set_to_none=True)
        loss_sum = 0.0
        for batch in train_loader:
            images = batch["image"].to(device, non_blocking=True)
            masks = batch["mask"].to(device, non_blocking=True)
            with torch.amp.autocast(
                "cuda",
                enabled=use_amp,
                dtype=torch.float16,
            ):
                logits = model(images)
                loss, _bce, _dice = _binary_loss(
                    logits,
                    masks,
                    bce_weight=bce_weight,
                    dice_weight=dice_weight,
                    pos_weight=pos_weight,
                )
            scaler.scale(loss).backward()
            if grad_clip > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            loss_sum += float(loss.item()) * images.shape[0]

        validation_result = evaluate_records(
            validation,
            model,
            config,
            device,
            threshold=monitor_threshold,
        )
        validation_aggregate = validation_result["aggregate"]
        val_dice = float(validation_aggregate["dice"])
        scheduler.step(val_dice)
        row = {
            "epoch": epoch,
            "train_loss": loss_sum / max(1, len(train_dataset)),
            "val_dice": val_dice,
            "val_iou": float(validation_aggregate["iou"]),
            "val_boundary_f1": float(
                validation_aggregate["boundary_f1"]
            ),
            "lr_encoder": float(optimizer.param_groups[0]["lr"]),
            "lr_decoder": float(optimizer.param_groups[1]["lr"]),
            "elapsed_s": time.perf_counter() - started,
        }
        history.append(row)
        _write_json(output_dir / "history.json", history)
        if val_dice > best_dice + min_delta:
            best_dice = val_dice
            best_epoch = epoch
            stale = 0
            model.save(
                output_dir / "best.pt",
                epoch=epoch,
                model_config=model_config.as_dict(),
                train_config=dict(config),
                validation=validation_aggregate,
            )
            _write_json(
                output_dir / "best_validation.json",
                {"epoch": epoch, "aggregate": validation_aggregate},
            )
        else:
            stale += 1
        print(
            f"[route-mask] epoch {epoch:03d}/{epochs} "
            f"loss={row['train_loss']:.4f} val_dice={val_dice:.4f} "
            f"val_iou={row['val_iou']:.4f} best={best_dice:.4f}@{best_epoch}",
            flush=True,
        )
        if stale >= early_patience:
            print(
                f"[route-mask] 早停：验证 Dice 连续 {stale} 轮无提升",
                flush=True,
            )
            break

    best_model = load_unet(output_dir / "best.pt", map_location=device).to(
        device
    )
    thresholds = [
        float(value)
        for value in config.get("eval.threshold_grid", [0.5])
    ]
    threshold_trials: list[dict[str, Any]] = []
    selected_threshold = thresholds[0]
    selected_score: tuple[float, float] | None = None
    selected_validation: dict[str, Any] = {}
    for threshold in thresholds:
        result = evaluate_records(
            validation,
            best_model,
            config,
            device,
            threshold=threshold,
        )
        result.pop("_predictions")
        aggregate = result["aggregate"]
        threshold_trials.append(
            {"threshold": threshold, "aggregate": aggregate}
        )
        score = (float(aggregate["dice"]), float(aggregate["iou"]))
        if selected_score is None or score > selected_score:
            selected_score = score
            selected_threshold = threshold
            selected_validation = result
    _write_json(
        output_dir / "validation_threshold_selection.json",
        {
            "selected_threshold": selected_threshold,
            "selected": selected_validation,
            "trials": threshold_trials,
        },
    )

    test_result = evaluate_records(
        test,
        best_model,
        config,
        device,
        threshold=selected_threshold,
    )
    test_predictions = test_result.pop("_predictions")
    _save_overlays(test_predictions, output_dir)
    summary = {
        "experiment": "route_mask_unet512_random80",
        "source": "synthetic",
        "acceptance_eligible": False,
        "device": str(device),
        "parameters_m": parameter_count / 1e6,
        "split": {
            "dataset_images": len(records),
            "train_pool_images": len(prepared["train_pool"]),
            "fit_images": len(fit),
            "validation_images": len(validation),
            "test_images": len(test),
            "seed": int(config.get("split.seed", 20261220)),
        },
        "training": {
            "epochs_run": len(history),
            "best_epoch": best_epoch,
            "best_validation_dice": best_dice,
            "selected_threshold": selected_threshold,
            "early_stopped": len(history) < epochs,
        },
        "validation": selected_validation,
        "test": test_result,
        "artifacts": {
            "checkpoint": str(output_dir / "best.pt"),
            "history": str(output_dir / "history.json"),
            "split": str(output_dir / "split.json"),
        },
    }
    _write_json(output_dir / "metrics.json", summary)
    return summary
