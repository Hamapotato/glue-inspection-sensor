"""轻量胶条二值分割网络（MobileNetV3-Small + U-Net 解码器）。"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass
class UNetConfig:
    """MobileNetV3SmallUNet 结构参数。"""

    architecture: str = "mobilenet_v3_small_unet"
    in_channels: int = 1
    out_channels: int = 1
    pretrained: bool = True
    dropout: float = 0.1

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def _conv_bn_relu(in_channels: int, out_channels: int) -> Any:
    import torch.nn as nn

    return nn.Sequential(
        nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=3,
            padding=1,
            bias=False,
        ),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
    )


def _decoder_block(
    in_channels: int,
    out_channels: int,
    dropout: float = 0.0,
) -> Any:
    import torch.nn as nn

    layers: list[nn.Module] = [
        nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=3,
            padding=1,
            bias=False,
        ),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
        nn.Conv2d(
            out_channels,
            out_channels,
            kernel_size=3,
            padding=1,
            bias=False,
        ),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
    ]
    if dropout > 0:
        layers.append(nn.Dropout2d(dropout))
    return nn.Sequential(*layers)


class MobileNetV3SmallUNet:
    """返回一个单通道输入、单通道 logits 输出的 MobileNetV3-Small U-Net。"""

    def __new__(cls, cfg: UNetConfig | None = None, **overrides: Any) -> Any:
        if cfg is None:
            cfg = UNetConfig(**overrides)
        elif overrides:
            values = cfg.as_dict()
            values.update(overrides)
            cfg = UNetConfig(**values)
        return _build_model(cfg)


def _build_model(cfg: UNetConfig) -> Any:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    try:
        import torchvision
        from torchvision.models import MobileNet_V3_Small_Weights
    except Exception as exc:  # pragma: no cover - 环境相关
        raise RuntimeError(f"torchvision 不可用：{exc}") from exc

    if cfg.architecture != "mobilenet_v3_small_unet":
        raise ValueError(f"不支持的架构：{cfg.architecture}")
    if cfg.in_channels != 1 or cfg.out_channels != 1:
        raise ValueError("当前掩膜网络只支持单通道灰度输入和二值输出")

    class _MobileNetV3SmallUNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            weights = (
                MobileNet_V3_Small_Weights.DEFAULT
                if cfg.pretrained
                else None
            )
            backbone = torchvision.models.mobilenet_v3_small(weights=weights)
            features = backbone.features
            first = features[0][0]
            gray_conv = nn.Conv2d(
                1,
                first.out_channels,
                kernel_size=first.kernel_size,
                stride=first.stride,
                padding=first.padding,
                bias=False,
            )
            if weights is not None:
                with torch.no_grad():
                    gray_conv.weight.copy_(
                        first.weight.mean(dim=1, keepdim=True)
                    )
            features[0][0] = gray_conv

            self.encoder_s2 = features[0:1]
            self.encoder_s4 = features[1:2]
            self.encoder_s8 = features[2:4]
            self.encoder_s16 = features[4:9]
            self.bottleneck = features[9:13]
            self.drop = (
                nn.Dropout2d(cfg.dropout)
                if cfg.dropout > 0
                else nn.Identity()
            )
            self.dec16 = _decoder_block(576 + 48, 128, cfg.dropout)
            self.dec8 = _decoder_block(128 + 24, 96)
            self.dec4 = _decoder_block(96 + 16, 64)
            self.dec2 = _decoder_block(64 + 16, 32)
            self.head = nn.Sequential(
                nn.Conv2d(32, 24, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(24),
                nn.ReLU(inplace=True),
                nn.Conv2d(24, 1, kernel_size=1),
            )

        @staticmethod
        def _merge_up(
            x: torch.Tensor,
            skip: torch.Tensor,
            block: nn.Module,
        ) -> torch.Tensor:
            x = F.interpolate(
                x,
                size=skip.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )
            return block(torch.cat([x, skip], dim=1))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            s2 = self.encoder_s2(x)
            s4 = self.encoder_s4(s2)
            s8 = self.encoder_s8(s4)
            s16 = self.encoder_s16(s8)
            bottleneck = self.drop(self.bottleneck(s16))
            d16 = self._merge_up(bottleneck, s16, self.dec16)
            d8 = self._merge_up(d16, s8, self.dec8)
            d4 = self._merge_up(d8, s4, self.dec4)
            d2 = self._merge_up(d4, s2, self.dec2)
            d1 = F.interpolate(
                d2,
                size=x.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )
            return self.head(d1)

        def save(self, path: str | Path, **extra: Any) -> None:
            payload = {
                "architecture": cfg.architecture,
                "config": cfg.as_dict(),
                "state_dict": self.state_dict(),
                **extra,
            }
            Path(path).parent.mkdir(parents=True, exist_ok=True)
            torch.save(payload, path)

    return _MobileNetV3SmallUNet().to(dtype=torch.float32)


def load_unet(
    path: str | Path,
    map_location: str | Any = "cpu",
) -> Any:
    """从训练 checkpoint 恢复模型。"""

    import torch

    payload = torch.load(path, map_location=map_location, weights_only=False)
    config_data = payload.get("config") or payload.get("model_config") or {}
    cfg = UNetConfig(**config_data)
    cfg.pretrained = False
    model = _build_model(cfg)
    model.load_state_dict(payload["state_dict"])
    model.eval()
    return model
