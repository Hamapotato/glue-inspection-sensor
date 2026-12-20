# 自生成总体胶路掩膜模型训练与验证

> 日期：2026-12-20
> 来源：`synthetic`，`acceptance_eligible=false`
> 结论：合成数据分割结果已形成闭环；不能替代真实相机与产线验收

## 1. 目标与边界

本实验为自生成总体胶路图片训练专用胶条像素分割模型，输入 Mono8 局部图，
输出与输入同尺寸的胶条掩膜。模型只回答“哪些像素属于胶条”，不加载总体
模板、不做百分比匹配、不做断胶/宽窄/弯曲缺陷 OK/NG 判定。

训练数据由同一个合成生成器产生，因此测试指标只能证明生成器、模型和推理
链路在相同数据分布内自洽，不能作为真实精度或泛化能力结论。

## 2. 数据集

生成入口：

```powershell
.\.venv\Scripts\python.exe scripts\generate_route_mask_dataset_360.py
```

数据位于被忽略的 `outputs/synthetic/glue-route-mask-360-v1/`：

| 项目 | 数量 |
|---|---:|
| 总体胶路工程 | 3 |
| 每个工程样本 | 120 |
| 总图像 | 360 |
| 正常 | 144 |
| 断胶/过宽/过窄/弯曲 | 各 54 |
| 图像尺寸 | 1440×1080 Mono8 |

每条工程均输出 `frames/`、`masks/glue/`、`labels/` 和 `manifest.csv`；
根目录清单汇总全部 360 张图像。每条工程的正常与缺陷样本按固定循环交错，
覆盖约 6%～94% 的弧长位置。

## 3. 80/20 划分与调参纪律

划分 seed 为 `20261220`，按 `路线 + 场景` 分层：

| 集合 | 数量 | 用途 |
|---|---:|---|
| 训练池 | 288 | 由 80% 图像组成 |
| 其中拟合集 | 259 | 反向传播 |
| 其中验证集 | 29 | 早停、模型选择和阈值选择 |
| 冻结测试集 | 72 | 最终模型冻结后只评估一次 |

最终拟合集 259 张 + 验证集 29 张 = 288 张训练池，测试集严格为其余 72 张。
没有使用 72 张测试集反复调参或挑选轮次。

## 4. 模型和训练

模型为 MobileNetV3-Small U-Net，约 2.15M 参数，单通道输入/输出。直接整张
1440×1080 缩到 512×512 会降低细胶条边缘精度，因此训练与推理采用原尺度
图块：

```text
训练：每图每轮随机 1 个正样本 512×512 图块 + 1 个随机背景图块
推理：512×512 滑窗，步距 384，重叠区域按边缘权重平均后拼接
```

该模型不使用 BF2 RPN：RPN 的 anchor 和训练域来自 BF2 实拍图，不能假定对
自生成胶路有效。`mask-model.json` 写明 `inference_mode=sliding_window`，
当前 Python 入口和 Windows 前端据此自动切换推理方式。

训练配置见
[route-mask-360.yaml](../../configs/experiments/route-mask-360.yaml)。

## 5. 训练结果

实际训练 28 轮后早停，最佳模型位于第 14 轮。验证集阈值搜索选择 `0.70`，
随后冻结模型和阈值，对 72 张测试集评估一次：

| 指标 | 29 张验证集 | 72 张冻结测试集 |
|---|---:|---:|
| Dice | 0.9995 | 0.9995 |
| IoU | 0.9990 | 0.9990 |
| Precision | 0.9996 | 0.9996 |
| Recall | 0.9994 | 0.9994 |
| Boundary F1 | 0.9994 | 0.9995 |

ONNX 与 PyTorch 最大概率绝对差为 `5.10e-4`，低于显式对拍容差 `1e-3`。
单张滑窗整图冒烟约 0.38～0.40 秒；这是本机单次观测，不是冻结性能指标。

## 6. 产物

模型规范说明见
[route_mask_unet512_random80_seed20261220](../../deployment/models/route_mask/route_mask_unet512_random80_seed20261220/README.md)。

模型检查点、ONNX 权重和评估元数据已按用户明确要求纳入 Git，保存在：

```text
outputs/models/route_mask/route_mask_unet512_random80_seed20261220/
├── best.pt
├── history.json
├── split.json
├── validation_threshold_selection.json
├── metrics.json
└── onnx/
    └── mask.onnx
```

前台后台参数页的三个预设分别切换：

| 预设 | 输入 | 模型与推理 |
|---|---|---|
| BF2 | 123 张 BF2 实拍 JPG | BF2 `mask.onnx` + RPN RoI |
| 自生成样本 | 360 张 route frames | route `mask.onnx` + 512 滑窗 |
| 生成测试集 | `route-set-01/occasional` 21 张 | route `mask.onnx` + 512 滑窗 + `route-set-01` 总体模板；模型掩膜继续进入总体胶路检测 |

这些结果仍是合成数据验证；真实相机验收必须先冻结真实测试集再重新训练和
评估，不能把 0.9995 当作真实产线精度。
