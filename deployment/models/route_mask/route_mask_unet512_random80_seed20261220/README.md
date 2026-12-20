# 自生成总体胶路胶条掩膜模型

本模型使用仓库生成的 360 张总体胶路局部图训练，负责输出胶条像素概率掩膜，
不负责模板匹配或缺陷 OK/NG 判定。模型权重和训练检查点按用户明确要求纳入
Git，保存在：

```text
outputs/models/route_mask/route_mask_unet512_random80_seed20261220/
├── best.pt
├── metrics.json
├── split.json
└── onnx/
    ├── mask.onnx
    └── mask-model.json
```

## 数据与划分

- 3 条不同总体路线，每条 120 张，共 360 张；
- 每条路线包含 48 张正常、断胶/过宽/过窄/弯曲各 18 张；
- 288 张训练池 / 72 张测试集，符合 80/20；
- 从 80% 训练池再固定切出 29 张验证集，最终拟合 259 张；
- 验证集只用于早停和阈值选择，72 张测试集只评估最终冻结模型。

完整数据均为 `source=synthetic`、`acceptance_eligible=false`，不能替代真实
相机图像和产线验收指标。

## 推理

BF2 RPN 只针对 BF2 实拍胶条定位，因此本模型不沿用 RPN。模型对 1440×1080
图像执行 512×512 滑窗，步距 384，重叠概率使用边缘加权平均后拼接；默认
推荐阈值由验证集选择为 0.70。

`mask-model.json` 中的 `inference_mode=sliding_window` 会被 Windows 前端和
Python 单帧入口读取，自动选择整图滑窗推理。BF2 预设继续使用原 RPN 模型，
两个预设不会混用模型和推理方式。

## 合成测试结果

| 指标 | 72 张冻结测试集 |
|---|---:|
| Dice | 0.9995 |
| IoU | 0.9990 |
| Precision | 0.9996 |
| Recall | 0.9994 |
| Boundary F1 | 0.9995 |

这些高值只说明模型拟合了同一生成器产生的合成图像分布。真实相机、不同
背景、反光和产线胶条外观必须重新采集数据训练并验收。

重新训练：

```powershell
.\.venv\Scripts\python.exe scripts\generate_route_mask_dataset_360.py
.\.venv\Scripts\python.exe scripts\train_route_mask.py
.\.venv\Scripts\python.exe scripts\export_route_mask_onnx.py `
  --checkpoint outputs\models\route_mask\route_mask_unet512_random80_seed20261220\best.pt `
  --out outputs\models\route_mask\route_mask_unet512_random80_seed20261220\onnx\mask.onnx `
  --threshold 0.70
```

完整文件大小和 SHA-256 见 [manifest.json](manifest.json)。
