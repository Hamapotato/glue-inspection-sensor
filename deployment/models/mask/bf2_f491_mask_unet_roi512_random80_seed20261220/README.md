# BF2-F491 胶条像素分割模型

本目录登记 BF2 胶条像素分割模型的规范名称、用途、输入输出、仓库位置和文件
哈希。实际模型权重按用户明确要求纳入 Git，保存在：

```text
outputs/models/mask/bf2_f491_mask_unet_roi512_random80_seed20261220/
└─ onnx/
   ├─ mask.onnx
   └─ mask-model.json
```

## 模型职责

该模型是 BF2 胶条的像素级分割模型，输出与输入同尺寸的胶条掩膜概率图。
它负责回答“哪个像素属于胶条”，不直接判断断胶、过宽、过窄或弯曲；这些
缺陷仍由后续二值化、旋转扫描矩形和边缘对量测得到。

模型信息：

| 项目 | 值 |
|---|---|
| 规范模型名 | `bf2_f491_mask_unet_roi512_random80_seed20261220` |
| 架构 | `mobilenet_v3_small_unet` |
| 训练配置 | `feat/host-app:configs/experiments/bf2-f491-mask-unet.yaml` |
| 输入 | `image [1,1,512,512] float32`，Mono 灰度，NCHW，范围 `[0,1]` |
| 输出 | `mask_probability [1,1,512,512] float32`，范围 `[0,1]` |
| 推荐阈值 | `0.65` |
| ONNX checkpoint epoch | `73` |

候选掩膜按导出元数据推荐值 `0.65` 二值化。该阈值只是模型导出时记录的默认
值，接入检测链路后仍需在冻结的真实数据上确认。

## 当前接入边界

Windows 前端已将 `configs/default.yaml` 的默认
`segmentation.model_path` 切换到本模型。当前无模板识别链路先由
`rpn_locator.model_path` 定位胶条 RoI，再按训练口径裁剪为 512×512 并运行
`mask.onnx`，最后把概率图还原到原图并二值化。界面默认加载 BF2 原始 JPG
数据集，只测试像素识别能力，不加载模板、不输出缺陷 OK/NG。

零输入前向仅确认模型可以由 ONNX Runtime 加载并核对输入输出形状；真实 BF2
图片快速运行确认裁剪、推理、还原和二值图闭链，但这些都不构成精度、误报率、
漏报率、耗时或产线节拍指标。`mask-model.json` 中
由导出过程记录的 ONNX/checkpoint 数值差也不是验收指标。

## 与四个 RPN 文件的关系

此前整理的 `rpn.onnx`、`rpn-static.onnx`、`rpn-fp16.rknn` 和
`rpn-int8.rknn` 是同一个 RPN RoI 定位模型的不同导出形式，输出 `cls` 和
`reg`，用于定位胶条候选框，不输出像素掩膜。本目录的 `mask.onnx` 才是本轮
新增的 BF2 胶条像素分割模型。

## 文件追溯

源目录中的 `mask.onnx` 和 `mask-model.json` 已在字节数及 SHA-256 核对一致后
剪切到仓库本地模型目录，原位置不再保留这两个文件。训练目录中的
`best.pt`、指标文件和叠加图不在本次“只整理 onnx 目录”的范围内，未移动
或删除。

完整文件大小、哈希和来源名称见 [manifest.json](manifest.json)。
