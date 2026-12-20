# 本地模型资产索引

本目录登记从训练或迁移目录整理出的模型资产。模型说明和 manifest 用于追溯
来源、规范名称、哈希、输入输出和实际用途；实际权重保留在
`outputs/models/` 的原相对位置，并按用户明确要求直接纳入 Git，确保克隆仓库
后前端默认路径可以直接加载。除此之外的 `outputs/` 生成结果继续忽略。

| 模型 | 用途 | 输出 | 资产说明 |
|---|---|---|---|
| `bf2_f491_rpn_320_w32_e120_seed0` | 胶条 RoI 预处理 | bounding boxes | [RPN 定位模型](rpn/bf2_f491_rpn_320_w32_e120_seed0/README.md) |
| `bf2_f491_mask_unet_roi512_random80_seed20261220` | 当前前端默认胶条像素分割 | 512×512 掩膜概率图 | [像素分割模型](mask/bf2_f491_mask_unet_roi512_random80_seed20261220/README.md) |
| `route_mask_unet512_random80_seed20261220` | 自生成总体胶路样本专用胶条像素分割 | 512×512 掩膜概率图，整图滑窗拼接 | [总体胶路掩膜模型](route_mask/route_mask_unet512_random80_seed20261220/README.md) |

`rpn(1).onnx`、`rpn-static(1).onnx`、`rpn-fp16(1).rknn` 和
`rpn-int8(1).rknn` 是同一 RPN 定位模型的不同导出变体，不输出像素掩膜。
用户本轮新训练的掩膜模型是
`bf2_f491_mask_unet_roi512_random80_seed20261220/onnx/mask.onnx`。
`route_mask_unet512_random80_seed20261220/onnx/mask.onnx` 是使用本仓库生成的
360 张总体胶路合成图训练的专用掩膜模型；只用于合成数据识别链路，不能作为
真实产线验收模型。
