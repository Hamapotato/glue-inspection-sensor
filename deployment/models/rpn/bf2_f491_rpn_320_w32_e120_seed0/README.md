# BF2-F491 RPN 胶条定位模型

本目录记录已训练 RPN 权重的大小、SHA-256、输入输出和用途。四个权重按用户
明确要求纳入 Git，保存在：

```text
outputs/models/rpn/bf2_f491_rpn_320_w32_e120_seed0/
├─ onnx/
│  ├─ anchors.json
│  ├─ rpn.onnx
│  └─ rpn-static.onnx
└─ rknn/
   ├─ rpn-fp16.rknn
   └─ rpn-int8.rknn
```

模型输入为 `[N,1,320,320]` Mono 灰度图，输出 `cls[N,3600]` 和
`reg[N,3600,4]`，经 Sigmoid、anchor 解码与 CIoU-NMS 后得到胶条候选框。
该模型是 RoI 定位模型，**不输出像素级胶条掩膜**。

Windows WPF/Python 识别前端加载 `onnx/rpn.onnx`。`rknn/rpn-fp16.rknn` 是
RK3588 板端推荐权重；`rpn-static.onnx` 用于静态输入 ONNX/ RKNN 转换与对拍。
RKNN 文件不能被当前 Windows 前端直接加载。

本轮收到的文件不包含 `best.pt`；训练产物只取回了 ONNX 与 RKNN 权重。
四个迁移原件已在 SHA-256 核对一致后移入 Windows 回收站，原迁移路径不再
保留这些文件。
完整大小与哈希见 [manifest.json](manifest.json)。
