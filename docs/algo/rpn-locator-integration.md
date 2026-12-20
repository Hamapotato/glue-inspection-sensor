# BF2-F491 RPN 胶条 RoI 定位接入

> 日期：2026-12-19
> 模型：`bf2_f491_rpn_320_w32_e120_seed0`
> 定位：识别前端的胶条 RoI 定位器，不是像素级分割模型

## 1. 模型边界

本轮接入的 BF2-F491 RPN 输入为 `[N,1,320,320]` Mono 灰度图，输出：

```text
cls [N,3600]
reg [N,3600,4]
  -> Sigmoid
  -> 9 个 K-means anchor 解码
  -> 分数与最小尺寸过滤
  -> CIoU-NMS
  -> 原图像素坐标中的胶条候选框
```

它输出候选 RoI 框和置信度，**不输出胶条像素掩膜**。RPN 定位框仍不能直接
当作掩膜。2026-12-19 后续已接入独立 `mask.onnx`：当前默认链路由 RPN 提供
RoI 裁剪，再由 BF2 掩膜模型输出同尺寸二值掩膜；当前模式仍只测试识别，
不判断缺陷 OK/NG。

## 2. 仓库资产与平台

RPN 的 ONNX/RKNN 权重已按用户明确要求纳入 Git，保存在：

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

大小、来源文件名和 SHA-256 记录在：

- `deployment/models/rpn/bf2_f491_rpn_320_w32_e120_seed0/manifest.json`
- `deployment/models/rpn/bf2_f491_rpn_320_w32_e120_seed0/README.md`

Windows 识别前端默认加载 `onnx/rpn.onnx`。`rpn-static.onnx` 用于固定
`[1,1,320,320]` 输入的 RKNN 转换与对拍。`rknn/rpn-fp16.rknn` 是 RK3588
推荐板端权重；当前 Windows Python 进程不能加载 `.rknn`，后台页选择该格式会
明确拒绝并提示改用对应 `.onnx`。

本轮收到的四个权重文件不包含训练权重 `best.pt`。

## 3. 识别前端链路

### 3.1 文件夹样本

`scripts/inspect_route_frame.py` 在原有真值掩膜边缘对检测之外运行 RPN：

```text
输入图像
  -> BF2-F491 RPN
  -> 胶条 RoI 与置信度
  -> 原路由真值掩膜
  -> 卡尺、边缘对和缺陷判定
```

RPN RoI 以黄色矩形叠加到处理图，结果 JSON 写入：

```json
{
  "model_role": "glue_strip_roi_locator",
  "model_loading_status": "rpn_onnx_loaded",
  "rpn_locator": {
    "roi_count": 1,
    "rois": [
      {"x1": 828.0, "y1": 429.0, "x2": 1244.8, "y2": 892.2, "score": 0.959}
    ]
  },
  "segmentation_source": "dataset_truth_mask",
  "diagnostics": "RPN ONNX 已加载 · RoI 1 个 · 最高置信度 0.959 · 像素掩膜=dataset_truth_mask"
}
```

精确边缘仍来自生成数据集的 `dataset_truth_mask`，结果中的
`degradations` 会明确说明 RPN 只提供 RoI，不替代像素掩膜。

### 3.2 相机内存帧

WPF 调用 `scripts/inspect_rpn_frame.py`，通过标准输入传递 Mono8/RGB24 原始
像素，不在检测前写入输入图片。该入口执行 RPN 并把定位框送入前端，但当前
没有可用于实拍帧的边缘量测掩膜，因此固定返回：

```text
verdict      = UNKNOWN
verdict_code = RPN_ROI_ONLY（未定位时为 NO_ROI）
```

输出仍包含原图的 RPN 叠加框和可选总体胶路图。该状态只证明模型已完成胶条
RoI 定位，不表示整帧缺陷检测已完成。

## 4. 后台参数

独立后台参数页新增“RPN 胶条定位”组，默认值来自 `configs/default.yaml`：

| 参数 | 当前默认 | 作用 |
|---|---:|---|
| `rpn_locator.score_threshold` | 0.5 | RoI 置信度阈值 |
| `rpn_locator.min_size_px` | 8 px | 最小候选框边长 |
| `rpn_locator.pre_nms_top_k` | 3000 | NMS 前候选数上限 |
| `rpn_locator.max_rois` | 1 | 最终返回 RoI 上限 |
| `rpn_locator.nms_iou_threshold` | 0.5 | CIoU-NMS 抑制阈值 |

模型输入尺寸、stride 和 9 个 anchor 固定保存在配置中，后台页不开放修改，
避免生成与训练权重不匹配的后处理参数。当前生产配置用独立
`rpn_locator.model_path` 指定本 RPN；后台文件中的 `model_path` 已改为编辑
`segmentation.model_path` 对应的 BF2 掩膜模型，不能两者混用。

## 5. 当前验证

- 四个本地文件的字节数和 SHA-256 与迁移清单一致；
- 动态 `rpn.onnx` 与静态 `rpn-static.onnx` 在同一张 BF2-F491 实拍图上输出
  相同 RoI 与置信度，作为本机往返解码自洽检查；
- 一次实拍快速验证定位到 1 个 RoI，置信度约 `0.9084`，CPU ONNX Runtime
  定位耗时约 3～4 ms；该观测不是数据集精度指标或产线节拍验收；
- 文件夹样本链路已实际加载 ONNX、绘制 RoI，并继续由真值掩膜完成合成样本
  边缘对判定；
- 后续 BF2 掩膜入口已用 BF2 数据实跑 RPN + `mask.onnx`，返回
  `UNKNOWN / MASK_SEGMENTATION_ONLY`，没有伪造 OK/NG。

像素掩膜模型已具备并进入识别测试链路；缺陷判定、真实冻结测试集和产线验收
仍未完成，不能把当前 UNKNOWN 识别模式表述为完整 OK/NG 检测。
