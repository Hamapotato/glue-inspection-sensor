# BF2-F491 胶条掩膜识别测试模式

> 日期：2026-12-19
> BF2 预设目标：只测试 BF2 胶条像素识别能力，不加载总体模板，不做路线
> 百分比匹配，不输出缺陷 OK/NG。工作台另有带总体模板的生成测试集检测预设。

## 1. 固定模型与数据

BF2 预设使用的模型：

```text
outputs/models/mask/bf2_f491_mask_unet_roi512_random80_seed20261220/onnx/mask.onnx
```

配套 RoI 定位模型：

```text
outputs/models/rpn/bf2_f491_rpn_320_w32_e120_seed0/onnx/rpn.onnx
```

首次启动回落的 BF2 输入数据：

```text
deployment/visionmaster/glue_bf2f491_inspection_v2/dataset/
bf2-f491-real-v2-20261208/images/*.jpg
```

默认目录存在时，BF2 预设加载 123 张 BF2 原始 JPG；选择数据集根目录时也会
自动进入其 `images` 子目录。点击 BF2 预设会清除之前可能恢复的总体模板，
后续检测请求不携带 `TemplatePath`，因此只进入无模板掩膜识别入口。

## 2. 推理链路

新掩膜模型训练时使用胶条 RoI 裁剪，不是整图直接训练。因此当前推理沿用
训练口径：

```text
BF2 原图
  -> rpn.onnx 定位最多 3 个候选 RoI
  -> 每个 RoI 按 expand_ratio=0.25、min_side=256 裁成正方形
  -> 缩放到 512×512
  -> 灰度值归一化到 [0,1]
  -> mask.onnx 输出 mask_probability
  -> 概率图按裁剪反变换还原到原图坐标
  -> 多个 RoI 概率逐像素取最大值
  -> threshold=0.65 二值化为 0/255
```

无 RPN RoI 时不会改跑整图或改用阈值算法，直接返回全黑掩膜和
`verdict_code=NO_ROI`。

## 3. 代码和前端接线

| 环节 | 实现 |
|---|---|
| ONNX 推理与裁剪还原 | `algo/bf2_mask.py` 的 `Bf2MaskOnnxSegmenter` |
| 单图/相机内存帧入口 | `scripts/inspect_bf2_mask_frame.py` |
| WPF 后端适配 | `PythonRouteInspectionBackend` |
| WPF 默认数据集 | `ViewerOptions.ResolveInitialInputFolder()` |
| 二值掩膜展示 | 右下“胶条识别掩膜” |
| 识别叠加图 | 右上“BF2 识别叠加图” |

`Bf2MaskOnnxSegmenter` 实现现有 `GlueSegmenter.predict` 接口。模型返回
`SegmentationOutput`：

- `mask`：与原图同尺寸的 `0/255` 二值掩膜；
- `score_map`：还原后的原图尺寸概率图；
- `source`：`bf2_mask_unet_roi512_onnx`，无 RoI 时为
  `bf2_mask_unet_roi512_no_roi`。

WPF 每次识别收到：

1. 原始图像；
2. 绿色概率掩膜轮廓与 RPN RoI 的叠加图；
3. 模型二值胶条掩膜图。

文件样本和工控机相机内存帧使用同一入口。相机像素通过标准输入传入，不必在
检测前落盘。

## 4. 配置

关键配置均位于 `configs/default.yaml`：

```yaml
segmentation:
  model_path: outputs/models/mask/bf2_f491_mask_unet_roi512_random80_seed20261220/onnx/mask.onnx
  threshold: 0.65

mask_segmenter:
  input_size: 512
  expand_ratio: 0.25
  min_side: 256

rpn_locator:
  enabled: true
  model_path: outputs/models/rpn/bf2_f491_rpn_320_w32_e120_seed0/onnx/rpn.onnx
  score_threshold: 0.3
  max_rois: 3
```

后台参数页现在编辑 `segmentation.model_path` 对应的 BF2 掩膜模型；RPN 路径
由 `rpn_locator.model_path` 单独维护。旧版后台文件里保存的 `rpn.onnx`、
RPN RKNN 或 VisionMaster `.bin` 路径会被识别为旧模型并忽略，避免覆盖当前
BF2 `mask.onnx`；其他已保存参数仍继续应用。

后台参数页顶部提供三个即时预设：

| 按钮 | 输入目录 | 模型与显示 |
|---|---|---|
| 一键切换到 BF2 | BF2-F491 实拍数据 `images`，123 张 JPG | BF2 `mask.onnx`，RPN RoI 裁剪 |
| 一键切换到自生成样本 | `outputs/synthetic/glue-route-mask-360-v1`，三套路线共 360 张 `frames` 原图 | route `mask.onnx`，512×512 整图滑窗 |
| 一键切换到生成测试集 | `outputs/synthetic/glue-route-sample-sets-v2/route-set-01/occasional`，21 张 `frames` | 自动选择 `route-set-01/template/route_reference.png` 和 route `mask.onnx`，用模型二值掩膜继续执行总体胶路检测 |

自生成样本聚合只接受明确路线目录下的 `frames`，不扫描 `masks/glue`、
`overlays` 或模板图。三个按钮都会立即保存对应模型路径和输入文件夹，不需要
再点击“保存并应用”。前两个预设不携带模板，只做像素识别；生成测试集预设
携带总体模板，因此后端改走 `inspect_route_frame.py`，模型输出掩膜经过阈值
二值化后进入理论卡尺、边缘对和缺陷判定。模型旁 `mask-model.json` 的
`inference_mode` 决定入口使用 BF2 RPN 裁剪还是 route 整图滑窗，不能把两种
预处理方式混用。

## 5. 结果和边界

识别完成后固定返回：

```text
verdict      = UNKNOWN
verdict_code = MASK_SEGMENTATION_ONLY
```

无 RPN RoI 时为：

```text
verdict      = UNKNOWN
verdict_code = NO_ROI
```

`UNKNOWN` 表示当前模式不产生质量判定，不表示模型报错。结果会记录：

- 模型加载状态 `bf2_mask_onnx_loaded`；
- RPN RoI 数量、坐标和置信度；
- 掩膜前景像素数与前景比例；
- 二值化阈值；
- RPN 耗时和掩膜整链路耗时；
- `acceptance_eligible=false`。

该模式明确不包含：

- 总体模板选择和路线 ID 校验；
- 拍摄位置百分比投影；
- 模板轨迹匹配、位姿修正和动态卡尺；
- 断胶、宽窄、弯曲等缺陷判定；
- 真实相机标定和毫米尺寸验收。

## 6. 本地验证

2026-12-19 本机验证：

- Python 主线测试 78 项全部通过；
- WPF Release 构建 0 警告、0 错误，界面和协议 smoke test 通过；
- 使用 BF2 数据 `07_07_26-Inspect1.jpg` 实跑：
  - 加载 `rpn.onnx` 和 `mask.onnx`；
  - RPN 返回 3 个 RoI；
  - 输出原图尺寸二值掩膜和叠加图；
  - 观测到前景 3,767 px、前景比例约 0.287%、总耗时约 109 ms。

上述单图数字只证明本机模型和执行链路能够闭合，不是固定测试集指标，也不是
产线节拍验收。正式评估仍需冻结真实测试集并记录分割精度、漏检、误检和耗时
分布。

## 7. 手动复现

```powershell
py -3 scripts\inspect_bf2_mask_frame.py `
  --image deployment\visionmaster\glue_bf2f491_inspection_v2\dataset\bf2-f491-real-v2-20261208\images\07_07_26-Inspect1.jpg `
  --out outputs\bf2-mask-smoke
```

然后启动 WPF 工作台：

```powershell
.\start-viewer.cmd
```
