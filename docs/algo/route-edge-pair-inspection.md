# 自研总体胶路边缘对检测实现与使用

> 日期：2026-12-20
> 分支：`feat/route-edge-pair-inspection`
> 状态：R1～R2 已实现，R3 基础判定合成闭环通过；标准边缘对配方持久化、
> 真实模型、真实相机和产线验收未完成

## 1. 实现目标

本实现脱离 VisionMaster 运行时，用总体标准胶路直接生成理论卡尺：

```text
标准路线 P(s)
  + 名义相机变换
  -> 理论卡尺
  -> 当前掩膜上的左右边缘对
  -> 受限二维刚体残余位姿
  -> 逐卡尺宽度、位置和缺失状态
  -> 宽度、断胶、局部弯曲和阶梯候选
```

卡尺位置来自标准胶路，不来自当前帧实际胶条骨架。

## 2. 代码模块

| 模块 | 作用 |
|---|---|
| `algo/route_dataset.py` | 生成总体胶路、局部拍摄图、真值掩膜、标签和 manifest |
| `algo/route_sample_sets.py` | 编排三套总体模板和每套三档局部数据集 |
| `algo/route_model.py` | 加载标准胶路、生成理论卡尺、执行刚体变换 |
| `algo/edge_pair.py` | 亚像素剖面采样、边缘对、连续性、位姿和缺陷判定 |
| `algo/route_pipeline.py` | 通过 `GlueSegmenter` 注入分割结果并执行单帧流水线 |
| `algo/route_visualize.py` | 以处理后二值掩膜为底图绘制卡尺、左右边缘、中点和缺陷区间 |
| `algo/backend_settings.py` | 定义后台参数中文名称、输入约束，校验并合并后台 JSON 覆盖 |

## 3. 生成数据

```powershell
py -3 scripts/generate_route_local_dataset.py `
  --out outputs/synthetic/glue-route-local-v1
```

默认输出：

- 一条 3600 x 1800 总体参考图和真值掩膜；
- 30 张 1440 x 1080 局部 Mono8 图像；
- 正常、断胶、过宽、过窄、局部弯曲各 6 张；
- 每张图对应的二值胶条掩膜、叠加图、JSON 标签和相机变换；
- 总体路线 `route.json`、`manifest.csv` 和 `dataset.json`。

命名示例：

```text
grl_0000_route-a_s000p3000_normal_000.png
grl_0006_route-a_s000p3000_break_000.png
grl_0012_route-a_s000p3000_wide_000.png
grl_0018_route-a_s000p3000_narrow_000.png
grl_0024_route-a_s000p3000_bend_000.png
```

所有生成结果都标记：

```text
source=synthetic
acceptance_eligible=false
model_validation_status=not_run
```

三套模板、三档样本的生成入口：

```powershell
py -3 scripts/generate_route_sample_sets.py `
  --out outputs/synthetic/glue-route-sample-sets-v2
```

每套工程包含 `template/` 和 `clean/occasional/severe`；每档 21 张，共
189 张。工作台先选择模板图，再选择同一 `route_id` 的样本文件夹。完整目录、
参数和验证见
[总体胶路三套三档合成样本集](route-sample-sets.md)。

## 4. 算法处理

### 4.1 理论卡尺

`RouteTemplate` 从 `route.json` 读取 `s`、中心、切线、法向和标准宽度。
`build_route_calipers` 只保留名义投影后落在图像内部的连续理论路径，按配置
步距生成卡尺。

### 4.2 边缘对搜索

`measure_edge_pairs` 在每个卡尺法向上：

1. 双线性采样胶条掩膜；
2. 提取完整前景段的入口和出口；
3. 在采样点间插值得到亚像素边缘；
4. 按宽度候选范围和连续性代价选择最合理边缘对；
5. 输出左右边缘、中点、宽度、宽度比和有符号位置偏移。

### 4.3 受限位姿修正

粗搜索后在名义卡尺中心和实际中点之间拟合二维刚体变换：

- 只允许 `dx / dy / dtheta`；
- 平移和角度必须落在配置机械范围内；
- 快速路径使用稳健迭代最小二乘；
- 离群点较多时使用确定抽样的两点刚体假设；
- 局部弯曲和断胶离群点不参与最终位姿；
- 内点率、残差、变换和失败原因均保留在结果中。

当前基准来自胶条掩膜自身，所以结果只能声明 `local_shape_residual`。
`absolute_route_deviation_px` 明确输出为空，并写入降级说明。

### 4.4 判定

当前已实现：

- `TOO_WIDE`：连续卡尺宽度比超过上限；
- `TOO_NARROW`：连续卡尺宽度比低于下限；
- `BROKEN`：连续卡尺找不到完整边缘对；
- `BENT`：位姿修正后局部中点偏移连续超限；
- `STEP`：相邻卡尺位置出现超限跳变，第一版尚未做专项冻结验证。

系统状态与质量状态分开：

```text
OK / NG
INVALID_LOCATION
INVALID_MEASUREMENT
```

定位或测量无效不会默认 OK。

### 4.5 后台参数覆盖

工作台主页面只保留“后台参数”入口，点击后整页切换到独立参数页。该页集中管理
模型路径、受限刚体位姿修正开关、RPN RoI 参数和四组边缘对参数：

- RPN 胶条定位（置信度、最小边长、候选数、最大输出和 CIoU-NMS）；
- 卡尺与边缘对搜索；
- 受限刚体位姿修正；
- 边缘对候选代价；
- 缺陷判定与 NG 阈值。

字段定义由 `scripts/backend_settings.py --schema` 从 `configs/default.yaml`
动态读取，WPF 不另存业务默认值。模型路径默认指向仓库内胶条像素分割
`mask.onnx`，RPN 路径由独立配置键保存；上次保存的非空路径优先，未重新选择
模型时保存其他参数会保留上次使用的路径。用户未修改其他字段时保持配置初始
值；保存后写入当前用户的
`%LOCALAPPDATA%\GlueInspect\backend-settings.json`。

带总体模板的每次检测通过 `scripts/inspect_route_frame.py --settings-json`
传入该文件。Python 后端会重新检查字段、数值范围和宽度上下限关系，再合并到
默认配置，并加载配置中的掩膜 ONNX。route 模型执行 512×512 整图滑窗，
以模型推荐阈值 0.70 将概率图二值化后送入边缘对量测；脚本不读取
`masks/glue` 真值掩膜，`labels` 只提供 `nominal_camera_transform` 等卡尺
初始布置元数据。检测结果记录实际 `route_inspection` 参数、模型路径、
`route_mask_onnx_loaded` 和模型掩膜来源。离线基准脚本仍可显式注入真值掩膜，
但该口径只用于验证分割之后的量测算法，不属于工作台检测链路。

## 5. 合成评测

```powershell
py -3 scripts/evaluate_route_local_dataset.py `
  --dataset outputs/synthetic/glue-route-local-v1 `
  --out outputs/route-inspection/glue-route-local-v1-eval
```

脚本把数据集真值掩膜注入 `MaskSegmenter`，因此只验证真值分割之后的算法。
当前默认运行结果：

```text
normal: 6/6 OK
break:  6/6 BROKEN
wide:   6/6 TOO_WIDE
narrow: 6/6 TOO_NARROW
bend:   6/6 BENT
```

评测输出目录包含：

- `results.json`：逐帧完整结果；
- `summary.json`：按合成场景汇总；
- `overlays/`：以实际送入检测器的后处理二值掩膜为底图（背景 `0`、胶条
  `255`），其上叠加卡尺、边缘点、中心点和异常区间；不再把半透明掩膜盖到
  原始灰度图上。

这些数字只是合成流程验证，不能写成真实分割、真实相机或产线验收指标。

三套三档 v2 数据在同一真值掩膜口径下另得到：

```text
主类别匹配：189 / 189
clean：63 / 63 OK
occasional：63 / 63 匹配
severe：63 / 63 匹配
```

该结果同样只用于验证样本设计与边缘对判定是否自洽。

## 6. 模型状态

生成图像沿用现有合成胶条灰度域，输出 Mono8 PNG 和 `background/glue`
真值掩膜。算法阶段直接注入真值掩膜，不需要重新训练分割模型。

BF2-F491 RPN 的 ONNX/RKNN 权重和 Windows 自研入口已经接入，见
[RPN 胶条 RoI 定位接入](rpn-locator-integration.md)。该模型只定位胶条框，
不输出像素掩膜，因此自研精确边缘对链路仍处于
`model_validation_status=not_run`。仓库中的 BF2-F491 V2 `.bin` 仍是 VM
专用分割模型；不能声称现有分割模型已经在新数据上完成脱离 VM 的识别测试。

## 7. 尚未完成

- 工控机 `s_gun`、相机—胶枪偏置和标定到名义图像变换的映射；
- 非胶条稳定特征或机器人实际位姿作为独立绝对基准；
- 标准边缘对模型的人工示教、保存、加载和版本管理；
- 气泡原始灰度剖面专项算法和真实数据；
- 工件级缺失段、重复段、结束标志和总体胶路图；
- ONNX/RKNN/Aidlite/VM 离线导出的分割模型适配；
- 真实相机、毫米标定、冻结测试集和节拍统计。
