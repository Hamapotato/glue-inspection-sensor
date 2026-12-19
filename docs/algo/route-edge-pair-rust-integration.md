# 总体胶路边缘对检测（Rust 接入）

> 来源：`feat/route-edge-pair-inspection`（最新提交 `7c412c2`）
>
> 日期：2026-12-20
>
> 状态：核心算法已移植到 Rust `glue-vision` 并接入 `glue-pipeline`/`glue-app`；
> 真实相机配置**尚未启用标准胶路**；真实标准路线、名义相机变换和独立胶条
> 分割模型仍需现场配置。当前真实图片只走 RPN RoI 与旧量测路径。

## 1. 接入范围

| 层级 | 文件 | 内容 |
| --- | --- | --- |
| core | `host/crates/core/src/lib.rs` | `route_inspection` 配置、结果结构、`BENT`/`STEP`/无效状态判定码 |
| vision | `host/crates/vision/src/route.rs` | 标准胶路加载、理论卡尺、边缘对搜索、受限二维刚体位姿和缺陷判定 |
| pipeline | `host/crates/pipeline/src/lib.rs` | 单帧检测后执行路线边缘对检测，覆盖判定并写入 `FrameResult.route` |
| app | `host/crates/app/src/ui.rs` | 叠加卡尺、左右边缘、中心点、缺陷区间，并在相机/检测页显示卡尺统计 |
| CLI/agent | `host/crates/cli`、`host/crates/agent` | JSON 输出包含完整 `route` 结果和降级说明 |

实现语义对齐原 Python 的 `route_model.py`、`edge_pair.py` 与
`route_pipeline.py`，默认参数见 `configs/default.yaml` 的 `route_inspection` 段。
核心视觉路径不依赖 OpenCV/Python。

## 2. 启用方式

`route_inspection.enabled` 默认为 `false`。启用时必须显式提供标准胶路文件：

```yaml
route_inspection:
  enabled: true
  route_path: /opt/glue/configs/routes/route.json
  # 可选：与图片同 ID 的配套二值掩膜目录；命中时在 notes 标明“真值掩膜、非模型推理”
  mask_dir: /opt/glue/board_val/masks
  roi:
    enabled: true
    margin_px: 0.0
    route_space: roi_local
  # route 坐标 -> 当前相机图像坐标的 2x3 仿射矩阵；null 表示单位矩阵
  nominal_transform: null
  geometry:
    step_px: 12.0
    image_edge_margin_px: 18.0
    caliper_length_factor: 3.2
    coarse_length_factor: 4.5
  pose:
    enabled: true
    max_translation_px: 90.0
    max_rotation_deg: 4.0
```

`route.json` 至少包含等长的 `s`、`x`、`y`、`tangent_x`、`tangent_y`、
`normal_x`、`normal_y`、`width_px` 数组，以及 `route_id` 和 `length_px`。
标准卡尺只从该路线投影生成，不使用当前帧骨架反推。

当前板端真实相机配置 `configs/experiments/bf2-f491-rknn-camera.yaml` 未配置
`route_inspection`，因此不会加载真实标准路线，也不会在真实图片上输出理论卡尺；
界面只显示 RPN RoI 和旧量测/判定结果。

启用 `roi.enabled=true` 后，RPN 输出的 ROI 是硬边界：

- 没有 ROI 时不生成卡尺；
- 卡尺中心、两端搜索点和法向采样必须全部位于 ROI 内；
- `route_space=roi_local` 表示 `route.json` 坐标相对 ROI 左上角，检测时按当前 ROI
  平移回整图坐标；
- 位姿修正后若 ROI 内剩余卡尺不足 2 条，返回 `INVALID_LOCATION`。

## 3. 检测流程

```text
标准路线 route.json
  -> 名义相机变换
  -> 图像内连续理论卡尺
  -> 每个卡尺法向剖面搜索左右边缘对
  -> 受限 dx/dy/dtheta 刚体位姿修正
  -> 逐卡尺宽度比、位置偏移和缺失统计
  -> 断胶 / 过宽 / 过窄 / 局部弯曲 / 阶梯判定
```

输出的主要字段：

- `route.pose`：角度、平移、内点率、残差、样本数和失败原因；
- `route.calipers`：理论卡尺中心、法向、标准宽度和长度；
- `route.samples`：左右边缘、中点、实测宽度、宽度比和位置偏移；
- `route.defects`：连续缺陷区间及路线弧长范围；
- `route.statistics`：有效卡尺比例、宽度范围、宽度比范围和最大偏移。

## 4. 分割与降级边界

1. `mask_dir` 存在与图片同 ID 的 PNG 掩膜时优先使用该配套真值掩膜，并明确写入
   “非模型推理”的 notes；
2. RPN/启发式定位产生掩膜时直接使用该掩膜；
3. RPN 路径没有整图掩膜时，当前使用 Rust Otsu+形态学掩膜，并明确写入
   “未接入独立分割模型”的 notes；
4. `enabled=true` 但未配置或无法加载 `route.json` 时，判定为
   `INVALID_LOCATION`，不会静默回退为普通检测；
5. 没有独立机器人位姿或非胶条基准时只输出局部形状残差，
   `absolute_route_deviation_px` 保持为空；
6. 当前实现不负责真实宽度毫米标定、反光检测或整机验收。

## 5. 已验证范围

- Rust 单元测试覆盖正常、断胶、过窄和空掩膜 fail-closed；
- ROI 单元测试覆盖 ROI 外卡尺过滤、卡尺/边缘点坐标均在 ROI 内、缺 ROI fail-closed；
- pipeline 测试覆盖路线模板加载、路线判定覆盖和缺模板显式失败；
- TL3588-EVM 的 `glue-app` 已用临时 `route.json + 正常/断胶合成样本`验证：
  处理图显示理论卡尺、左右边缘点和缺陷区间，正常样本为 `OK`，断胶样本为
  `BROKEN`；也曾在临时配置下用 `board_val` 配套真值掩膜验证过 ROI 内卡尺，
  验证完成后已撤销真实相机标准路线配置。

上述样本为合成验证，不代表真实相机、真实宽度或反光验收指标。
