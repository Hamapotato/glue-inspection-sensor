# 接口契约

## 1. 分割模型接口

```python
class GlueSegmenter(Protocol):
    def predict(self, image: np.ndarray) -> SegmentationOutput: ...
```

`SegmentationOutput` 字段：

| 字段 | 含义 |
|---|---|
| `mask` | 概率图或二值掩膜 |
| `source` | 模型或数据源标识 |
| `threshold` | 模型建议阈值，流水线可由配置覆盖 |
| `fallback` | 是否为开发 fallback |
| `score_map` | 可选原始概率图 |

流水线会把概率统一到 `[0,1]`，按 `segmentation.threshold` 二值化，再执行
`segmentation.morph` 配置的开闭运算。

无分割模型时不得静默改用旧算法。只有显式设置：

```yaml
segmentation:
  mode: development_threshold
```

才允许启用仅供冒烟的阈值 fallback，并在结果中记录降级。

## 2. 检测器入口

```python
inspector = GlueInspector(
    cfg=config,
    segmenter=model_segmenter,
    calib=calibration,
)
result = inspector.run(image)
```

`GlueInspector` 不再接收 RoI 定位器或反光检测器。

## 3. 扫描窗

`ScanWindow` 关键字段：

| 字段 | 含义 |
|---|---|
| `cx, cy` | 扫描窗中心，原图像素坐标 |
| `angle_deg` | 沿局部涂胶方向的旋转角 |
| `length_px` | 沿胶条方向的窗口长度 |
| `window_width_px` | 沿法向的窗口宽度，默认至少 3 倍胶宽 |
| `width_px` | 左右边缘点之间的实际胶宽 |
| `left/right` | 左右边缘点 |
| `midpoint` | 左右边缘点中点 |
| `valid` | 是否找到左右两个边缘点 |
| `break_detected` | 是否属于断胶窗 |

## 4. 输出结构

`FrameResult.as_dict()` 示例：

```json
{
  "verdict": {
    "code": "OK",
    "severity": "none",
    "message": "合格",
    "details": {}
  },
  "measure": {
    "width_mm": 10.2,
    "min_width_mm": 9.9,
    "max_width_mm": 10.5,
    "width_std_mm": 0.16,
    "curve_deviation_mm": 1.1,
    "break_windows": 0,
    "scan_windows": [
      {
        "window_width_px": 120.0,
        "left": [80.0, 100.0],
        "right": [120.0, 100.0],
        "midpoint": [100.0, 100.0]
      }
    ],
    "centerline_segments": []
  },
  "segmentation": {
    "source": "visiontrain_model",
    "threshold": 0.5,
    "fallback": false,
    "foreground_ratio": 0.08
  },
  "degradations": []
}
```

## 5. 配置键

```yaml
segmentation:
  mode: external
  # Windows 前端当前解释为 BF2 胶条像素分割模型路径。
  model_path: outputs/models/mask/bf2_f491_mask_unet_roi512_random80_seed20261220/onnx/mask.onnx
  threshold: 0.65
  morph:
    ksize: 5
    order: open-close

mask_segmenter:
  input_size: 512
  expand_ratio: 0.25
  min_side: 256
  window_stride: 384

rpn_locator:
  enabled: true
  model_path: outputs/models/rpn/bf2_f491_rpn_320_w32_e120_seed0/onnx/rpn.onnx
  input_size: 320
  stride: 16
  score_threshold: 0.3
  pre_nms_top_k: 3000
  max_rois: 3
  min_size_px: 8.0
  nms_type: ciou
  nms_iou_threshold: 0.5
  letterbox_fill: 114
  anchors_wh: []

measure:
  mask_connectivity: 8
  min_area_px: 200
  scan:
    enabled: true
    step_px: 12
    window_length_px: 24
    window_width_factor: 3.0
    max_ray_px: 180
    ray_step_px: 0.5
    break_min_missing_windows: 1
    centerline_smooth_window: 7
    width_range_alarm_mm: 1.2
    width_std_alarm_mm: 0.30
    curve_warn_mm: 2.0
    curve_alarm_mm: 3.0
```

### 5.1 M06 同轨迹验证集配置

```yaml
m06_validation:
  version: m06-glue-matched-v1
  trajectory_id: m06_fixed_path_v1
  seed: 20261121
  total_samples: 100
  image_size: [1080, 1440]
  pixel_format: Mono8
  counts:
    reference_good: 1
    normal: 19
    break: 20
    narrow: 20
    wide: 20
    bend: 20
  fixed_trajectory: {}
  variants: {}
```

`fixed_trajectory` 中所有样本共用同一条标准胶路；`variants` 控制断胶长度、
宽度缩放和弯曲幅值。完整参数见 `configs/default.yaml`。这些参数只用于
生成合成验证数据，不是产线业务阈值。

### 5.2 总体胶路局部数据集配置

`route_local_dataset` 控制总体胶路、局部拍摄和缺陷生成：

```yaml
route_local_dataset:
  version: glue-route-local-v1
  seed: 20261219
  route_id: route-a
  image_size: [1080, 1440]
  global_image_size: [1800, 3600]
  counts:
    normal: 6
    break: 6
    wide: 6
    narrow: 6
    bend: 6
  route: {}
  camera: {}
  scene: {}
  glue_appearance: {}
  camera_rendering: {}
  defects: {}
  preview: {}
```

完整参数以 `configs/default.yaml` 为准。输出始终标记
`source=synthetic`、`acceptance_eligible=false` 和
`model_validation_status=not_run`。

可选 `scenario_sequence` 用于显式规定样本场景顺序；配置后生成器不再按场景
集中生成，而是按序列交错出图，并按全局样本序号在 `camera.s_min` 与
`camera.s_max` 内均匀选择拍摄位置。`bend_interval_span_s` 可为弯曲样本单独
指定缺陷弧长跨度，避免把较缓的位置偏差生成成尖锐断口。

### 5.3 多样本集三档数据配置

```yaml
route_sample_sets:
  version: glue-route-sample-sets-v2
  seed: 20261220
  tier_order: [clean, occasional, severe]
  dataset_overrides: {}
  tiers:
    clean:
      scenario_sequence: [normal, normal]
    occasional:
      scenario_sequence: [normal, break]
    severe:
      scenario_sequence: [wide, narrow]
  sets:
    - sample_set_id: route-set-01
      display_name: 单波平稳胶路
      route_id: route-set-01
      seed: 20261220
      dataset_overrides: {}
```

生成器将基础 `route_local_dataset`、共享覆盖项、样本集覆盖项和档位序列逐层
合并。每个样本集有一条不同总体模板，三档共用同一 `route_id`、`route.json`
和模板图；每档仍是独立自包含的局部检测数据集。完整配置见
[总体胶路三档样本集设计](route-sample-sets.md)。

### 5.4 自研理论轨迹卡尺配置

`route_inspection` 控制理论卡尺、受限位姿和缺陷判定：

```yaml
route_inspection:
  geometry:
    mask_foreground_threshold: 0.5
    step_px: 12.0
    image_edge_margin_px: 18.0
    caliper_length_factor: 3.2
    coarse_length_factor: 4.5
    ray_step_px: 0.5
    min_pair_ratio: 0.28
    max_pair_ratio: 2.20
  pose:
    enabled: true
    max_translation_px: 90.0
    max_rotation_deg: 4.0
    robust_cutoff_px: 12.0
    inlier_threshold_px: 12.0
    min_pair_distance_px: 36.0
    min_inlier_ratio: 0.55
    min_samples: 12
    iterations: 8
    max_pair_hypotheses: 256
  measure: {}
  decide: {}
```

这些值均为合成开发初值，不能直接当作真实工艺阈值。

## 6. 降级规则

| 缺失 | 行为 |
|---|---|
| 分割模型 | 默认报错；仅显式配置开发 fallback 时运行并记录降级 |
| 标定 | 输出像素宽度，跳过毫米报警，记录 `uncalibrated` |
| GPU | 允许 CPU，但必须重新统计耗时 |

## 7. VM 结果查看器外部契约

查看器是独立 WPF 前端，不引用 `algo`、分割模型或检测流水线。

### 7.1 内存图像帧 v1（发送端和查看器源码均已接入）

外部 VM 兼容链路为 VM C# 脚本客户端 -> `MemoryFrameReceiver`，使用
`127.0.0.1:5001`。每帧在一个二进制包中同时发送两张图片和检测结果，不再
使用图片目录或文件时间戳绑定。当前自有工作台默认入口使用本地文件夹和
自研后端，**不会启动该监听**；接收器源码和协议测试仅为旧 VM 兼容保留。
完整协议、脚本变量和 VM 接线见
[VisionMaster 内存图像帧传输](visionmaster-memory-frame.md)。

固定帧头为 72 字节、所有整数使用小端序。关键字段：

| 字段 | 约定 |
|---|---|
| `magic` | ASCII `GIFR` |
| `version` | `1` |
| `frame_length` | 整帧字节数 |
| `frame_id` | 每帧递增的 ID |
| `timestamp_ms` | VM 发送时的 UTC Unix 毫秒 |
| `verdict` | `0=OK`、`1=NG`、`2=UNKNOWN` |
| `flaw_count` | 缺陷个数 |
| `defect_types` | 非零缺陷类型 `uint16[]` |
| `original` | 原图宽高、stride、像素格式和原始像素 |
| `caliper` | 卡尺图宽高、stride、像素格式和原始像素 |

像素格式编码固定为 `1=Mono8`、`2=RGB24`。查看器应直接在内存中解析并显示；
只有 `verdict=NG` 时把原图、卡尺图和 `record.json` 写入缺陷历史目录。OK 帧
不得逐帧创建图片或历史目录。

VM 兼容状态：`solution/glue_m06_inspection_v1.sol` 已包含
`scripts/VmFrameSender.cs` 对应的脚本模块、图形输出和 TCP 接线。脚本已按
VM 4.4 脚本 API 编译验证；查看器源码已实现同一协议的 TCP 流拆帧、
Mono8/RGB24 内存解码、双图显示和 NG-only 原子保存。该兼容接收器当前不由
默认工作台启动；从正式方案连续运行与产线节拍仍需按 M-49 验证。

### 7.2 旧目录与文本通道（兼容保留）

旧查看器实现和冒烟测试仍保留以下两条兼容通道，但默认源码入口已切换到
7.1 的内存帧协议：

| 通道 | 方向 | 约定 |
|---|---|---|
| 输出图像 | VM -> 本地目录 | `original_YYYYMMddHHmmssfff.*`、`caliper_YYYYMMddHHmmssfff.*` |
| TCP 结果 | VM 客户端 -> 查看器监听端 | `YYYYMMddHHmmssfff|OK` 或 `YYYYMMddHHmmssfff|NG` |

默认端点为 `127.0.0.1:5000`。查看器在默认 2000 ms 窗口内分别选择最接近消息
时间的原图和卡尺图，并要求文件写入稳定且可解码。找不到完整图片时写入缺图
降级信息，不回退绑定旧图。

历史记录号统一为 `yyyyMMddHHmmssfff`；VM 未发送时间时使用结果到达时间。
`record.json` 至少保存：

- `Sequence`：时间记录号；
- `Verdict`：`OK` 或 `NG`；
- `OriginalTimestamp`、`CaliperTimestamp`；
- `OriginalSourceName`、`CaliperSourceName`；
- `Degradations`；
- `ReceivedAt`、`RawMessage`。

完整启动参数、清理范围和验证边界见
[VM 结果查看器](../../deployment/vm-viewer/README.md)。

## 8. 自研总体胶路边缘对接口

### 8.1 标准胶路

```python
route = RouteTemplate.from_json("route.json")
```

`RouteTemplate` 保存弧长 `s`、工件坐标中心、切线、法向和标准宽度。
卡尺由标准胶路和名义图像变换生成，不从当前帧胶条骨架生成。

### 8.2 单帧检测

```python
inspector = RouteInspector(
    route=route,
    cfg=config,
    segmenter=model_segmenter,
)
frame = inspector.run(
    image=image,
    nominal_transform=nominal_transform,
)
result = frame.as_dict()["inspection"]
```

`nominal_transform` 是理论胶路所在工件坐标到当前图像坐标的 2x3 名义变换。
当前实现由输入提供；从 `s_gun`、相机—胶枪标定和机器人轨迹自动计算该变换
仍属于 R-05。

### 8.3 单帧输出

`RouteInspectionResult` 至少包含：

- `status`、`verdict_code` 和 `message`；
- 受限刚体位姿、角度、平移、内点率和残差；
- 每个理论卡尺的中心、法向、理想宽度和长度；
- 每个卡尺的左右边缘、中点、局部宽度、宽度比、位置偏移和状态；
- 连续缺陷区间及对应 `s_start/s_end`；
- 逐卡尺统计；
- `local_shape_residual_px`；
- 明确为空的 `absolute_route_deviation_px`，直到存在独立位姿基准。

当前状态码：

```text
OK
NG
INVALID_LOCATION
INVALID_MEASUREMENT
```

定位失败、空掩膜或有效边缘对比例不足时不得判 OK。

### 8.4 工作台输入控制接口

本地工作台通过两个接口隔离输入源、检测实现和界面：

```csharp
public interface IInspectionBackend
{
    Task<InspectionBackendResult> InspectAsync(
        InspectionBackendRequest request,
        string outputRoot,
        CancellationToken cancellationToken = default);
}

public interface ICameraImageSource : IAsyncDisposable
{
    string DisplayName { get; }
    bool IsConfigured { get; }
    Task<CapturedCameraFrame> CaptureAsync(
        CancellationToken cancellationToken = default);
}
```

单帧请求通过 `TemplatePath` 携带界面选择的总体模板图片：

```csharp
public sealed record InspectionBackendRequest(
    string DisplayName,
    string? ImagePath,
    MemoryImage? CameraImage = null,
    string? TemplatePath = null);
```

当前实现：

- `InspectionBackendRequest.TemplatePath` 为空时，
  `PythonRouteInspectionBackend` 调用 `scripts/inspect_bf2_mask_frame.py`，
  只返回胶条像素掩膜；携带总体模板时改为调用
  `scripts/inspect_route_frame.py`，执行总体胶路边缘对检测；
- 文件夹输入支持 PNG/JPG/BMP/TIFF 列表、单张点击和连续输入；
- 界面选择总体模板后会保存 `TemplatePath`，并在后续每个单帧/连续请求中携带；
  Python 后端要求模板附近存在 `route.json`，并强制校验模板 `route_id` 与
  样本 `route_id` 一致，拒绝混用不同模板；
- 海康相机控制由 WPF 启动 `scripts/camera_mvs_bridge.py` 实现，MVS SDK
  采集的 Mono8 帧按 `GLUE | width:u32 | height:u32 | length:u32 | data`
  返回，并直接转换为 `MemoryImage`；
- 电脑模式支持软件触发一帧和 `TriggerMode=Off` 连续取景；连续取景只更新
  原图预览，不调用检测后端、不累计结果墙和成功率；
- 工控机模式固定使用 `TriggerSource=Line2`、`TriggerMode=On`、
  `TriggerActivation=RisingEdge`、`AcquisitionBurstFrameCount=1`、
  `TriggerCacheEnable=False`；持续接收时每个 Line2 上升沿产生一帧，静止
  电平不重复触发，程序不发送软件触发；
- 工控机帧进入容量为 2 的有界内存队列，随后调用
  `IInspectionBackend.InspectAsync(CameraImage=...)`；不得先写输入图片；
- 本地样本“从头连续执行”固定从第 1 张到末张，不插入帧间等待；完整跑完
  才进入工件人工确认，中途停止不构成工件结束；
- 人工确认通过时清空当前 OK/NG 矩阵、统计和本地 NG 历史；人工确认不通过
  时保留这些数据，并调用：

  ```csharp
  Task IIndustrialPcSignalSender.SendWorkpieceFailedAsync(
      WorkpieceReviewContext context,
      CancellationToken cancellationToken = default);
  ```

  默认 `ReservedIndustrialPcSignalSender.IsConfigured=false`，界面必须明确
  显示接口已调用但尚未配置实际工控机通道；
- 单帧结果统一携带 `original`、`caliper/overlay` 和可选 `route_map` 三张内存图；
- 总体胶路图由理论路线、当前卡尺范围和缺陷 `s_start/s_end` 绘制；
- NG 历史在存在第三张图时额外保存 `route-map.png`。

当前默认工作台只使用本地文件夹/相机接口/自研后端链路，启动时不监听
`127.0.0.1:5001`。`MemoryFrameReceiver`、`TcpResultReceiver` 和旧命令行参数
作为历史兼容源码保留，不代表默认入口仍在启用 TCP。

文件夹和相机入口按请求是否携带总体模板选择检测程序：

```text
无 TemplatePath -> inspect_bf2_mask_frame.py -> UNKNOWN / 掩膜识别
有 TemplatePath -> inspect_route_frame.py -> 总体胶路检测
```

无模板的掩膜识别入口按模型旁 `mask-model.json` 的 `inference_mode` 选择：

```text
Bf2MaskOnnxSegmenter（默认 rpn_roi）
原图
  -> rpn_locator.model_path 定位 RoI
  -> mask_segmenter 裁剪几何
  -> segmentation.model_path 的 BF2 mask.onnx
  -> 概率图还原
  -> segmentation.threshold 二值化
```

```text
RouteMaskTiledOnnxSegmenter（sliding_window）
原图
  -> 512×512 滑窗，window_stride=384
  -> route mask.onnx
  -> 重叠区域边缘加权平均
  -> segmentation.threshold 二值化
```

无模板模式不读取总体模板或路线百分比。它只返回像素掩膜和识别证据，固定写
`verdict=UNKNOWN`、`verdict_code=MASK_SEGMENTATION_ONLY`（无 RoI 时为
`NO_ROI`），不能据此伪造 OK/NG。

携带模板的总体胶路入口执行：

```text
原图
  -> segmentation.model_path 的 route mask.onnx
  -> 512×512 整图滑窗和概率拼接
  -> 模型推荐阈值二值化为 0/255
  -> 理论卡尺、受限位姿修正、左右边缘对和缺陷判定
  -> OK / NG；定位或量测无效时为 UNKNOWN
```

该入口不再读取生成数据集的 `masks/glue` 标注图，也不使用
`expected_result` 生成判定。`labels` 只提供
`nominal_camera_transform`、`s_view_center` 等理论卡尺初始布置元数据；
结果显式记录 `mask_generation=model_probability_threshold` 和
`route_placement_source=labels.nominal_camera_transform`。离线评估脚本中的
真值掩膜仍用于算法基准对照，不接入工作台检测请求。

### 8.5 后台参数页与 Python 配置覆盖

工作台顶部“后台参数”进入独立页面，前台检测页只保留入口按钮。页面字段定义
由 `scripts/backend_settings.py --schema` 从 `configs/default.yaml` 生成，
默认值不在 WPF 源码中复制。

主模型路径默认指向仓库内 BF2-F491 像素分割模型：

```text
outputs/models/mask/bf2_f491_mask_unet_roi512_random80_seed20261220/onnx/mask.onnx
```

配套 RPN 路径由独立键 `rpn_locator.model_path` 提供，不再与掩膜模型共用
`segmentation.model_path`。

相对路径在运行和参数页展示时按仓库根目录解析。若本机已有上次保存的后台
参数，则优先恢复上次使用的非空模型路径；只有首次使用或旧记录为空时才回落
到默认模型。修改其他检测参数但未重新选择模型时，保存会继续写入并保留当前/
上次使用的模型路径。

Windows 前端只加载 `.onnx`。后台页会拒绝 `.rknn`，因为 RKNN 权重只能在
安装 `librknnrt` 的 RK3588 板端运行。

本机保存文件默认位于：

```text
%LOCALAPPDATA%\GlueInspect\backend-settings.json
```

文件格式：

```json
{
  "schema_version": 1,
  "model_path": "D:\\models\\glue-segmenter.onnx",
  "pose_correction_enabled": true,
  "values": {
    "route_inspection.geometry.caliper_length_factor": 3.2,
    "route_inspection.decide.width_low_ratio": 0.75,
    "route_inspection.decide.width_high_ratio": 1.25
  }
}
```

`PythonRouteInspectionBackend` 在文件存在时调用：

```text
inspect_bf2_mask_frame.py --settings-json <backend-settings.json>
```

Python 将非空 `model_path` 解析为绝对路径后写入 `segmentation.model_path`，将
`pose_correction_enabled` 写入 `route_inspection.pose.enabled`，并将 `values`
中的点号键合并到 `rpn_locator` 或 `route_inspection`。未知键、非有限数值、
越界值和不存在的模型文件均拒绝执行。

`rpn_locator.enabled=true` 时：

- BF2 掩膜入口先执行 ONNX RPN，再对每个 RoI 执行 `mask.onnx`；
- 结果记录 `rpn_locator`、`model_loading_status=bf2_mask_onnx_loaded`、
  阈值、前景像素数、前景比例和耗时；
- 当前只测试识别能力，不执行模板/路线匹配和缺陷判定；无 RoI 时返回
  `NO_ROI`，不静默改跑全图模型；
- WPF 相机内存帧通过标准输入进入同一脚本，不在检测前写输入图片。

若模型元数据为 `inference_mode=sliding_window`，入口不调用 RPN，结果记录
`model_loading_status=route_mask_onnx_loaded`、滑窗图块数、前景和耗时。后台
参数的 BF2/自生成样本预设会同时切换模型文件和输入数据，不混用 RPN 与滑窗；
“生成测试集”预设进一步加载
`outputs/synthetic/glue-route-sample-sets-v2/route-set-01/occasional`、
`route-set-01/template/route_reference.png` 和 route `mask.onnx`，随后使用
`inspect_route_frame.py` 的模型掩膜总体胶路检测链路。
