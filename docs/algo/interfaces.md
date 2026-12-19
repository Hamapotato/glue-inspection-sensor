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
  model_path: null
  threshold: 0.5
  morph:
    ksize: 5
    order: open-close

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

### 5.3 自研理论轨迹卡尺配置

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

正式目标链路为 VM C# 脚本客户端 -> 查看器 TCP 监听端，默认使用
`127.0.0.1:5001`。每帧在一个二进制包中同时发送两张图片和检测结果，不再
使用图片目录或文件时间戳绑定。完整协议、脚本变量和 VM 接线见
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

当前状态：正式 `solution/glue_m06_inspection_v1.sol` 已包含
`scripts/VmFrameSender.cs` 对应的脚本模块、图形输出和 TCP 接线。脚本已按
VM 4.4 脚本 API 编译验证；查看器源码已实现同一协议的 TCP 流拆帧、
Mono8/RGB24 内存解码、双图显示和 NG-only 原子保存。从正式方案连续运行与
产线节拍仍需按 M-49 验证。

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

当前实现：

- `PythonRouteInspectionBackend` 调用 `scripts/inspect_route_frame.py`；
- 文件夹输入支持 PNG/JPG/BMP/TIFF 列表、单张点击和连续输入；
- `NotConfiguredCameraImageSource` 明确报告相机 SDK 尚未配置，不报告虚假在线；
- 单帧结果统一携带 `original`、`caliper/overlay` 和可选 `route_map` 三张内存图；
- 总体胶路图由理论路线、当前卡尺范围和缺陷 `s_start/s_end` 绘制；
- NG 历史在存在第三张图时额外保存 `route-map.png`。

当前 Python 后端只接受生成数据集中的局部图，并从同 ID `labels` 和
`masks/glue` 读取相机变换与真值分割掩膜。任意实拍目录或相机 `MemoryImage`
必须等真实 `GlueSegmenter` 推理适配完成后才能接入，不能回退为伪造结果。
