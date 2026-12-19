# 相机电脑控制与工控机触发模式方案

> 日期：2026-12-20  
> 适用前端：`deployment/vm-viewer` WPF 工作台  
> 相机：HIKROBOT `MV-CB016-10UM-S`（USB3 Vision）  
> 状态：方案冻结，进入实现

## 1. 目标

在现有 WPF 前端内增加两个明确的相机入口：

1. **电脑控制模式**
   - 点击“拍摄一帧”：工控机程序通过海康 SDK 软件触发一次，收回一帧；
   - 点击“开始连续拍摄”：相机关闭触发并连续出图，前端连续显示；
   - 连续拍摄只用于取景和曝光确认，不送入缺陷检测，也不计入 OK/NG
     结果墙和成功率。
2. **工控机模式**
   - 程序配置相机为外部触发，启动取流后只等待接收；
   - 工控机或 PLC 每次将 `Line2` 从低拉高时产生一帧；
   - 接收线程在一次采集会话内持续等待并读取相机返回的帧；
   - 收到的图像以 `MemoryImage` 进入检测队列，不先保存为输入文件；
   - 检测结果显示在原图、结果墙、统计和 NG 历史链路中。

两套模式互斥。同一时刻只能存在一个相机采集进程，避免重复打开设备。

## 2. 硬件与触发语义

工控机模式按
[工控机—海康相机触发与接线对接说明](../hardware/industrial-pc-camera-trigger-interface.md)
实现，默认参数为：

| 参数 | 值 |
|---|---|
| `TriggerSelector` | `FrameBurstStart` |
| `TriggerMode` | `On` |
| `TriggerSource` | `Line2` |
| `TriggerActivation` | `RisingEdge` |
| `TriggerCacheEnable` | `False` |
| `AcquisitionBurstFrameCount` | `1` |
| `TriggerDelay` | `0 us` |
| `LineMode` | `Input` |

电脑模式单帧拍摄使用：

```text
TriggerMode=On
TriggerSource=Software
StartGrabbing
TriggerSoftware
接收恰好一帧
StopGrabbing
关闭相机
```

电脑模式连续拍摄使用 `TriggerMode=Off`。开始取流即连续出图，直到用户点击
停止或切换模式。程序不会在连续取流期间发送软件触发命令。

## 3. 进程与内存边界

WPF 不直接链接海康 C/C++ SDK，而是启动仓库内 Python 采集适配器：

```text
WPF 相机控制
  -> Python camera_mvs_bridge.py
  -> 海康 MVS SDK
  -> USB3 Vision 相机
  <- GLUE 二进制帧
  <- MemoryImage
```

每帧协议保持与现有 Rust 上位机一致，整数为小端序：

```text
b"GLUE" | width:u32 | height:u32 | length:u32 | Mono8[length]
```

标准输出只允许出现帧协议；SDK、触发和错误日志写入标准错误。WPF 独立读取
标准错误并显示在相机状态区，避免日志破坏帧流。

这样做只增加一次进程内管道拷贝，不引入临时图片文件，也不需要打开 MVS
客户端。MVS SDK 必须已安装；MVS 客户端在采集前必须关闭。

## 4. 前端控制逻辑

左侧控制台增加第三个页签“相机控制”，包含：

- 相机状态和设备信息；
- “拍摄一帧”；
- “开始连续拍摄 / 停止连续拍摄”；
- “开始等待工控机触发 / 停止接收”；
- 固定的 `Line2 上升沿（RisingEdge）`触发方式提示；
- 采集帧数、尺寸、像素格式和最近错误。

状态发送给 `MemoryMainViewModel` 时分两条路径：

### 4.1 电脑预览路径

```text
GLUE 帧
  -> MemoryImage
  -> WPF 原图窗格
  -> 清空检测叠加图和总体胶路图
  -> 判定显示“仅预览”
```

这条路径不调用 `IInspectionBackend`，不创建历史目录，不改变结果墙、成功率
和缺陷统计。

### 4.2 工控机检测路径

```text
Line2 上升沿触发
  -> GLUE 帧
  -> MemoryImage
  -> 有界内存队列
  -> IInspectionBackend.InspectAsync(CameraImage=...)
  -> MemoryFrame
  -> 现有结果墙、统计和 NG 历史
```

队列只保留有限数量的待检帧。检测速度低于触发速度时明确显示丢帧计数，不能
无界堆积导致内存持续增长。

## 5. 当前检测能力边界

当前 `PythonRouteInspectionBackend` 只支持生成数据集中的磁盘图片和同 ID
真值掩膜；`GlueSegmenter` 的真实相机推理适配尚未完成。因此本轮实现必须：

1. 完成从相机到 `MemoryImage`、再到检测入口的内存传输；
2. 调用检测入口时传入 `CameraImage`，不落输入图片；
3. 当前后端不能处理真实相机帧时返回明确的 `UNKNOWN` 和原因；
4. 不生成虚假的 OK/NG，不把合成真值掩膜用于实拍图；
5. 待 R-07 接入真实分割模型后，只替换检测后端，不改相机控制和 UI 链路。

## 6. 生命周期与异常

- 点击新的采集动作前先停止旧会话；
- 切换电脑控制/工控机模式时先调用 `StopGrabbing`、关闭设备并回收子进程；
- 程序退出时无条件回收采集子进程；
- 相机被 MVS 或其他进程占用时显示 SDK 返回码和“设备可能被占用”；
- 外部触发等待超时不等同于断胶，界面只显示“等待触发”，不产生检测结果；
- 拔线、进程 EOF 或取流失败时停止当前会话并显示错误；
- 停止按钮只停止程序侧采集，不代替工控机停机或安全联锁。

## 7. 验收项

本轮软件实现与自动化验证：

- [x] Python 适配器能枚举相机并报告型号、序列号和数量；
- [x] 软件触发、连续和工控机三种模式的 SDK 参数配置通过伪设备测试；
- [x] 工控机模式只配置 `Line2 + On + RisingEdge`，程序自身不发送软件触发；
- [x] WPF 能解析 GLUE 帧并转换为 `MemoryImage`；
- [x] 电脑模式使用独立预览入口，不调用检测后端；
- [x] 工控机模式的每帧进入内存队列并调用 `CameraImage` 检测入口；
- [x] 当前检测后端不支持实拍帧时显示 `UNKNOWN` 和明确原因；
- [x] Release 构建、现有冒烟测试和相机控制页窗口截图通过。

真实硬件验收还需要在相机在线且 MVS 客户端关闭后执行：

- [ ] 单次软件触发收到 1 帧；
- [ ] 连续模式能显示并停止，停止后设备可再次打开；
- [ ] 静止低/高电平时不产帧，每次 Line2 上升沿恰好产生一帧；
- [ ] 工控机模式收到的每帧均进入检测入口；
- [ ] 模式切换、异常退出和程序关闭后设备均被释放；
- 高有效 PNP、公共地和 `RisingEdge` 设置与对接文档一致。
