# 海康相机、镜头与触发核对

> 日期：2026-12-14
> 当前设备：HIKROBOT `MV-CB016-10UM-S`（黑白、M12）+ `MVL-HF0628-05S`
> 状态：文档参数、MVS 当前配置和软件触发语义已核对；Line2/Line5 物理边沿
> 实测尚需外部信号或工控机接线

## 1. 证据来源

本文区分四类证据，不能互相替代：

1. 厂商 PDF：说明相机/镜头参数和设备能力；
2. MVS 5.1.2 界面：读取当前相机参数；
3. MVS SDK 4.9.0.3 / Runtime 4.9.1.2：枚举设备、读取节点并执行可恢复的
   软件取流测试；
4. 物理 I/O 测试：向 Line2 或 Line5 施加真实电信号，当前尚未完成。

通用用户手册《USB3.0 板级相机 用户手册》V3.0.2 补充了 4-pin 物理针脚、
PNP/NPN 接法和输入电气特性。可直接发给工控机侧的整理稿见
[工控机—海康相机触发与接线对接说明](industrial-pc-camera-trigger-interface.md)。

两份原始 PDF 已按用途命名并保存在本地的 `references/source/`，不进入 Git：

| 文件 | SHA-256 |
|---|---|
| `hikrobot-mv-cb016-10umuc-camera-datasheet-20260921.pdf` | `C0A329310EC4B062B63FC33C63A58ADA6442F8759F58DA713305020F53CC0A60` |
| `hikrobot-mvl-hf0628-05s-lens-datasheet-20261203.pdf` | `9341C66CE903B66360DBD40E108AE9EC1F568AACBF4179F652847369B96AF8A6` |
| `hikrobot-usb3-board-camera-user-manual-v3-0-2-20260827.pdf` | `FB8E9D683E9D9E8714E51A9F99C1124127CE16C327467168ABC6B371F020FBAE` |

## 2. 当前硬件和文档参数

### 2.1 相机

当前 USB 枚举结果：

| 项目 | 实测值 |
|---|---|
| 型号 | `MV-CB016-10UM-S` |
| 序列号 | `DB2638436` |
| 设备版本 | `V2.0.47 2602051760368 26020302` |
| 接口 | USB 3.0，M12 镜头口 |
| 黑白/彩色 | 黑白 |

相机 PDF 第 2 页列出的主要参数：

- Sony `IMX273` CMOS，全局快门；
- 像元 `3.45 μm × 3.45 μm`，靶面 `1/2.9"`；
- `1440 × 1080`，Mono 8；
- 曝光正常模式 `15 μs ～ 10 s`，另有 `1 μs ～ 14 μs` 超短曝光模式；
- 增益 `0 dB ～ 17 dB`；
- 自动曝光、手动曝光和一键曝光；
- 2 路双向可配置、非隔离数字 I/O：`Line2`、`Line5`；
- 支持 USB3 Vision 和 GenICam。

2026-12-14 从当前相机读取到的工作参数：

| 节点 | 当前值 |
|---|---|
| 图像尺寸 | `1440 × 1080` |
| 像素格式 | `Mono8` |
| 自动曝光 | `Off` |
| 曝光时间 | `5000 μs` |
| 自动增益 | `Off` |
| 增益 | `0 dB` |

这些值是测试时相机状态，不代表已经冻结为项目验收参数。

### 2.2 镜头

镜头 PDF 第 2 页列出的参数：

- 型号 `MVL-HF0628-05S`，6 mm、F2.8、M12（S-Mount）；
- 像面尺寸 `Φ9 mm（1/1.8"）`，可覆盖当前更小的 `1/2.9"` 相机靶面；
- 工作距离 `100 ～ 850 ～ ∞ mm`；
- TV 畸变 `0.5%`；
- 全玻璃镜片、全金属镜筒。

镜头 PDF 的“视野范围”表按 `1/1.8"` 像面计算，不是当前相机的
`1/2.9"` 靶面。不能把表中的视野数值直接抄成当前系统的视野或标定尺度，
仍需按真实相机和固定工作距离取得图像后标定。

## 3. 相机启停与触发

### 3.1 三个不同动作不能混为一谈

MVS 中“连接相机”“开始取流”“触发一帧”是不同层级：

```text
打开相机句柄
  -> StartGrabbing：进入可接收图像的采集状态
  -> TriggerMode=Off：取流立即连续产帧
  -> TriggerMode=On：取流会等待配置的触发源
  -> StopGrabbing：停止本次采集
  -> CloseDevice：释放相机
```

当前没有证据表明相机本身提供“给一个 IO 就启动或停止相机电源”的独立语义。
工控机控制方案应通过相机的采集/触发接口实现，而不是假设设备能根据一个电平
直接开关电源。

### 3.2 当前触发节点和固件选项

MVS SDK 读取到的触发能力：

| 节点 | 当前值 | 可选值 |
|---|---|---|
| `TriggerSelector` | `FrameBurstStart` | 仅 `FrameBurstStart` |
| `TriggerMode` | `Off` | `Off`、`On` |
| `TriggerSource` | `Software` | `Software`、`Line2`、`Line5`、`Counter0`、`Anyway` |
| `TriggerDelay` | `0 μs` | `0 ～ 16,000,000 μs` |
| `TriggerCacheEnable` | `False` | — |
| `LineSelector` | `Line2` | `Line2`、`Line5` |

Line2 和 Line5 当前都为 `Input` 模式，选项为 `Input`、`Strobe`；当前
Line Debouncer Time 均为 `50 μs`，范围 `0 ～ 1,000,000 μs`。把
`TriggerSource` 切到 Line2 或 Line5 后，固件给出的
`TriggerActivation` 选项为：

```text
RisingEdge
FallingEdge
LevelHigh
LevelLow
AnyEdge
```

两种外部输入切换后读取到的当前激活方式都是 `RisingEdge`。当触发源为
`Software` 或 Line 处于 Input 模式时，`TriggerActivation`、输出用的
`LineSource` 和 `LineInverter` 可能返回节点访问条件错误
`MV_E_GC_ACCESS (0x80000106)`；这表示当前状态下不可访问，不表示节点丢失。

### 3.3 软件启停和软件触发实测

测试时正常关闭 MVS，由 SDK 独占打开同一台相机；没有保存图片。测试结束后
已恢复 `TriggerMode=Off`、`TriggerSource=Software`、
`TriggerSelector=FrameBurstStart`。

| 配置/动作 | 观测结果 | 结论 |
|---|---|---|
| `TriggerMode=Off`，`StartGrabbing` 后 500 ms 不发送触发 | 收到 82 帧 | Trigger Off 时，开始取流即连续采集 |
| `TriggerMode=On`、`TriggerSource=Software`，`StartGrabbing` 后 400 ms 不发命令 | 0 帧 | 开始取流只进入等待触发状态，不自动拍图 |
| 软件发送第 1 次 `TriggerSoftware` 后观察 500 ms | 恰有 1 帧 | 一次软件触发对应 1 帧 |
| 再等待 300 ms 且不触发 | 0 帧 | 一帧完成后不会继续连拍 |
| 软件发送第 2 次 `TriggerSoftware` 后观察 500 ms | 恰有 1 帧 | 可重复，一次命令对应一帧 |
| `StopGrabbing` | 返回成功 | 停止本次采集，相机随后恢复原配置并关闭 |

`AcquisitionStatus` 节点在当前固件返回 `MV_E_GC_NODE_NOT_FOUND
(0x80000109)`，因此没有把它当作启停状态来源。生产前端若要显示采集状态，
应使用调用 `StartGrabbing`/`StopGrabbing` 后的软件状态或另行确认可用事件。

### 3.4 外部 Line 触发的当前结论

已确认的固件能力：

- Line2 和 Line5 是当前相机实际提供的两路输入；
- 两者都能作为 `TriggerSource`；
- 可选择上升沿、下降沿、任意边沿、高电平或低电平触发；
- 当前切换到外部输入后默认激活方式为上升沿；
- 外部输入没有观测到信号时，400 ms 内为 0 帧。

物理行为的解释：

- 选择 `RisingEdge` 或 `FallingEdge`：表示每次对应边沿产生一次触发事件，
  适合“一脉冲一帧”；真实边沿和帧数仍需接线后验证；
- 选择 `LevelHigh` 或 `LevelLow`：表示在电平条件满足期间持续允许触发，
  按帧周期可能连续出图，不能当作“高电平启动相机、低电平停止相机”的独立
  启停指令直接使用；
- `AnyEdge` 会同时响应上升沿和下降沿，一个完整脉冲可能产生两个触发事件，
  不应作为“一脉冲一帧”方案。

本次没有向 Line2/Line5 接入真实电平或 PLC 脉冲，因此**尚不能把物理接线
标为验收通过**。尤其不能只凭固件选项补写“一沿一定一帧”的实机测试结论。

## 4. 对生产控制流程的建议

供工控机侧实施和联调的表单见
[工控机—海康相机触发与接线对接说明](industrial-pc-camera-trigger-interface.md)。
除非现场工控机输出类型另有要求，当前建议固定用 Line2 作为触发输入、
Line5 保留，逻辑定义为：

```text
相机打开并完成参数配置
  -> TriggerMode=On
  -> TriggerSource=Line2
  -> TriggerActivation=根据 PLC 脉冲选择 RisingEdge 或 FallingEdge
  -> StartGrabbing，进入等待触发状态
  -> PLC 每发一个脉冲，相机产生一帧
  -> 工件结束时 StopGrabbing
```

不能仅因为“收到一帧图片”就推断相机已经停止或一个工件已经结束；工件结束仍
需要独立的工控机/IO 信号或已确认的触发点数。该结论与
[老师指导意见落地工作规划](../project/teacher-guidance-work-plan.md)中的待确认
问题一致。

## 5. 物理接线后必须补做的测试

1. 确认工控机 DO 为 PNP 还是 NPN、公共地和电平范围，并按对接文档连接
   4-pin 线序；
2. 选择 RisingEdge 或 FallingEdge，先用低频单脉冲测试；
3. 记录发送脉冲数、相机实际帧数、每帧时间戳和漏帧数；
4. 分别测试高电平持续时间和低电平间隔，确认帧率、触发缓存和重复触发；
5. 再测试断开输入、输入浮空、反相和毛刺，确认 50 μs 去抖是否合适；
6. 对正式触发逻辑形成独立记录，不能用软件触发结果代替物理 I/O 验收。

## 6. 厂商 PDF 中的异常项

整理时发现两处文档自身不一致，使用时应以完整技术参数页和实机节点为准：

- 相机 PDF 第 1 页的一个参数表头出现 `MV-CB060-10UM-B/UC-B`，但订货型号、
  第 2 页完整参数和当前实机均为 `MV-CB016-10UM-S`，判断是模板残留；
- 镜头 PDF 的视野表中，工作距离 700/800/850 mm 的放大倍率依次为
  `0.009/0.008/0.001`，最后一项与趋势明显不一致，且同表 850 mm 视野仍与
  前值连续，判断为文档录入异常。`0.001` 不应用于计算。

这些问题已保留原始 PDF 原样，没有在源文件中改写。
