# GlueInspect 本地检测工作台

> 状态：0.9.0。当前默认切换为 BF2-F491 胶条像素识别测试：RPN RoI →
> 512×512 裁剪 → 新 `mask.onnx` → 原图二值掩膜。当前模式不加载总体模板、
> 不输出缺陷 OK/NG；WPF 构建、协议/界面冒烟和真实 BF2 图片单帧推理通过，
> 真实产线指标仍需单独验收。

Windows WPF 工作台默认使用本地输入路径：

1. 启动时默认打开仓库内 BF2-F491 原始 JPG 数据集；
2. 点击图片或连续执行，调用 BF2 掩膜 Python 入口；
3. 将原图、识别叠加图和二值胶条掩膜交给同一前端展示。

旧 VisionMaster GIFR v1 接收源码继续保留用于兼容测试，但不属于默认启动路径。

## 1. 数据链路

```text
BF2 原始 JPG 文件夹
    └── 左侧输入控制台
        ├── 缩略图列表 / 单张 / 连续
        └── BF2 Python 识别入口
              ├── RPN 胶条 RoI
              ├── 512×512 RoI 裁剪
              └── mask.onnx 概率还原与二值化
                         │
                         ▼
                    WPF 工作台
                      ├── 四宫格三图显示
                      ├── 原图 / 识别叠加图 / 胶条掩膜
                      ├── UNKNOWN 识别记录
                      └── 不加载总体模板、不伪造 OK/NG
```

默认 NG 历史目录：

```text
D:\GlueVM\history
```

## 2. 当前生产界面布局

界面按老师指导工作单分成左右两部分：

```text
┌──────────────┬──────────────────────┬──────────────────────┬────────────────┐
│ 左侧控制栏   │ 左上：原始图像        │ 右上：BF2 识别叠加图  │ 本轮结果墙      │
│ 输入控制 /   ├──────────────────────┼──────────────────────┤ OK/NG 网格      │
│ 系统接口     │ 左下：GPIO 数字波形   │ 右下：胶条识别掩膜    ├────────────────┤
│ 缩略图列表   │                      │ 模型二值输出          │ 统计、缺陷历史  │
└──────────────┴──────────────────────┴──────────────────────┴────────────────┘
```

行为约定：

- 每收到一帧，在结果墙末尾增加一个绿色 `OK` 或红色 `NG` 矩形；
- 结果墙从左到右排列，到最右侧后自动换到下一行；
- `UNKNOWN` 用黄色“未知”显示，并计入总帧数，避免从统计中静默消失；
- 当前成功率按单帧计算：`OK / 全部已收结果`；页面明确显示“单帧成功率”；
- 结果墙、成功率和缺陷类型统计按当前工件轮次累计；人工确认“通过”或点击
  “清除矩阵与历史”时清零；
- 缺陷类型统计汇总每帧的缺陷类型和次数，缺少类型明细的缺陷单列为
  “类型未提供”；
- 无模板的 BF2/训练样本识别帧固定返回
  `UNKNOWN / MASK_SEGMENTATION_ONLY`（无 RoI 时为 `NO_ROI`）；
- 生成测试集 occasional 预设会携带 `route-set-01` 总体模板，模型掩膜进入
  理论卡尺和边缘对后返回合成检测 `OK/NG/UNKNOWN`；
- 无模板模式右下显示模型二值胶条掩膜；有模板模式显示总体胶路定位图，
  右上叠加图始终以送入检测器的二值掩膜为底图。

### 2.1 左侧输入控制

- “选择 BF2 图像文件夹”扫描当前目录中的 PNG/JPG/BMP/TIFF；若选择的是数据集
  根目录且顶层没有图片，会自动使用其 `frames` 或 `images` 子目录，但界面
  文件夹路径保留用户选择的根目录，不用实际扫描子目录覆盖显示；
- 后台参数页提供“一键切换到 BF2”“一键切换到自生成样本”和
  “一键切换到生成测试集”：前两项分别加载
  123 张 BF2 原始 JPG 并选择 BF2 `mask.onnx`、加载三套路线共 360 张
  `frames` 原图并选择 route `mask.onnx`；生成测试集加载
  `glue-route-sample-sets-v2/route-set-01/occasional` 的 21 张原图，自动选择
  `route-set-01/template/route_reference.png` 并执行总体胶路检测。三个预设
  都不会把 `masks`、`overlays` 或模板图混入检测输入；
- 默认目录固定为
  `deployment/visionmaster/glue_bf2f491_inspection_v2/dataset/bf2-f491-real-v2-20261208/images`；
  默认存在时启动后直接列出 123 张 BF2 原始 JPG；
- 上次选择的图像文件夹和有效总体模板保存到当前 Windows 用户的
  `%LOCALAPPDATA%\GlueInspect\viewer-input-selections.json`，重启后恢复；
  BF2/训练样本预设会明确清除模板，避免错误进入总体胶路检测；
- 所有图片以缩略图列表显示，单击任意图片即调用检测后端；
- “从头连续执行”始终从文件夹第 1 张开始，按文件名顺序读到末张，不设置
  帧间等待；前一张检测完成并送入前端后立即开始下一张；
- 全部图片执行完成才进入“等待人工判断”，中途“停止执行”不会产生工件完成
  状态；
- 人工选择“确认通过”时清空 OK/NG 矩阵、成功率、缺陷统计和本地 NG 历史；
- 人工选择“确认不通过”时保留矩阵、统计和 NG 历史，并调用
  `IIndustrialPcSignalSender.SendWorkpieceFailedAsync`；具体工控机发送通道
  尚未确定，当前占位实现明确显示“接口已调用但未配置”；
- 识别完成后，原图、模型轮廓/概率叠加图和二值胶条掩膜作为同一帧刷新前端；
- 无模板模式下第三张图是模型二值胶条掩膜；有模板模式下第三张图是理论路线、
  当前卡尺范围和缺陷区间的总体胶路图。

### 2.2 后端与相机接口

`IInspectionBackend` 隔离界面与检测实现。请求不带 `TemplatePath` 时调用
`scripts/inspect_bf2_mask_frame.py`：

```text
BF2 原图
  -> rpn.onnx 定位最多 3 个胶条 RoI
  -> 按训练参数扩展 25%、缩放到 512×512
  -> mask.onnx
  -> 概率图还原到原图坐标
  -> 多 RoI 逐像素取最大值
  -> threshold=0.65 二值化
```

请求带有效的 `TemplatePath` 时改为调用 `scripts/inspect_route_frame.py`：

```text
原图
  -> route mask.onnx 512×512 整图滑窗
  -> 重叠概率加权平均
  -> 模型推荐阈值 0.70 二值化
  -> 理论卡尺、受限位姿、左右边缘对和缺陷判定
```

该脚本不读取数据集 `masks/glue` 标注图，也不使用 `expected_result` 决定输出。
`labels` 仅提供 `nominal_camera_transform` 和 `s_view_center` 作为卡尺初始
布置元数据。RPN-only 脚本继续保留用于定位器离线验证。

`ICameraImageSource` 保留为通用相机图像源契约。当前海康
`MV-CB016-10UM-S` 通过独立的“相机控制”页接入：WPF 启动仓库内
`scripts/camera_mvs_bridge.py`，由它调用已安装的 MVS SDK，并通过 GLUE
二进制协议把 Mono8 帧返回为统一的 `MemoryImage`。程序不打开 MVS 图形客户端。

### 2.2.1 独立后台参数页

- 主工作台顶部只增加“后台参数”入口按钮；点击后整页切换到独立后台参数页，
  不再把模型路径、卡尺和 NG 阈值混入生产检测页面；
- 主模型路径默认指向仓库内 BF2-F491 像素分割模型：
  `outputs/models/mask/bf2_f491_mask_unet_roi512_random80_seed20261220/onnx/mask.onnx`。
  配套 RPN 路径位于配置键 `rpn_locator.model_path`：
  `outputs/models/rpn/bf2_f491_rpn_320_w32_e120_seed0/onnx/rpn.onnx`。
  可通过文件选择器修改或恢复默认模型。上次保存的非空路径优先于默认值；未
  修改模型路径时保存其他参数，仍会继续保留上次使用的路径。保存后路径写入
  `%LOCALAPPDATA%\GlueInspect\backend-settings.json`，并随每次 Python
  检测请求传入；旧版保存的 RPN、RKNN 或 VM `.bin` 路径会自动忽略并回落到
  当前 BF2 `mask.onnx` 默认值；
- Windows 前端只加载 `.onnx`。选择 RK3588 使用的 `.rknn` 时后台页会明确
  拒绝并提示改用对应 ONNX；
- 后台页公开 `route_inspection` 的四组专业参数：
  卡尺与边缘对搜索、受限刚体位姿修正、边缘对候选代价、缺陷判定与 NG 阈值；
- 同时公开“RPN 胶条定位”参数组：RoI 置信度阈值、最小边长、NMS 前候选数、
  最终最大 RoI 数和 CIoU-NMS 阈值；
- 包含卡尺布置步距、正式/粗搜索卡尺长度系数、候选宽度范围、法向采样步距、
  位姿平移/旋转范围与内点门槛，以及过窄、过宽、位置偏移、相邻卡尺阶跃、
  最小连续缺陷数和最小有效边缘对比例；
- 参数默认值从 `configs/default.yaml` 动态读取，WPF 不复制业务阈值；未修改时
  使用配置初始值，“恢复初始值”也恢复同一基线；
- 保存前校验数值范围、模型文件存在性和宽度上下限关系；Python 后端读取 JSON
  后再次独立校验并合并到默认配置；
- 无模板 BF2 模型记录 `bf2_mask_onnx_loaded`，route 模型记录
  `route_mask_onnx_loaded`，并记录阈值和总耗时；不把资产存在或一次快速运行
  冒充模型精度验收。
- 后台页顶部的数据预设按钮立即保存默认模型路径并切换输入目录，无需再点
  “保存并应用”；当前数据集名称直接显示在按钮上方，输入目录仍由工作台持久化，
  重启后会恢复上次选择。
- BF2 模型使用 RPN RoI 裁剪；自生成 route 模型旁 `mask-model.json` 标记
  `inference_mode=sliding_window`，入口自动按 512×512、步距 384 做整图滑窗，
  不再错误调用 BF2 RPN；生成测试集沿用该 route 模型，但额外携带总体模板，
  因而执行完整总体胶路检测；

### 2.3 相机控制页

左侧控制台第三个页签是“相机控制”，包含两组互斥模式：

**电脑控制模式**

- “拍摄一帧”：设置 `TriggerMode=On`、`TriggerSource=Software`，调用一次
  `TriggerSoftware`，收回恰好一帧；
- “开始连续拍摄”：设置 `TriggerMode=Off`，连续取景并刷新原图；
- 连续拍摄只用于取景和曝光确认，不送入检测，不累计 OK/NG 结果墙、成功率
  或缺陷统计；
- “停止当前拍摄”结束采集进程并释放相机。

**工控机触发模式**

- “开始等待触发”：设置 `TriggerSelector=FrameBurstStart`、
  `TriggerMode=On`、`TriggerSource=Line2`、`TriggerCacheEnable=False`、
  `AcquisitionBurstFrameCount=1`，启动取流后只等待外部触发；
- 当前相机 `Line2` 已是 `Input` 时不重复写入 `LineMode`，避免固件返回
  `MV_E_GC_ACCESS (0x80000106)`；只有读取结果不是 `Input` 时才写入；
- 固定使用 `TriggerActivation=RisingEdge`；Line2 从低变高时产生一帧，静止高电平
  或低电平不会重复触发；
- 程序不发送软件触发；接收线程持续等待并接收每个上升沿产生的帧；
- 每帧以 `MemoryImage` 进入容量为 2 的内存检测队列，然后调用接收
  `CameraImage` 的 `IInspectionBackend`；采集线程不等待检测结束；
- 队列满时丢弃新帧并保留数量依据，不进行无界内存堆积。

相机控制页提供 GPIO1/Line2 数字状态监测开关，波形固定在主界面左下方原空图
位显示：通过同一个 MVS 进程轮询 `LineStatus`，默认 20 ms 一个采样点，显示
最近 10 秒 HIGH/LOW、上升沿次数和最后变化时间。该波形不是模拟电压测量，
不能区分 5 V、12 V 或 24 V。波形监测与工控机 `RisingEdge` 接收共用同一个
MVS 进程，可同时运行；电脑单帧或连续取景前仍需先关闭波形监测。

工控机模式的内存帧通过标准输入进入
`scripts/inspect_bf2_mask_frame.py`，不在检测前写入输入图片。链路执行同一个
RPN + BF2 掩膜模型，并把识别叠加图和二值掩膜送入前端；结果为
`UNKNOWN / MASK_SEGMENTATION_ONLY`（未定位时为 `NO_ROI`），不会伪造 OK/NG。

采集前必须关闭 MVS 客户端，避免设备独占；可通过
`--camera-device`、`--camera-fps`、`--camera-exposure-us`、
`--camera-gain-db` 和 `--camera-sdk` 传入相机参数。SDK Python 路径通常从本机
MVS 安装登记自动定位，也可通过 `MVS_PYTHON_PATH` 指定。

### 2.4 现场测试顺序

1. 连接相机，关闭 MVS 客户端；
2. 在仓库根目录先确认 SDK 能看到设备：

   ```powershell
   py -3 scripts\camera_mvs_bridge.py --mode enumerate
   ```

   正常时应打印相机型号、序列号和非零数量；返回 0 台时先检查 USB3 口、
   线缆和设备占用。
3. 双击 `deployment\vm-viewer\start-viewer.cmd`；
4. 左侧点击“相机控制”；
5. 电脑模式先点“拍摄一帧”，确认原图出现一帧；再点“开始连续拍摄”，
   确认画面连续刷新但不进入检测统计，然后点“停止当前拍摄”；
6. 工控机模式确认显示 `Line2 上升沿（RisingEdge）`，点击“开始等待触发”；
   静止低/高电平不应产帧，每次完成一次“低 → 高”才应出现一帧并进入
   `UNKNOWN` 检测调度；
7. 测试结束后点击“停止接收”或“停止当前拍摄”，再关闭前端。

现有 PNP 高有效脉冲接法无需改线：每个有效上升沿产生一帧。NPN 低有效接法
不能直接配合当前 `RisingEdge` 模式；需反相为高有效上升沿后再接 `Line2`。

标准输出是二进制帧协议，不要在普通 PowerShell 终端里直接运行
`software-once`、`continuous` 或 `external` 模式查看图片；应通过 WPF 页面
启动，或重定向到独立二进制接收程序。

## 3. 旧 VM 兼容链路

旧兼容代码使用 TCP 客户端连接 `MemoryFrameReceiver`。当前默认工作台不启动
该接收器，因此仅保留参数和协议说明供历史方案迁移：

| 参数 | 配置 |
|---|---|
| 协议类型 | TCP 客户端 |
| 目标 IP | `127.0.0.1` |
| 目标端口 | `5001` |
| 自动重连 | 开启 |
| 数据上传 | 关闭 |

VM 的 `caliperImage` 必须订阅“图形收集后再由输出图像模块生成的
`OutputImage.OutImage`”，不能直接订阅图形收集模块。完整接线见
[VisionMaster 内存图像帧传输](../../docs/algo/visionmaster-memory-frame.md)。

## 4. 旧协议校验

查看器按 `GIFR v1` 校验：

- magic、协议版本和 72 字节帧头；
- 整帧长度、缺陷类型数组长度和两张图片长度是否闭合；
- `stride * height == image_length`；
- `stride >= width * bytes_per_pixel`；
- 帧号严格递增；
- 像素格式只接受 `1=Mono8`、`2=RGB24`。

TCP 是字节流，一次读取不等于一帧。查看器会持续读取直到帧头声明的完整长度，
因此 VM 分包或粘包不会破坏后面的帧。

### 4.1 缺陷类型显示

查看器同时保留 VM 原始数字代号并显示中文名称：

| 代号 | 中文显示 |
|---:|---|
| 1 | 边缘对宽度缺陷 |
| 2 | 边缘对位置偏移 |
| 3 | 边缘对阶梯缺陷 |
| 4 | 边缘对断裂缺陷 |
| 5 | 边缘对气泡缺陷 |

界面上只显示中文名称，不显示括号和数字代号；`record.json` 中仍保留原始
数字。同一种缺陷出现多次时显示次数，例如 `边缘对断裂缺陷 ×2`。未知代号显示
为 `未知缺陷`，不会直接隐藏。映射按仓库现有 VM 4.4 核对资料记录；若现场模块
枚举发生变化，以 VM 实际 `DefectType` 结果为准并同步修改
`src/GlueInspect.VmViewer/Models/DefectTypeCatalog.cs`。

## 5. 历史记录兼容

当前 BF2 识别模式固定为 `UNKNOWN`，不会创建新的 NG 历史记录。下面的
VM/路线兼容链路仍保留用于回看旧结果。

只有 `verdict=NG` 才创建磁盘记录。目录结构：

```text
D:\GlueVM\history\YYYYMMDD\时间记录号_接收时间\
├── original.png
├── caliper.png
├── route-map.png
└── record.json
```

`route-map.png` 只在本地控制帧携带总体胶路图时创建。

图片和 JSON 先写入临时目录，全部成功后再改名为正式记录目录。`record.json`
包含帧号、VM 时间戳、判定、缺陷个数、缺陷类型、接收时间和原始数据摘要。
OK 帧不会创建目录、图片或记录。

“清除矩阵与历史”同时清空当前 OK/NG 结果墙、成功率和缺陷统计，并删除 NG
历史目录；不清空当前原图画面。该操作无法撤销。

## 6. 构建与验证

要求 Windows 和 .NET 10 SDK。本轮构建验证使用仓库本地
`.cache/dotnet-sdk/dotnet.exe`；启动脚本会优先使用该本地 SDK，再回退到
`PATH` 中的 `dotnet.exe`。

也可以直接双击仓库根目录的 `start-viewer.cmd`。它调用下面的工作台脚本，
自动构建 Release 并启动查看器：

```text
deployment\vm-viewer\start-viewer.cmd
```

也可以在 PowerShell 中运行：

```powershell
.\scripts\run-viewer.ps1
```

启动脚本默认使用
`D:\WORK\.dotnet-sdk-10.0.402\dotnet.exe`；该路径不存在时会使用 `PATH` 中的
`dotnet.exe`。如果查看器已经运行，脚本只显示现有 PID，不会重复启动或关闭窗口。

启动后默认打开 BF2-F491 的 123 张原始 JPG 数据集，不再要求选择模板。

也可以传入初始样本文件夹：

```powershell
$dotnet = "D:\WORK\.dotnet-sdk-10.0.402\dotnet.exe"
& $dotnet .\deployment\vm-viewer\src\GlueInspect.VmViewer\bin\Release\net10.0-windows\GlueInspect.VmViewer.dll `
  --input-folder deployment\visionmaster\glue_bf2f491_inspection_v2\dataset\bf2-f491-real-v2-20261208\images
```

```powershell
$dotnet = ".\.cache\dotnet-sdk\dotnet.exe"

& $dotnet build .\src\GlueInspect.VmViewer\GlueInspect.VmViewer.csproj -c Release
.\scripts\test.ps1 -Dotnet $dotnet
```

直接运行源码：

```powershell
& $dotnet run --project .\src\GlueInspect.VmViewer -c Release
```

冒烟测试覆盖：

- 二进制帧字段和图像元数据解析；
- TCP 分包、粘包和连续两帧接收；
- Mono8/RGB24 到 WPF 位图的内存像素转换；
- 文件夹扫描、缩略图列表、单击调用、从第一张到末张无间隔执行和人工确认；
- 后台参数页一键切换 BF2、三档 `frames` 聚合训练样本和
  `route-set-01/occasional` 生成测试集，排除 `overlays`，并同步切换模型与
  occasional 总体模板；
- 人工通过调用清理、不通过调用工控机信号接口且不清除数据；
- 有效总体模板会持久化和恢复；无模板预设清除模板，有模板检测请求携带
  `TemplatePath` 并选择总体胶路入口；
- 原图、识别叠加图、胶条掩膜三图帧提交；
- Python 相机内存帧标准输入、BF2 掩膜模型 schema 和默认路径；
- 相机接口未配置时显式拒绝采集；
- GLUE 相机帧解析为 Mono8 `MemoryImage`、非法 magic/长度拒绝；
- 电脑单帧、连续取景、工控机 Line2 三种采集参数；
- 双图缩放和平移在开启时同步、关闭时独立，重新开启时以最后操作窗格为准；
- 缺陷类型中文映射、未知代号保留和重复类型计数；
- 成功率的 OK/NG/UNKNOWN 分母口径、缺陷类型累计和“类型未提供”统计；
- OK 内存帧拒绝落盘，磁盘零文件；
- NG 双图、可选总体图和 `record.json` 原子保存；
- 旧目录链路的兼容测试；
- 真实启动 WPF 窗口并生成非空截图，覆盖 XAML 资源、只读绑定和运行期布局
  错误。

Release 构建为 0 警告、0 错误。这里的通过只能证明源码链路，不代表检测精度、
产线节拍或长时间稳定性已经验收。

界面预览可用下面的命令生成。`--verdict` 可用逗号输入多次模拟结果，仅用于
布局和统计预览，不启动检测算法，也不写 NG 历史：

```powershell
$dotnet = "D:\WORK\.dotnet-sdk-10.0.402\dotnet.exe"
& $dotnet .\deployment\vm-viewer\src\GlueInspect.VmViewer\bin\Release\net10.0-windows\GlueInspect.VmViewer.dll `
  --screenshot outputs\viewer-ui\production-dashboard.png `
  --verdict "OK,OK,NG,OK,NG,NG"
```

## 7. 当前边界

- 默认入口使用 BF2 JPG 文件夹、RPN RoI、`mask.onnx` 和胶条掩膜展示，
  不加载总体模板、不启动任何 TCP 监听；
- 界面顶部“双图同步”默认开启；关闭后可分别缩放和拖动两张图；
- 人工通过和手动清理会清除本轮结果墙与统计；人工不通过会保留；
- 外部 GIFR v1 没有 BF2 胶条掩膜；第三张图由当前 BF2 后端返回；
- 海康单路相机采集已经接入，但软件链路测试不能代替真实相机、外部脉冲和
  长时间稳定运行验收；
- 当前真实执行的是 RPN RoI + BF2 像素掩膜模型，输出二值掩膜；一次 BF2
  单图快速运行不构成正式精度、误报、漏报或节拍验收；
- 文件夹的无模板输入和工控机相机内存帧返回
  `UNKNOWN / MASK_SEGMENTATION_ONLY`；带模板的生成测试集文件夹输入执行
  总体胶路检测。合成 occasional 结果只用于链路验证；
- 旧目录监听和文本 TCP 实现保留作迁移对照，但不再由默认界面启用；
- 尚未完成真实 VM 连续运行、断线重连、缺帧和实际节拍记录；
- 尚未完成异常断电、磁盘占满和长时间运行验收；
- 本机回环 TCP 没有网络认证和加密。

## 8. 目录

```text
deployment/vm-viewer/
├── README.md
├── bundle.json
├── scripts/
│   ├── publish.ps1
│   └── test.ps1
├── src/GlueInspect.VmViewer/
└── tests/GlueInspect.VmViewer.SmokeTests/
```
