# GlueInspect 本地检测工作台

> 状态：0.6.0。模板和样本文件夹选择、自研后端调用、三图展示和旧协议兼容
> 冒烟测试通过；默认不启动 TCP 监听，真实相机尚未验收。

Windows WPF 工作台默认使用本地输入路径：

1. 分别选择总体模板图片和样本文件夹；
2. 通过可替换后端调用仓库内自研 Python 检测入口；
3. 将原图、检测叠加图和总体胶路图交给同一前端展示。

旧 VisionMaster GIFR v1 接收源码继续保留用于兼容测试，但不属于默认启动路径。

## 1. 数据链路

```text
总体模板图片 + 样本文件夹
    └── 左侧输入控制台
        ├── 路线 ID 校验
        ├── 缩略图列表 / 单张 / 连续
        └── 自研 Python 检测入口
              ├── 原图
              ├── 二值检测叠加图
              └── 总体胶路质量图
                         │
                         ▼
                    WPF 工作台
                      ├── 四宫格三图显示
                      ├── OK/NG 结果墙
                      ├── 成功率和缺陷统计
                      └── NG 历史与回看
```

默认 NG 历史目录：

```text
D:\GlueVM\history
```

## 2. 当前生产界面布局

界面按老师指导工作单分成左右两部分：

```text
┌──────────────┬──────────────────────┬──────────────────────┬────────────────┐
│ 左侧控制栏   │ 左上：原始图像        │ 右上：检测叠加图      │ 本轮结果墙      │
│ 输入控制 /   ├──────────────────────┼──────────────────────┤ OK/NG 网格      │
│ 系统接口     │ 左下：暂时空置        │ 右下：总体胶路图      ├────────────────┤
│ 缩略图列表   │                      │ 理论路线/当前段/缺陷  │ 统计、缺陷历史  │
└──────────────┴──────────────────────┴──────────────────────┴────────────────┘
```

行为约定：

- 每收到一帧，在结果墙末尾增加一个绿色 `OK` 或红色 `NG` 矩形；
- 结果墙从左到右排列，到最右侧后自动换到下一行；
- `UNKNOWN` 用黄色“未知”显示，并计入总帧数，避免从统计中静默消失；
- 当前成功率按单帧计算：`OK / 全部已收结果`；页面明确显示“单帧成功率”；
- 结果墙、成功率和缺陷类型统计从查看器本次启动起累计，尚未按工件轮次自动
  清零；工件起止条件需在相机/IO 流程确认后接入；
- 缺陷类型统计汇总每帧的缺陷类型和次数，缺少类型明细的缺陷单列为
  “类型未提供”；
- 右下继续使用现有 NG 历史列表；点击记录会回看当时图片，存在总体图时一并
  回看，历史模式仍不改变已经累计的实时统计。

左下继续空置。右下显示本地控制帧携带的总体胶路质量图：灰色为理论全路线，
绿色/橙色粗线为当前局部拍摄段，红色段为缺陷区间。外部 VM 的 GIFR v1 仍只
包含原图和卡尺图，所以纯 VM 帧会明确显示“当前输入帧没有总体胶路图”，不会
沿用上一张本地图片的总体图。

### 2.1 左侧输入控制

- “选择总体模板”单独选择某套工程的 `template/route_reference.png`；
- “选择样本文件夹”扫描当前目录中的 PNG/JPG/BMP/TIFF；若选择的是数据集
  根目录且顶层没有图片，会自动使用其 `frames` 子目录；
- 模板路径随检测请求传给后端；模板与样本 `route_id` 不一致时明确拒绝；
- 所有图片以缩略图列表显示，单击任意图片即调用检测后端；
- “连续输入”按列表顺序逐张送入，间隔由界面中的毫秒值控制；
- “停止连续”取消当前后端进程并停止后续输入；
- 检测完成后，原图、检测叠加图、总体胶路图和判定作为同一帧刷新右侧结果墙、
  成功率和缺陷统计；
- “检测叠加图”的底图就是实际送入边缘对检测器的后处理二值掩膜：背景为纯黑
  `0`、胶条为纯白 `255`，卡尺、边缘点和缺陷证据叠加在二值图之上；
- NG 帧同时保存 `original.png`、`caliper.png`、`route-map.png` 和
  `record.json`。

### 2.2 后端与相机接口

`IInspectionBackend` 隔离界面与检测实现。当前实现调用
`scripts/inspect_route_frame.py`；它只支持带 `route.json`、`labels` 和
`masks/glue` 的生成数据集，使用同 ID 真值掩膜验证边缘对算法，不冒充已完成
真实分割模型推理。

请求携带界面选择的 `TemplatePath`。后端会从模板图片目录或其上级目录查找
`route.json`，并校验模板和样本的 `route_id`；不能跨工程混用。

`ICameraImageSource` 已冻结相机接入契约，`CaptureAsync` 返回统一的
`MemoryImage`。当前实现明确显示“尚未接入 SDK”。后续接入海康 MVS 时实现该
接口，再由根目录图像源切换到相机图像源；在这之前不会显示伪造的相机在线
状态。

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

## 5. NG 历史记录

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

“清除历史”只删除 NG 历史目录，不清空当前内存画面。该操作不可撤销。

## 6. 构建与验证

要求 Windows 和 .NET 10 SDK。本轮只改源码，不执行封装或发布。

双击下面的脚本即可自动构建 Release 并启动查看器：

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

启动后先在左侧选择某套工程的
`outputs\synthetic\glue-route-sample-sets-v2\<工程>\template\route_reference.png`，
再选择同一工程下的 `clean`、`occasional` 或 `severe`。

也可以传入初始样本文件夹：

```powershell
$dotnet = "D:\WORK\.dotnet-sdk-10.0.402\dotnet.exe"
& $dotnet .\deployment\vm-viewer\src\GlueInspect.VmViewer\bin\Release\net10.0-windows\GlueInspect.VmViewer.dll `
  --input-folder outputs\synthetic\glue-route-sample-sets-v2\route-set-01\clean
```

```powershell
$dotnet = "D:\WORK\.dotnet-sdk-10.0.402\dotnet.exe"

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
- 文件夹扫描、缩略图列表、单击调用和连续输入；
- 总体模板选择、模板路径传递和不同 `route_id` 的拒绝校验；
- 原图、叠加图、总体胶路图三图帧提交；
- 相机接口未配置时显式拒绝采集；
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

- 默认入口使用本地模板/文件夹/自研后端，不启动任何 TCP 监听；
- 界面顶部“双图同步”默认开启；关闭后可分别缩放和拖动两张图；
- 结果墙和统计按查看器进程累计，尚未接入工件开始、结束和确认后清零；
- 外部 GIFR v1 仍没有第三张总体胶路图；第三张图只随本地控制帧进入；
- 当前自研后端仅支持生成数据集真值掩膜；真实相机 SDK、分割模型推理适配和
  通用实拍图片尚未完成；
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
