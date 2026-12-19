# VM 结果查看器

> 状态：0.4.0。生产界面布局原型、结果墙、单帧成功率和缺陷统计已接入；
> 内存帧接收与显示链路仍只通过源码冒烟测试，真实 VM 连续运行尚未验收。

Windows WPF 前端，用于接收 VisionMaster 发送的 GIFR v1 内存图像帧。程序不
引用检测算法，不执行分割、量测或缺陷判定。

## 1. 数据链路

```text
VisionMaster C# 脚本
└── TCP 客户端 127.0.0.1:5001
    └── 单帧同时包含原图、卡尺图、OK/NG、缺陷个数和缺陷类型
                         │
                         ▼
VM 结果查看器
├── 从 TCP 流连续拆出完整二进制帧
├── 在内存中把 Mono8/RGB24 原始像素转换为 WPF 位图
├── 左侧四宫格显示原图、处理图、预留区和总体胶路图槽位
├── 右侧显示本轮 OK/NG 结果墙、单帧成功率、缺陷类型和 NG 历史
├── 双图同步开关：同步缩放和拖动位置，关闭后两边独立
├── OK：只刷新界面，不创建图片或历史目录
└── NG：把双图和 record.json 原子写入历史目录
```

默认监听地址：

```text
127.0.0.1:5001
```

默认 NG 历史目录：

```text
D:\GlueVM\history
```

## 2. 当前生产界面布局

界面按老师指导工作单分成左右两部分：

```text
┌──────────────────────┬──────────────────────┬─────────────────────┐
│ 左上：原始图像        │ 右上：处理后的图像    │ 右上：本轮结果墙     │
├──────────────────────┼──────────────────────┤ OK / NG 自动换行     │
│ 左下：暂时空置        │ 右下：总体胶路图槽位  ├─────────────────────┤
│                      │                      │ 右下：检测统计       │
│                      │                      │ 成功率、缺陷和历史    │
└──────────────────────┴──────────────────────┴─────────────────────┘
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
- 右下继续使用现有 NG 历史列表；点击记录会回看当时双图，历史模式仍不
  改变已经累计的实时统计。

左下按当前要求保持空置。右下已预留总体胶路图区域，但 GIFR v1 一帧只包含
原图和卡尺处理图，当前没有总体胶路图数据源或局部图到总体图的位置对应
关系，因此该区域只显示明确的等待状态，不用现有图片冒充总体图。

## 3. VM 侧要求

VM 使用 TCP 客户端连接查看器：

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

## 4. 协议校验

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
└── record.json
```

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
- 双图缩放和平移在开启时同步、关闭时独立，重新开启时以最后操作窗格为准；
- 缺陷类型中文映射、未知代号保留和重复类型计数；
- 成功率的 OK/NG/UNKNOWN 分母口径、缺陷类型累计和“类型未提供”统计；
- OK 内存帧拒绝落盘，磁盘零文件；
- NG 双图与 `record.json` 原子保存；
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
  --port 0 `
  --verdict "OK,OK,NG,OK,NG,NG"
```

## 7. 当前边界

- 默认入口只监听内存帧 `127.0.0.1:5001`；
- 界面顶部“双图同步”默认开启；关闭后可分别缩放和拖动两张图；
- 结果墙和统计按查看器进程累计，尚未接入工件开始、结束和确认后清零；
- 总体胶路图只有界面槽位，尚缺第三张图或外层总体胶路数据；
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
