# GlueInspect VM Viewer

> 状态：0.5.0；内存帧、左侧输入控制台、三图链路和 UI 冒烟测试通过。

VisionMaster 结果查看器和本地输入控制工作台。当前支持：

- 在 `127.0.0.1:5001` 监听 VM TCP 客户端；
- 从 GIFR v1 字节流拆帧并校验两张图片、判定和缺陷信息；
- 把 Mono8/RGB24 原始像素直接在内存中转换为 WPF 位图；
- 同时显示原图和卡尺检测图；
- 把 VM 的缺陷类型代号同时显示为中文名称；
- OK 只刷新界面，不创建图片或历史目录；
- NG 把两张图和 `record.json` 原子保存到 `D:\GlueVM\history`；
- 回看 NG 历史、缩放、平移和适应窗口。
- “双图同步”开关控制两张图片同步或独立缩放、平移。
- 左侧打开图片文件夹、生成缩略图列表、单击单张输入和连续输入。
- 通过 `IInspectionBackend` 调用自研 Python 单帧入口，显示原图、检测叠加图和
  总体胶路质量图。
- 检测叠加图以实际送入检测器的后处理二值掩膜为底图，黑 `0` 白 `255`；卡尺和
  边缘证据叠加在二值图上。
- 通过 `ICameraImageSource` 预留相机图像源；当前未配置 SDK，不伪造连接。

VM TCP 路径仍然只负责显示外部结果；本地控制路径才调用自研检测后端。两者最终
共用同一结果墙、统计、历史和三图显示链路。

## 启动

双击 `deployment/vm-viewer/start-viewer.cmd` 可以自动构建 Release 并启动。
也可以在 `deployment/vm-viewer` 目录运行：

```powershell
.\scripts\run-viewer.ps1
```

源码调试方式：

```powershell
dotnet run --project .
```

默认参数：

```text
--history D:\GlueVM\history
--host 127.0.0.1
--port 5001
--controller-output D:\GlueVM\controller
--input-folder <可选：启动时加载的图片目录>
```

VM 必须配置为 TCP 客户端并主动连接查看器。旧 `--images`、`--match-window-ms`
和 `--tcp-client` 参数仍由兼容代码解析，但默认内存界面不使用目录图片。

## 通信格式

一帧同时包含：

```text
GIFR v1 帧头
缺陷类型 uint16[]
原图原始像素
卡尺图原始像素
```

帧头中的判定编码：

```text
0 = OK
1 = NG
2 = UNKNOWN
```

查看器按整帧长度读取，不依赖一次 TCP 读取对应一帧。帧号必须递增；长度、
行跨度和像素格式不合法时，当前连接会被关闭，VM 自动重连。

本地控制帧复用同一个 `MemoryFrame` 模型，并额外携带可选的 `RouteMap` 第三张
内存图。它不改变 GIFR v1 线上格式，因此现有 VM 发送端无需修改。

## 历史记录

只有 NG 会创建：

```text
D:\GlueVM\history\YYYYMMDD\记录号_接收时间\
├── original.png
├── caliper.png
├── route-map.png
└── record.json
```

临时目录写完后再改名为正式记录，避免只保存到一半的缺陷记录。OK 帧的图片只
存在于内存和当前界面。

`route-map.png` 只在对应帧确实携带总体胶路图时创建。当前自研检测入口只支持
生成数据集的局部图及其同 ID 真值掩膜；通用相机图像和分割模型适配仍待接入。
