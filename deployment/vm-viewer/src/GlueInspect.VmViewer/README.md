# GlueInspect 本地检测工作台

> 状态：0.7.0；模板/样本选择、三图链路、海康相机电脑控制和工控机触发接入
> 冒烟测试通过，默认不监听 TCP。

当前默认支持：

- 分别选择总体模板图片和样本文件夹；
- 记住上次选择的总体模板和样本文件夹，重启后恢复；失效路径会明确提示；
- 扫描样本文件夹、生成缩略图、单击输入和连续输入；
- 连续执行固定从文件夹第 1 张无间隔跑到末张；完成后进入人工判断，
  “通过”清除矩阵和 NG 历史，“不通过”保留并调用工控机信号接口；
- 把模板路径传给自研后端，并校验模板与样本 `route_id`；
- 同时显示原图、二值检测叠加图和总体胶路质量图；
- OK 只刷新界面，不创建图片或历史目录；
- NG 把三张图和 `record.json` 原子保存到 `D:\GlueVM\history`；
- 回看 NG 历史、缩放、平移和适应窗口。
- “双图同步”开关控制两张图片同步或独立缩放、平移。
- 检测叠加图以实际送入检测器的后处理二值掩膜为底图，黑 `0` 白 `255`；卡尺和
  边缘证据叠加在二值图上。
- 第三个“相机控制”页支持电脑软件触发单帧、电脑连续取景和工控机 Line2
  上升沿触发；采集通过 MVS SDK Python 桥以 Mono8 内存帧进入 WPF。
- 同一页可打开 GPIO1/Line2 数字状态波形，显示最近 10 秒 `LineStatus`
  HIGH/LOW、上升沿和最后变化时间；该功能只显示逻辑状态，不测量模拟电压；
  波形监测可与工控机上升沿触发接收在同一个 MVS 进程中同时运行。
- 主工作台顶部“后台参数”进入独立页面，可管理默认/上次使用的模型路径、
  位姿开关和四组边缘对检测参数；保存后由 Python 检测后端校验并应用。
- 电脑连续取景只更新预览；工控机帧进入内存检测队列并调用 `CameraImage`
  后端。真实相机分割模型未接入时明确返回 `UNKNOWN`。

`MemoryFrameReceiver`、`TcpResultReceiver` 和 GIFR v1 代码保留作历史兼容，
默认入口不会创建监听器。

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
--controller-output D:\GlueVM\controller
--input-folder <可选：启动时加载的图片目录>
```

旧 `--host`、`--port`、`--images`、`--match-window-ms` 和 `--tcp-client`
参数由兼容代码解析，但默认本地界面不使用它们，也不启动监听。

## 旧通信格式（兼容代码）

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
