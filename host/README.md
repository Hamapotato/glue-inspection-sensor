# 涂胶检测上位机（Rust / egui）

> 分支：`feat/host-app`
> 状态：Windows 上位机基础闭环和生产工作台原型可运行；Linux 板端无界面服务与
> RK3588 RPN RKNN 已验证。三路同步、硬触发、PLC/IO、总体胶路数据源和产线验收
> 尚未完成。

`host/` 是自研 Rust 上位机与边缘服务代码。它脱离 VisionMaster 运行时完成文件
回放检测、单路相机采集、结果展示、配方、历史和统计，并可编译为 Linux 板端
`glue-agent`。

## 1. 当前可运行功能

| 功能 | 当前状态 |
|---|---|
| 文件回放检测 | 单张、上一张/下一张、目录批量检测 |
| 生产工作台 | 原图、处理图、总体胶路等待槽位、OK/NG/未知结果墙、单帧成功率、缺陷统计和历史缺陷列表 |
| 相机页 | 通过 `camera.command` 接入单路 MVS 脚本，支持启动/停止、实时预览，以及按「检测当前」或空格执行一次单帧识别并冻结显示 ROI 与结果 |
| 总体胶路线检测 | `glue-vision` 已接入 RPN ROI 内理论卡尺、左右边缘对、受限刚体位姿和断胶/宽度/弯曲判定；配置 `route.json` 与 ROI 门控后启用 |
| 配方页 | 标准宽度、预警/报警线、`mm/px`、保存和加载配方 JSON |
| 历史页 | SQLite 记录、清空、选择记录查看详情 |
| 统计页 | 总检测、合格率、耗时 p50/p95、判定分布和宽度分布 |
| 设置页 | 配置文件、数据库和配方文件路径，重新加载配置 |
| 推理链路 | `glue-infer` 支持 tract/ONNX；AidLite 与 RKNN 为可选 feature |
| 板端服务 | `glue-agent` 可交叉编译为 aarch64-musl，支持文件扫描与可选推理 |

“总体胶路图”目前只显示等待槽位，没有数据源时不会用当前局部图冒充。结果墙和
单帧统计从本次应用启动起累计；`UNKNOWN` 计入成功率分母，工件轮次自动清零尚未
接入。

## 2. 快速运行

在 Windows 开发机打开 PowerShell：

```powershell
cd host
.\build.bat
.\run-app.bat
```

`run-app.bat` 会在未构建时先调用 `build.bat`。演示推理版本和依赖配置见：

- [运行与演示脚本](run-demo.bat)
- [MVS 相机接入](deploy/CAMERA-MVS.md)
- [模型产物与配置对应表](../docs/project/model-artifact-inventory.md)
- [RK3588 部署](DEPLOY-RK3588.md)
- [板端 Ubuntu 清单](deploy/UBUNTU-CHECKLIST.md)

## 3. 测试

```powershell
cd host
cargo fmt --all -- --check
cargo clippy --all-targets -- -D warnings
cargo test --release
```

2026-12-20 在本分支执行 `cargo test --release`：55 项通过、0 项失败。CLI 和
agent 的可执行测试入口没有单元测试，但 workspace 中的 core、vision、camera、
infer、pipeline、store 和 app 测试均执行成功。

## 4. 当前边界

- 已接入单路命令式相机采集，TL3588-EVM 上完成真实相机预览与按需单帧 RKNN 联调；三路时间同步、24 V 硬触发和 8 小时稳定运行未完成；
- 真实相机配置当前未启用标准胶路卡尺，先把 RPN RoI 和量测链路保持稳定；
- 已实现模拟检测闭环，PLC/机器人 IO 未接入；
- 生产工作台已具备接口和状态逻辑，但总体胶路图没有真实数据源；
- BF2-F491 RPN 的真实标注结果只代表 RPN 定位，不代表胶条宽度、缺陷或整机精度；
- 当前没有真实产线节拍、误报率、长稳或整机验收结论。

## 5. 代码地图

| 路径 | 职责 |
|---|---|
| `crates/core` | 配置、类型、判定、配方数据 |
| `crates/vision` | 图像质量、分割、形态学、连通域、骨架、宽度和总体胶路边缘对 |
| `crates/infer` | RPN/YOLO、tract、AidLite、RKNN 适配 |
| `crates/camera` | `FrameSource` 与 command/MVS 帧协议 |
| `crates/pipeline` | 单帧检测编排、计时和降级 |
| `crates/store` | SQLite 历史与统计 |
| `crates/app` | egui 页面、生产工作台和结果墙 |
| `crates/agent` | Linux 板端无界面服务 |
| `crates/cli` | 批量评测、样本和基准工具 |

完整设计、数据模型、测试策略和里程碑见
[上位机软件架构](../docs/host-software-architecture.md)；开发规范见
[AGENTS.md](AGENTS.md)。
