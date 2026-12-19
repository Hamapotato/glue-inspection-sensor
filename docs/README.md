# 项目文档索引

本目录按文档职责分为算法、上位机、硬件、板端部署和项目五类。新增文档时应放入
对应位置，并同步更新本索引。

## 算法

| 文档 | 内容 |
|---|---|
| [算法与标定阶段汇报](algo/algorithm-and-calibration-report.md) | 当前算法成果、验证结果、模型边界和近期标定安排 |
| [单相机标定计划](algo/calibration-plan.md) | 标定靶、3D 打印支架、采图、标定和尺寸验证流程 |
| [算法复现方案](algo/plan.md) | 论文算法拆解、分层架构、数据与评估方案 |
| [阶段进度](algo/progress.md) | 当前完成度、流程图和阶段性结论 |
| [P0 指标与数据规范](algo/p0-spec.md) | M1–M10 指标口径、数据规范与假设登记 |
| [接口契约](algo/interfaces.md) | 算法接口、配置键、输出结构和降级策略 |
| [任务清单](algo/tasks.md) | P0–P5 任务、依赖关系与阻塞项 |
| [P1 宽度量测报告](algo/reports/p1-measure.md) | 当前合成自检报告；真实指标待现场验证 |
| [P3 RoI 定位报告](algo/reports/p3-roi.md) | RPN 结构、合成训练与冒烟指标 |
| [P4 反光检测报告](algo/reports/p4-reflect.md) | YOLOv3-5FL + SPP 结构与当前收敛情况 |
| [P5 ONNX 与推理性能](algo/reports/p5-onnx.md) | ONNX 导出、数值对拍与 CPU 推理耗时基线 |
| [演示权重报告](algo/reports/demo-weights.md) | 合成数据集、RPN 训练与 20/20 端到端演示 |
| [RKNN（RK3588）](algo/reports/npu-rknn.md) | RKNN 转换/验证与 BF2-F491 板端 FP16 实测结果 |
| [总体胶路边缘对检测（Rust）](algo/route-edge-pair-rust-integration.md) | 新分支理论卡尺、边缘对、位姿修正算法接入 `glue-app` 的配置与边界 |

## 上位机软件

| 文档 | 内容 |
|---|---|
| [Rust 上位机入口](../host/README.md) | 当前功能、快速启动、测试方法、代码地图和未完成边界 |
| [上位机软件架构](host-software-architecture.md) | 分层架构、数据模型、页面、性能、部署与里程碑 |
| [上位机开发规范](../host/AGENTS.md) | `host/` 目录的 UI、依赖、测试、提交和部署约束 |

## 硬件

| 文档 | 内容 |
|---|---|
| [复现 BOM](hardware/reproduction-bom.md) | 相机、镜头、LED、电源、接口和 PCB 初步方案 |
| [相机与镜头选型](hardware/hikrobot-usb-camera-comparison.md) | HIKROBOT USB 3.0 相机横向对比和最终选型 |
| [相机与镜头选型 PDF](hardware/hikrobot-usb-camera-comparison.pdf) | 便于汇报和分享的 PDF 版本 |
| [第一批采购清单](hardware/first-procurement-list.md) | 首台相机、镜头、线缆、安装件和到货验收要求 |

## 板端部署与 NPU

| 文档 | 内容 |
|---|---|
| [RK3588 部署说明](../host/DEPLOY-RK3588.md) | 交叉编译、上板、systemd、GUI 板端构建 |
| [相机接入（MVS）](../host/deploy/CAMERA-MVS.md) | 海康 MVS 安装、udev、采集脚本与排障 |
| [QCS8550 NPU](../host/deploy/NPU-QCS8550.md) | AidLite/SNPE/QNN 路线与板端探测 |
| [AidLite/NPU 测试流程](../host/deploy/AIDLITE-TEST-PLAN.md) | 板端测试步骤、记录模板与纪律 |
| [RKNN 前置清单](../host/deploy/RKNN-CHECKLIST.md) | RK3588 RKNN 转换、对拍与板端实测清单（BF2-F491 已验证） |

## 项目

| 文档 | 内容 |
|---|---|
| [产品开发路线](project/product-development-roadmap.md) | 从论文装置到 RK3588 工程样机和产品化的开发路线 |
| [导师汇报摘要](project/mentor-report-summary.md) | 项目总体方案、阶段安排和汇报重点 |
| [相机接入与 ROI 推理验证报告](project/camera-infer-verification-2026-11-22.md) | 板端相机链路、RPN 推理接入与算法耗时实测（2026-11-22） |
| [BF2-F491 数据集检查](project/dataset-bf2-f491-audit.md) | 现场涂胶照片的规模、质量统计、标签情况与可用性评估 |
| [BF2-F491 RK3588 部署与验证](project/bf2-f491-rk3588-deploy.md) | TL3588-EVM 接入、板端 RKNN 转换、FP16/INT8 对拍与实测结果 |
| [模型产物与配置对应表](project/model-artifact-inventory.md) | 合成 Demo 与实际样本的 PyTorch/ONNX/RKNN 路径、配置映射和 SHA256 |
| [Git 操作规范](project/git-workflow.md) | 分支模型、提交规范、同步/变基/推送与清理流程 |

## 数据

| 文档 | 内容 |
|---|---|
| [数据目录规范](../data/README.md) | 原始图像、标注、manifest、宽度真值和数据集划分规范 |

## 维护规则

1. 算法方法、指标和实验文档放在 `docs/algo/`；
2. 上位机状态、架构和开发入口以 `host/README.md` 与
   `docs/host-software-architecture.md` 为准；
3. 器件、采购、相机和光学选型放在 `docs/hardware/`；
4. 产品路线、导师汇报和跨专业项目材料放在 `docs/project/`；
5. 新增顶层类别时同步修改本索引和根目录 `README.md`；
6. 移动文档后必须检查相对链接；
7. 合成数据结果必须标明“非真实指标”，不得与正式验收结果混写。
