# 项目文档索引

本目录保留当前“胶条分割模型 + 旋转扫描矩形”技术路线及其部署、结果查看
链路的项目文档。

## 算法

| 文档 | 内容 |
|---|---|
| [算法与标定报告](algo/algorithm-and-calibration-report.md) | 当前分割主线、扫描量测和标定边界 |
| [单相机标定计划](algo/calibration-plan.md) | 标定靶、3D 打印支架、采图、标定和尺寸验证流程 |
| [算法主线方案](algo/plan.md) | 分割模型、旋转扫描矩形、边缘中点曲线和质量判定 |
| [阶段进度](algo/progress.md) | 当前完成度和阶段性结论 |
| [P0 指标与数据规范](algo/p0-spec.md) | 分割、扫描量测、判定指标与假设登记 |
| [接口契约](algo/interfaces.md) | 算法接口、配置键、输出结构和降级策略 |
| [任务清单](algo/tasks.md) | 主线清理、模型、量测、标定和部署任务 |
| [VisionTrain 数据准备](algo/visiontrain-data-preparation.md) | 胶条/背景二分类数据生成、缺陷场景元数据、输出格式和非验收边界 |
| [VisionTrain 人工校验](algo/visiontrain-manual-review.md) | 新版二分类导入、缺陷场景语义检查和失败记录 |
| [VisionTrain 训练与部署 SOP](algo/visiontrain-training-sop.md) | 胶条/背景二分类训练、评估和接入主线 |
| [VisionMaster 部署流程](algo/visionmaster-deployment-sop.md) | VM 4.4 加载分割模型、输出掩膜、单图验证和接入主线 |
| [VisionMaster 纯 VM 主线](algo/visionmaster-pure-vm-mainline.md) | VM 内完成分割、掩膜、边缘对轨迹、缺陷和 OK/NG 判断 |
| [定点分段模板检测方案](algo/fixed-position-template-inspection.md) | 固定位置停止采图、按位置选择局部模板、汇总工件结果的方案设计 |
| [VisionMaster 拖拽端到端 SOP](algo/visionmaster-dragdrop-end-to-end.md) | 从空方案开始，按顺序配置模块、订阅输入、连接流程并输出 OK/NG |
| [VisionMaster 内存图像帧传输](algo/visionmaster-memory-frame.md) | C# 脚本将双图、判定和缺陷信息通过 TCP 二进制帧发送，避免逐帧落盘 |
| [M06 同轨迹验证数据集](algo/m06-matched-validation-dataset.md) | 固定标准胶路的正常、断胶、宽窄和弯曲配对数据 |
| [总体胶路与自研边缘对检测方案](algo/route-edge-pair-inspection-plan.md) | 脱离 VM 的理论胶路、百分比选段、动态卡尺、边缘对模型和局部拍摄数据方案 |
| [自研总体胶路边缘对检测实现与使用](algo/route-edge-pair-inspection.md) | 已实现的数据生成、理论卡尺、边缘对、受限位姿、合成评测和当前边界 |
| [总体胶路三套三档合成样本集](algo/route-sample-sets.md) | 三套独立模板、三档缺陷密度、位置覆盖、界面选择和模板路线校验 |
| [BF2-F491 RPN 胶条 RoI 定位接入](algo/rpn-locator-integration.md) | ONNX/RKNN 权重清单、Windows 前端调用、参数、相机内存帧和“不是像素掩膜”的边界 |
| [BF2-F491 胶条掩膜识别测试模式](algo/bf2-mask-recognition-mode.md) | 当前默认无模板链路：RPN RoI、512 裁剪、`mask.onnx`、二值掩膜和 UNKNOWN 边界 |
| [自生成总体胶路掩膜模型训练](algo/route-mask-model-training.md) | 360 张合成图、80/20 划分、MobileNetV3-Small U-Net、滑窗推理和冻结测试结果 |
| [相机电脑控制与工控机触发方案](algo/camera-control-modes-plan.md) | WPF 电脑软件触发、连续取景、工控机 Line2 外部触发、内存帧队列和硬件验收边界 |
| [旋转扫描矩形量测](algo/scanline-measurement.md) | 沿胶条方向生成扫描窗、左右边缘点、中心曲线、断胶/宽度/弯曲判定 |

## 部署

| 文档 | 内容 |
|---|---|
| [本地模型资产索引](../deployment/models/README.md) | RPN 胶条 RoI 与新增 BF2-F491 像素掩膜模型的规范名称、用途、输入输出和本地路径 |
| [M06 首轮部署包](../deployment/visionmaster/glue_m06_inspection_v1/README.md) | 正式命名且含内存帧接线的 VM 方案、VM 440 CPU 模型、M06 配套验证集和当前事实边界 |
| [BF2-F491 V2 资产包](../deployment/visionmaster/glue_bf2f491_inspection_v2/README.md) | 当前实际 VM 方案、V2 Nvidia 分割模型、真实图像数据集、哈希和本地资产边界 |
| [BF2-F491 胶条像素分割模型](../deployment/models/mask/bf2_f491_mask_unet_roi512_random80_seed20261220/README.md) | 当前默认 `mask.onnx` 的输入输出、推荐阈值、哈希、无模板接入和验收边界 |
| [自生成总体胶路掩膜模型](../deployment/models/route_mask/route_mask_unet512_random80_seed20261220/README.md) | route `mask.onnx` 的数据、滑窗推理、合成指标、哈希和非验收边界 |
| [VM 结果查看器](../deployment/vm-viewer/README.md) | 接收 VM 结果、双图同步或独立缩放平移、历史保存/回看、清理功能、构建和冒烟测试 |

## 项目与流程

| 文档 | 内容 |
|---|---|
| [Git 操作规范](project/git-workflow.md) | 分支模型、提交规范、同步/变基/推送与清理流程 |
| [老师指导意见落地工作规划](project/teacher-guidance-work-plan.md) | 前端、相机触发与工件轮次、胶路工作流、硬件采购和中文论文的任务拆解 |
| [VM 4.4 百分比选段胶路工作流](project/vm44-percent-route-inspection-workflow.md) | 按拍摄位置选择总体胶路局部段、位姿修正、边缘对量测和工件汇总的模块级方案 |
| [论文算法 vs 产品算法对照](project/thesis-vs-product-algorithm.md) | 两份材料的算法拆解、逐项对比、选型建议与证据引用 |

## 硬件

| 文档 | 内容 |
|---|---|
| [海康相机、镜头与触发核对](hardware/hikrobot-camera-lens-and-trigger-notes.md) | 当前相机/镜头参数、MVS/SDK 读取结果、启停和软件触发实测、Line2/Line5 边界 |
| [工控机—海康相机触发与接线对接](hardware/industrial-pc-camera-trigger-interface.md) | 可发给工控机侧的 4-pin 线序、PNP/NPN 接法、触发参数、启停边界和验收表 |
| [海康 USB 相机对比](hardware/hikrobot-usb-camera-comparison.pdf) | 候选 USB 相机的参数比较资料 |

## 归档

| 文档 | 内容 |
|---|---|
| [旧论文算法归档](../archive/legacy-paper-algorithm/README.md) | RPN、YOLO 反光、面积/骨架平均宽度、旧合成演示和历史文档 |
| [非主线文档归档](../archive/non-mainline-docs/README.md) | 硬件、采购、BOM、产品路线和汇报材料 |

## 数据

| 文档 | 内容 |
|---|---|
| [数据目录规范](../data/README.md) | 原始图像、标注、manifest、宽度真值和数据集划分规范 |

## 维护规则

1. 当前技术路线文档放在 `docs/algo/`；
2. 数据规范放在 `data/README.md`；
3. 非当前技术路线材料移入 `archive/`，不留在主文档入口；
4. 移动文档后必须检查相对链接；
5. 合成数据结果必须标明“非真实指标”，不得与正式验收结果混写。
