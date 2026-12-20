# glue-inspection-sensor

基于机器视觉的车身涂胶在线检测仓库。

当前唯一算法主线：

```text
胶条/背景分割模型
  -> 概率图二值化与形态学后处理
  -> 沿涂胶方向生成旋转扫描矩形
  -> 每个矩形内定位左右胶条边缘点
  -> 左右边缘点中点形成实际中心曲线
  -> 断胶、宽窄不一致、弯曲判定
```

模型只负责胶条像素分割；缺陷由扫描窗中的边缘、宽度和中心线几何量测得到。

GitHub：[Hamapotato/glue-inspection-sensor](https://github.com/Hamapotato/glue-inspection-sensor)

## 当前状态

- [x] 确定“胶条分割模型 + 旋转扫描矩形”为唯一算法主线
- [x] 完成分割模型接口、二值后处理和主线流水线
- [x] 完成旋转扫描矩形、边缘中点曲线和缺陷判定
- [x] 扫描矩形横向宽度默认至少为实测胶宽的 3 倍
- [x] 归档旧论文 RPN、YOLO 反光、面积/骨架平均宽度等实现
- [x] 生成 `visiontrain-glue-binary-v5` 合成训练与导出数据
- [x] 完成 VisionMaster 首轮方案运行、正式命名和部署资产归档
- [x] 完成 VM 结果查看前端、TCP 通信、时间绑定、历史回看和清理
- [x] 完成 VM 内存帧发送脚本、配置和二进制组帧冒烟测试
- [x] 接入查看器内存帧接收、OK 零图片写入和 NG 原子保存
- [x] 将内存帧脚本、图形输出和 TCP 接线归档到正式 `glue_m06_inspection_v1.sol`
- [x] 归档当前 BF2-F491 V2 方案、实际 Nvidia 模型和真实图像数据集
- [x] 完成脱离 VM 的总体胶路模板、动态卡尺和边缘对自研原型
- [x] 生成三套不同总体胶路及 clean/occasional/severe 三档合成样本
- [x] 工作台接入模板选择、样本文件夹选择和三图本地检测链路
- [x] 工作台接入电脑软件触发、连续取景和工控机 Line2 外部触发控制
- [x] 工作台记住上次输入选择，并显示工控机 GPIO1 / Line2 数字状态波形
- [x] 工作台接入工件级无间隔连续执行、人工通过/不通过确认和数据清理语义
- [x] 工作台增加独立后台参数页，集中管理模型路径与边缘对检测参数
- [x] 取回 BF2-F491 RPN ONNX/RKNN 权重并接入前端胶条 RoI 定位与相机内存帧预览
- [x] 归档 BF2-F491 胶条像素分割模型 `mask.onnx`，记录输入输出、阈值、来源和哈希
- [x] 前端默认切换为 BF2 数据集 + RPN RoI + `mask.onnx` 无模板识别模式
- [x] 后台参数页一键同步切换 BF2/route 模型及各自 123/360 张样本
- [x] 生成 360 张总体胶路掩膜训练集并训练 route `mask.onnx`
- [x] 后台增加生成测试集预设，自动选择总体模板并用 route 模型掩膜执行总体胶路检测
- [x] 默认工作台去除 TCP 监听，改为本地输入模式
- [ ] 训练并部署经真实数据验证的胶条/背景分割模型
- [ ] 完成真实相机标定、尺寸验证和缺陷验收

## 目录

```text
.
├── algo/                    # 分割接口、扫描量测、判定、标定
├── configs/                 # 主线参数
├── scripts/                 # 数据集生成、导出、标定和演示入口
├── tests/                   # 主线单元测试
├── deployment/              # VM 方案、独立结果查看前端和部署说明
├── docs/
│   ├── README.md            # 文档索引
│   └── algo/                # 当前技术路线文档
├── data/                    # 数据规范与 manifest 模板
├── archive/
│   ├── legacy-paper-algorithm/
│   └── non-mainline-docs/
└── references/              # 版权与资料说明
```

## 快速入口

- [文档索引](docs/README.md)
- [算法主线方案](docs/algo/plan.md)
- [接口契约](docs/algo/interfaces.md)
- [旋转扫描矩形量测](docs/algo/scanline-measurement.md)
- [单相机标定计划](docs/algo/calibration-plan.md)
- [VisionTrain 数据准备](docs/algo/visiontrain-data-preparation.md)
- [VisionTrain 训练 SOP](docs/algo/visiontrain-training-sop.md)
- [VisionMaster 部署 SOP](docs/algo/visionmaster-deployment-sop.md)
- [VisionMaster 纯 VM 主线](docs/algo/visionmaster-pure-vm-mainline.md)
- [VisionMaster 拖拽端到端 SOP](docs/algo/visionmaster-dragdrop-end-to-end.md)
- [VisionMaster 内存图像帧传输](docs/algo/visionmaster-memory-frame.md)
- [定点分段模板检测方案](docs/algo/fixed-position-template-inspection.md)
- [M06 首轮部署包](deployment/visionmaster/glue_m06_inspection_v1/README.md)
- [BF2-F491 V2 资产包](deployment/visionmaster/glue_bf2f491_inspection_v2/README.md)
- [VM 结果查看器](deployment/vm-viewer/README.md)
- [M06 同轨迹验证数据集](docs/algo/m06-matched-validation-dataset.md)
- [自研总体胶路边缘对检测](docs/algo/route-edge-pair-inspection.md)
- [总体胶路三套三档合成样本集](docs/algo/route-sample-sets.md)
- [BF2-F491 RPN 胶条 RoI 定位接入](docs/algo/rpn-locator-integration.md)
- [本地模型资产索引](deployment/models/README.md)
- [BF2-F491 胶条像素分割模型](deployment/models/mask/bf2_f491_mask_unet_roi512_random80_seed20261220/README.md)
- [BF2-F491 胶条掩膜识别测试模式](docs/algo/bf2-mask-recognition-mode.md)
- [任务清单](docs/algo/tasks.md)
- [旧论文算法归档](archive/legacy-paper-algorithm/README.md)
- [非主线文档归档](archive/non-mainline-docs/README.md)
- [AI agent 协作规范](AGENTS.md)

## 常用命令

```powershell
# 单元测试
py -3 -m unittest discover -s tests -v

# VM 结果查看器冒烟测试（需要 .NET 10 SDK）
.\deployment\vm-viewer\scripts\test.ps1

# 双击或执行脚本启动查看器
.\deployment\vm-viewer\start-viewer.cmd

# 在仓库根目录直接启动同一个查看器
.\start-viewer.cmd

# VM 内存帧脚本编译和协议冒烟测试（需要 VisionMaster 4.4 和 .NET Framework）
.\deployment\visionmaster\glue_m06_inspection_v1\scripts\test-frame-sender.ps1

# 合成掩膜主线演示
py -3 scripts/demo_scanline.py --out outputs/demo

# 生成 v5 合成数据
py -3 scripts/generate_visiontrain_dataset.py `
  --out outputs/synthetic/visiontrain-glue-binary-v5-500 `
  --samples 500 `
  --seed 20261121

# 导出 VisionTrain 二分类标注
py -3 scripts/export_visiontrain_annotations.py `
  --source outputs/synthetic/visiontrain-glue-binary-v5-500 `
  --out outputs/visiontrain-export/visiontrain-glue-binary-v5-500-full

# 生成 M06 同轨迹验证集（1 张模板 + 19 正常 + 80 异常）
py -3 scripts/generate_m06_validation_dataset.py `
  --out outputs/m06-validation/glue-m06-matched-v1-100

# 生成三套总体模板、三档样本（每档 21 张，共 189 张）
py -3 scripts/generate_route_sample_sets.py `
  --out outputs/synthetic/glue-route-sample-sets-v2

# 生成 360 张总体胶路掩膜训练图，使用 GPU 训练并导出 ONNX
.\.venv\Scripts\python.exe scripts\generate_route_mask_dataset_360.py
.\.venv\Scripts\python.exe scripts\train_route_mask.py
```

## 验证边界

当前已有 VisionMaster 4.4 首轮方案及 VM 440 CPU 分割模型，并已在用户人工
运行中观察到断胶、过宽、过窄和气泡响应。尚无逐类命中数、误报率、耗时等
冻结指标；M06 验证集仍是合成数据，真实相机胶宽和缺陷验收也尚未完成。

当前 Windows 识别前端保留 BF2-F491 的无模板掩膜测试模式，并新增
`route-set-01/occasional` 生成测试集预设。无模板输入执行
`RPN RoI -> 512×512 裁剪 -> mask.onnx -> 原图坐标概率还原 -> 二值掩膜`。
无模板文件夹输入和相机内存帧只测试胶条像素识别能力，固定返回
`UNKNOWN / MASK_SEGMENTATION_ONLY`；生成测试集预设会自动选择
`route-set-01` 总体模板和 route `mask.onnx`，把模型概率输出按阈值二值化后
直接送入理论卡尺和边缘对检测。该入口不再读取 `masks/glue` 标注掩膜。

VM 结果查看器保留旧 TCP 协议代码作为兼容入口；当前默认工作台已改为 BF2
无模板掩膜识别模式，启动时不监听 `127.0.0.1:5001`。三套三档共
189 张高分辨率合成图的真值掩膜边缘对主判定全部匹配，但只证明合成样本和
自研量测链路自洽，不代表现有分割模型或真实产线已经验收。当前 81 项 Python
测试和前端冒烟测试均通过。

正式 `glue_m06_inspection_v1.sol` 已包含内存帧脚本、通信和图形输出接线；
VM 4.4 脚本 API 静态编译、帧字段和 OK 无缺陷明细冒烟测试通过。查看器源码
已接入同一 TCP 二进制协议：两张图直接从内存解码显示，OK 不生成图片或历史
记录，NG 原子写入历史目录。目前尚缺从正式方案连续运行、断线重连和实际
节拍验证，因此不能声明整条产线链路已经验收。

当前实际 V2 方案、Nvidia 模型和 123 张真实图像源数据已整理到
`glue_bf2f491_inspection_v2`。模型可用性由用户确认；数据集当前划分为
97/26/0，尚无独立冻结测试集，因此本资产归档不代表分割、缺陷或产线指标
已经验收。
