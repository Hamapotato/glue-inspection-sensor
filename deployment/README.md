# 部署资产

本目录集中保存可运行的部署包及其追溯清单。二进制方案、模型权重、验证图像
与标注属于本地资产，默认不提交到 Git；对应的 `README.md` 和
`bundle.json` 可以入库。

## 当前部署包

| 部署包 | 软件 | 用途 |
|---|---|---|
| [glue_m06_inspection_v1](visionmaster/glue_m06_inspection_v1/README.md) | VisionMaster 4.4 | 首轮胶条缺陷检测方案、VM 440 CPU 分割模型和 M06 配套验证集 |
| [vm-viewer](vm-viewer/README.md) | .NET 10 / WPF | 当前 BF2 无模板掩膜识别工作台；保留相机控制、三图展示和历史兼容 |

## 模型资产

[本地模型资产索引](models/README.md) 记录从训练和迁移目录整理出的规范名称、
用途、输入输出、文件哈希和本地忽略路径。当前包括 BF2-F491 RPN 胶条 RoI
定位模型，以及当前前端默认使用的 BF2-F491 胶条像素分割模型 `mask.onnx`。

## 目录规则

```text
deployment/
├── models/                 # 模型资产说明、追溯清单与本地权重映射
├── visionmaster/
│   └── <方案名>/
│       ├── README.md       # 使用说明和当前事实边界
│       ├── bundle.json     # 来源、正式命名、哈希和验证状态
│       ├── solution/       # 本地 .sol 方案
│       ├── models/         # 本地模型及配套文件
│       └── validation/     # 本地验证图像、掩膜和标签
└── vm-viewer/              # VM 结果前端源码、脚本和冒烟测试
    ├── README.md
    ├── bundle.json
    ├── src/
    ├── tests/
    └── scripts/
```

方案或模型被移动、重新导出后，必须同步更新 `bundle.json` 中的路径和
SHA-256，不能只修改文件名。

`deployment/models/` 保存模型说明、清单和哈希；本次按用户明确要求，将 BF2
掩膜 ONNX、route 掩膜 ONNX/检查点及 RPN 四个 ONNX/RKNN 权重从
`outputs/models/` 直接提交到 Git。其余生成输出仍由 `.gitignore` 忽略。

`vm-viewer` 当前只入库源码、脚本、说明和冒烟测试；自包含发布产物不进入 Git。
