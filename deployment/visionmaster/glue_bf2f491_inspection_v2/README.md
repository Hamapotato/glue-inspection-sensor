# BF2-F491 V2 胶条检测资产包

> 方案正式名：`glue_bf2f491_inspection_v2`
> 软件：VisionMaster 4.4
> 模型：`glue_bg_seg_bf2f491_real_v2_v001_Nvidia.bin`
> 数据：`bf2-f491-real-v2-20261208`
> 状态：当前资产已整理；模型可用性由用户确认，尚未形成冻结测试指标

## 1. 本包用途

本包把当前实际使用的 VM 方案、BF2-F491 V2 Nvidia 胶条分割模型以及原始
VisionTrain 工作数据集中到一个可追溯目录中，并使用正式文件名。

本次整理只改变目录和文件命名，以及方案内部 `SolutionName`。模型文件保持
字节一致，数据集保持字节一致。资产存在或用户确认模型可用，不等于真实缺陷
检出率、误报率和端到端性能已经验收。

## 2. 目录

```text
glue_bf2f491_inspection_v2/
├── README.md
├── bundle.json
├── dataset-manifest.csv
├── classified-photos-manifest.csv
├── solution/
│   └── glue_bf2f491_inspection_v2.sol
├── models/
│   └── glue_bg_seg_bf2f491_real_v2_v001_Nvidia.bin
├── dataset/
│   └── bf2-f491-real-v2-20261208/
│       ├── images/
│       ├── originImage/
│       ├── images.zip
│       └── project.xml
├── photos/
│   └── bf2-f491-classified/
├── archives/
│   └── bf2-f491-glue-photos.zip
└── source/
    └── beifen-memory.sol
```

`models/`、`dataset/`、`photos/`、`archives/` 和 `source/` 是本地部署
资产，不进入 Git。正式 `.sol`、本说明、`bundle.json` 和两个 CSV 清单可以
入库。

## 3. 资产对应关系

| 资产 | 正式位置 | 原始来源 | Git |
|---|---|---|---|
| 当前方案 | `solution/glue_bf2f491_inspection_v2.sol` | `deployment/visionmaster/glue_m06_inspection_v1/solution/beifen-memory.sol` | 入库 |
| 原始方案副本 | `source/beifen-memory.sol` | 同一来源文件的逐字节副本 | 本地保留 |
| V2 Nvidia 模型 | `models/glue_bg_seg_bf2f491_real_v2_v001_Nvidia.bin` | `D:\VMProjects\base\data\1\Flaw_1_100_202612081847046_V2_Nvidia.bin` | 本地保留 |
| 实际数据集 | `dataset/bf2-f491-real-v2-20261208/` | `D:\VMProjects\base\base\1` | 本地保留 |
| 数据校验清单 | `dataset-manifest.csv` | 根据上述数据集生成 | 入库 |
| 分类照片 | `photos/bf2-f491-classified/` | 仓库根目录 `BF2-F491涂胶照片/` | 本地保留 |
| 照片压缩包 | `archives/bf2-f491-glue-photos.zip` | 仓库根目录 `BF2-F491涂胶照片.zip` | 本地保留 |
| 分类照片清单 | `classified-photos-manifest.csv` | 根据分类照片生成 | 入库 |

用户确认上述 Nvidia 模型为当前实际可用胶条分割模型。

## 4. 方案整理结果

方案正式副本的整理规则：

```text
origin:
  beifen-memory.sol
  internal SolutionName = beifen-memory

formal:
  glue_bf2f491_inspection_v2.sol
  internal SolutionName = glue_bf2f491_inspection_v2
```

保留原始 `source/beifen-memory.sol`，便于核对来源。正式方案共有 144 个压缩
条目和 120 个模块附件图。正式方案在当前 VisionMaster 中的最后保存时间为
`2026-12-13 15:15:32`；与最初来源副本相比，`VmServer.xml`、流程控制和
框架数据发生更新，模块附件也重新编号为 `031640` 至 `031644` 五组。120 个
附件均能在源数据中找到 SHA-256 相同的图片。

本包没有改变 VM 内的模块连接、卡尺轨迹、阈值、模型类别映射或执行设备。

## 5. V2 模型

```text
formal_name:
  glue_bg_seg_bf2f491_real_v2_v001_Nvidia.bin

source_name:
  Flaw_1_100_202612081847046_V2_Nvidia.bin

size_bytes:
  4147691

sha256:
  BE4E70194BC104B4733C8118BAE8954642CE7297447236C19D9BF813BA96CB46
```

模型文件只是改名复制，文件内容未修改。加载方案时如果 VM 提示模型路径失效，
重新选择本包中的正式模型文件即可。

## 6. 数据集

源数据目录已完整复制，共 681 个文件，总计 `247674777` 字节。

| 内容 | 数量 |
|---|---:|
| JPG | 246 |
| PNG | 202 |
| JSON | 226 |
| TXT | 5 |
| XML | 1 |
| ZIP | 1 |

数据结构：

```text
bf2-f491-real-v2-20261208/
├── images/
│   ├── *.jpg
│   ├── *.json
│   ├── dataset.json
│   ├── LabelFiltering.json
│   ├── label_color.txt
│   ├── mark.txt
│   └── data/
├── originImage/
├── images.zip
└── project.xml
```

`images/dataset.json` 当前记录：

| 项目 | 数量 |
|---|---:|
| 图像 | 123 |
| train | 97 |
| val | 26 |
| test | 0 |
| 类别 | 2，`background` / `glue` |

当前没有独立冻结测试集，因此该数据集不能单独给出正式验收指标。数据划分、
后续测试集冻结和指标口径仍按 [P0 规范](../../../docs/algo/p0-spec.md) 执行。

`dataset-manifest.csv` 记录了每个源文件相对路径、字节数和 SHA-256，可用于
核对复制后的数据集。

分类照片目录包含 250 张 JPG，其中：

| 分类 | 数量 |
|---|---:|
| OK | 125 |
| NG | 2 |
| 未分类 `base` | 123 |

分类照片按 `工单/判定/相机/文件` 组织，独立清单记录 250 个文件的路径、
字节数和 SHA-256。原始照片压缩包保留在 `archives/`，其 SHA-256 为
`DDDA5F4BF9EDEBA99D982AD742313076223BACB12E735566D95A2E2889168773`。

## 7. 文件哈希

| 文件 | 大小（字节） | SHA-256 |
|---|---:|---|
| `solution/glue_bf2f491_inspection_v2.sol` | 64034323 | `E007338D07D4DB9FF715DBD833E7BE7348B184E138A6215320A66611DBFCA797` |
| `source/beifen-memory.sol` | 63983361 | `A1DBA5C453EFEF94668F74A898C7B24BE64A12762F3B7D42CCAF4FB7BDF17B19` |
| `models/glue_bg_seg_bf2f491_real_v2_v001_Nvidia.bin` | 4147691 | `BE4E70194BC104B4733C8118BAE8954642CE7297447236C19D9BF813BA96CB46` |
| `dataset-manifest.csv` | 75830 | `2309276DE4474E09247FF66E5E350F04BD1B8484491DD456E5BE4782C7D2E20A` |
| `classified-photos-manifest.csv` | 39604 | `B5DAFF8C16C649A40C55FD2D5B6B66EB6B0C3365FEDBC4AF5D889F7DA22CC47E` |

## 8. 使用步骤

1. 双击本包根目录的 `start-viewer.cmd` 启动 VM 结果查看器。
2. 用 VisionMaster 4.4 打开：

   ```text
   deployment/visionmaster/glue_bf2f491_inspection_v2/solution/glue_bf2f491_inspection_v2.sol
   ```

3. 检查 DL 图像分割模块加载的模型。如有必要，重新选择：

   ```text
   deployment/visionmaster/glue_bf2f491_inspection_v2/models/glue_bg_seg_bf2f491_real_v2_v001_Nvidia.bin
   ```

4. 检查模块类别仍为 `background/glue`，并确认执行设备与模型匹配。
5. 打开 `dataset/bf2-f491-real-v2-20261208/images/` 进行单图运行。
6. 核对原始图像、胶条掩膜、边缘对、中心点和缺陷结果。
7. 正式指标必须另建冻结测试集后统计，不能把本轮训练/验证数据直接当作验收集。

方案内部可能仍保存制作机器的模型绝对路径。移动资产包后，只移动文件而不在
VM 中重新选择模型，可能导致模型加载失败。

## 9. 校验命令

```powershell
$root = ".\deployment\visionmaster\glue_bf2f491_inspection_v2"

Get-FileHash -Algorithm SHA256 `
  "$root\solution\glue_bf2f491_inspection_v2.sol", `
  "$root\models\glue_bg_seg_bf2f491_real_v2_v001_Nvidia.bin"

(Import-Csv "$root\dataset-manifest.csv").Count
```

数据集共应有 681 条清单记录。

## 10. 当前边界

已确认：

- 用户指定的方案、模型和数据源路径有效；
- 模型是用户当前实际使用且可用的胶条分割模型；
- 方案、模型和数据已复制到本包；
- 数据集复制后与源目录 681 个文件的 SHA-256 一致；
- 分类照片 250 个文件已从仓库根目录移入本地资产区，并生成独立清单；
- 正式方案当前哈希和 VM 保存时间已记录，原始来源副本保留用于对照；
- 正式方案中的 120 个模块附件均能在源图像中找到 SHA-256 相同的文件。

尚未确认：

- 独立冻结测试集上的 S1-S4；
- 真实缺陷 Q1-Q6；
- 真实相机标定和毫米误差；
- VM 4.4 连续运行、断线重连和端到端节拍。

这些内容必须在真实数据和正式运行记录上填写，不能根据资产已归档推定通过。
