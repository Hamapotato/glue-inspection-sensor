# 模型产物与配置对应表

> 更新日期：2026-12-19
>
> 目的：区分“合成生成样本训练的演示模型”和“BF2-F491 实际标注样本训练模型”，
> 并说明 PyTorch、ONNX、RKNN 产物及对应配置。所有模型权重均位于被 `.gitignore`
> 排除的 `outputs/` 目录，不随 Git 提交；仓库只保留配置、训练脚本和文档。

## 1. 先看结论

| 类别 | 训练数据 | 当前用途 | 推荐产物 |
| --- | --- | --- | --- |
| 合成生成样本模型（Demo） | `make_demo_dataset.py` 生成的 200 张训练、40 张验证合成图 | 只验证推理链路和界面演示，不代表真实精度 | `outputs/demo/onnx/rpn.onnx`（CPU/ONNX）；RKNN 需另行导出 |
| BF2-F491 实际样本模型 | 实际标注样本，当前划分为训练 74 张、验证 25 张 | 板端真实相机与 RK3588 RKNN 检测 | `outputs/bf2_f491_rpn_320_w32_e120_seed0/rknn/rpn-fp16.rknn` |

当前板端真实相机加载的是 **BF2-F491 实际样本 FP16 RKNN 模型**，不是 Demo 模型。
当前两个运行的配置都只启用 RPN 定位（`reflect.enabled: false`），没有加载反光 YOLO
模型；不要把 RPN RoI 定位结果等同于胶条宽度测量或反光判定精度。

## 2. 合成生成样本模型（Demo）

生成与训练入口：

```powershell
powershell -ExecutionPolicy Bypass -File scripts\build-demo-weights.ps1
```

脚本先生成合成数据，再训练 RPN 演示权重并导出 ONNX。当前工作区产物：

| 阶段 | 路径 | 说明 |
| --- | --- | --- |
| PyTorch 训练权重 | `outputs/demo/rpn/best.pt` | 演示模型最佳权重 |
| PyTorch 末轮权重 | `outputs/demo/rpn/last.pt` | 第 40 轮权重 |
| 动态 ONNX | `outputs/demo/onnx/rpn.onnx` | CPU/ONNX 推理可用 |
| 静态 ONNX | `outputs/demo/onnx/rpn-static.onnx` | 输入固定，用于 RKNN 转换 |
| Anchor | `outputs/demo/anchors.json` | 必须与配置中的 `anchors_wh` 匹配 |
| RKNN | `outputs/demo/rknn/rpn.rknn` | `demo-rknn.yaml` 引用的目标文件；当前本地工作区未生成 |

相关配置：

| 配置 | 权重路径 | 当前状态 |
| --- | --- | --- |
| `configs/experiments/demo-rpn.yaml` | `outputs/demo/onnx/rpn.onnx` | 文件存在，可用于 ONNX/CPU 演示 |
| `configs/experiments/camera-rpn.yaml` | `outputs/demo/onnx/rpn.onnx` | 合成相机演示配置 |
| `configs/experiments/demo-rknn.yaml` | `outputs/demo/rknn/rpn.rknn` | 配置存在，当前本地缺少对应 `.rknn` 文件 |

## 3. BF2-F491 实际样本模型

训练数据与划分来自：

```text
data/manifest.csv
data/raw/
data/labels/roi/
data/splits/bf2-f491-train.txt
data/splits/bf2-f491-val.txt
```

当前训练指标记录为训练集 74 张、验证集 25 张，具体口径以
`outputs/bf2_f491_rpn_320_w32_e120_seed0/metrics.json` 为准。模型产物：

| 阶段 | 路径 | 说明 |
| --- | --- | --- |
| PyTorch 训练权重 | `outputs/bf2_f491_rpn_320_w32_e120_seed0/best.pt` | 第 110 轮最佳权重 |
| PyTorch 末轮权重 | `outputs/bf2_f491_rpn_320_w32_e120_seed0/last.pt` | 第 120 轮权重 |
| 动态 ONNX | `outputs/bf2_f491_rpn_320_w32_e120_seed0/onnx/rpn.onnx` | CPU/ONNX 推理使用 |
| 静态 ONNX | `outputs/bf2_f491_rpn_320_w32_e120_seed0/onnx/rpn-static.onnx` | RKNN 转换输入 |
| Anchor | `outputs/bf2_f491_rpn_320_w32_e120_seed0/onnx/anchors.json` | 9 个 K-means anchor |
| RKNN FP16 | `outputs/bf2_f491_rpn_320_w32_e120_seed0/rknn/rpn-fp16.rknn` | **当前推荐部署模型** |
| RKNN INT8 | `outputs/bf2_f491_rpn_320_w32_e120_seed0/rknn/rpn-int8.rknn` | 速度对照，精度有损失 |
| 部署副本 ONNX | `outputs/bf2_f491_rknn_deploy/models/rpn-static.onnx` | 板端部署包中的静态 ONNX |

当前 BF2-F491 RPN 是**定位模型**，输出 `cls/reg` 解码后的 RoI 矩形
`[x1,y1,x2,y2]`，不输出像素级胶条掩膜。当前板端真实相机配置只使用该 RoI，
未启用标准胶路卡尺，也没有接入 BF2-F491 V2 的 VM 分割模型。

`data/labels/mask/<image_id>.png` 是从 COCO 风格逐图标注里的
`segmentation` 多边形栅格化生成的真值掩膜：

```text
scripts/import_roi_annotations.py --mask-out data/labels/mask
```

这些掩膜只用于离线评估/回放验证，不是 RPN 推理输出，也不是实时相机分割结果。

相关配置及用途：

| 配置 | 权重路径 | 用途 |
| --- | --- | --- |
| `configs/experiments/bf2-f491-rpn.yaml` | `.../bf2_f491_rpn_320_w32_e120_seed0/onnx/rpn.onnx` | CPU/ONNX |
| `configs/experiments/bf2-f491-rknn.yaml` | `.../bf2_f491_rpn_320_w32_e120_seed0/rknn/rpn-fp16.rknn` | RK3588 RKNN |
| `configs/experiments/bf2-f491-rknn-int8.yaml` | `.../bf2_f491_rpn_320_w32_e120_seed0/rknn/rpn-int8.rknn` | INT8 对照 |
| `configs/experiments/bf2-f491-rknn-camera.yaml` | `.../bf2_f491_rpn_320_w32_e120_seed0/rknn/rpn-fp16.rknn` | **当前板端真实相机配置** |

板端运行目录的相对路径与仓库一致：

```text
/opt/glue/outputs/bf2_f491_rpn_320_w32_e120_seed0/rknn/rpn-fp16.rknn
/opt/glue/configs/experiments/bf2-f491-rknn-camera.yaml
```

`/opt/glue/run-glue-app.sh` 默认加载 `bf2-f491-rknn-camera.yaml`，因此板端相机检测
加载的是上述 FP16 RKNN 模型。

## 4. 本地文件校验值

以下 SHA256 为 2026-12-19 对当前构建机 `outputs/` 中实际文件的核对结果，可用于
确认拷贝的不是另一套模型：

| 模型 | 路径 | SHA256 |
| --- | --- | --- |
| Demo PyTorch | `outputs/demo/rpn/best.pt` | `8C0B8DE80082698E34C5A68C2C4B72A0CD2696147D2BDB07905ECE318404D6D8` |
| Demo ONNX | `outputs/demo/onnx/rpn.onnx` | `F85CC1E3B13A8D936B980F159709EE2B55CA3B6CADFE655627418D822C492C91` |
| Demo 静态 ONNX | `outputs/demo/onnx/rpn-static.onnx` | `FB84B4E24E555AFE24DE9D9142C900C78846C883C98043B635E5E3D680291BAE` |
| BF2-F491 PyTorch | `outputs/bf2_f491_rpn_320_w32_e120_seed0/best.pt` | `4FD3EDF175DE97194DCECF837C9555559A02B4DF58063B537655E96367503455` |
| BF2-F491 ONNX | `outputs/bf2_f491_rpn_320_w32_e120_seed0/onnx/rpn.onnx` | `328C4D7510FFB617361B3868B47645FF8AEA6DD36B15B94B3460C38206130323` |
| BF2-F491 RKNN FP16 | `outputs/bf2_f491_rpn_320_w32_e120_seed0/rknn/rpn-fp16.rknn` | `62811F20210C3915B27CED5FDEC0F5C23B04FD7AF07503AD30562C2F73F58BBA` |
| BF2-F491 RKNN INT8 | `outputs/bf2_f491_rpn_320_w32_e120_seed0/rknn/rpn-int8.rknn` | `A5039F1C3A74F305F57363219828B58DC103349BE8FB3AD6B303B6FA718FE031` |

Windows 上可重新计算：

```powershell
Get-FileHash outputs\bf2_f491_rpn_320_w32_e120_seed0\rknn\rpn-fp16.rknn -Algorithm SHA256
```

Linux 上可重新计算：

```bash
sha256sum outputs/bf2_f491_rpn_320_w32_e120_seed0/rknn/rpn-fp16.rknn
```

## 5. 使用边界

1. Demo 模型由合成样本训练，只能用于验证软件和 NPU 推理链路，不能报告为真实现场精度。
2. BF2-F491 模型当前只验证 RPN RoI 定位；不能替代真实宽度标定、反光检测或整机验收。
3. `.pt`、`.onnx`、`.rknn` 权重及 `outputs/` 下的评测产物均不进入 Git；换机构建时需从构建机或部署包单独拷贝。
4. 切换模型时必须同时检查配置中的 `weights`、输入尺寸、anchor、阈值和板端相对路径。
