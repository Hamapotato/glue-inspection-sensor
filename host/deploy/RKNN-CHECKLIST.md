# RKNN NPU 验证：前置工作清单

> 适用：**RK3588（Rockchip）**。当前主控为 Qualcomm QCS8550 的板子请看 [NPU-QCS8550.md](NPU-QCS8550.md)；本清单仅作备用。

> 目标：把 RPN 从 CPU（ONNX/tract）切到 RK3588 NPU（RKNN）。
> 当前状态：**已在 TL3588-EVM 完成转换、编译、对拍和板端实测**。
> - 推荐方案：FP16 `rpn-fp16.rknn`，Top-1 IoU `0.8625`、命中率 `96%`、locate p50 `6.55 ms`、完整链路 `37.5 fps`；
> - INT8 `rpn-int8.rknn` 速度更快（locate p50 `3.50 ms`），但 Top-1 IoU 降至 `0.7906`、`verify_rknn.py` reg 误差超阈值，仅作对照；
> - 推荐配置：`configs/experiments/bf2-f491-rknn.yaml`（FP16），对照配置：`configs/experiments/bf2-f491-rknn-int8.yaml`。
> - BF2-F491 完整板端转换/实测流程见 [docs/project/bf2-f491-rk3588-deploy.md](../../docs/project/bf2-f491-rk3588-deploy.md)。

## 1. 已完成（仓库内可核查）

| 项 | 内容 | 位置 |
| --- | --- | --- |
| 静态 ONNX | RPN 静态 batch 导出（RKNN 要求），输入 `[1,1,320,320]`；算子 `Conv / Mul / Reshape / Sigmoid / Transpose`（均为 RKNN 常规支持算子） | `scripts/export_onnx.py --rpn-static` |
| 转换脚本 | 自动生成 320×320 letterbox 校准集 → `rknn.config(mean=0,std=255)` → 量化/FP16 → `.rknn`；转换前检查静态维并打印算子；支持 `--no-quant`、`--quantized-dtype`、`--quantized-algorithm` | `scripts/export_rknn.py` |
| 板端验证脚本 | RKNN vs ONNX：原始 cls/reg 输出误差 + 解码框 IoU；判据 reg 误差 <0.05 | `scripts/verify_rknn.py` |
| 前置检查 | 按角色（转换/推理）检查平台、Python 包、ONNX 静态性、校准集、`librknnrt.so`、NPU 设备、`.rknn` | `scripts/rknn_preflight.py` |
| Rust 运行时 | `rknn` feature：`dlopen("librknnrt.so")`，UINT8/NHWC 输入、anchors/解码/NMS 与 ONNX 路径共用；`rknn_output` FFI 布局有回归测试；失败回退启发式并写 `notes` | `host/crates/infer/src/rknn.rs` |
| 配置 | `locate.type=rknn`；BF2-F491 推荐 FP16 与 INT8 对照，以及演示/相机配置 | `configs/experiments/bf2-f491-rknn*.yaml`、`demo-rknn.yaml`、`camera-rknn.yaml` |
| 权重获取 | `fetch_demo_weights.py` 同时拉 `rpn.onnx` 与 `rpn-static.onnx` | `scripts/fetch_demo_weights.py` |

验证方式（任意机器可跑，检查本地缺什么）：

```bash
python3 scripts/rknn_preflight.py              # 自动判断转换/板端角色
python3 scripts/rknn_preflight.py --role convert
python3 scripts/rknn_preflight.py --role runtime
```

## 2. 外部依赖（当前状态）

| 依赖 | 用途 | 当前解决方式 |
| --- | --- | --- |
| `rknn-toolkit2 2.3.2` | ONNX → RKNN 转换 | 已用 TL3588-EVM 资料包 `Demo.zip` 内的 aarch64 wheel 在板端 Python 3.10 venv 完成转换；x86_64 Linux 仍是可选路径 |
| 板端 `librknnrt.so` | RKNN 运行时 | 板端 `/usr/lib/librknnrt.so` 已存在，版本 `2.3.2`；可用 `GLUE_RKNN_LIB` 指定 |
| 板端 NPU 设备 | 推理执行 | `/dev/dri/renderD128~130` 已存在，NPU 推理实测通过 |
| `.rknn` 文件 | 板端推理 | 已生成 `rpn-fp16.rknn`（推荐）与 `rpn-int8.rknn`（对照） |

## 3. 执行顺序

```bash
# ① 构建机（Windows）：导出静态 ONNX（已有演示权重时）
python scripts/export_onnx.py --rpn-weights outputs/demo/rpn/best.pt --rpn-static --out outputs/demo/onnx

# ② 转换机（x86_64 Linux）
pip install rknn-toolkit2
python3 scripts/rknn_preflight.py --role convert          # 全部 OK 再继续
python3 scripts/export_rknn.py \
    --onnx outputs/demo/onnx/rpn-static.onnx \
    --out  outputs/demo/rknn/rpn.rknn

# ③ 拷 .rknn 到板端 outputs/demo/rknn/，然后板端：
python3 scripts/rknn_preflight.py --role runtime
python3 scripts/verify_rknn.py \
    --rknn outputs/demo/rknn/rpn.rknn \
    --onnx outputs/demo/onnx/rpn-static.onnx

# ④ 板端构建带 NPU 的软件并运行
cd host && cargo build --release -p glue-agent --features rknn
./target/release/glue-agent --config ../configs/experiments/camera-rknn.yaml \
    --camera --frames 100 --mm-per-px 0.0833 --state ../outputs/camera.jsonl
```

## 4. 验收标准与风险

| 项 | 标准 |
| --- | --- |
| 转换成功 | `export_rknn.py` 输出 `.rknn`，无算子不支持报错 |
| 数值一致 | FP16：`verify_rknn.py` 最差 reg 误差 `0.03734 < 0.05`，10 张验证图 top-IoU `0.9962~0.9991`；INT8 为 `0.65907`，未通过 |
| 板端可跑 | `preflight --role runtime` 仅剩 `.rknn` 文件项时补入模型即可；`glue-cli/glue-agent --features rknn` 编译通过并成功初始化 NPU |
| 性能 | 板端 BF2-F491 FP16：locate p50 `6.55 ms`，完整链路 p50 `26.00 ms`（37.5 fps）；CPU 基线完整链路 p50 `96.06 ms`（10.3 fps） |

风险：
1. 个别算子量化不支持 → 先 `--no-quant` 排查，再调 `quantized_algorithm`/混合量化；
2. 转换工具与板端运行库版本不一致 → `rknn_init` 失败；
3. 当前 BF2-F491 的 INT8 校准使用 50 张训练集真实图（74 张中选取）；换型或现场光照变化后仍需重新校准和复测；
4. 动态 batch 的 ONNX 不能转换，必须用 `--rpn-static` 版本。
